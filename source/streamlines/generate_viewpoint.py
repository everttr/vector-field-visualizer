import bpy
import gpu
import numpy as np
import numpy.typing as npt
from math import ceil
from mathutils import Matrix, Vector
from ..globals import *
from ..vector_field.lib import *
from .lib import *
from .shaders import *
from .generate_gpu import generate_random_gpu

__all__ = [
    'generate_viewpoint',
]

# The algorithm in this file is adapted from the paper
#   View Point Evaluation and Streamline Filtering for Flow Visualization (2011)
#       by: Teng-Yok Lee, Oleg Mishchenko, Han-Wei Shen, Roger Crawfis
#       doi: https://doi.org/10.1109/TVCG.2010.212

# ~~~~~~~~~~~~~~~~~~~~
#        Helpers
# ~~~~~~~~~~~~~~~~~~~~

def w_divide(vec: Vector|np.ndarray) -> Vector|np.ndarray:
    if isinstance(vec, Vector):
        return vec.copy() / vec.w
    return vec.copy() / vec[3]

def w_multiply(vec: Vector|np.ndarray) -> Vector|np.ndarray:
    if isinstance(vec, Vector):
        return vec.copy() * vec.w
    return vec.copy() * vec[3]

def normalize_proj_matrix(
    proj_mat: Matrix,
    bounds_min: npt.ArrayLike,
    bounds_max: npt.ArrayLike,
) -> tuple[Vector, Vector]:
    '''Returns normalization constants such that ((proj_matrix @ point).xyz + offset) * scale
        is [0,1] for all points within bounds'''
    # calculate where bounds lie in image space
    corners_local = [
        Vector((bounds_min[0], bounds_min[1], bounds_min[2], 1)), # min, min, min
        Vector((bounds_min[0], bounds_min[1], bounds_max[2], 1)), # min, min, max
        Vector((bounds_min[0], bounds_max[1], bounds_min[2], 1)), # min, max, min
        Vector((bounds_min[0], bounds_max[1], bounds_max[2], 1)), # min, max, max
        Vector((bounds_max[0], bounds_min[1], bounds_min[2], 1)), # max, min, min
        Vector((bounds_max[0], bounds_min[1], bounds_max[2], 1)), # max, min, max
        Vector((bounds_max[0], bounds_max[1], bounds_min[2], 1)), # max, max, min
        Vector((bounds_max[0], bounds_max[1], bounds_max[2], 1)), # max, max, max
    ]
    corners_img = np.array([np.array(proj_mat @ corner) for corner in corners_local])
    for c in corners_img:
        if c[2] <= 0: # depth <= 0 means point behind camera
            raise OperatorError('Vector field not wholly visible in provided camera')
    corners_homogenized = np.array([w_divide(corner) for corner in corners_img])

    # calculate extrema
    min_u = np.min(corners_homogenized[:, 0])
    max_u = np.max(corners_homogenized[:, 0])
    range_u = max_u - min_u
    min_v = np.min(corners_homogenized[:, 1])
    max_v = np.max(corners_homogenized[:, 1])
    range_v = max_v - min_v
    min_d = np.min(corners_img[:, 2]) # use depth from pre-homogeneous-divide step
    max_d = np.max(corners_img[:, 2])
    range_d = max_d - min_d

    return (
        Vector((min_u, min_v)),     # image_offset
        Vector((range_u, range_v)), # image_range
        min_d,                      # depth_offset
        range_d                     # depth_range
    )

def normalize_ndarray(arr: np.ndarray, exclude_nonzero: bool=True) -> np.ndarray:
    min_val = None
    if exclude_nonzero:
        nonzero = np.nonzero(arr)
        if len(nonzero) > 0 and len(nonzero[0]) > 0:
            min_val = np.min(arr[nonzero])
    if min_val is None:
        min_val = np.min(arr)
    max_val = np.max(arr)
    range = max_val - min_val
    offset = np.maximum(
        np.subtract(arr, min_val, dtype=arr.dtype),
        0, dtype=arr.dtype)
    if range == 0:
        return offset
    return np.divide(offset, range, dtype=arr.dtype)

# ~~~~~~~~~~~~~~~~~~~~
#    Big Function(s)
# ~~~~~~~~~~~~~~~~~~~~

def generate_viewpoint(
    context: bpy.types.Context,
    camera: bpy.types.Object,
    vf: VectorFieldHandler,
    candidates_seed: int,
    candidates_seed_count: int,
    step_size: float,
    iter_limit: int=200,
    entropy_framebuffer_res: int=512,
    candidates_chosen: float=0.1,
    visual_factor: float=1.0,
    boundary_clip: bool=True,
    output_entropy_field: bool=False,
    output_entropy_framebuffers: bool=False,
    name: str='Vector Field',
) -> bpy.types.Curve:
    '''Generates streamlines as to maximize visibility of features to the provided viewing point'''
    # preliminary input checking
    nonflat_dims = 0
    for dim in vf.size:
        if dim > 1:
            nonflat_dims += 1
    if nonflat_dims < 3:
        raise OperatorError('Can only generate viewpoint streamlines on 3D vector fields')
    if camera is None:
        raise OperatorError('No camera provided');
    if camera.type != 'CAMERA':
        raise OperatorError('Provided camera object is not a camera');
    # calculate projection matrix from the vector field's local coords to the camera's image coords
    cam_mat = camera.calc_matrix_camera(context.view_layer.depsgraph)
    cam_world_to_local_mat = camera.matrix_world.inverted_safe()
    vf_local_to_world_mat = vf.obj.matrix_world.copy()
    # applied left to right (and don't forget it!)
    proj_mat = cam_mat @ cam_world_to_local_mat @ vf_local_to_world_mat
    # normalize matrix so projected VF points always lie in [0, 1] for XY plane
    bounds_min, bounds_max = vf.get_bounds()
    image_offset, image_range, depth_offset, depth_range = normalize_proj_matrix(proj_mat, bounds_min, bounds_max)
    # we also need matrices to be able to go in reverse (as far as I'm aware this can't be done with one 4x4)
    inv_proj_mat = cam_mat.inverted_safe()
    cam_to_vf_mat = vf.obj.matrix_world.inverted_safe() @ camera.matrix_world.copy()

    # ~~~~~~~~~~~~~~~~~~~~
    # generate many potential streamlines
    # ~~~~~~~~~~~~~~~~~~~~
    candidate_streamlines, vf_texture = generate_random_gpu(
        context=context,
        vf=vf,
        seed=candidates_seed,
        seed_count=candidates_seed_count,
        step_size=step_size,
        iter_limit=iter_limit,
        name=name,
        output_curve=False,
        boundary_clip=False, # we do this later
    )

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate view-independent entropy field
    # ~~~~~~~~~~~~~~~~~~~~
    # prepare inputs
    shader_wrapper = get_shader_entropy_field()
    efield_size = np.subtract(vf.size, 1, dtype=np.int32)
    world_dims = np.array(vf.dims)

    # create buffers
    entropy_texture = size_to_texture(
        size=[int(s) for s in efield_size],
        type='FLOAT',
        linear_filter=True,
        # CLAMP_TO_BORDER with linear interpolation
        # interpolates the outermost layer with the border :(
        extend_mode='EXTEND')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('vf_data', vf_texture)
    shader.image('entropy', entropy_texture)
    shader.uniform_float('world_dims', world_dims)
    gpu.compute.dispatch(
        shader,
        ceil(efield_size[0] / local_group_size[0]),
        ceil(efield_size[1] / local_group_size[1]),
        ceil(efield_size[2] / local_group_size[2])
    )

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate view-dependent maximum entropy framebuffer (MEF)
    # ~~~~~~~~~~~~~~~~~~~~
    # prepare inputs
    shader_wrapper = get_shader_mep_framebuffer()
    MEF_size = (max(1, int(entropy_framebuffer_res)), max(1, int(entropy_framebuffer_res)))
    # take at a minimum approx. X samples per grid cell intersected
    sample_count = min(2048, max(16, int(np.max(vf.size) * np.sqrt(3) * 3)))
    # put most inputs into uniform buffers (because min size for constants is 128 bytes)
    # and these UBOs have to be vec4s(?), so we package them as such
    mef_float_params = ndarray_to_uniform(np.concat((
        world_dims, (0,), # [0].xyz
        image_offset, image_range, # [1].xyzw
        (float(depth_offset), float(depth_range),), # [2].xy
    ), dtype=np.float32), type='FLOAT', vec4pad=True)
    mef_uint_params = ndarray_to_uniform(np.array((
        sample_count,
    ), dtype=np.uint32), type='UINT', vec4pad=True)

    # create buffers
    MEP_val_texture = size_to_texture(MEF_size, type='FLOAT')
    MEP_depth_texture = size_to_texture(MEF_size, type='FLOAT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('entropy', entropy_texture)
    shader.image('MEP_val', MEP_val_texture)
    shader.image('MEP_depth', MEP_depth_texture)
    shader.uniform_float('inv_proj_mat', inv_proj_mat)
    shader.uniform_float('cam_to_vf_mat', cam_to_vf_mat)
    shader.uniform_block('float_params', mef_float_params)
    shader.uniform_block('uint_params', mef_uint_params)
    gpu.compute.dispatch(
        shader,
        ceil(MEF_size[0] / local_group_size[0]),
        ceil(MEF_size[1] / local_group_size[1]),
        1
    )

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate priority for each potential streamline (omega_s)
    # ~~~~~~~~~~~~~~~~~~~~
    # prepare inputs
    shader_wrapper = get_shader_priority()
    max_streamline_len = 0
    for s in candidate_streamlines:
        if len(s) > max_streamline_len:
            max_streamline_len = len(s)
    sl_points = np.zeros((len(candidate_streamlines), max_streamline_len, 4), dtype=np.float32) # (vec3 buffer stored as vec4)
    sl_ends = np.zeros(len(candidate_streamlines), dtype=np.int32)
    for i, s in enumerate(candidate_streamlines):
        sl_points[i, :len(s), :3] = s
        sl_ends[i] = len(s)

    # create buffers (luckily all the entropy/framebuffer data stays on the GPU!)
    sl_points_ssbo = ndarray_to_ssbo(sl_points, type='FLOAT')
    sl_ends_ssbo = ndarray_to_ssbo(sl_ends, type='INT')
    priority_ssbo = size_to_ssbo(len(candidate_streamlines), type='FLOAT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('entropy', entropy_texture)
    shader.uniform_sampler('MEP_val', MEP_val_texture)
    shader.uniform_sampler('MEP_depth', MEP_depth_texture)
    shader.storage_block('sl_points', sl_points_ssbo)
    shader.storage_block('sl_ends', sl_ends_ssbo)
    shader.storage_block('priority', priority_ssbo)
    shader.uniform_int('max_points', max_streamline_len)
    shader.uniform_int('num_streamlines', len(candidate_streamlines))
    shader.uniform_float('local_to_camera_mat', proj_mat)
    shader.uniform_float('world_dims', world_dims)
    shader.uniform_float('image_offset', image_offset)
    shader.uniform_float('image_range', image_range)
    shader.uniform_float('visual_factor', visual_factor)
    gpu.compute.dispatch(
        shader, ceil(len(candidate_streamlines) / local_group_size[0]), 1, 1)

    # interpret results
    priorities = read_from_gpu(priority_ssbo, dtype=np.float32)
    print(f'priorities min: {np.min(priorities)}')
    print(f'priorities max: {np.max(priorities)}')

    # ~~~~~~~~~~~~~~~~~~~~
    # select only the highest priority streamlines
    # (the Teng-Yok Lee et al. use a more involved algorithm which adds
    #   them back until an expected entropy density is met, but I don't
    #   have the time to implement that currently)
    # todo: this selection algorithm, as described above
    # ~~~~~~~~~~~~~~~~~~~~
    order = np.argsort(priorities, axis=0) # can only sort ascending in this numpy ver
    selected = order[-min(len(candidate_streamlines)-1,
        max(0, ceil(len(candidate_streamlines) * candidates_chosen))):]
    streamlines = [candidate_streamlines[i] for i in selected]

    # ~~~~~~~~~~~~~~~~~~~~
    # beautify & convert to curve data
    # ~~~~~~~~~~~~~~~~~~~~
    # we only clip now because it really only matters visually
    # (beyond very small inaccuracies in priority calculation. oh boo-hoo.)
    if boundary_clip:
        clip_streamlines(streamlines, bounds_min, bounds_max, data_size=vf.size)

    curve = create_curve_from_streamlines(f'{name} Viewpoint', streamlines)

    # ~~~~~~~~~~~~~~~~~~~~
    # optionally create volume, temporary image data-blocks for the
    #   entropy data; for debugging and also just to look cool!
    # ~~~~~~~~~~~~~~~~~~~~
    if output_entropy_field:
        # create volume data from 3D entropy field
        entropy_data = read_from_gpu(entropy_texture, dtype=np.float32, shape=efield_size)
        create_volume_from_field(context, vf, field=entropy_data, bounds_max=bounds_max)
    if output_entropy_framebuffers:
        # create images from MEP framebuffer values
        MEP_val_data = read_from_gpu(MEP_val_texture, dtype=np.float32, shape=MEF_size)
        MEP_depth_data = read_from_gpu(MEP_depth_texture, dtype=np.float32, shape=MEF_size)
        # normalize both values
        MEP_val_data = normalize_ndarray(MEP_val_data)
        MEP_depth_data = normalize_ndarray(MEP_depth_data)
        # write to images
        create_image_from_framebuffer(MEP_val_data, name=f'{name} MEP Entropy')
        create_image_from_framebuffer(MEP_depth_data, name=f'{name} MEP Depth')

    return curve

