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

def normalize_proj_matrix(
    proj_mat: Matrix,
    bounds_min: npt.ArrayLike,
    bounds_max: npt.ArrayLike,
    normalize_z: bool=False, # depth normalization not necessary
) -> tuple[Vector, Vector]:
    '''Returns normalization constants such that ((proj_matrix @ point).xyz + offset) * scale
        is [0,1] for all points within bounds'''
    # calculate where bounds lie in image space
    corners_local = [
        Vector(bounds_min),                                    # min, min, min
        Vector((bounds_min[0], bounds_min[1], bounds_max[2])), # min, min, max
        Vector((bounds_min[0], bounds_max[1], bounds_min[2])), # min, max, min
        Vector((bounds_min[0], bounds_max[1], bounds_max[2])), # min, max, max
        Vector((bounds_max[0], bounds_min[1], bounds_min[2])), # max, min, min
        Vector((bounds_max[0], bounds_min[1], bounds_max[2])), # max, min, max
        Vector((bounds_max[0], bounds_max[1], bounds_min[2])), # max, max, min
        Vector(bounds_max),                                    # max, max, max
    ]
    # mathutils automatically adds, then removes the bias row in the vectors. thanks!
    corners_img = np.array([np.array(proj_mat @ corner) for corner in corners_local])
    for c in corners_img:
        if c[2] <= 0: # depth <= 0 means point behind camera
            raise Exception('Vector field not wholly visible in provided camera')

    # calculate extrema
    min_x = np.min(corners_img[:, 0])
    max_x = np.max(corners_img[:, 0])
    range_x = max_x - min_x
    min_y = np.min(corners_img[:, 1])
    max_y = np.max(corners_img[:, 1])
    range_y = max_y - min_y
    if normalize_z:
        min_z = np.min(corners_img[:, 2])
        max_z = np.max(corners_img[:, 2])
        range_z = max_z - min_z

    # construct matrix accordingly
    norm_offset = Vector((-min_x, -min_y, 0))
    norm_scale = Vector((1 / range_x, 1 / range_y, 1))
    if normalize_z:
        norm_offset[2] = -min_z
        norm_scale[2] = 1 / range_z

    return norm_offset, norm_scale

def normalize_ndarray(arr: np.ndarray, exclude_nonzero: bool=True) -> np.ndarray:
    min_val = np.min(arr[np.nonzero(arr)] if exclude_nonzero else arr)
    max_val = np.max(arr)
    range = max_val - min_val
    return np.divide(
        np.maximum(
            np.subtract(arr, min_val, dtype=arr.dtype),
            0, dtype=arr.dtype),
        range, dtype=arr.dtype
    )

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
    entropy_framebuffer_res: int=256,
    candidates_chosen: float=0.1,
    output_entropy_field: bool=False,
    output_entropy_framebuffers: bool=False,
    name: str='Vector Field',
) -> bpy.types.Curve:
    '''Generates streamlines as to maximize visibility of features to the provided viewing point'''
    # preliminary input checking
    if camera is None:
        raise Exception('No camera provided');
    if camera.type != 'CAMERA':
        raise Exception('Provided camera object is not a camera');
    # calculate projection matrix from the vector field's local coords to the camera's image coords
    cam_mat = camera.calc_matrix_camera(context.view_layer.depsgraph)
    cam_world_to_local_mat = camera.matrix_world.copy()
    cam_world_to_local_mat.invert()
    vf_local_to_world_mat = vf.obj.matrix_world.copy()
    # applied left to right (and don't forget it!)
    proj_mat = cam_mat @ cam_world_to_local_mat @ vf_local_to_world_mat
    # normalize matrix so projected VF points always lie in [0, 1] for XY plane
    bounds_min, bounds_max = vf.get_bounds()
    norm_offset, norm_scale = normalize_proj_matrix(proj_mat, bounds_min, bounds_max)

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
    )

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate view-independent entropy field
    #   & view-dependent maximum entropy framebuffer (MEF)
    # ~~~~~~~~~~~~~~~~~~~~
    # prepare inputs
    shader_wrapper = get_shader_entropy_field()
    efield_size = np.subtract(vf.size, 1, dtype=np.int32)
    efield_totalsize = int(np.prod(efield_size, dtype=np.int32))
    world_dims = np.array(vf.dims)
    MEP_size = (entropy_framebuffer_res, entropy_framebuffer_res)

    # create buffers
    entropy_texture = size_to_texture([int(s) for s in efield_size], type='FLOAT')
    MEP_val_texture = size_to_texture(MEP_size, type='FLOAT')
    MEP_depth_texture = size_to_texture(MEP_size, type='FLOAT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('vf_data', vf_texture)
    shader.image('entropy', entropy_texture)
    shader.image('MEP_val', MEP_val_texture)
    shader.image('MEP_depth', MEP_depth_texture)
    shader.uniform_float('world_dims', world_dims)
    shader.uniform_float('local_to_camera_mat', proj_mat)
    shader.uniform_float('norm_offset', norm_offset)
    shader.uniform_float('norm_scale', norm_scale)
    gpu.compute.dispatch(
        shader,
        ceil(efield_size[0] / local_group_size[0]),
        ceil(efield_size[1] / local_group_size[1]),
        ceil(efield_size[2] / local_group_size[2])
    )

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate priority for each potential streamline (omaga_s)
    # ~~~~~~~~~~~~~~~~~~~~
    # prepare inputs
    shader_wrapper = get_shader_priority()
    max_streamline_len = 0
    for s in candidate_streamlines:
        if len(s) > max_streamline_len:
            max_streamline_len = len(s)
    sl_points = np.zeros((len(candidate_streamlines), max_streamline_len, 4)) # (vec3 buffer stored as vec4)
    sl_ends = np.zeros(len(candidate_streamlines))
    for i, s in enumerate(candidate_streamlines):
        sl_points[i, :len(s), :3] = s
        sl_ends[i] = len(s)

    # create buffers (luckily all the entropy/framebuffer data stays on the GPU!)
    sl_points_ssbo = ndarray_to_ssbo(sl_points, type='FLOAT')
    sl_ends_ssbo = ndarray_to_ssbo(sl_ends, type='INT')
    priority_ssbo = size_to_ssbo(len(candidate_streamlines), type='INT')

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
    shader.uniform_float('norm_offset', norm_offset)
    shader.uniform_float('norm_scale', norm_scale)
    gpu.compute.dispatch(
        shader, ceil(len(candidate_streamlines) / local_group_size[0]), 1, 1)

    # interpret results
    priorities = read_from_gpu(priority_ssbo, dtype=np.int32)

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
    # convert to curve data
    # ~~~~~~~~~~~~~~~~~~~~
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
        MEP_val_data = read_from_gpu(MEP_val_texture, dtype=np.float32, shape=MEP_size)
        MEP_depth_data = read_from_gpu(MEP_depth_texture, dtype=np.float32, shape=MEP_size)
        # normalize both values
        MEP_val_data = normalize_ndarray(MEP_val_data)
        MEP_depth_data = normalize_ndarray(MEP_depth_data)
        # write to images
        create_image_from_framebuffer(MEP_val_data, name=f'{name} MEP Entropy')
        create_image_from_framebuffer(MEP_depth_data, name=f'{name} MEP Depth')

    return curve

