import bpy
import gpu
import numpy as np
# from gpu.types import GPUTexture, Buffer, GPUStorageBuf, GPUShader
from math import ceil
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
#    Big Function(s)
# ~~~~~~~~~~~~~~~~~~~~

def generate_viewpoint(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    candidates_seed: int,
    candidates_seed_count: int,
    step_size: float,
    iter_limit: int=200,
    # something about max density
    candidates_chosen: float=0.1,
    name: str='Vector Field'
) -> bpy.types.Curve:
    '''Generates streamlines as to maximize visibility of features to the provided viewing point'''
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
    # ~~~~~~~~~~~~~~~~~~~~

    # prepare inputs
    shader_wrapper = get_shader_entropy_field()
    efield_size = np.subtract(vf.size, 1, dtype=np.int32)
    efield_totalsize = int(np.prod(efield_size, dtype=np.int32))
    world_dims = np.array(vf.dims)
    data_dims = np.array(vf.size)

    # create buffers
    entropy_ssbo = size_to_ssbo(efield_totalsize, type='FLOAT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('vf_data', vf_texture)
    shader.storage_block('entropy', entropy_ssbo)
    shader.uniform_float('world_dims', world_dims)
    shader.uniform_float('data_dims', data_dims)
    gpu.compute.dispatch(
        shader,
        ceil(efield_size[0] / local_group_size[0]),
        ceil(efield_size[1] / local_group_size[1]),
        ceil(efield_size[2] / local_group_size[2])
    )

    # our output is in entropy_ssbo,
    entropy = read_ssbo(entropy_ssbo, dtype=np.float32, shape=efield_size)

    # ~~~~~~~~~~~~~~~~~~~~
    # calculate maximum entropy framebuffer (MEF)
    # ~~~~~~~~~~~~~~~~~~~~
    # (able to do on CPU? requires ray intersections with entropy field grid)

    #########################################################
    # todo: implement me!
    #
    # input:
    #   framebuffer_width: int
    #   framebuffer_height: int (or maybe another way of calculating size)
    #   entropy field: efield_size, dtype=np.float32
    #   camera object: bpy.types.Object
    #   - use obj.calc_matrix_camera(depsgraph: bpy.types.Depsgraph)
    #   - https://docs.blender.org/api/current/bpy.types.Object.html#bpy.types.Object.calc_matrix_camera
    #   - maybe error check projection of pointcloud's bounding box corners to make sure everything's even visible
    # output:
    #   MEP_val: [framebuffer_width, framebuffer_width], dtype=np.float32
    #   MEP_depth: [framebuffer_width, framebuffer_width], dtype=np.float32
    #########################################################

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

    # create buffers
    entropy_texture = ndarray_to_texture(entropy)
    MEP_val_texture = ndarray_to_texture(MEP_val)
    MEP_depth_texture = ndarray_to_texture(MEP_depth)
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
    shader.uniform_float('world_dims', world_dims)
    shader.uniform_int('max_points', max_streamline_len)
    shader.uniform_int('num_streamlines', len(candidate_streamlines))
    gpu.compute.dispatch(
        shader, ceil(len(candidate_streamlines) / local_group_size[0]), 1, 1)

    # interpret results
    priorities = read_ssbo(priority_ssbo, dtype=np.int32)

    # ~~~~~~~~~~~~~~~~~~~~
    # select only the highest priority streamlines
    # (the Teng-Yok Lee et al. use a more involved algorithm which adds
    #   them back until an expected entropy density is met, but I don't
    #   have the time to implement that currently)
    # todo: this selection algorithm, as described above
    # ~~~~~~~~~~~~~~~~~~~~
    order = np.argsort(priorities, axis=0, descending=True)
    selected = order[:ceil(len(candidate_streamlines) * candidates_chosen)]
    streamlines = candidate_streamlines[selected]

    # ~~~~~~~~~~~~~~~~~~~~
    # convert to curve data
    # ~~~~~~~~~~~~~~~~~~~~
    curve = create_curve_from_streamlines(f'{name} Random', streamlines)

    return curve

