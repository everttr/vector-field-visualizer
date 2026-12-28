import bpy
import gpu
import numpy as np
from gpu.types import GPUShader
from math import ceil
from typing import Callable
from ..globals import *
from ..vector_field.lib import *
from .lib import *
from .shaders import *

__all__ = [
    'generate_grid_gpu',
    'generate_random_gpu',
]

# ~~~~~~~~~~~~~~~~~~~~
#    Big Function(s)
# ~~~~~~~~~~~~~~~~~~~~

def _generate(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    shader_wrapper: ComputeShaderWrapper,
    set_uniforms: Callable[[GPUShader], None],
    seed_dims: tuple[int],
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
    boundary_clip: bool=True,
) -> bpy.types.Curve | np.ndarray:
    # prepare inputs
    bounds_min, bounds_max = vf.get_bounds()
    data_dims = np.array(vf.size)
    world_dims = np.array(vf.dims)
    seed_count = int(np.prod(seed_dims, dtype=np.int32)) # causes error when un-casted... unsure why...
    step_count = iter_limit

    # create the textures/buffers
    data_wrangler = vf.cache_data(VFV_ATTR_VEC, context)
    # (vec3 texture stored as RGBA32F, so we just add an uninitialized extra column)
    vf_data = np.pad(data_wrangler.tensor, [(0,0)] * len(data_dims) + [(0,1)], mode='empty')
    vf_texture = ndarray_to_texture(vf_data, type='FLOAT', vec_size=4)
    sl_points_ssbo = size_to_ssbo(2 * seed_count * step_count * 4, type='FLOAT') # (vec3 buffer stored as vec4)
    sl_ends_ssbo = size_to_ssbo(2 * seed_count, type='INT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('vf_data', vf_texture)
    shader.storage_block('sl_points', sl_points_ssbo)
    shader.storage_block('sl_ends', sl_ends_ssbo)
    shader.uniform_float('world_dims', world_dims)
    shader.uniform_int('step_count', step_count)
    shader.uniform_float('step_size', step_size)
    set_uniforms(shader)
    gpu.compute.dispatch(
        shader,
        ceil(seed_dims[0] / local_group_size[0]),
        ceil(seed_dims[1] / local_group_size[1]),
        ceil(seed_dims[2] / local_group_size[2]))

    # interpret results
    # (vec3s are actually vec4s with a useless last element)
    sl_points = read_from_gpu(sl_points_ssbo, dtype=np.float32, shape=(-1, 2, step_count, 4))[..., :3]
    sl_ends = read_from_gpu(sl_ends_ssbo, dtype=np.int32, shape=(-1, 2))
    streamlines = [None] * len(sl_points)
    for i in range(len(streamlines)):
        streamlines[i] = np.concatenate(
            (
                sl_points[i][1][max(0,sl_ends[i][1]-1):0:-1], # backwards pass (doesn't include start)
                sl_points[i][0][:sl_ends[i][0]], # forwards pass (includes starting point)
            ),
            casting='no'
        )

    # optionally clip streamlines to boundaries
    if boundary_clip:
        clip_streamlines(streamlines, bounds_min, bounds_max, data_size=vf.size)

    # if for internal use, output raw data & texture for further calculations
    if not output_curve:
        return streamlines, vf_texture

    # convert to curve data
    curve = create_curve_from_streamlines(f'{name} Random', streamlines)

    return curve

def _set_uniforms_grid(shader, seed_dims):
    shader.uniform_int('seed_dims', seed_dims)
def generate_grid_gpu(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    grid_size: list[int],
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
    boundary_clip: bool=True,
) -> bpy.types.Curve | np.ndarray:
    seed_dims = np.array(grid_size)
    return _generate(
        context=context,
        vf=vf,
        shader_wrapper=get_shader_grid(),
        set_uniforms=lambda shader: _set_uniforms_grid(shader, seed_dims),
        seed_dims=seed_dims,
        step_size=step_size,
        iter_limit=iter_limit,
        name=name,
        output_curve=output_curve,
        boundary_clip=boundary_clip,
    )

def _set_uniforms_random(shader, seed, seed_count):
    shader.uniform_int('seed', seed)
    shader.uniform_int('seed_count', seed_count)
def generate_random_gpu(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    seed: int,
    seed_count: int,
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
    boundary_clip: bool=True,
) -> bpy.types.Curve | np.ndarray:
    # can't do pure-random seed because higher values are unstable... whoops
    # real_seed = int(np.array(np.random.bytes(4)).view(dtype=np.int32)) if seed is None else seed
    real_seed = np.random.randint(-10000, 10000) if seed is None else seed
    return _generate(
        context=context,
        vf=vf,
        shader_wrapper=get_shader_random(),
        set_uniforms=lambda shader: _set_uniforms_random(shader, real_seed, seed_count),
        seed_dims=(seed_count, 1, 1),
        step_size=step_size,
        iter_limit=iter_limit,
        name=name,
        output_curve=output_curve,
        boundary_clip=boundary_clip,
    )

