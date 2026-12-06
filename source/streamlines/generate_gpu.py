import bpy
import gpu
import numpy as np
from gpu.types import GPUTexture, Buffer, GPUStorageBuf, GPUShader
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
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

def _ndarray_to_texture(arr):
    vec_size = arr.shape[-1]
    pixel_format = {1:'R32F', 2:'RG32F', 4:'RGBA32F'}[vec_size] # no RGB32F... this is why we use SSBOs...

    buffer = Buffer('FLOAT', arr.shape, arr)
    texture = GPUTexture(size=(arr.shape[0], arr.shape[1], arr.shape[2]), layers=0, format=pixel_format, data=buffer)
    # texture.mipmap_mode(False, False) # either the documentation is wrong or this function is bugged
    texture.filter_mode(True) # just a boolean? sure, I guess
    return texture

def _size_to_ssbo(size: tuple[int], type: str):
    buffer = Buffer(type, size)
    return GPUStorageBuf(buffer)

def _read_ssbo(ssbo, dtype: np.dtype, shape: tuple[int]=None):
    buffer_out = ssbo.read()
    np_buffer = np.array(buffer_out).view(dtype=dtype)
    if shape is not None:
        np_buffer = np_buffer.reshape(shape)
    return np_buffer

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
) -> bpy.types.Curve:
    ###############################################################
    # now cache EVERYTHING POSSIBLE
    # - buffer/ssbo from vf should be cached in data wrangler (add function for invalidate cache)
    ###############################################################

    # prepare inputs
    data_dims = np.array(vf.size)
    world_dims = np.array(vf.dims)
    seed_count = int(np.prod(seed_dims, dtype=np.int32)) # causes error when un-casted... unsure why...
    step_count = iter_limit

    # create the textures/buffers
    data_wrangler = vf.cache_data(VFV_ATTR_VEC, context)
    # (vec3 texture stored as RGBA32F, so we just add an uninitialized extra column)
    vf_data = np.pad(data_wrangler.tensor, [(0,0)] * len(data_dims) + [(0,1)], mode='empty')
    vf_texture = _ndarray_to_texture(vf_data)
    sl_points_ssbo = _size_to_ssbo((2 * seed_count * step_count * 4), type='FLOAT') # (vec3 buffer stored as vec4)
    sl_ends_ssbo = _size_to_ssbo((2 * seed_count), type='INT')

    # dispatch it!
    shader = shader_wrapper.shader
    local_group_size = shader_wrapper.local_group_size
    shader.bind()
    shader.uniform_sampler('vf_input', vf_texture)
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
    sl_points = _read_ssbo(sl_points_ssbo, dtype=np.float32, shape=(-1, 2, step_count, 4))[..., :3]
    sl_ends = _read_ssbo(sl_ends_ssbo, dtype=np.int32, shape=(-1, 2))
    streamlines = [None] * len(sl_points)
    for i in range(len(streamlines)):
        streamlines[i] = np.concatenate(
            (
                sl_points[i][1][max(0,sl_ends[i][1]-1):0:-1], # backwards pass (doesn't include start)
                sl_points[i][0][:sl_ends[i][0]], # forwards pass (includes starting point)
            ),
            casting='no'
        )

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
    name: str='Vector Field'
) -> bpy.types.Curve:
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
    name: str='Vector Field'
) -> bpy.types.Curve:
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
    )

