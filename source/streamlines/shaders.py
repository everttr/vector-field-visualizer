import bpy
import gpu
import numpy as np
from gpu.types import GPUShaderCreateInfo, GPUShader, GPUTexture, GPUStorageBuf, Buffer
from pathlib import Path

__all__ = [
    'ndarray_to_texture',
    'ndarray_to_ssbo',
    'size_to_texture',
    'size_to_ssbo',
    'read_ssbo',
    'ComputeShaderWrapper',
    'get_shader_grid',
    'get_shader_random',
    'get_shader_entropy_field',
    'get_shader_priority',
]

# ~~~~~~~~~~~~~~~~~~~~
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

_PIXEL_FORMAT_DICT = {
    'FLOAT':{1:'R32F', 2:'RG32F', 4:'RGBA32F'},
    'INT':{1:'R32I', 2:'RG32I', 4:'RGBA32I'},
    'UINT':{1:'R32UI', 2:'RG32UI', 4:'RGBA32UI'},
} # no RGB32X? this is why we use SSBOs...

def ndarray_to_texture(arr: np.ndarray, type: str, vec_size: int=1) -> GPUTexture:
    if vec_size > 1:
        texture_dims = arr.shape[:-1]
    else:
        texture_dims = arr.shape
    vec_size = arr.shape[-1] if len(arr.shape)>1 else 1
    pixel_format = _PIXEL_FORMAT_DICT[type][vec_size]

    buffer = Buffer(type, arr.shape, arr)
    texture = GPUTexture(size=(arr.shape[0], arr.shape[1], arr.shape[2]), layers=0, format=pixel_format, data=buffer)
    # texture.mipmap_mode(False, False) # either the documentation is wrong or this function is bugged
    texture.filter_mode(True) # just a boolean? sure, I guess
    return texture

def ndarray_to_ssbo(arr: np.ndarray, type: str) -> GPUStorageBuf:
    buffer = Buffer(type, arr.shape, arr)
    return GPUStorageBuf(buffer)

def size_to_texture(size: tuple[int], type: str, vec_size: int=1) -> GPUTexture:
    if vec_size > 1:
        texture_dims = arr.shape[:-1]
    else:
        texture_dims = arr.shape
    pixel_format = _PIXEL_FORMAT_DICT[type][vec_size]

    buffer = Buffer(type, size)
    texture = GPUTexture(size=texture_dims, layers=0, format=pixel_format, data=buffer)
    # texture.mipmap_mode(False, False) # either the documentation is wrong or this function is bugged
    texture.filter_mode(True) # just a boolean? sure, I guess
    return texture

def size_to_ssbo(size: int, type: str) -> GPUStorageBuf:
    buffer = Buffer(type, size)
    return GPUStorageBuf(buffer)

def read_ssbo(ssbo, dtype: np.dtype, shape: tuple[int]=None) -> np.ndarray:
    buffer_out = ssbo.read()
    np_buffer = np.array(buffer_out).view(dtype=dtype)
    if shape is not None:
        np_buffer = np_buffer.reshape(shape)
    return np_buffer

# ~~~~~~~~~~~~~~~~~~~~
#   Globals/Constants
# ~~~~~~~~~~~~~~~~~~~~

SHADER_SRC_PATH = Path(__file__).parent / 'shader_src'
SHADER_FILE_GRID = 'grid.glsl'
SHADER_FILE_RAND = 'rand.glsl'
SHADER_FILE_ENTROPY_FIELD = 'entropy_field.glsl'
SHADER_FILE_PRIORITY = 'priority.glsl'

GRID_LOCAL_GROUP_SIZE = (4, 4, 4) # product must be under min of 1024 (might need to fiddle with for performance)
GRID_SHADER = None
RAND_LOCAL_GROUP_SIZE = (64, 1, 1)
RAND_SHADER = None
ENTROPY_FIELD_LOCAL_GROUP_SIZE = (4, 4, 4)
ENTROPY_FIELD_SHADER = None
PRIORITY_LOCAL_GROUP_SIZE = (64, 1, 1)
PRIORITY_SHADER = None

# ~~~~~~~~~~~~~~~~~~~~
# Shader Instantiation
# ~~~~~~~~~~~~~~~~~~~~

class ComputeShaderWrapper:
    shader: GPUShader
    local_group_size: tuple[int]

    def __init__(self, shader: GPUShader, local_group_size: tuple[int]):
        self.shader = shader
        self.local_group_size = local_group_size

def get_shader_grid() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the grid-based streamline compute shader'''
    global SHADER_SRC_PATH
    global SHADER_FILE_GRID
    global GRID_LOCAL_GROUP_SIZE
    global GRID_SHADER

    if GRID_SHADER is None:
        shader_info = GPUShaderCreateInfo()
        shader_info.sampler(0, 'FLOAT_3D', 'vf_data')
        shader_info.storage_buf(0, 'vec3', 'sl_points[]', qualifiers={'WRITE'})
        shader_info.storage_buf(1, 'int', 'sl_ends[]', qualifiers={'WRITE'})
        shader_info.push_constant('IVEC3', 'seed_dims')
        shader_info.push_constant('VEC3', 'world_dims')
        shader_info.push_constant('UINT', 'step_count')
        shader_info.push_constant('FLOAT', 'step_size')
        shader_info.local_group_size(GRID_LOCAL_GROUP_SIZE[0], GRID_LOCAL_GROUP_SIZE[1], GRID_LOCAL_GROUP_SIZE[2])
        with (SHADER_SRC_PATH / SHADER_FILE_GRID).open('rt') as f:
            shader_info.compute_source(f.read())
        GRID_SHADER = ComputeShaderWrapper(gpu.shader.create_from_info(shader_info), GRID_LOCAL_GROUP_SIZE)
        del shader_info
    return GRID_SHADER

def get_shader_random() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the randomly-seeded streamline compute shader'''
    global SHADER_SRC_PATH
    global SHADER_FILE_RAND
    global RAND_LOCAL_GROUP_SIZE
    global RAND_SHADER

    if RAND_SHADER is None:
        shader_info = GPUShaderCreateInfo()
        shader_info.sampler(0, 'FLOAT_3D', 'vf_data')
        shader_info.storage_buf(0, 'vec3', 'sl_points[]', qualifiers={'WRITE'})
        shader_info.storage_buf(1, 'int', 'sl_ends[]', qualifiers={'WRITE'})
        shader_info.push_constant('INT', 'seed')
        shader_info.push_constant('UINT', 'seed_count')
        shader_info.push_constant('VEC3', 'world_dims')
        shader_info.push_constant('UINT', 'step_count')
        shader_info.push_constant('FLOAT', 'step_size')
        shader_info.local_group_size(RAND_LOCAL_GROUP_SIZE[0], RAND_LOCAL_GROUP_SIZE[1], RAND_LOCAL_GROUP_SIZE[2])
        with (SHADER_SRC_PATH / SHADER_FILE_RAND).open('rt') as f:
            shader_info.compute_source(f.read())
        RAND_SHADER = ComputeShaderWrapper(gpu.shader.create_from_info(shader_info), RAND_LOCAL_GROUP_SIZE)
        del shader_info
    return RAND_SHADER

def get_shader_entropy_field() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the entropy field calculation compute shader'''
    global SHADER_SRC_PATH
    global SHADER_FILE_ENTROPY_FIELD
    global ENTROPY_FIELD_LOCAL_GROUP_SIZE
    global ENTROPY_FIELD_SHADER

    if ENTROPY_FIELD_SHADER is None:
        shader_info = GPUShaderCreateInfo()
        shader_info.sampler(0, 'FLOAT_3D', 'vf_data')
        shader_info.image(0, 'R32I', 'INT_3D', 'entropy', qualifiers={'READ', 'WRITE'}) # ditto v (but this one's atomic for a dumb reason)
        shader_info.image(1, 'R32I', 'INT_2D', 'MEP_val', qualifiers={'READ', 'WRITE'}) # atomic operations count as both reads & writes
        shader_info.image(2, 'R32I', 'INT_2D', 'MEP_depth', qualifiers={'READ', 'WRITE'}) # ditto ^
        shader_info.push_constant('VEC3', 'world_dims')
        shader_info.push_constant('MAT4', 'local_to_camera_mat')
        shader_info.define('HISTOGRAM_LEN', '8') # might be good to fiddle with this number
        shader_info.define('DEPTH_INT_SCALE', '10000')
        shader_info.define('ENTROPY_INT_SCALE', '100000')
        shader_info.local_group_size(ENTROPY_FIELD_LOCAL_GROUP_SIZE[0], ENTROPY_FIELD_LOCAL_GROUP_SIZE[1], ENTROPY_FIELD_LOCAL_GROUP_SIZE[2])
        with (SHADER_SRC_PATH / SHADER_FILE_ENTROPY_FIELD).open('rt') as f:
            shader_info.compute_source(f.read())
        ENTROPY_FIELD_SHADER = ComputeShaderWrapper(gpu.shader.create_from_info(shader_info), ENTROPY_FIELD_LOCAL_GROUP_SIZE)
        del shader_info
    return ENTROPY_FIELD_SHADER

def get_shader_priority() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the entropy field calculation compute shader'''
    global SHADER_SRC_PATH
    global SHADER_FILE_PRIORITY
    global PRIORITY_LOCAL_GROUP_SIZE
    global PRIORITY_SHADER

    if PRIORITY_SHADER is None:
        shader_info = GPUShaderCreateInfo()
        shader_info.sampler(0, 'FLOAT_3D', 'entropy', qualifiers={'READ'})
        shader_info.sampler(1, 'FLOAT_2D', 'MEP_val', qualifiers={'READ'})
        shader_info.sampler(2, 'FLOAT_2D', 'MEP_depth', qualifiers={'READ'})
        shader_info.storage_buf(0, 'vec3', 'sl_points[]', qualifiers={'READ'})
        shader_info.storage_buf(1, 'int', 'sl_ends[]', qualifiers={'READ'})
        shader_info.storage_buf(2, 'float', 'priority[]', qualifiers={'WRITE'})
        shader_info.push_constant('VEC3', 'world_dims')
        shader_info.push_constant('UINT', 'max_points')
        shader_info.push_constant('UINT', 'num_streamlines')
        shader_info.push_constant('MAT4', 'local_to_camera_mat')
        shader_info.local_group_size(PRIORITY_LOCAL_GROUP_SIZE[0], PRIORITY_LOCAL_GROUP_SIZE[1], PRIORITY_LOCAL_GROUP_SIZE[2])
        with (SHADER_SRC_PATH / SHADER_FILE_PRIORITY).open('rt') as f:
            shader_info.compute_source(f.read())
        PRIORITY_SHADER = ComputeShaderWrapper(gpu.shader.create_from_info(shader_info), PRIORITY_LOCAL_GROUP_SIZE)
        del shader_info
    return PRIORITY_SHADER

