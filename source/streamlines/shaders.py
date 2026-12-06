import bpy
import gpu
from gpu.types import GPUShaderCreateInfo, GPUShader
from pathlib import Path

__all__ = [
    'ComputeShaderWrapper',
    'get_shader_grid',
    'get_shader_random',
]

SHADER_SRC_PATH = Path(__file__).parent / 'shader_src'
SHADER_FILE_GRID = 'grid.comp'
SHADER_FILE_RAND = 'rand.comp'

GRID_LOCAL_GROUP_SIZE = (4, 4, 4) # product must be under min of 1024 (might need to fiddle with for performance)
GRID_SHADER = None
RAND_LOCAL_GROUP_SIZE = (64, 1, 1)
RAND_SHADER = None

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
        shader_info.sampler(0, 'FLOAT_3D', 'vf_input')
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
    '''Retrieves and/or compiles the grid-based streamline compute shader'''
    global SHADER_SRC_PATH
    global SHADER_FILE_RAND
    global RAND_LOCAL_GROUP_SIZE
    global RAND_SHADER

    if RAND_SHADER is None:
        shader_info = GPUShaderCreateInfo()
        shader_info.sampler(0, 'FLOAT_3D', 'vf_input')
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

