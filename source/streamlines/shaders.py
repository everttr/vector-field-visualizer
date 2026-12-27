import bpy
import gpu
import numpy as np
from math import ceil
from gpu.types import GPUShaderCreateInfo, GPUShader, GPUTexture, GPUStorageBuf, GPUUniformBuf, Buffer
from pathlib import Path

__all__ = [
    'ndarray_to_texture',
    'ndarray_to_ssbo',
    'ndarray_to_uniform',
    'size_to_texture',
    'size_to_ssbo',
    'read_from_gpu',
    'ComputeShaderWrapper',
    'get_shader_grid',
    'get_shader_random',
    'get_shader_entropy_field',
    'get_shader_mep_framebuffer',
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

def _configure_texture(
    texture: GPUTexture,
    linear_filter: bool=True,
    anisotropic_filter: bool=False,
    extend_mode: str='EXTEND'
) -> GPUTexture:
    # texture.mipmap_mode(False, False) # either the documentation is wrong or this function is bugged
    texture.filter_mode(linear_filter)
    texture.anisotropic_filter(anisotropic_filter) # can't even turn mipmaps on so like...
    texture.extend_mode(extend_mode)
    return texture

def ndarray_to_texture(
    arr: np.ndarray,
    type: str,
    vec_size: int=1,
    linear_filter: bool=True,
    extend_mode: str='EXTEND',
) -> GPUTexture:
    if vec_size > 1:
        texture_dims = arr.shape[:-1]
    else:
        texture_dims = arr.shape
    vec_size = arr.shape[-1] if len(arr.shape)>1 else 1
    pixel_format = _PIXEL_FORMAT_DICT[type][vec_size]

    buffer = Buffer(type, arr.shape, arr)
    texture = GPUTexture(size=(arr.shape[0], arr.shape[1], arr.shape[2]), layers=0, format=pixel_format, data=buffer)
    return _configure_texture(texture, linear_filter=linear_filter, extend_mode=extend_mode)

def ndarray_to_ssbo(arr: np.ndarray, type: str) -> GPUStorageBuf:
    buffer = Buffer(type, arr.shape, arr)
    return GPUStorageBuf(buffer)

def ndarray_to_uniform(arr: np.ndarray, type: str, vec4pad: bool=True) -> GPUUniformBuf:
    # UBOs required to be array of gvec4's
    if vec4pad and arr.shape[-1] % 4 != 0:
        shape = list(arr.shape)
        shape[-1] = int(ceil(arr.shape[-1] / 4) * 4)
        padding = [(0, 0)] * len(shape)
        padding[-1] = (0, shape[-1] - arr.shape[-1])
        arr = np.pad(arr, padding)
    else:
        shape = arr.shape
    buffer = Buffer(type, shape, arr)
    return GPUUniformBuf(buffer)

def size_to_texture(
    size: tuple[int],
    type: str,
    vec_size: int=1,
    linear_filter: bool=True,
    extend_mode: str='EXTEND',
) -> GPUTexture:
    if vec_size > 1:
        texture_dims = size[:-1]
    else:
        texture_dims = size
    pixel_format = _PIXEL_FORMAT_DICT[type][vec_size]

    buffer = Buffer(type, size)
    texture = GPUTexture(size=texture_dims, layers=0, format=pixel_format, data=buffer)
    return _configure_texture(texture, linear_filter=linear_filter, extend_mode=extend_mode)

def size_to_ssbo(size: int, type: str) -> GPUStorageBuf:
    buffer = Buffer(type, size)
    return GPUStorageBuf(buffer)

def read_from_gpu(gpu_obj: GPUStorageBuf | GPUTexture, dtype: np.dtype, shape: tuple[int]=None) -> np.ndarray:
    buffer_out = gpu_obj.read()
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
SHADER_FILE_MEP_FRAMEBUFFER = 'mep_framebuffer.glsl'
SHADER_FILE_PRIORITY = 'priority.glsl'

GRID_LOCAL_GROUP_SIZE = (4, 4, 4) # product must be under min of 1024 (might need to fiddle with for performance)
GRID_SHADER = None
RAND_LOCAL_GROUP_SIZE = (64, 1, 1)
RAND_SHADER = None
ENTROPY_FIELD_LOCAL_GROUP_SIZE = (4, 4, 4)
ENTROPY_FIELD_SHADER = None
MEP_FRAMEBUFFER_LOCAL_GROUP_SIZE = (8, 8, 1)
MEP_FRAMEBUFFER_SHADER = None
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

def _make_shader(
    filename: str,
    local_group_size: tuple[int],
    samplers: list[tuple[str, str]]=None, # [(type, name)]
    ssbos: list[tuple[str, str, set[str]]]=None, # [(type, name, qualifiers)]
    textures: list[tuple[str, str, str, set[str]]]=None, # [(format, type, name, qualifiers)]
    uniform_buf: list[tuple[str, str]]=None, # [(type, name)]
    uniform_consts: list[tuple[str, str]]=None, # [(type, name)]
    defines: list[tuple[str, str]]=None, # [(identifier, value)]
) -> ComputeShaderWrapper:
    '''Compiles a given shader source with the given uniforms, samplers, etc.'''
    global SHADER_SRC_PATH

    shader_info = GPUShaderCreateInfo()
    # Samplers
    if samplers is not None:
        for i, (type, name) in enumerate(samplers):
            shader_info.sampler(i, type, name)
    # SSBOS
    if ssbos is not None:
        for i, (type, name, qualifiers) in enumerate(ssbos):
            shader_info.storage_buf(i, type, name, qualifiers=qualifiers)
    # Textures/Images
    if textures is not None:
        for i, (format, type, name, qualifiers) in enumerate(textures):
            shader_info.image(i, format, type, name, qualifiers=qualifiers)
    # Uniform Buffers
    if uniform_buf is not None:
        for i, (type, name) in enumerate(uniform_buf):
            shader_info.uniform_buf(i, type, name)
    # Uniform Constants
    # (Blender calls them push constants but I believe that's misapplied Vulkan terminology?)
    if uniform_consts is not None:
        for (type, name) in uniform_consts:
            shader_info.push_constant(type, name)
    # Defines/Macros
    if defines is not None:
        for (identifier, value) in defines:
            shader_info.define(identifier, value)
    shader_info.local_group_size(local_group_size[0], local_group_size[1], local_group_size[2])
    with (SHADER_SRC_PATH / filename).open('rt') as f:
        shader_info.compute_source(f.read())
    shader = ComputeShaderWrapper(gpu.shader.create_from_info(shader_info), local_group_size)
    del shader_info
    return shader

def get_shader_grid() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the grid-based streamline compute shader'''
    global SHADER_FILE_GRID
    global GRID_LOCAL_GROUP_SIZE
    global GRID_SHADER

    if GRID_SHADER is None:
        GRID_SHADER = _make_shader(
            filename=SHADER_FILE_GRID,
            local_group_size=GRID_LOCAL_GROUP_SIZE,
            samplers=[
                ('FLOAT_3D', 'vf_data'),
            ],
            ssbos=[
                ('vec3', 'sl_points[]', {'WRITE'}),
                ('int', 'sl_ends[]', {'WRITE'}),
            ],
            textures=None,
            uniform_consts=[
                ('IVEC3', 'seed_dims'),
                ('VEC3', 'world_dims'),
                ('UINT', 'step_count'),
                ('FLOAT', 'step_size'),
            ],
            defines=None,
        )
    return GRID_SHADER

def get_shader_random() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the randomly-seeded streamline compute shader'''
    global SHADER_FILE_RAND
    global RAND_LOCAL_GROUP_SIZE
    global RAND_SHADER

    if RAND_SHADER is None:
        RAND_SHADER = _make_shader(
            filename=SHADER_FILE_RAND,
            local_group_size=RAND_LOCAL_GROUP_SIZE,
            samplers=[
                ('FLOAT_3D', 'vf_data'),
            ],
            ssbos=[
                ('vec3', 'sl_points[]', {'WRITE'}),
                ('int', 'sl_ends[]', {'WRITE'}),
            ],
            textures=None,
            uniform_consts=[
                ('INT', 'seed'),
                ('UINT', 'seed_count'),
                ('VEC3', 'world_dims'),
                ('UINT', 'step_count'),
                ('FLOAT', 'step_size'),
            ],
            defines=None,
        )
    return RAND_SHADER

def get_shader_entropy_field() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the entropy field calculation compute shader'''
    global SHADER_FILE_ENTROPY_FIELD
    global ENTROPY_FIELD_LOCAL_GROUP_SIZE
    global ENTROPY_FIELD_SHADER

    if ENTROPY_FIELD_SHADER is None:
        ENTROPY_FIELD_SHADER = _make_shader(
            filename=SHADER_FILE_ENTROPY_FIELD,
            local_group_size=ENTROPY_FIELD_LOCAL_GROUP_SIZE,
            samplers=[
                ('FLOAT_3D', 'vf_data'),
            ],
            ssbos=None,
            textures=[
                ('R32F', 'FLOAT_3D', 'entropy', {'WRITE'}),
            ],
            uniform_consts=[
                ('VEC3', 'world_dims'),
            ],
            defines=[
                ('HISTOGRAM_LEN', '8'), # might be good to fiddle with this number
            ],
        )
    return ENTROPY_FIELD_SHADER

def get_shader_mep_framebuffer() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the entropy field calculation compute shader'''
    global SHADER_FILE_MEP_FRAMEBUFFER
    global MEP_FRAMEBUFFER_LOCAL_GROUP_SIZE
    global MEP_FRAMEBUFFER_SHADER

    if MEP_FRAMEBUFFER_SHADER is None:
        MEP_FRAMEBUFFER_SHADER = _make_shader(
            filename=SHADER_FILE_MEP_FRAMEBUFFER,
            local_group_size=MEP_FRAMEBUFFER_LOCAL_GROUP_SIZE,
            samplers=[
                ('FLOAT_3D', 'entropy'),
            ],
            ssbos=None,
            textures=[
                ('R32F', 'FLOAT_2D', 'MEP_val', {'READ', 'WRITE'}),
                ('R32F', 'FLOAT_2D', 'MEP_depth', {'WRITE'}),
            ],
            uniform_buf=[
                # [
                #   world_dims[0],
                #   world_dims[1],
                #   world_dims[2],
                #   image_offset[0],
                #   image_offset[1],
                #   image_range[0],
                #   image_range[1],
                #   depth_offset,
                #   depth_range,
                # ]
                ('float', 'float_params[]'),
                # [
                #   sample_count,
                # ]
                ('uint', 'uint_params[]'),
            ],
            uniform_consts=[
                ('MAT4', 'inv_proj_mat'),
                ('MAT4', 'cam_to_vf_mat'),
            ],
            defines=None,
        )
    return MEP_FRAMEBUFFER_SHADER

def get_shader_priority() -> ComputeShaderWrapper:
    '''Retrieves and/or compiles the entropy field calculation compute shader'''
    global SHADER_FILE_PRIORITY
    global PRIORITY_LOCAL_GROUP_SIZE
    global PRIORITY_SHADER

    if PRIORITY_SHADER is None:
        PRIORITY_SHADER = _make_shader(
            filename=SHADER_FILE_PRIORITY,
            local_group_size=PRIORITY_LOCAL_GROUP_SIZE,
            samplers=[
                ('FLOAT_3D', 'entropy'),
                ('FLOAT_2D', 'MEP_val'),
                ('FLOAT_2D', 'MEP_depth'),
            ],
            ssbos=[
                ('vec3', 'sl_points[]', {'READ'}),
                ('int', 'sl_ends[]', {'READ'}),
                ('float', 'priority[]', {'WRITE'}),
            ],
            textures=None,
            uniform_consts=[
                ('UINT', 'max_points'),
                ('UINT', 'num_streamlines'),
                ('VEC3', 'world_dims'),
                ('VEC2', 'image_offset'),
                ('VEC2', 'image_range'),
                ('MAT4', 'local_to_camera_mat'),
            ],
            defines=None,
        )
    return PRIORITY_SHADER
