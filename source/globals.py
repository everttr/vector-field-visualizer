import bpy.types
import addon_utils
import warnings
import numpy as np
from .. import bl_info
from .vector_field.lib import *

# ~~~~~~~~~~~~~~~~~~~~
#      Constants
# ~~~~~~~~~~~~~~~~~~~~

# add-on name
VFV_ADDON_NAME = bl_info.get('name')

# point cloud vector value attribute name
VFV_ATTR_VEC = 'value'
# attribute name for entropy field
VFV_ATTR_ENTROPY = 'entropy'

# default basic visualization values set relative to the object's size
VFV_POINT_RADIUS_PER_UNIT = 0.055
VFV_ARROW_SCALE_PER_UNIT = 0.95
VFV_ARROW_WIDTH_PER_UNIT = 0.75

# node group names
VFV_NG_GRID_VISUALIZER = 'Vector Grid on Points'
VFV_NG_MOD_UNIFORM = 'Vector Field Uniform'
VFV_NG_MOD_NOISE = 'Vector Field Noise'
VFV_NG_ENTROPY_VOLUME = 'Volume from Entropy Field'

# node group input references
# for grid visualizer
VFV_NG_SOCKET_ARROW_SCALE = 'Socket_3'
VFV_NG_SOCKET_ARROW_WIDTH = 'Socket_5'

# ~~~~~~~~~~~~~~~~~~~~
#      Variables
# ~~~~~~~~~~~~~~~~~~~~

VFV_NODE_GROUPS = {}

VFV_IMAGES = {}

# ~~~~~~~~~~~~~~~~~~~~
#       Classes
# ~~~~~~~~~~~~~~~~~~~~

class OperatorError(Exception):
    '''An error of improper user input/context to be caught in VFV operators'''
    pass

# ~~~~~~~~~~~~~~~~~~~~
#      Functions
# ~~~~~~~~~~~~~~~~~~~~

def clear_resource_links():
    '''Clears any persistent references after a new file is loaded'''
    VFV_NODE_GROUPS.clear()

def get_this_addon():
    mods = [m for m in addon_utils.modules() if m.bl_info.get('name') == VFV_ADDON_NAME]
    if len(mods) == 0:
        raise Exception(f'Could not find addon "{VFV_ADDON_NAME}", even though that\'s what\' running this')
    if len(mods) > 1:
        warnings.warn(f'When searching for addon "{VFV_ADDON_NAME}" found more than one ({len(m)}), choosing the first')
    return mods[0]

def calc_coordinate_grid_arr(
    max_coords: tuple[float],
    dimensions: tuple[int],
):
    '''Returns an array of vectors of ordered points within a given 3D grid'''
    # this horrible expression below just creates a 3D grid... why's there no simple function?
    return np.array(
        np.meshgrid(
            np.linspace(0, max_coords[0], dimensions[0], dtype=np.float32),
            np.linspace(0, max_coords[1], dimensions[1], dtype=np.float32),
            np.linspace(0, max_coords[2], dimensions[2], dtype=np.float32),
            indexing='ij'
        )
    ).T.reshape((-1, 3))

def get_obj_vector_field(
    obj: bpy.types.Object,
    context: bpy.types.Context=None,
) -> VectorFieldHandler:
    '''Parses an object as a vector field'''
    if not isinstance(obj, bpy.types.Object):
        return None
    if not obj.type == 'POINTCLOUD':
        return None
    # attempt to interpret it as a vector field
    pc = obj.data
    if not isinstance(pc, bpy.types.PointCloud):
        return None
    # (this is very low-cost)
    return vfhandler_from_pc_existing(obj, pc, context)

def get_or_make_image(
    name: str,
    width: int,
    height: int,
    alpha: bool=False,
    float_buffer: bool=True,
    is_data: bool=True
) -> bpy.types.Image:
    '''Makes a new image as specified or fetches one already created by this function'''
    # fetch existing if valid
    if name in VFV_IMAGES:
        im = VFV_IMAGES[name]
        try:
            if im.size[0] == width and im.size[1] == height and im.is_float == float_buffer:
                return im
            # make a new one if properties are now outdated
            bpy.data.images.remove(im)
        except ReferenceError:
            # can occur if undoing image creation (our own reference isn't updated)
            pass
        del VFV_IMAGES[name]

    # make a new one!
    im = bpy.data.images.new(
        name=name,
        width=width,
        height=height,
        alpha=alpha,
        float_buffer=float_buffer,
        is_data=is_data)
    VFV_IMAGES[name] = im
    return im
