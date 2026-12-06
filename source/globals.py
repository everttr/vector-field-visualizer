import bpy.types
import addon_utils
import warnings
from .. import bl_info
from .vector_field.lib import *

# ~~~~~~~~~~~~~~~~~~~~
#      Constants
# ~~~~~~~~~~~~~~~~~~~~

# add-on name
VFV_ADDON_NAME = bl_info.get('name')

# point cloud vector value attribute name
VFV_ATTR_VEC = 'value'

# default basic visualization values set relative to the object's size
VFV_POINT_RADIUS_PER_UNIT = 0.055
VFV_ARROW_SCALE_PER_UNIT = 0.95
VFV_ARROW_WIDTH_PER_UNIT = 0.75

# node group names
VFV_NG_GRID_VISUALIZER = 'Vector Grid on Points'
VFV_NG_MOD_UNIFORM = 'Vector Field Uniform'
VFV_NG_MOD_NOISE = 'Vector Field Noise'

# node group input references
# for grid visualizer
VFV_NG_SOCKET_ARROW_SCALE = 'Socket_3'
VFV_NG_SOCKET_ARROW_WIDTH = 'Socket_5'


# ~~~~~~~~~~~~~~~~~~~~
#      Variables
# ~~~~~~~~~~~~~~~~~~~~

VFV_NODE_GROUPS = {}

# ~~~~~~~~~~~~~~~~~~~~
#      Functions
# ~~~~~~~~~~~~~~~~~~~~

def clear_resource_links():
    '''Clears any persistent references after a new file is loaded'''
    VFV_NODE_GROUPS.clear()

def get_this_addon():
    mods = [m for m in addon_utils.modules() if m.bl_info.get('name') == VFV_ADDON_NAME]
    if len(mods) == 0:
        raise Error(f'Could not find addon "{VFV_ADDON_NAME}", even though that\'s what\' running this')
    if len(mods) > 1:
        warnings.warn(f'When searching for addon "{VFV_ADDON_NAME}" found more than one ({len(m)}), choosing the first')
    return mods[0]

def get_pc_vector_field(pc: bpy.types.PointCloud) -> VectorFieldHandler:
    '''Parses a point cloud as a vector field'''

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
    try:
        return vfhandler_from_pc_existing(obj, pc, context)
    except Exception as e:
        print(f'caught exception from vfhandler_from_pc_existing:\n- {e}')
        return None
