import bpy
from typing import Callable, Any

__all__ = [
    'VectorFieldHandler',
    'vfhandler_from_pc_new',
    'vfhandler_from_pc_existing',
]

# ~~~~~~~~~~~~~~~~~~~~
#      Properties
# ~~~~~~~~~~~~~~~~~~~~

class VFProp:
    get_value: Callable[[bpy.types.PointCloud], Any]
    set_value: Callable[[bpy.types.PointCloud, Any], None]
    get_prop: Callable[None, bpy.props._PropertyDeferred]
    set_prop: Callable[[bpy.props._PropertyDeferred], None]
    prop: bpy.props._PropertyDeferred

    def __init__(self,
            get_value: Callable[[bpy.types.PointCloud], Any],
            set_value: Callable[[bpy.types.PointCloud, Any], None],
            get_prop: Callable[None, bpy.props._PropertyDeferred],
            set_prop: Callable[[bpy.props._PropertyDeferred], None],
            prop: bpy.props._PropertyDeferred):
        self.get_value = get_value
        self.set_value = set_value
        self.get_prop = get_prop
        self.set_prop = set_prop
        self.prop = prop

vf_prop_is_vf = VFProp(
    lambda pc: pc.vfv_is_vf,
    lambda pc, val: setattr(pc, 'vfv_is_vf', val),
    lambda: bpy.types.PointCloud.vfv_is_vf,
    lambda prop: setattr(bpy.types.PointCloud, 'vfv_is_vf', prop),
    bpy.props.BoolProperty(
        name='Is Vector Field',
        description='Whether this point cloud is set up to be treated as a vector field',
        default=False,
        options={'HIDDEN'},
    )
)
vf_prop_dimensions = VFProp(
    lambda pc: pc.vfv_dimensions,
    lambda pc, val: setattr(pc, 'vfv_dimensions', val),
    lambda: bpy.types.PointCloud.vfv_dimensions,
    lambda prop: setattr(bpy.types.PointCloud, 'vfv_dimensions', prop),
    bpy.props.IntVectorProperty(
        name='Vector Field Dimensions',
        description='Dimensions of represented vector field (1 in last dim if 2D)',
        size=3,
        default=[1, 1, 1],
        min=1,
        options={'HIDDEN'},
    )
)

vf_props = [
    vf_prop_is_vf,
    vf_prop_dimensions,
]

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

def register():
    # add all required custom properties to the point cloud type
    for vf_prop in vf_props:
        try:
            if vf_prop.get_prop() == vf_prop.prop:
                continue
        except AttributeError:
            pass
        vf_prop.set_prop(vf_prop.prop)

def unregister():
    # remove all added custom properties from point cloud type
    # (or instance? which?)
    ...
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # how to do this?????? ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# ~~~~~~~~~~~~~~~~~~~~
#        Class
# ~~~~~~~~~~~~~~~~~~~~

class VectorFieldHandler:
    pc: bpy.types.PointCloud
    dims: list[int]

    def __init__(self, pc: bpy.types.PointCloud, dims: list[int]):
        self.pc = pc
        self.dims = dims

# ~~~~~~~~~~~~~~~~~~~~
#      Functions
# ~~~~~~~~~~~~~~~~~~~~

def vfhandler_from_pc_new(pc: bpy.types.PointCloud, dims: list[int]) -> VectorFieldHandler:
    '''Sets key properties on a new vector field point cloud (and returns corresponding VectorFieldHandler object)'''
    vf_prop_is_vf.set_value(pc, True)
    vf_prop_dimensions.set_value(pc, dims)
    return VectorFieldHandler(pc, dims)

def vfhandler_from_pc_existing(pc: bpy.types.PointCloud) -> VectorFieldHandler:
    """Creates a VectorFieldHandler object from an existing point cloud's custom properties"""
    if not vf_prop_is_vf.get_value(pc):
        raise Error('Point cloud cannot be interpreted as vector field; it isn\'t one')
    dims = vf_prop_dimensions.get_value(pc)
    return VectorFieldHandler(pc, dims)
