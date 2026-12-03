import bpy
import mathutils
import numpy as np
import numpy.typing as npt
from typing import Callable, Any

__all__ = [
    'VectorFieldHandler',
    'VectorFieldDataWrangler',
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
vf_prop_size = VFProp(
    lambda pc: pc.vfv_data_dimensions,
    lambda pc, val: setattr(pc, 'vfv_data_dimensions', val),
    lambda: bpy.types.PointCloud.vfv_data_dimensions,
    lambda prop: setattr(bpy.types.PointCloud, 'vfv_data_dimensions', prop),
    bpy.props.IntVectorProperty(
        name='Vector Field Size',
        description='Dimensions of data in vector field (1 in last dim if 2D)',
        size=3,
        default=[1, 1, 1],
        min=1,
        options={'HIDDEN'},
    )
)
vf_prop_dimensions = VFProp(
    lambda pc: pc.vfv_spatial_dimensions,
    lambda pc, val: setattr(pc, 'vfv_spatial_dimensions', val),
    lambda: bpy.types.PointCloud.vfv_spatial_dimensions,
    lambda prop: setattr(bpy.types.PointCloud, 'vfv_spatial_dimensions', prop),
    bpy.props.FloatVectorProperty(
        name='Vector Field Dimensions',
        description='Local spatial dimensions of represented vector field (last dim ignored if 2D)',
        size=3,
        default=[1.0, 1.0, 1.0],
        min=0.,
        options={'HIDDEN'},
    )
)

vf_props = [
    vf_prop_is_vf,
    vf_prop_size,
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
    # todo: how to do this?????? ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# ~~~~~~~~~~~~~~~~~~~~
#        Class
# ~~~~~~~~~~~~~~~~~~~~

class VectorFieldDataWrangler:
    tensor: np.ndarray
    to_pointspace: npt.ArrayLike

    def __init__(self, tensor: np.ndarray, to_pointspace: npt.ArrayLike):
        self.tensor = tensor
        self.to_pointspace = to_pointspace

    def __linear(self, point: npt.ArrayLike, i1: int, i2: int, j: int, k: int) -> npt.ArrayLike:
        t = i2 - point[0]
        return (self.tensor[i1, j, k] * t
              + self.tensor[i2, j, k] * (1 - t))

    def __bilinear(self, point: npt.ArrayLike, i1: int, i2: int, j1: int, j2: int, k: int) -> npt.ArrayLike:
        t = j2 - point[1]
        return (self.__linear(point, i1, i2, j1, k) * t
              + self.__linear(point, i1, i2, j2, k) * (1 - t))

    def sample_trilinear(self, coord: npt.ArrayLike) -> npt.ArrayLike:
        '''Tri-linearly interpolates vector value between nearby points'''
        point = np.multiply(coord, self.to_pointspace)
        max_indices = np.subtract(self.tensor.shape, 1)
        i1 = max(0, min(max_indices[0], int(point[0])))
        i2 = min(max_indices[0], i1+1)
        j1 = max(0, min(max_indices[1], int(point[1])))
        j2 = min(max_indices[1], j1+1)
        k1 = max(0, min(max_indices[2], int(point[2])))
        k2 = min(max_indices[2], k1+1)
        t = k2 - point[2]
        return (self.__bilinear(point, i1, i2, j1, j2, k1) * t
              + self.__bilinear(point, i1, i2, j1, j2, k2) * (1 - t))

class VectorFieldHandler:
    pc: bpy.types.PointCloud
    size: tuple[int]
    dims: tuple[float]

    def __init__(self, pc: bpy.types.PointCloud, size: tuple[int], dims: tuple[float]):
        self.pc = pc
        self.size = size
        self.dims = dims

    def can_create_streamlines(self) -> bool:
        # can be visualized if it exists and has at least 2 real dimensions dimensions
        return ((self.pc is not None)
            and (np.sum(np.array(self.size)>1) >= 2))

    def get_bounds(self) -> tuple[npt.ArrayLike, npt.ArrayLike]:
        '''Returns (min, max) of local bounding box of vector field'''
        bounds_min = self.pc.points[0].co
        return (bounds_min, bounds_min + mathutils.Vector(self.dims))

    def sample_point(self, coord: tuple[int]) -> bpy.types.Point:
        '''Returns the point object at the given multi-dimensional point-space coords'''
        linear = 0
        size_step = 1
        for i in range(len(coord)):
            linear += coord * size_step
            size_step *= self.size[i]
        return self.pc.points[linear]

    def cache_data(self, attr_name: str) -> VectorFieldDataWrangler:
        '''Caches current vector field data into a wrangler object which can efficiently read tensor'''
        # attribute parameter only here to avoid annoying circular import (global module import these classes)
        attr = self.pc.attributes[attr_name]
        vf_data = np.zeros((len(self.pc.points) * 3), dtype=np.float32)
        attr.data.foreach_get('vector', vf_data)
        vf_data = vf_data.reshape(self.size + (3,))
        no_zeros_dims = np.array(self.dims)
        no_zeros_dims[no_zeros_dims==0] = 1
        return VectorFieldDataWrangler(
            vf_data,
            to_pointspace=np.divide(np.array(self.size) - 1, no_zeros_dims))

# ~~~~~~~~~~~~~~~~~~~~
#      Functions
# ~~~~~~~~~~~~~~~~~~~~

def vfhandler_from_pc_new(pc: bpy.types.PointCloud, size: tuple[int], dims: tuple[float]) -> VectorFieldHandler:
    '''Sets key properties on a new vector field point cloud (and returns corresponding VectorFieldHandler object)'''
    vf_prop_is_vf.set_value(pc, True)
    vf_prop_size.set_value(pc, size)
    vf_prop_dimensions.set_value(pc, dims)
    return VectorFieldHandler(pc, size, dims)

def vfhandler_from_pc_existing(pc: bpy.types.PointCloud) -> VectorFieldHandler:
    """Creates a VectorFieldHandler object from an existing point cloud's custom properties"""
    if not vf_prop_is_vf.get_value(pc):
        raise Error('Point cloud cannot be interpreted as vector field; it isn\'t one')
    size = tuple(vf_prop_size.get_value(pc))
    dims = tuple(vf_prop_dimensions.get_value(pc))
    return VectorFieldHandler(pc, size, dims)
