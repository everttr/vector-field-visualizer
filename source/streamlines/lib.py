import bpy
import numpy as np
import numpy.typing as npt
from typing import Iterator
from ..globals import *
from ..vector_field.lib import *

__all__ = [
    'create_curve_from_streamlines',
    'create_volume_from_field',
    'create_image_from_framebuffer',
]

def create_curve_from_streamlines(
    name: str,
    streamlines: Iterator[npt.ArrayLike],
    interpolation: bool=True,
    set_handles_manually: bool=False,
) -> bpy.types.Curve:
    '''Creates a Blender Curve data-block from given streamlines'''

    # create curve data-block
    curve = bpy.data.curves.new(f'{name} Streamlines', 'CURVE')
    curve.dimensions = '3D'
    # don't do interpolation before we set the points (unsure if it actually works like this)
    curve.resolution_u = 1

    # apply streamlines as splines
    handle_type_left = bpy.types.BezierSplinePoint.bl_rna.properties['handle_left_type'].enum_items['AUTO'].value
    handle_type_right = bpy.types.BezierSplinePoint.bl_rna.properties['handle_right_type'].enum_items['AUTO'].value
    for streamline in streamlines:
        if streamline is None or len(streamline) <= 1:
            continue
        # create new spline
        spline = curve.splines.new('BEZIER')
        points = spline.bezier_points
        points.add(len(streamline) - len(points))

        # set positions en masse
        flattened = np.array(streamline).flatten()
        points.foreach_set('co', flattened)
        # (setting handles only necessary for the CPU and I don't know why)
        if set_handles_manually:
            points.foreach_set('handle_left', flattened)
            points.foreach_set('handle_right', flattened)

        # and handle types! doing this with enums is a bit strange but at least it works
        points.foreach_set('handle_left_type', np.full(len(streamline), handle_type_left, dtype=np.int8))
        points.foreach_set('handle_right_type', np.full(len(streamline), handle_type_right, dtype=np.int8))

    if interpolation:
        # enable (minimal) interpolation
        curve.resolution_u = 3
        # (unfortunately the curve doesn't update its interpolation after foreach_set,
        #   so we have to force each spline to update by setting a property)
        # (this still leaves artifacts on some spline ends, but only when computed on the CPU?)
        for spline in curve.splines:
            spline.bezier_points[0].handle_left_type = 'AUTO'

    return curve

def create_volume_from_field(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    field: npt.ArrayLike,
    bounds_max: npt.ArrayLike,
) -> bpy.types.Object:
    '''Creates a Blender Volume(-like) object from given streamlines'''
    # blender doesn't expose volume data to in its Python API, you can only
    #   import via an OpenVDB file or generate it through geometry nodes.
    #   so we're gonna do the latter!

    # gather inputs
    entropy_size = field.shape
    totalsize = np.prod(entropy_size)

    # create pointcloud data-block
    pc = bpy.data.pointclouds.new('Entropy Data')
    pc.attributes.new(VFV_ATTR_ENTROPY, type='FLOAT', domain='POINT')
    pc.resize(totalsize)

    # set pointcloud data
    # grid-aligned coordinates
    coords = calc_coordinate_grid_arr(max_coords=bounds_max, dimensions=entropy_size)
    linear_coords = coords.reshape((-1))
    pc.points.foreach_set('co', linear_coords)
    # geo nodes relies on radius being min space between points
    point_spacing = np.divide(bounds_max, field.shape)
    radius = np.min(point_spacing[np.nonzero(point_spacing)])
    radii = np.full_like(linear_coords, radius, dtype=np.float32)
    pc.points.foreach_set('radius', radii)
    # the entropy field itself
    linear_field = field.reshape((-1))
    pc.attributes[VFV_ATTR_ENTROPY].data.foreach_set('value', linear_field)

    # create, parent object linked to pointcloud
    obj = bpy.data.objects.new('Entropy Field', pc)
    for collection in vf.obj.users_collection:
        collection.objects.link(obj)
    obj.parent = vf.obj # this copies the transform!

    # add volume-generating modifier to object
    m = obj.modifiers.new('Visualize Entropy Field', 'NODES')
    m.node_group = VFV_NODE_GROUPS[VFV_NG_ENTROPY_VOLUME]

    return obj

def create_image_from_framebuffer(
    framebuffer: npt.ArrayLike,
    name: str,
) -> bpy.types.Image:
    # get/make image
    im = get_or_make_image(
        name=name,
        width=framebuffer.shape[0],
        height=framebuffer.shape[1],
        alpha=False,
        float_buffer=True,
        is_data=True,
    )
    # reshape data to fit RGB format
    # (why did I overcomplicate this? I only call it with 2D float arrays...)
    if len(framebuffer.shape) == 2:
        framebuffer = np.expand_dims(framebuffer, axis=2)
    if len(framebuffer.shape) == 3:
        if framebuffer.shape[-1] == 1:
            rgba_data = np.concat((framebuffer, framebuffer, framebuffer, np.ones(framebuffer.shape, dtype=framebuffer.dtype)), axis=-1)
        elif framebuffer.shape[-1] == 2:
            rgba_data = np.concat(
                (
                    framebuffer,
                    np.zeros((framebuffer.shape[0], framebuffer.shape[1], 1), dtype=framebuffer.dtype),
                    np.ones((framebuffer.shape[0], framebuffer.shape[1], 1), dtype=framebuffer.dtype),
                ), axis=-1)
        elif framebuffer.shape[-1] == 3:
            rgba_data = np.concat(
                (
                    framebuffer,
                    np.ones((framebuffer.shape[0], framebuffer.shape[1], 1), dtype=framebuffer.dtype),
                ), axis=-1)
        else:
            raise Exception(f'Provided framebuffer has unworkable number of channels: {framebuffer.shape[-1]}')
    else:
        raise Exception(f'Provided framebuffer has unworkable number of dimensions: {len(framebuffer.shape)}')
    rgba_data = rgba_data.reshape((-1))
    im.pixels.foreach_set(rgba_data)
    return im

