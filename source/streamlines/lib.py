import bpy
import numpy as np
import numpy.typing as npt
from typing import Iterator
from ..globals import *
from ..vector_field.lib import *

__all__ = [
    'create_curve_from_streamlines',
]

def create_curve_from_streamlines(
    name: str,
    streamlines: Iterator[npt.ArrayLike],
    interpolation: bool=True
) -> bpy.types.Curve:
    '''Creates a Blender Curve data-block from given streamlines'''

    # create curve data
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
        # (setting handles no longer necessary)
        # points.foreach_set('handle_left', flattened)
        # points.foreach_set('handle_right', flattened)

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
