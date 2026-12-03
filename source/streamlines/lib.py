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
        points.foreach_set('handle_left', flattened)
        points.foreach_set('handle_right', flattened)

        # also need to set handle type... but I'm not sure how to do that efficiently...
        for i, point in enumerate(points):
            point.handle_left_type = 'AUTO'
            point.handle_right_type = 'AUTO'

    if interpolation:
        # enable (minimal) interpolation
        curve.resolution_u = 3

    return curve
