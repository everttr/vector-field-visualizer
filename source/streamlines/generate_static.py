import bpy
import mathutils
from ..globals import *
from ..vector_field.lib import *


def generate(vf: VectorFieldHandler, seed_count: int, step_size: float, name: str='Vector Field') -> bpy.types.Curve:
    curve = bpy.data.curves.new(f'{name} Static Streamline Viz', 'CURVE')

    # this is just for testing!
    spline = curve.splines.new('BEZIER')
    points = spline.bezier_points
    points.add(2)
    for point in points:
        point.handle_left_type = 'AUTO'
        point.handle_right_type = 'AUTO'
    points[0].co = mathutils.Vector((0., 0., 0.))
    points[1].co = mathutils.Vector((0., 0., 1.))

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # todo: implement this!
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    return curve
