import bpy
import mathutils
import numpy as np
import numpy.typing as npt
from ..globals import *
from ..vector_field.lib import *

__all__ = [
    'generate'
]

# threshold to consider a vector field's value as 0 (AKA it's a singularity and we have to stop there)
SINGULARITY_THRESH = 1e-12
DEBUG_PRINTING = True

class _IterData:
    '''Used for easier repeated passing of arguments'''
    vf_data: VectorFieldDataWrangler
    step_size: float
    bounds_min: npt.ArrayLike
    bounds_max: npt.ArrayLike
    boundary_x: bool
    boundary_y: bool
    boundary_z: bool

    def __init__(self,
            vf_data: VectorFieldDataWrangler,
            step_size: float,
            bounds_min: npt.ArrayLike,
            bounds_max: npt.ArrayLike,
            boundary_x: bool,
            boundary_y: bool,
            boundary_z: bool):
        self.vf_data = vf_data
        self.step_size = step_size
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.boundary_x = boundary_x
        self.boundary_y = boundary_y
        self.boundary_z = boundary_z

def _iter_step_debug(prev: npt.ArrayLike, iter_data: _IterData) -> tuple[npt.ArrayLike, bool]:
    '''For debugging trilinear sampling, each streamline is only 3 points'''
    curr = prev.copy()
    vec = iter_data.vf_data.sample_trilinear(curr)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return None, True
    curr += vec * 2.5
    return curr, True

def _iter_step(prev: npt.ArrayLike, iter_data: _IterData) -> tuple[npt.ArrayLike, bool]:
    # step of static size
    curr = prev.copy()
    vec = iter_data.vf_data.sample_trilinear(curr)
    norm = np.linalg.norm(vec)
    if norm <= SINGULARITY_THRESH:
        return None, True
    curr += vec * (iter_data.step_size / norm)
    # end & clip vector if we've exceeded bounds
    if np.any(curr<=iter_data.bounds_min) or np.any(curr>=iter_data.bounds_max):
        # find which border plane it intersected first and use the point on its edge
        if DEBUG_PRINTING:
            print(f'- streamline clipping from {prev} to {curr}')
        to = curr - prev
        bees = []
        # equation of a line: (x - x_0) / x_dir = (y - y_0) / y_dir = (z - z_0) / z_dir
        # so if we know x=x_bound, then:
        #   - y = y_0 + y_dir * x_val
        #   - z = z_0 + z_dir * x_val
        # where x_val = (x_bound - x_0) / x_dir

        if iter_data.boundary_x:
            # YZ-min
            b_val = (iter_data.bounds_min[0] - curr[0]) / to[0] if to[0] != 0 else np.nan
            bees.append(np.array((iter_data.bounds_min[0], curr[1] + to[1] * b_val, curr[2] + to[2] * b_val)))
            # YZ-max
            b_val = (iter_data.bounds_max[0] - curr[0]) / to[0] if to[0] != 0 else np.nan
            bees.append(np.array((iter_data.bounds_max[0], curr[1] + to[1] * b_val, curr[2] + to[2] * b_val)))

        if iter_data.boundary_y:
            # XZ-min
            b_val = (iter_data.bounds_min[1] - curr[1]) / to[1] if to[1] != 0 else np.nan
            bees.append(np.array((curr[0] + to[0] * b_val, iter_data.bounds_min[1], curr[2] + to[2] * b_val)))
            # XZ-max
            b_val = (iter_data.bounds_max[1] - curr[1]) / to[1] if to[1] != 0 else np.nan
            bees.append(np.array((curr[0] + to[0] * b_val, iter_data.bounds_max[1], curr[2] + to[2] * b_val)))

        if iter_data.boundary_z:
            # XY-min
            b_val = (iter_data.bounds_min[2] - curr[2]) / to[2] if to[2] != 0 else np.nan
            bees.append(np.array((curr[0] + to[0] * b_val, curr[1] + to[1] * b_val, iter_data.bounds_min[2])))
            # XY-max
            b_val = (iter_data.bounds_max[2] - curr[2]) / to[2] if to[2] != 0 else np.nan
            bees.append(np.array((curr[0] + to[0] * b_val, curr[1] + to[1] * b_val, iter_data.bounds_max[2])))

        # choose plane-intersection with smallest distance to last position
        dists = np.linalg.norm(np.subtract(np.array(bees), prev), axis=1)
        return bees[np.argmin(dists)], True
    # otherwise, carry on
    return curr, False

def generate(
        vf: VectorFieldHandler,
        seed_count: int,
        step_size: float,
        seed: int=None,
        iter_hard_limit: int=500,
        name: str='Vector Field'
        ) -> bpy.types.Curve:
    # cache all data for quicker access
    bounds_min, bounds_max = vf.get_bounds()
    vf_data = vf.cache_data(VFV_ATTR_VEC)
    iter_data = _IterData(
        vf_data,
        step_size,
        bounds_min,
        bounds_max,
        boundary_x=vf.size[0] > 1,
        boundary_y=vf.size[1] > 1,
        boundary_z=vf.size[2] > 1,
        )

    # calculate streamlines
    streamlines = []
    rng = np.random.default_rng(seed)
    for i in range(seed_count):
        p = np.random.uniform(bounds_min, bounds_max, size=3)
        if DEBUG_PRINTING:
            print(f'seed point {i}: {p}')
        # forward pass
        forward = [p]
        for _ in range(iter_hard_limit):
            vec, ends = _iter_step(forward[-1], iter_data)
            if vec is not None:
                forward.append(vec)
            if ends:
                break
        # backwards pass
        backward = [p]
        for _ in range(iter_hard_limit):
            vec, ends = _iter_step(backward[-1], iter_data)
            if vec is not None:
                backward.append(vec)
            if ends:
                break
        # put both passes in one array
        streamline = backward[::-1] + forward[1:]
        if len(streamline) > 1:
            streamlines.append(streamline)
        elif DEBUG_PRINTING:
            print(f'- not added, streamline invalid')

    # create curve data
    curve = bpy.data.curves.new(f'{name} Static Streamlines', 'CURVE')
    curve.dimensions = '3D'
    # interpolation of the endpoints can break (auto handles default to origin at edges I believe)
    curve.resolution_u = 1

    # apply streamlines as splines
    for streamline in streamlines:
        # create new spline
        spline = curve.splines.new('BEZIER')
        points = spline.bezier_points
        points.add(len(streamline) - len(points))

        # set positions en masse
        flattened = np.array(streamline).flatten()
        points.foreach_set('co', flattened)

        # also need to set handle type... but I'm not sure how to do that efficiently...
        for i, point in enumerate(points):
            point.handle_left_type = 'AUTO'
            point.handle_right_type = 'AUTO'

    return curve
