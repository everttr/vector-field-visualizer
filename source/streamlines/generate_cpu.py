import bpy
import numpy as np
import numpy.typing as npt
from typing import Iterator
from ..globals import *
from ..vector_field.lib import *
from .lib import *

__all__ = [
    'generate_grid_cpu',
    'generate_random_cpu',
]

# ~~~~~~~~~~~~~~~~~~~~
#        Globals
# ~~~~~~~~~~~~~~~~~~~~

DEBUG_PRINTING = False
# threshold to consider a vector field's value as 0 (AKA it's a singularity and we have to stop there)
SINGULARITY_THRESH = 1e-12
# threshold to the border to not bother extending a clipped curve
BOUNDARY_EXTENSION_CLIP_THRESH = 1e-6
# threshold to consider a dimension to be be zero-width and not draw more than one streamline across it
ZERO_WIDTH_DIM_THRESH = 1e-10

# ~~~~~~~~~~~~~~~~~~~~
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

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
        boundary_z: bool
    ):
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
    if np.any(curr<iter_data.bounds_min) or np.any(curr>iter_data.bounds_max):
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
        mindist = np.argmin(dists)
        if dists[mindist] <= BOUNDARY_EXTENSION_CLIP_THRESH:
            # if the previous point was already on the border enough, don't bother extending it
            return None, True
        return bees[np.argmin(dists)], True
    # otherwise, carry on
    return curr, False

class _GridIterator:
    i: int
    j: int
    k: int
    max_i: int
    max_j: int
    max_k: int
    multiplier: np.ndarray
    addend: np.ndarray

    def __init__(self,
        size: list[int],
        bounds_min: npt.ArrayLike,
        bounds_max: npt.ArrayLike
    ):
        self.i = 0
        self.j = 0
        self.k = 0
        self.max_i = size[0]
        self.max_j = size[1]
        self.max_k = size[2]
        self.multiplier = np.subtract(bounds_max, bounds_min)
        self.addend = np.array(bounds_min, copy=True)

    def __len__(self):
        return self.max_i * self.max_j * self.max_k

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        if self.k >= self.max_k:
            raise StopIteration
        self.i += 1
        if self.i >= self.max_i:
            self.i = 0
            self.j += 1
            if self.j >= self.max_j:
                self.j = 0
                self.k += 1
        return np.add(
            self.addend,
            np.multiply(
                self.multiplier,
                (
                    self.i / (self.max_i-1) if self.max_i>1 else 0.5,
                    self.j / (self.max_j-1) if self.max_j>1 else 0.5,
                    self.k / (self.max_k-1) if self.max_k>1 else 0.5,
                )
            )
        )

class _RandomIterator:
    rng: np.random.Generator
    count: int
    counter: int
    low: npt.ArrayLike
    high: npt.ArrayLike

    def __init__(self,
        count: int,
        seed: int,
        low: npt.ArrayLike,
        high: npt.ArrayLike
    ):
        self.rng = np.random.default_rng(seed)
        self.count = count
        self.counter = 0
        self.low = low
        self.high = high

    def __len__(self):
        return self.count

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        if self.counter >= self.count:
            raise StopIteration
        self.counter += 1
        return self.rng.uniform(self.low, self.high)

# ~~~~~~~~~~~~~~~~~~~~
#     Big Functions
# ~~~~~~~~~~~~~~~~~~~~

def _generate(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    seed_points: Iterator[np.ndarray],
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
) -> bpy.types.Curve | np.ndarray:
    '''Generates simple streamlines from the given seed points'''

    # cache all data for quicker access
    bounds_min, bounds_max = vf.get_bounds()
    vf_data = vf.cache_data(VFV_ATTR_VEC, context)
    iter_data = _IterData(
        vf_data=vf_data,
        step_size=step_size,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        boundary_x=vf.size[0] > 1,
        boundary_y=vf.size[1] > 1,
        boundary_z=vf.size[2] > 1,
        )

    # calculate streamlines from given seed points
    streamlines = [None] * len(seed_points) # my iterators implement this. cool it, ok? it's python.
    for i, p in enumerate(seed_points):
        if DEBUG_PRINTING:
            print(f'seed point {i}: {p}')
        # forward pass
        forward = [p]
        iter_data.step_size = step_size
        for _ in range(iter_limit):
            vec, ends = _iter_step(forward[-1], iter_data)
            if vec is not None:
                forward.append(vec)
            if ends:
                break
        # backwards pass
        backward = [p]
        iter_data.step_size = -step_size
        for _ in range(iter_limit):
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

    # if for internal use, output raw data
    if not output_curve:
        return streamlines

    # convert to curve data
    curve = create_curve_from_streamlines(f'{name} Random', streamlines, set_handles_manually=True)

    return curve

def generate_grid_cpu(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    grid_size: list[int],
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
) -> bpy.types.Curve | np.ndarray:
    '''Generates simple streamlines from regular grid points within the bounds'''
    bounds_min, bounds_max = vf.get_bounds()
    # squash requested grid axes if there's no room for them
    for i in range(len(grid_size)):
        if (bounds_max[i] - bounds_min[i] <= ZERO_WIDTH_DIM_THRESH):
            grid_size[i] = 1
    return _generate(
        context=context,
        vf=vf,
        seed_points=_GridIterator(grid_size, bounds_min, bounds_max),
        step_size=step_size,
        iter_limit=iter_limit,
        name=name,
        output_curve=output_curve,
    )

def generate_random_cpu(
    context: bpy.types.Context,
    vf: VectorFieldHandler,
    seed: int,
    seed_count: int,
    step_size: float,
    iter_limit: int=200,
    name: str='Vector Field',
    output_curve: bool=True,
) -> bpy.types.Curve | np.ndarray:
    '''Generates simple streamlines from random seed points within the bounds'''
    bounds_min, bounds_max = vf.get_bounds()
    return _generate(
        context=context,
        vf=vf,
        seed_points=_RandomIterator(seed_count, seed, bounds_min, bounds_max),
        step_size=step_size,
        iter_limit=iter_limit,
        name=name,
        output_curve=output_curve,
    )
