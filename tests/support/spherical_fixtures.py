"""Shared single-ray BSSN and particle grid for spherical Cartoon tests."""

import unittest

try:
    import JAX_BSSN
except ModuleNotFoundError as error:
    if error.name == "JAX_BSSN":
        raise unittest.SkipTest("Optional JAX_BSSN dependency is not installed") from error
    raise

from tests.kernel_fixtures import kernel_parameters
from PyPIC3D.relativity.bssn_parameters import build_bssn_parameters


def spherical_state(nr=24, dx=.1):
    static, dynamic = kernel_parameters(
        Nx=nr, Ny=1, Nz=1, x_wind=nr*dx, y_wind=dx, z_wind=dx,
        x_min=.5*dx, y_min=0., z_min=0., tile_shape=(nr, 1, 1),
        guard_cells=4, solver="dynamic_metric", cartoon="spherical", metric="numerical",
        particle_pusher="hybrid_boris_geodesic", current_deposition="GR_direct",
        boundary_conditions=(3, 0, 0), particle_boundary_conditions=(2, 0, 0),
        shape_factor=2, dt=.01, particle_batch_size=8)
    static, bssn = build_bssn_parameters(static, dynamic, evolution_parameters={"nu": 0.})
    return static, dynamic._replace(bssn_parameters=bssn)
