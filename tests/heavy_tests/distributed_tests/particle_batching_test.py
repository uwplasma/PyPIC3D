"""Reverse mode through tiles with unequal particle batch counts."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from PyPIC3D.deposition.J_from_rhov import J_from_rhov
from PyPIC3D.deposition.rho import compute_rho
from PyPIC3D.pusher.particle_push import particle_push
from tests.kernel_fixtures import (
    build_tiled_particles,
    empty_tiled_scalar,
    empty_tiled_vector,
    kernel_parameters,
    particle_species,
)

jax.config.update("jax_enable_x64", True)


class TestTiledParticleBatchGradients(unittest.TestCase):
    def test_empty_tile_runs_masked_batches_with_finite_gradients(self):
        # Tile 0 holds four active particles (two batches of two); tile 1 holds
        # none, so the shared bound drives it through two all-invalid batches.
        # Positions stay at least 0.019 from every cell centre and vertex.
        static, dynamic = kernel_parameters(
            Nx=8, Ny=1, Nz=1, tile_shape=(4, 1, 1), dt=0.01, x_wind=1.0, y_wind=1.0, z_wind=1.0,
            relativistic=True, particle_batch_size=2,
        )
        species = [particle_species(
            "electron", -1.0, 1.0, weight=0.5, x1=np.asarray([-0.41, -0.29, -0.16, -0.035]),
            u1=np.asarray([0.1, -0.2, 0.3, 0.15]), u2=np.asarray([0.2, 0.1, -0.05, 0.1]),
        )]
        particles, species_config = build_tiled_particles(species, static, dynamic, capacity_factor=1.0)
        self.assertEqual(particles.active.sum(axis=(1, 2, 3, 4)).tolist(), [4, 0])
        E = tuple(jnp.full_like(c, 0.3 * (axis + 1)) for axis, c in enumerate(empty_tiled_vector(static, dynamic)))
        B = tuple(jnp.full_like(c, (0.5, -0.2, 0.7)[axis]) for axis, c in enumerate(empty_tiled_vector(static, dynamic)))
        J0, rho0 = empty_tiled_vector(static, dynamic), empty_tiled_scalar(static, dynamic)
        weights = jax.random.normal(jax.random.PRNGKey(1), (4,) + rho0.shape)

        def site_scalars(a):
            moved = particles._replace(x=particles.x.at[..., 0].add(0.003 * a), u=a * particles.u)
            charge = species_config._replace(charge=a * species_config.charge)
            pushed = particle_push(moved, species_config, tuple(a * c for c in E), B, static, dynamic)
            rho = compute_rho(moved, charge, rho0, static, dynamic)
            J = J_from_rhov(moved, charge, J0, static, dynamic)
            return jnp.stack((jnp.sum(pushed.u ** 2), jnp.sum(weights[0] * rho),
                              sum(jnp.sum(w * c) for w, c in zip(weights[1:], J))))

        h = 1.0e-5
        f = jax.jit(site_scalars)
        fd = (f(1.0 + h) - f(1.0 - h)) / (2 * h)
        grad = jax.jit(jax.jacrev(site_scalars))(1.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
        np.testing.assert_allclose(grad, fd, rtol=1.0e-8)


if __name__ == "__main__":
    unittest.main()
