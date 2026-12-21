"""Regular-origin shell deposition and the shared low-lapse particle mask."""

import unittest

import jax
import jax.numpy as jnp

from tests.light_tests.code_tests.spherical_symmetry_test import spherical_state
from PyPIC3D.boundary_conditions.lapse_deleting import lapse_deleting
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.spherical_symmetry import (
    build_metric, compact_field, particle_boundary, fold_particles, particle_sources,
)


class SphericalParticleBoundaryTests(unittest.TestCase):
    def test_failed_orbits_stay_active_and_padding_is_ignored(self):
        from PyPIC3D.diagnostics.static_metric import step_diagnostics
        from PyPIC3D.relativity.spherical_symmetry import shell_trajectory_current
        from tests.kernel_fixtures import empty_tiled_vector

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, lapse_threshold=1.1,
                                 current_deposition="cartoon_esirkepov", puncture_charge_transfer=True)
        metric = build_metric(dynamic.bssn_parameters.state, static, dynamic)
        zero = empty_tiled_vector(static, dynamic)
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        x = jnp.zeros((1,1,1,1,4,3)).at[..., 0].set(.35)
        active = jnp.array([True, True, True, False]).reshape(x.shape[:-1])
        old = TiledParticles(x, jnp.zeros_like(x), active)
        pushed = old._replace(x=x.at[..., 0].set(jnp.array([jnp.nan, jnp.inf, .35, jnp.nan])),
                              u=old.u.at[..., 2, 0].set(jnp.inf))

        budget = step_diagnostics(old, pushed, zero, species, static, dynamic)
        assert budget.invalid_push
        assert jnp.all(budget.absorbed_count == 0)
        assert jnp.all(budget.absorbed_charge == 0.)
        assert jnp.all(budget.removed_grid_charge == 0.)

        def losses(p):
            bounded = particle_boundary(p, static, dynamic)
            end = lapse_deleting(bounded, metric, static, dynamic)
            _, captured, escaped = shell_trajectory_current(
                old, p, bounded, end, species, zero, static, dynamic)
            return end.active, captured, escaped

        for mask, captured, escaped in (losses(pushed), jax.jit(losses)(pushed)):
            assert jnp.array_equal(mask, active)
            assert captured == escaped == 0.

    def test_neutral_shells_reflect_then_delete_by_local_lapse(self):
        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True)
        r = (jnp.arange(static.tile_shape[0])+.5)*dynamic.dx
        radius = jnp.array((-.001, .35, .75, static.tile_shape[0]*dynamic.dx+.01))
        x = jnp.stack((radius, 0.*radius, 0.*radius), axis=-1).reshape(1,1,1,1,4,3)
        p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        p = particle_boundary(fold_particles(p), static, dynamic)
        assert jnp.array_equal(p.active.ravel(), jnp.array([True, True, True, False]))
        species = SpeciesConfig(jnp.array([0.]), jnp.array([1.]), jnp.array([1.]), jnp.ones((1, 3), bool))
        state = dynamic.bssn_parameters.state
        flat = build_metric(state, static, dynamic)
        volume = 4*jnp.pi/3*((r+.5*dynamic.dx)**3-(r-.5*dynamic.dx)**3)
        rho, _, _ = particle_sources(p, species, flat, static, dynamic)
        assert jnp.isclose(rho[4:,0,0] @ volume, 3., rtol=1.e-12, atol=1.e-12)

        # A central pocket of low lapse removes the innermost shell and
        # leaves exterior matter active even when the areal minimum moves.
        state = state._replace(lapse=compact_field(.075+.25*r*r),
                               conformal_factor=compact_field(r/(.3+(r-.65)**2)))
        metric = build_metric(state, static, dynamic)
        assert jnp.argmin(r/state.conformal_factor[4:,0,0]) == 6
        q = lapse_deleting(p, metric, static, dynamic)
        assert jnp.array_equal(q.active.ravel(), jnp.array([False, True, True, False]))
        rho, _, _ = particle_sources(q, species, metric, static, dynamic)
        assert jnp.isclose(rho[4:,0,0] @ (volume/state.conformal_factor[4:,0,0]**3),
                           2., rtol=1.e-12, atol=1.e-12)
        assert jnp.array_equal(lapse_deleting(q, flat, static, dynamic).active, q.active)
