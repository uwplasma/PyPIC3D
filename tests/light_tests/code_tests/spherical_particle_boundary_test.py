"""Regular-origin shell deposition and the shared puncture capture mask."""

import unittest

import jax
import jax.numpy as jnp

from tests.support.spherical_fixtures import spherical_state
from PyPIC3D.relativity.punctures import Punctures, capture_particles, initialize_punctures
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.energy_momentum_tensor import compute_particle_energy_momentum
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric
from PyPIC3D.relativity.spherical_symmetry import (
    compact_field, particle_boundary, fold_particles,
)


class SphericalParticleBoundaryTests(unittest.TestCase):
    def test_failed_orbits_stay_active_and_padding_is_ignored(self):
        from PyPIC3D.diagnostics.static_metric import step_diagnostics
        from tests.kernel_fixtures import empty_tiled_vector

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, lapse_threshold=1.1,
                                 current_deposition="esirkepov")
        origin = Punctures(jnp.zeros(1), jnp.zeros((1,3)), jnp.ones(1, bool))
        zero = empty_tiled_vector(static, dynamic)
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        x = jnp.zeros((1,1,1,1,4,3)).at[..., 0].set(.35)
        active = jnp.array([True, True, True, False]).reshape(x.shape[:-1])
        old = TiledParticles(x, jnp.zeros_like(x), active)
        pushed = old._replace(x=x.at[..., 0].set(jnp.array([jnp.nan, jnp.inf, .035, jnp.nan])),
                              u=old.u.at[..., 2, 0].set(jnp.inf))

        budget = step_diagnostics(old, pushed, zero, species, static, dynamic)
        assert budget.invalid_push
        assert jnp.all(budget.absorbed_count == 0)
        assert jnp.all(budget.absorbed_charge == 0.)
        assert jnp.all(budget.removed_grid_charge == 0.)

        def losses(p):
            bounded = particle_boundary(p, static, dynamic)
            end, tracker, _ = capture_particles(bounded, species, static, dynamic, origin)
            return end.active, tracker.charge[0], jnp.sum(p.active & ~bounded.active)

        for mask, captured, escaped in (losses(pushed), jax.jit(losses)(pushed)):
            assert jnp.array_equal(mask, active)
            assert captured == escaped == 0.

    def test_neutral_shells_reflect_then_capture_at_origin(self):
        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, current_deposition="esirkepov")
        r = (jnp.arange(static.tile_shape[0])+.5)*dynamic.dx
        radius = jnp.array((-.001, .35, .75, static.tile_shape[0]*dynamic.dx+.01))
        x = jnp.stack((radius, 0.*radius, 0.*radius), axis=-1).reshape(1,1,1,1,4,3)
        p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        p = particle_boundary(fold_particles(p), static, dynamic)
        assert jnp.array_equal(p.active.ravel(), jnp.array([True, True, True, False]))
        species = SpeciesConfig(jnp.array([0.]), jnp.array([1.]), jnp.array([1.]), jnp.ones((1, 3), bool))
        state = dynamic.bssn_parameters.state
        flat = build_bssn_metric(state, static, dynamic)
        volume = 4*jnp.pi/3*((r+.5*dynamic.dx)**3-(r-.5*dynamic.dx)**3)
        rho, _, _ = compute_particle_energy_momentum(p, species, flat, static, dynamic)
        assert jnp.isclose(rho[4:,0,0] @ volume, 3., rtol=1.e-12, atol=1.e-12)

        # A central pocket of low lapse removes the innermost shell and
        # leaves exterior matter active even when the areal minimum moves.
        shift = compact_field(jnp.stack((.05*r, 0.*r, 0.*r)))
        state = state._replace(lapse=compact_field(.075+.25*r*r), shift=shift,
                               conformal_factor=compact_field(r/(.3+(r-.65)**2)))
        metric = build_bssn_metric(state, static, dynamic)
        assert jnp.argmin(r/state.conformal_factor[4:,0,0]) == 6
        origin = initialize_punctures(state, static, dynamic, metric=metric)
        q, origin, _ = capture_particles(p, species, static, dynamic, origin)
        assert origin.active[0] and origin.charge[0] == 0.
        assert jnp.array_equal(q.active.ravel(), jnp.array([False, True, True, False]))
        rho, _, _ = compute_particle_energy_momentum(q, species, metric, static, dynamic)
        assert jnp.isclose(rho[4:,0,0] @ (volume/state.conformal_factor[4:,0,0]**3),
                           2., rtol=1.e-12, atol=1.e-12)
        again, _, _ = capture_particles(q, species, static, dynamic, origin)
        assert jnp.array_equal(again.active, q.active)
