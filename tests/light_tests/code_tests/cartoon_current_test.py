"""Shell-integrated and native Yee continuity for reflected trajectory weights."""

import unittest
from itertools import product

import jax.numpy as jnp

from tests.kernel_fixtures import empty_tiled_vector
from tests.light_tests.code_tests.spherical_symmetry_test import spherical_state
from PyPIC3D.diagnostics.static_metric import shell_continuity_error, continuity_residual
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.spherical_symmetry import (
    build_metric, fold_particles, particle_boundary, shell_trajectory_current, charge_density,
    shell_integrals, shell_history_current,
)


class CartoonCurrentTests(unittest.TestCase):
    def test_integer_shell_charge(self):
        static, dynamic = spherical_state()
        static = static._replace(current_deposition="cartoon_esirkepov")
        metric = build_metric(dynamic.bssn_parameters.state, static, dynamic)
        zero = empty_tiled_vector(static, dynamic)
        nr = static.tile_shape[0]
        # At r = 2 dx both CIC and TSC split the unit charge evenly.
        x = jnp.array([2*dynamic.dx, 0., 0.]).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array([.2, 0., 0.]).reshape(x.shape)
        old = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        new = old._replace(x=x.at[..., 0].add(.002))
        integer = SpeciesConfig(jnp.array([1]), jnp.ones(1), jnp.array([1]), jnp.ones((1, 3), bool))
        floating = integer._replace(charge=jnp.ones(1), weight=jnp.ones(1))

        for shape in (1, 2):
            with self.subTest(shape=shape):
                static = static._replace(shape_factor=shape)
                Q = shell_integrals(x[..., 0].ravel(), integer.charge, nr, dynamic.dx, shape)
                Q_float = shell_integrals(x[..., 0].ravel(), floating.charge, nr, dynamic.dx, shape)
                assert jnp.allclose(Q, Q_float, rtol=0., atol=1.e-14)
                assert jnp.allclose(Q[1:3], .5, rtol=0., atol=1.e-14)
                assert jnp.isclose(Q.sum(), 1., rtol=0., atol=1.e-14)

                history = shell_history_current(old, integer, zero, metric, static, dynamic)
                reference = shell_history_current(old, floating, zero, metric, static, dynamic)
                assert jnp.max(jnp.abs(history[0])) > 0.
                for value, expected in zip(history, reference):
                    assert jnp.all(jnp.isfinite(value))
                    assert jnp.allclose(value, expected, rtol=0., atol=1.e-14)

                J, _, _ = shell_trajectory_current(old, new, new, new, integer, zero, static, dynamic)
                defect = shell_continuity_error(old, new, J, integer, static, dynamic, dynamic)
                assert defect < 5.e-15

    def test_stationary_puncture_is_not_a_lost_particle(self):
        from PyPIC3D.diagnostics.static_metric import step_diagnostics

        static, dynamic = spherical_state()
        static = static._replace(current_deposition="cartoon_esirkepov", lapse_deleting=True,
                                 puncture_charge_transfer=True)
        dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(puncture_charge=.25))
        x = jnp.array([.5, 0., 0.]).reshape(1,1,1,1,1,3)
        p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        budget = step_diagnostics(p, p, empty_tiled_vector(static, dynamic), species, static, dynamic)
        assert jnp.all(budget.removed_grid_charge == 0.)

    def test_reflected_shell_transfer(self):
        for shape, sign in product((1, 2), (-1., 1.)):
            with self.subTest(shape=shape, sign=sign):
                static, dynamic = spherical_state()
                static = static._replace(current_deposition="cartoon_esirkepov", shape_factor=shape,
                                         lapse_deleting=True, puncture_charge_transfer=True)
                zero = empty_tiled_vector(static, dynamic)
                # Inward, outward, through the origin, many-face capture, escape, inactive slot.
                old_r = jnp.array([.77, 1.1, .028, 1.92, 2.22, jnp.nan])
                new_r = jnp.array([.72, 1.14, -.017, 1.9, 2.43, jnp.nan])
                def positions(r):
                    return jnp.stack([r, jnp.zeros_like(r), jnp.zeros_like(r)], axis=-1).reshape(1,1,1,1,6,3)
                x = positions(old_r)
                old = TiledParticles(x, jnp.zeros_like(x), jnp.isfinite(x[..., 0]))
                species = SpeciesConfig(jnp.array([sign]), jnp.ones(1), jnp.array([.25]), jnp.ones((1,3), bool))
                pushed = fold_particles(old._replace(x=positions(new_r)))
                bounded = particle_boundary(pushed, static, dynamic)
                end = bounded._replace(active=bounded.active.at[..., 3].set(False))
                J, captured, escaped = shell_trajectory_current(old, pushed, bounded, end, species, zero, static, dynamic)
                bssn = dynamic.bssn_parameters._replace(puncture_charge=captured, escaped_charge=escaped)
                after = dynamic._replace(bssn_parameters=bssn)
                q = sign*.25
                assert captured == q and escaped == q
                assert (jnp.sum(end.active)*q + captured + escaped) == jnp.sum(old.active)*q
                ray = (0, 0, 0, slice(4, -4), 4, 4)
                faces = (jnp.arange(24)+1)*dynamic.dx
                flux = 4*jnp.pi*faces**2*J[0][ray]*dynamic.dt
                assert jnp.allclose(flux[13:17], -q, rtol=0., atol=5.e-15)
                assert jnp.isclose(flux[-1], q, rtol=0., atol=5.e-15)
                assert J[0][0,0,0,3,4,4] == 0.
                defect = shell_continuity_error(old, end, J, species, static, dynamic, after)
                native = jnp.max(jnp.abs(continuity_residual(old, end, J, species, static, dynamic, after_dynamic=after)[ray]))
                print(f"shape={shape} q={q} integrated shell defect={float(defect):.3e} native max={float(native):.6g}")
                assert defect < 5.e-15 and jnp.isfinite(native)
                empty = end._replace(active=jnp.zeros_like(end.active))
                density = charge_density(empty, species, zero[0], static, after)[ray]
                volume = (4*jnp.pi/3)*jnp.diff(jnp.arange(25,dtype=jnp.float64)**3)*dynamic.dx**3
                assert jnp.isclose(jnp.sum(volume*density), q, rtol=0., atol=5.e-15)
                assert jnp.all(density[1:] == 0.)
                J, captured, escaped = shell_trajectory_current(empty, empty, empty, empty, species, zero, static, after)
                assert captured == 0. and escaped == 0. and all(jnp.all(v == 0.) for v in J)
