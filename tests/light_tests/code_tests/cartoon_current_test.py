"""Shell-integrated and native Yee continuity for reflected trajectory weights."""

import unittest
from unittest.mock import patch
from itertools import product

import jax.numpy as jnp

from tests.kernel_fixtures import empty_tiled_vector
from tests.support.spherical_fixtures import spherical_state
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.diagnostics.static_metric import divergence, shell_continuity_error, continuity_residual
from PyPIC3D.relativity.core import D_FIELD_LOCATIONS
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.spherical_symmetry import (
    build_metric, fold_particles, particle_boundary, shell_trajectory_current, charge_density,
    shell_integrals, shell_history_current,
)


class CartoonCurrentTests(unittest.TestCase):
    def test_integer_shell_charge(self):
        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov")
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
                faces = (jnp.arange(nr)+1)*dynamic.dx
                volume = (4*jnp.pi/3)*jnp.diff(faces**3, prepend=0.)
                ray = (0, 0, 0, slice(4,-4), 4, 4)
                flux = 4*jnp.pi*faces**2*history[0][ray]
                assert jnp.allclose(divergence(history, dynamic)[ray]*volume, jnp.diff(flux, prepend=0.),
                                    rtol=0., atol=1.e-14)
                for value, expected in zip(history, reference):
                    assert jnp.all(jnp.isfinite(value))
                    assert jnp.allclose(value, expected, rtol=0., atol=1.e-14)

                J, _, _ = shell_trajectory_current(old, new, new, new, integer, zero, static, dynamic)
                defect = shell_continuity_error(old, new, J, integer, static, dynamic, dynamic)
                assert defect < 5.e-15

    def test_face_flux_and_native_continuity(self):
        static, dynamic = spherical_state()
        zero = empty_tiled_vector(static, dynamic)
        g, nr = static.guard_cells, static.tile_shape[0]
        ray = (0, 0, 0, slice(g, -g), g, g)
        dr, dt = dynamic.dx, dynamic.dt
        faces = (jnp.arange(nr)+1)*dr
        volume = 4*jnp.pi/3*jnp.diff(faces**3, prepend=0.)

        # Both signs move. The third species is frozen and the padded slots are inactive.
        r = jnp.array([[.097, .35, jnp.nan], [.52, 1.05, jnp.nan], [.85, 1.65, jnp.nan]])
        x = jnp.stack((r, jnp.zeros_like(r), jnp.zeros_like(r)), axis=-1)[None, None, None]
        old = TiledParticles(x, jnp.zeros_like(x), jnp.isfinite(x[..., 0]))
        new = old._replace(x=x.at[..., 0].add(jnp.array([[.01, -.03, 0.], [-.05, .06, 0.], [0., 0., 0.]])))
        species = SpeciesConfig(jnp.array([1., -1., 1.]), jnp.ones(3), jnp.array([.25, .5, .75]),
                                jnp.ones((3, 3), bool).at[2].set(False))

        for shape in (1, 2):
            with self.subTest(shape=shape):
                static = static._replace(shape_factor=shape, current_deposition="esirkepov")
                with patch("PyPIC3D.relativity.spherical_symmetry.Esirkepov_current", wraps=Esirkepov_current) as deposit:
                    J, captured, escaped = shell_trajectory_current(old, new, new, new, species, zero, static, dynamic)
                deposit.assert_called_once()
                assert captured == escaped == 0.
                before = charge_density(old, species, zero[0], static, dynamic)[ray]
                after = charge_density(new, species, zero[0], static, dynamic)[ray]
                flux = dt*4*jnp.pi*faces**2*J[0][ray]
                assert jnp.allclose(flux, -jnp.cumsum(volume*(after-before)), rtol=0., atol=1.e-14)
                assert jnp.all(J[1][ray] == -J[1][0,0,0,g:-g,g-1,g])
                assert jnp.all(J[2][ray] == -J[2][0,0,0,g:-g,g,g-1])
                assert jnp.all(J[1][ray] == J[2][ray])
                residual = continuity_residual(old, new, J, species, static, dynamic)[ray]
                defect = jnp.max(jnp.abs(dt*volume*residual))
                assert defect < 1.e-14, (defect, jnp.max(jnp.abs(residual)))

    def test_spherical_gather_keeps_transverse_symmetry(self):
        from PyPIC3D.pusher.hybrid_boris_geodesic import gather_vector
        from PyPIC3D.relativity.spherical_symmetry import refresh_vector

        static, dynamic = spherical_state()
        zero = empty_tiled_vector(static, dynamic)
        g = static.guard_cells
        faces = (1 + jnp.arange(static.tile_shape[0]))*dynamic.dx
        Dx = zero[0].at[0,0,0,g:-g,g,g].set(faces**3)
        D = refresh_vector((Dx, zero[1], zero[2]), static, D_FIELD_LOCATIONS)
        center = tuple(axis[0,0,0] for axis in dynamic.grids.tiled_center_grid)
        vertex = tuple(axis[0,0,0] for axis in dynamic.grids.tiled_vertex_grid)
        positions = jnp.array([[.035, 0., 0.], [.73, 0., 0.]])
        for shape in (1, 2):
            def gather(method):
                parameters = static._replace(current_deposition=method, shape_factor=shape)
                return gather_vector(tuple(v[0,0,0] for v in D), D_FIELD_LOCATIONS, positions,
                                     center, vertex, parameters, (True, True, True), (g,g,g))
            field = gather("esirkepov")
            assert jnp.all(field[:, 0] > 0.)
            assert jnp.allclose(field[:, 1:], 0., rtol=0., atol=1.e-14)
            assert jnp.allclose(field, gather("GR_direct"), rtol=0., atol=1.e-14)

    def test_opposite_sign_capture_and_escape(self):
        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov", lapse_deleting=True,
                                 puncture_charge_transfer=True)
        zero = empty_tiled_vector(static, dynamic)
        species = SpeciesConfig(jnp.array([-1., 1.]), jnp.ones(2), jnp.array([.25, .5]), jnp.ones((2,3), bool))
        x = jnp.zeros((1,1,1,2,1,3)).at[0,0,0,:,0,0].set(jnp.array([.85, 2.38]))
        old = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        # The negative shell disappears at the metric switch, before the positive shell moves.
        pushed = old._replace(x=x.at[0,0,0,1,0,0].set(2.43), active=old.active.at[0,0,0,0,0].set(False))
        bounded = particle_boundary(pushed, static, dynamic)
        J, captured, escaped = shell_trajectory_current(old, pushed, bounded, bounded, species, zero, static, dynamic)
        assert captured == -.25 and escaped == .5
        after = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(puncture_charge=captured))
        assert shell_continuity_error(old, bounded, J, species, static, dynamic, after) < 1.e-14
        native = continuity_residual(old, bounded, J, species, static, dynamic, after_dynamic=after)
        assert jnp.max(jnp.abs(native[0,0,0,4:-4,4,4])) < 1.e-10

    def test_stationary_puncture_is_not_a_lost_particle(self):
        from PyPIC3D.diagnostics.static_metric import step_diagnostics

        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov", lapse_deleting=True,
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
                static = static._replace(current_deposition="esirkepov", shape_factor=shape,
                                         lapse_deleting=True, puncture_charge_transfer=True)
                zero = empty_tiled_vector(static, dynamic)
                # Inward, outward, through the origin, many-face capture, escape, inactive slot.
                old_r = jnp.array([.77, 1.1, .028, 1.92, 2.38, jnp.nan])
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
                # At 2.38, CIC leaves 0.7 on the grid. TSC loses 0.5 * 0.8**2.
                retained = .7 if shape == 1 else .68
                assert jnp.isclose(flux[-1], retained*q, rtol=0., atol=5.e-15)
                assert J[0][0,0,0,3,4,4] == 0.
                defect = shell_continuity_error(old, end, J, species, static, dynamic, after)
                residual = continuity_residual(old, end, J, species, static, dynamic, after_dynamic=after)[ray]
                volume = (4*jnp.pi/3)*jnp.diff(faces**3, prepend=0.)
                native = jnp.max(jnp.abs(residual*volume*dynamic.dt))
                assert defect < 5.e-15 and native < 1.e-14, (shape, q, defect, native)
                empty = end._replace(active=jnp.zeros_like(end.active))
                density = charge_density(empty, species, zero[0], static, after)[ray]
                assert jnp.isclose(jnp.sum(volume*density), q, rtol=0., atol=5.e-15)
                assert jnp.all(density[1:] == 0.)
                J, captured, escaped = shell_trajectory_current(empty, empty, empty, empty, species, zero, static, after)
                assert captured == 0. and escaped == 0. and all(jnp.all(v == 0.) for v in J)
