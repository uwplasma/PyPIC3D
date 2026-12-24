"""Shell charge conservation and spherical interpolation of trajectory currents."""

import unittest
from unittest.mock import patch
from itertools import product

import jax
import jax.numpy as jnp

from demos.dynamical_relativity.spherically_symmetric_charge_collapse.initial_data import solve_electric_field
from tests.kernel_fixtures import empty_tiled_vector
from tests.support.spherical_fixtures import spherical_state
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.diagnostics.static_metric import (
    electromagnetic_constraints, shell_continuity_error, spherical_gauss_residual, total_charge_density,
)
from PyPIC3D.relativity.core import D_FIELD_LOCATIONS
from PyPIC3D.relativity.punctures import Punctures, capture_particles
from PyPIC3D.solvers.GR_yee.time_loop import time_loop_static_metric
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.spherical_symmetry import (
    build_metric, shell_current, shell_flux_current, charge_density,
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
                ray = (0, 0, 0, slice(4,-4), 4, 4)
                flux = 4*jnp.pi*faces**2*history[0][ray]
                # At 2 dx both shapes transfer charge across the second face at v/dx.
                velocity = .2/jnp.sqrt(1. + .2**2)
                expected_flux = jnp.zeros(nr).at[1].set(velocity/dynamic.dx)
                assert jnp.allclose(flux, expected_flux, rtol=0., atol=1.e-14)
                for value, expected in zip(history, reference):
                    assert jnp.all(jnp.isfinite(value))
                    assert jnp.allclose(value, expected, rtol=0., atol=1.e-14)

                raw = Esirkepov_current(old, new, integer, zero, static, dynamic)
                J = shell_current(raw, new, ~new.active, integer, static, dynamic)
                defect = shell_continuity_error(old, new, J, integer, static, dynamic, dynamic)
                assert defect < 5.e-15

    def test_transverse_current_interpolates_radial_profile(self):
        static, dynamic = spherical_state()
        zero = empty_tiled_vector(static, dynamic)
        g, nr = static.guard_cells, static.tile_shape[0]
        dx = dynamic.dx
        faces = (1+jnp.arange(nr))*dx
        flux = 4*jnp.pi*faces**5
        Jx, Jy, Jz = shell_flux_current(flux, zero, static, dynamic)
        assert jnp.allclose(Jx[0,0,0,g:-g,g,g], faces**3, rtol=1.e-14, atol=0.)

        # For Jr = r³, Jy = y r² at x = y = dx/2, z = 0. Likewise for Jz.
        transverse = dx**3/4
        assert jnp.isclose(Jy[0,0,0,g,g,g], transverse, rtol=1.e-14, atol=0.)
        assert jnp.isclose(Jz[0,0,0,g,g,g], transverse, rtol=1.e-14, atol=0.)

    def test_face_flux_and_shell_continuity(self):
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
                raw = Esirkepov_current(old, new, species, zero, static, dynamic)
                J = shell_current(raw, new, jnp.zeros_like(new.active), species, static, dynamic)
                before = charge_density(old, species, zero[0], static, dynamic)[ray]
                after = charge_density(new, species, zero[0], static, dynamic)[ray]
                flux = dt*4*jnp.pi*faces**2*J[0][ray]
                assert jnp.allclose(flux, -jnp.cumsum(volume*(after-before)), rtol=0., atol=1.e-14)
                assert jnp.all(J[1][ray] == -J[1][0,0,0,g:-g,g-1,g])
                assert jnp.all(J[2][ray] == -J[2][0,0,0,g:-g,g,g-1])
                assert jnp.all(J[1][ray] == J[2][ray])
                defect = shell_continuity_error(old, new, J, species, static, dynamic, dynamic)
                assert defect < 1.e-14, defect

    def test_radial_gauss_law_through_shell_motion_and_capture(self):
        from PyPIC3D.relativity.dynamical_relativity import initialize_dynamical_relativity

        static, dynamic = spherical_state(nr=24, dx=.025)
        static = static._replace(current_deposition="esirkepov", lapse_deleting=True)
        origin = Punctures(jnp.zeros(1), jnp.zeros((1, 3)), jnp.ones(1, bool))
        dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(punctures=origin))
        g, nr = static.guard_cells, static.tile_shape[0]
        ray = (0, 0, 0, slice(g, -g), g, g)
        faces = (jnp.arange(nr)+1)*dynamic.dx
        volume = 4*jnp.pi/3*jnp.diff(faces**3, prepend=0.)

        q = .2
        x = jnp.array([1.5*dynamic.dx, 0., 0.]).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array([-4., 0., 0.]).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([q]), jnp.ones(1), jnp.ones(1), jnp.ones((1, 3), bool))

        # The demo must enclose the TSC shares at successive positive faces.
        shells = jnp.zeros(nr).at[:3].set(q*jnp.array([.125, .75, .125]))
        zero = empty_tiled_vector(static, dynamic)
        D = solve_electric_field(x[..., 0].ravel(), species.charge, static, dynamic)
        assert jnp.allclose(faces**2 * D[0][ray], jnp.cumsum(shells), rtol=0., atol=1.e-14)
        fields = (D, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)

        # A flux error on the first face enters the two adjacent shells with
        # opposite signs. The last face contributes to the outermost shell.
        delta = jnp.zeros(nr).at[0].set(.1).at[-1].set(-.2)
        perturbed = (fields[0][0].at[ray].add(delta/faces**2), *fields[0][1:])
        gauss, _ = electromagnetic_constraints(particles, species, (perturbed, *fields[1:]), static, dynamic)
        expected = jnp.zeros(nr).at[0].set(.1).at[1].set(-.1).at[-1].set(-.2)
        assert jnp.allclose(gauss[ray], 4*jnp.pi*expected/volume, rtol=1.e-13, atol=1.e-9)

        # Use the staggered PIC interval and history while holding the metric fixed.
        dynamic = dynamic._replace(dt=fields[7][3])
        fields = fields[:7] + (fields[7][:2], fields[8])

        def radial_gauss(particles, fields, dynamic):
            rho = total_charge_density(particles, species, fields[3], static, dynamic)[ray]
            D_r = fields[0][0][ray]
            residual = spherical_gauss_residual(D_r, rho, dynamic.dx)
            flux = faces**2 * D_r
            reference = 4*jnp.pi*(jnp.diff(flux, prepend=0.) - volume*rho)/volume
            assert jnp.allclose(residual, reference, rtol=0., atol=1.e-10)
            return residual

        initial = radial_gauss(particles, fields, dynamic)
        assert jnp.max(jnp.abs(initial)) < 1.e-9
        for step in range(1, 100):
            particles, fields, tracker = time_loop_static_metric(
                particles, species, fields, static, dynamic, punctures=dynamic.bssn_parameters.punctures)
            dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(punctures=tracker))
            residual = radial_gauss(particles, fields, dynamic)
            assert jnp.max(jnp.abs(residual)) < 1.e-9, (step, residual)
            assert jnp.max(jnp.abs(residual - initial)) < 1.e-9, (step, residual - initial)

            if step == 1:
                assert particles.active.item() and 0. < particles.x[..., 0].item() < 1.5*dynamic.dx
                assert tracker.charge[0] == 0.
            # Require capture by the penultimate step and retention on the last.
            if step >= 3:
                assert not particles.active.item()
                assert tracker.charge[0] == q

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

    def test_capture_anchor_at_origin_and_first_transition(self):
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        origin = Punctures(jnp.zeros(1), jnp.zeros((1,3)), jnp.ones(1, bool))
        for shape, dx in product((1, 2), (.01, .025, .125)):
            with self.subTest(shape=shape, dx=dx):
                static, dynamic = spherical_state(dx=dx)
                static = static._replace(shape_factor=shape, lapse_deleting=True, current_deposition="esirkepov")
                edge = .5 if shape == 1 else 1.
                radius = dx*jnp.array([0., edge-1.e-6, edge+1.e-6, 1.6])
                x = jnp.zeros((1,1,1,1,4,3)).at[..., 0].set(radius)
                p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
                capture = jax.jit(lambda p: capture_particles(p, species, static, dynamic, origin))
                end, tracker, owners = capture(p)
                assert jnp.array_equal(owners.ravel(), jnp.array([0, 0, -1, -1]))
                assert jnp.all(end.x[..., :2, :] == 0.)
                assert tracker.charge[0] == 2.

    def test_signed_capture_and_escape(self):
        # One shell enters the capture cell, one frozen shell starts there,
        # and a shell of the opposite sign escapes with partial grid overlap.
        for shape, sign, dx in product((1, 2), (-1., 1.), (.01, .025, .125)):
            with self.subTest(shape=shape, sign=sign, dx=dx):
                static, dynamic = spherical_state(dx=dx)
                static = static._replace(current_deposition="esirkepov", shape_factor=shape, lapse_deleting=True)
                origin = Punctures(jnp.zeros(1), jnp.zeros((1,3)), jnp.ones(1, bool))
                dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(punctures=origin))
                zero = empty_tiled_vector(static, dynamic)
                metric = build_metric(dynamic.bssn_parameters.state, static, dynamic)
                q = sign*.25
                species = SpeciesConfig(sign*jnp.array([1., 1., -1.]), jnp.ones(3), jnp.array([.25, .125, .5]),
                                        jnp.ones((3,3), bool).at[1].set(False))
                start, finish = (1.2, .4) if shape == 1 else (1.6, .8)
                x = jnp.zeros((1,1,1,3,1,3)).at[0,0,0,:,0,0].set(dx*jnp.array([start, finish, 23.8]))
                # Isolate the post-push transfer at small spacings. Include
                # the pre-push capture on the binary-exact grid.
                frozen = dx == .125
                active = jnp.array([True, frozen, True]).reshape(x.shape[:-1])
                old = TiledParticles(x, jnp.zeros_like(x), active)
                charges = species.charge * species.weight * active.ravel()
                D = solve_electric_field(x[..., 0].ravel(), charges, static, dynamic)
                fields = (D, zero, zero, zero[0], zero[0], (zero, zero), metric, (D, zero), jnp.array(False))

                def push(p, *args):
                    assert not p.active[0,0,0,1,0]
                    # Cross the outer face, retaining the physical endpoint for deposition.
                    pushed = p.x.at[0,0,0,0,0,0].set(dx*finish).at[0,0,0,2,0,0].set(dx*24.3)
                    return p._replace(x=pushed), p

                with patch("PyPIC3D.solvers.GR_yee.time_loop.hybrid_boris_geodesic_push", push):
                    end, result, budget, tracker, escaped, displacement = time_loop_static_metric(
                        old, species, fields, static, dynamic, punctures=origin, return_diagnostics=True,
                        return_displacement=True, return_escaped_charge=True)
                assert not jnp.any(end.active)
                assert jnp.all(end.x[old.active & (x[...,0] < dx*2)] == 0.)
                assert tracker.charge[0] == q + frozen*q/2 and escaped == -2*q
                assert tracker.charge[0] + escaped == -q + frozen*q/2
                assert not budget.invalid_push and jnp.sum(budget.absorbed_charge) == escaped
                assert jnp.isclose(displacement, .8, rtol=0., atol=1.e-14)
                after = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(
                    punctures=tracker, escaped_charge=escaped))
                ray = (0,0,0,slice(4,-4),4,4)
                faces = (jnp.arange(24)+1)*dx
                J = result[2]
                flux = 4*jnp.pi*faces**2*J[0][ray]*dynamic.dt
                # TSC fractions at 1.6 dx are (.08, .74, .18). The frozen
                # shell at .8 dx moves its remaining .32 across face one.
                expected = [-.7*q, 0.] if shape == 1 else [-.92*q - frozen*.32*q/2, -.18*q]
                assert jnp.allclose(flux[:2], jnp.array(expected), rtol=0., atol=1.e-14), flux
                retained = .7 if shape == 1 else .68
                assert jnp.isclose(flux[-1], retained*escaped, rtol=0., atol=1.e-14)
                assert J[0][0,0,0,3,4,4] == 0.
                defect = shell_continuity_error(old, end, J, species, static, dynamic, after)
                assert defect < 1.e-14, defect
                # Only the captured charge remains inside every positive face.
                D_r = result[0][0][ray]
                rho = total_charge_density(end, species, zero[0], static, after)[ray]
                assert jnp.allclose(faces**2 * D_r, tracker.charge[0], rtol=0., atol=1.e-14)
                # Compare in charge units across resolutions. The first shell's
                # density residual amplifies flux roundoff as dx⁻³.
                volume = 4*jnp.pi/3*jnp.diff(faces**3, prepend=0.)
                residual = spherical_gauss_residual(D_r, rho, dx)
                assert jnp.max(jnp.abs(residual)*volume/(4*jnp.pi)) < 1.e-14

    def test_reflection_and_escape_without_capture_or_diagnostics(self):
        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov")
        zero = empty_tiled_vector(static, dynamic)
        metric = build_metric(dynamic.bssn_parameters.state, static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), metric, (zero, zero), jnp.array(False))
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        x = jnp.zeros((1,1,1,1,3,3)).at[..., 0].set(jnp.array([.028, 2.38, jnp.nan]))
        old = TiledParticles(x, jnp.zeros_like(x), jnp.isfinite(x[..., 0]))
        pushed = old._replace(x=x.at[..., 0].set(jnp.array([-.017, 2.43, jnp.nan])))
        for shape in (1, 2):
            static = static._replace(shape_factor=shape)
            with patch("PyPIC3D.solvers.GR_yee.time_loop.hybrid_boris_geodesic_push", return_value=(pushed, old)):
                end, result, escaped = time_loop_static_metric(
                    old, species, fields, static, dynamic, return_escaped_charge=True)
            assert jnp.array_equal(end.active.ravel(), jnp.array([True, False, False]))
            assert jnp.isclose(end.x.ravel()[0], .017, rtol=0., atol=1.e-15)
            assert escaped == 1.
            assert shell_continuity_error(old, end, result[2], species, static, dynamic, dynamic) < 2.e-14

    def test_stationary_puncture_charge_on_nonflat_grid(self):
        from PyPIC3D.diagnostics.output_adapters import build_field_output_map

        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov", lapse_deleting=True)
        origin = Punctures(jnp.array([-.25]), jnp.zeros((1,3)), jnp.ones(1, bool))
        bssn = dynamic.bssn_parameters
        state = bssn.state._replace(conformal_factor=.8*bssn.state.conformal_factor)
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=state, punctures=origin))
        zero = empty_tiled_vector(static, dynamic)
        metric = build_metric(state, static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), metric, (zero, zero), jnp.array(False))
        x = jnp.zeros((1,1,1,1,1,3))
        p = TiledParticles(x, x, jnp.zeros(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        end, result, budget, tracker, escaped = time_loop_static_metric(
            p, species, fields, static, dynamic, punctures=origin, return_diagnostics=True, return_escaped_charge=True)
        assert escaped == 0. and tracker.charge[0] == -.25
        assert jnp.all(budget.removed_grid_charge == 0.)
        assert all(jnp.all(v == 0.) for v in result[2])
        assert jnp.all(charge_density(end, species, zero[0], static, dynamic) == 0.)
        fields = fields[:7] + ((zero, zero, zero, dynamic.dt/2), fields[8])
        output = build_field_output_map(fields, end, species, static, dynamic, include_charge_density=True)
        ray = (0,0,0,slice(4,-4),4,4)
        volume = 4*jnp.pi/3*jnp.diff((jnp.arange(25)*dynamic.dx)**3)
        Q = output["rho"][ray]*metric.center.sqrt_gamma[ray]*volume
        assert jnp.isclose(Q[0], -.25, rtol=0., atol=1.e-14)
        assert jnp.all(Q[1:] == 0.)
