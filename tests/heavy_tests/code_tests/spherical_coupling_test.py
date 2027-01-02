"""Exercise the complete shared split loop on analytic spherical data."""

import unittest
import tempfile
import jax
import jax.numpy as jnp

from tests.support.spherical_fixtures import spherical_state
from tests.kernel_fixtures import empty_tiled_vector
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric, initialize_dynamical_relativity
from PyPIC3D.solvers.GR_yee.time_loop_dynamical_relativity import time_loop_dynamical_relativity
from PyPIC3D.solvers.GR_yee.time_loop import time_loop_static_metric
from PyPIC3D.diagnostics.static_metric import bssn_constraint_norms
from PyPIC3D.diagnostics.output_adapters import build_field_output_map


class SphericalCouplingTests(unittest.TestCase):
    def test_frozen_shell_keeps_momentum_and_charge_without_current(self):
        from PyPIC3D.deposition.rho import compute_rho
        from PyPIC3D.particles.particle_initialization import load_particles_from_toml

        static, dynamic = spherical_state()
        block = dict(charge=.25, mass=1., weight=1., N_particles=1, temperature=0.,
                     initial_vx=.12, initial_vy=.03, initial_vz=-.04)
        config = {"particle1": dict(block, name="fixed", initial_x=.55, update_x=False),
                  "particle2": dict(block, name="mobile", initial_x=1.75)}
        particles, species, *_ = load_particles_from_toml(config, static, dynamic)
        zero = empty_tiled_vector(static, dynamic)
        D = (zero[0] + .1, zero[1], zero[2])
        initial = (D, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        fixed = (0, 0, 0, 0, 0)
        mobile = (0, 0, 0, 1, 0)

        for method in ("GR_direct", "esirkepov"):
            params = static._replace(current_deposition=method, metric_backreaction=False)
            p, fields, d = initialize_dynamical_relativity(particles, species, initial, params, dynamic)
            assert jnp.array_equal(p.u[fixed], particles.u[fixed])
            assert p.u[mobile][0] != particles.u[mobile][0]
            after, fields, _ = time_loop_dynamical_relativity(p, species, fields, params, d)
            assert after.active[fixed]
            assert jnp.array_equal(after.x[fixed], particles.x[fixed])
            assert jnp.array_equal(after.u[fixed], particles.u[fixed])
            assert after.x[mobile][0] != particles.x[mobile][0]

            # The two shell stencils lie in opposite halves of the radial grid.
            rho = compute_rho(after, species, zero[0], params, d)
            g = params.guard_cells
            mid = g + params.tile_shape[0] // 2
            assert jnp.max(rho[0, 0, 0, g:mid, g, g]) > 0.
            jr = fields[2][0][0, 0, 0, :, g, g]
            assert jnp.allclose(jr[g:mid], 0., rtol=0., atol=1.e-14)
            assert jnp.max(jnp.abs(jr[mid:-g])) > 0.

    def test_radial_displacement_is_stationary_without_current(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        static = static._replace(metric_backreaction=False)
        r = (jnp.arange(static.tile_shape[0]) + .5) * dynamic.dx
        shift = compact_field(jnp.stack((.05*r, jnp.zeros_like(r), jnp.zeros_like(r))))
        bssn = dynamic.bssn_parameters
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=bssn.state._replace(shift=shift)))

        zero = empty_tiled_vector(static, dynamic)
        face = r + .5*dynamic.dx
        profile = face*jnp.exp(-face**2)
        D = (zero[0].at[0, 0, 0, 4:-4, 4, 4].set(profile), *zero[1:])
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((0.,)), jnp.array((1.,)), jnp.array((1.,)), jnp.ones((1, 3), bool))
        fields = (D, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        p, fields, dynamic = initialize_dynamical_relativity(p, species, fields, static, dynamic)
        # The spherical update starts from D at t=0 and leaves its unused prior history zero.
        assert jnp.allclose(fields[0][0][0, 0, 0, 4:-4, 4, 4], profile, rtol=0., atol=1.e-12)
        assert all(jnp.all(component == 0.) for component in fields[7][0])

        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, return_diagnostics=True))
        _, fields, _, diagnostics = step(p, fields, dynamic)
        assert set(diagnostics) == {"max_cell_displacement"}
        for displacement in (fields[0], fields[7][0]):
            assert jnp.allclose(displacement[0][0, 0, 0, 4:-4, 4, 4], profile, rtol=0., atol=1.e-12)
        assert all(jnp.all(component == 0.) for component in fields[1])

    def test_central_detection_uses_transverse_shift_derivatives_and_latches(self):
        from JAX_BSSN.evolution.derivatives import divergence_3d
        from PyPIC3D.relativity.punctures import initialize_punctures, discover_punctures
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, current_deposition="esirkepov")
        r = (jnp.arange(24)+.5)*dynamic.dx
        flat = dynamic.bssn_parameters.state
        origin = initialize_punctures(flat, static, dynamic, metric=build_bssn_metric(flat, static, dynamic))
        assert origin.active.shape == (1,) and not origin.active[0]
        for a, alpha, expected in [(0., .05, False), (-.1, .05, False), (.1, .1, False),
                                   (.1, .5, False), (.1, .05, True)]:
            shift = compact_field(jnp.stack((a*r, 0.*r, 0.*r)))
            state = flat._replace(lapse=alpha*flat.lapse, shift=shift)
            metric = build_bssn_metric(state, static, dynamic)
            beta = jnp.moveaxis(metric.center.shift[0,0,0], -1, 0)
            div = divergence_3d(beta, dynamic.dx)[4,4,4]
            assert jnp.isclose(div, 3*a, rtol=0., atol=1.e-13), div
            origin = discover_punctures(origin, state, static, dynamic, metric=metric)
            assert bool(origin.active[0]) == expected
        origin = discover_punctures(origin, flat, static, dynamic, metric=build_bssn_metric(flat, static, dynamic))
        assert origin.active[0] and jnp.all(origin.position == 0.)

    def test_initial_transfer_and_escape_correct_D_once(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        from PyPIC3D.relativity.dynamical_relativity import rephase_pic_state

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, current_deposition="esirkepov", metric_backreaction=False)
        r = (jnp.arange(24)+.5)*dynamic.dx
        bssn = dynamic.bssn_parameters
        shift = compact_field(jnp.stack((.05*r, 0.*r, 0.*r)))
        state = bssn.state._replace(lapse=.05*bssn.state.lapse, shift=shift)
        x = jnp.zeros((1,1,1,1,3,3)).at[..., 0].set(jnp.array([.08, .35, 2.42]))
        particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        q = -.002
        species = SpeciesConfig(jnp.array([q]), jnp.ones(1), jnp.ones(1), jnp.zeros((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        ray = (0,0,0,slice(4,-4),4,4)
        for detected in (False, True):
            initial = state if detected else state._replace(shift=bssn.state.shift)
            d = dynamic._replace(bssn_parameters=bssn._replace(state=initial))
            p, f, d = initialize_dynamical_relativity(particles, species, fields, static, d)
            tracker = d.bssn_parameters.punctures
            assert jnp.array_equal(p.active.ravel(), jnp.array([not detected, True, False]))
            assert tracker.charge[0] == (q if detected else 0.)
            assert d.bssn_parameters.escaped_charge == q
            # At .8 dx, TSC puts .32 in shell two. At 24.2 dx the
            # escaping shape still has .32 in the last physical shell.
            expected = jnp.zeros(24).at[-1].set(-.32*q)
            if detected:
                expected = expected.at[0].set(.32*q)
            _, rephased = rephase_pic_state(p, species, f, f[6], static, d, punctures=tracker)
            for result in (f, rephased):
                assert jnp.allclose((r+.5*dynamic.dx)**2*result[0][0][ray], expected, rtol=0., atol=1.e-14)
                assert all(jnp.all(value == 0.) for value in result[2])

    def test_discovery_after_second_half_and_capture_on_next_interval(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, current_deposition="esirkepov", metric_backreaction=False)
        r = (jnp.arange(24)+.5)*dynamic.dx
        shift = compact_field(jnp.stack((.05*r, 0.*r, 0.*r)))
        dt = dynamic.dt
        x = jnp.zeros((1,1,1,1,2,3)).at[..., 0].set(jnp.array([.08, .35]))
        particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        q = -.002
        species = SpeciesConfig(jnp.array([q]), jnp.ones(1), jnp.ones(1), jnp.zeros((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)

        def gauge(state, time):
            lapse = jnp.full_like(state.lapse, jnp.where((time >= dt/2) & (time < 1.5*dt), .05, 1.))
            return lapse, shift, jnp.zeros_like(lapse), jnp.zeros_like(shift)

        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, prescribed_gauge=gauge, return_diagnostics=True))
        for n in range(3):
            particles, fields, dynamic, diagnostics = step(particles, fields, dynamic)
            tracker = dynamic.bssn_parameters.punctures
            assert tracker.active[0] and jnp.all(tracker.position == 0.)
            assert jnp.array_equal(particles.active.ravel(), jnp.array([n == 0, True]))
            assert tracker.charge[0] == (0. if n == 0 else q)
            assert dynamic.bssn_parameters.escaped_charge == 0.
            assert diagnostics["max_cell_displacement"] == 0.
            assert len(diagnostics["shell_charge_error"]) == 2
            assert jnp.all(jnp.asarray(diagnostics["shell_charge_error"]) < 1.e-14)
            assert all(jnp.all(component == 0.) for component in fields[2])

    def test_spherical_push_is_independent_of_field_history(self):
        from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric, rephase_pic_state

        static, dynamic = spherical_state()
        x = jnp.array([.77, 0., 0.]).reshape(1,1,1,1,1,3)
        u = jnp.array([.12, 0., 0.]).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([.25]), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        D = (zero[0] + .1, zero[1], zero[2])
        initial = (D, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        ray = (0,0,0,slice(4,-4),4,4)

        for method in ("GR_direct", "esirkepov"):
            static = static._replace(current_deposition=method)
            p, fields, params = initialize_dynamical_relativity(particles, species, initial, static, dynamic)
            assert jnp.allclose(fields[0][0][ray], .1, rtol=0., atol=1.e-14)
            assert all(jnp.all(v == 0.) for v in (*fields[2], *fields[7][0]))

            # Changing lapse rephases the momentum while preserving the deposited current.
            state = params.bssn_parameters.state
            state = state._replace(lapse=.5*state.lapse)
            params = params._replace(bssn_parameters=params.bssn_parameters._replace(state=state))
            metric = build_bssn_metric(state, static, params)

            @jax.jit
            def advance(p, fields):
                p, fields = rephase_pic_state(p, species, fields, metric, static, params)
                pic = params._replace(dt=fields[7][3])
                native = fields[:7] + (fields[7][:2], fields[8])
                after, advanced = time_loop_static_metric(p, species, native, static, pic)
                return p.u, fields[2], after.x, after.u, advanced[0], advanced[2]

            # Perturb both incoming J and previous D while holding physical D fixed.
            altered = fields[:2] + (D,) + fields[3:7] + ((D, *fields[7][1:]), fields[8])
            seeded = advance(p, fields)
            perturbed = advance(p, altered)
            assert jnp.max(jnp.abs(seeded[0] - p.u)) > 0.
            assert jnp.max(jnp.abs(seeded[-1][0][ray])) > 0.
            for result, expected in ((seeded, zero), (perturbed, D)):
                assert jnp.allclose(result[1][0], expected[0], rtol=0., atol=1.e-14)
            for value, expected in zip(jax.tree.leaves(seeded[2:]), jax.tree.leaves(perturbed[2:])):
                assert jnp.allclose(value, expected, rtol=0., atol=1.e-14)

    def test_one_cell_check_sees_transverse_motion_before_folding(self):
        static, dynamic = spherical_state()
        static = static._replace(metric_backreaction=False)
        zero = empty_tiled_vector(static, dynamic)
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array((0., 100., 0.)).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((0.,)), jnp.array((1.,)), jnp.array((.01,)), jnp.ones((1, 3), bool))
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        pic_fields = fields[:7] + (fields[7][:2], fields[8])
        step = jax.jit(lambda p, f: time_loop_static_metric(
            p, species, f, static, dynamic._replace(dt=jnp.array(.3)), return_displacement=True))
        after, _, displacement = step(particles, pic_fields)
        assert float(displacement) > 1.
        # The radial displacement alone would miss this violation.
        assert bool(jnp.all(jnp.abs(after.x[..., 0]-particles.x[..., 0]) < dynamic.dx))

    def test_esirkepov_motion_limit_before_and_after_folding(self):
        from unittest.mock import patch
        from PyPIC3D.solvers.GR_yee import time_loop

        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov")
        zero = empty_tiled_vector(static, dynamic)
        x = jnp.array([.09, 0., 0.]).reshape(1,1,1,1,1,3)
        p = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        p, fields, dynamic = initialize_dynamical_relativity(p, species, fields, static, dynamic)
        fields = fields[:7] + (fields[7][:2], fields[8])

        # The diagonal exceeds one cell in radius only. A reflected push
        # can exceed one cell in x while changing the radius very little.
        def push_to(endpoint):
            pushed = p._replace(x=endpoint.reshape(x.shape))
            with patch.object(time_loop, "hybrid_boris_geodesic_push", return_value=(pushed, p)):
                result = time_loop_static_metric(p, species, fields, static, dynamic,
                                                 return_diagnostics=True, return_displacement=True)
            return result[2].invalid_push, result[3]

        step = jax.jit(push_to)
        for endpoint in ([.19, 0., 0.], [.19001, 0., 0.], [.18, .09, .09], [-.12, 0., 0.]):
            endpoint = jnp.array(endpoint)
            invalid, displacement = step(endpoint)
            raw = jnp.max(jnp.abs(endpoint - x))
            folded = jnp.abs(jnp.linalg.norm(endpoint) - .09)
            expected = jnp.maximum(raw, folded)/dynamic.dx
            assert jnp.isclose(displacement, expected, rtol=0., atol=1.e-14)
            assert bool(invalid) == bool(expected > 1. + 1.e-12)

    def test_matter_backreaction_and_halfstep_continuity_diagnostics(self):
        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov")
        zero = empty_tiled_vector(static, dynamic)
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array((.1, .02, .03)).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((.2,)), jnp.array((1.,)), jnp.array((1.e-5,)), jnp.ones((1, 3), bool))
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, return_diagnostics=True))
        particles, fields, dynamic, diagnostics = step(particles, fields, dynamic)
        jax.block_until_ready(dynamic)
        assert bool(jnp.max(jnp.abs(dynamic.bssn_parameters.state.trace_K)) > 0.)
        assert bool(jnp.max(jnp.abs(fields[2][0])) > 0.)
        assert set(diagnostics) == {"shell_charge_error", "max_cell_displacement"}
        assert len(diagnostics["shell_charge_error"]) == 2
        assert max(diagnostics["shell_charge_error"]) < 1.e-18
        assert float(diagnostics["max_cell_displacement"]) < 1.
        for leaf in jax.tree.leaves((particles, fields, dynamic, diagnostics)):
            assert bool(jnp.all(jnp.isfinite(leaf)))

    def test_configuration_selects_shared_loop_and_cartoon_storage(self):
        from PyPIC3D.initialization import initialize_simulation
        with tempfile.TemporaryDirectory() as directory:
            config = {"metric": {"cartoon": "spherical"}, "simulation_parameters": {
                "solver": "dynamic_metric", "output_dir": directory,
                "particle_x_bc": "absorbing", "lapse_deleting": True, "max_punctures": 8,
                "Nx": 24, "x_wind": 2.4, "Nt": 1, "dt": .01}}
            loop, particles, fields, static, dynamic, _, plasma, _ = initialize_simulation(config)
            assert plasma == {}
            assert loop is time_loop_dynamical_relativity
            assert static.solver == "dynamic_metric"
            assert static.cartoon == "spherical"
            assert static.current_deposition == "esirkepov"
            from PyPIC3D.utilities.parameters import static_parameters_for_output
            assert static.max_punctures == static_parameters_for_output(static)["max_punctures"] == 1
            assert dynamic.bssn_parameters.punctures.active.shape == (1,)
            assert static.particle_boundary_conditions == (2, 0, 0)
            assert static.lapse_deleting and static.lapse_threshold == .1
            assert dynamic.bssn_parameters.state.lapse.shape == (28, 1, 1)
            assert bool(jnp.isclose(dynamic.grids.center[0][1], .05, atol=1.e-14))

    def test_cartoon_radius_sets_centers_faces_and_parity_ghosts(self):
        from PyPIC3D.initialization import initialize_simulation

        with tempfile.TemporaryDirectory() as directory:
            params = dict(solver="dynamic_metric", output_dir=directory, Nx=24, Nt=1, dt=.01)
            for key in ("x_wind", "x_max"):
                config = {"metric": {"cartoon": "spherical"}, "simulation_parameters": params, "dynamic_parameters": {key: 2.4}}
                _, _, _, static, dynamic, *_ = initialize_simulation(config)
                g = static.guard_cells
                center = dynamic.grids.tiled_center_grid[0][0, 0, 0]
                face = dynamic.grids.tiled_vertex_grid[0][0, 0, 0]
                spacing = jnp.array([dynamic.dx, dynamic.dy, dynamic.dz])
                assert jnp.allclose(spacing, .1, rtol=1.e-12, atol=1.e-12)
                assert jnp.allclose(center[g:-g], (jnp.arange(24)+.5)*.1, rtol=1.e-12, atol=1.e-12)
                assert jnp.allclose(center[:g], -center[g:2*g][::-1], rtol=1.e-12, atol=1.e-12)
                # The first D_x face is at dr, with the origin one index to its left.
                assert jnp.allclose(face[g-1:-g], jnp.arange(25)*.1, rtol=1.e-12, atol=1.e-12)

    def test_spherical_current_selection(self):
        from PyPIC3D.initialization import initialize_simulation

        with tempfile.TemporaryDirectory() as directory:
            params = dict(solver="dynamic_metric", output_dir=directory,
                          particle_x_bc="absorbing", Nx=24, x_wind=2.4, Nt=1, dt=.01, lapse_deleting=False)
            config = {"metric": {"cartoon": "spherical"}, "simulation_parameters": params}
            _, _, _, static, *_ = initialize_simulation(config)
            assert static.current_deposition == "GR_direct"
            for method, expected in (("GR_direct_deposition", "GR_direct"), ("esirkepov", "esirkepov")):
                params.update(current_calculation=method)
                _, _, _, static, *_ = initialize_simulation(config)
                assert static.current_deposition == expected
            for invalid in (dict(current_calculation="cartoon_esirkepov"),
                            dict(current_calculation="GR_direct_deposition", lapse_deleting=True),
                            dict(filter_j="digital")):
                with self.assertRaises(ValueError):
                    initialize_simulation({**config, "simulation_parameters": {**params, **invalid}})

    def test_shell_endpoints_with_and_without_diagnostics(self):
        from unittest.mock import patch
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        from PyPIC3D.solvers.GR_yee import time_loop

        static, dynamic = spherical_state()
        static = static._replace(metric_backreaction=False)
        r = (jnp.arange(24) + .5)*dynamic.dx
        bssn = dynamic.bssn_parameters
        state = bssn.state._replace(lapse=compact_field(.06 + .2*r**2))
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=state))
        zero = empty_tiled_vector(static, dynamic)
        x = jnp.zeros((1,1,1,1,4,3)).at[..., 0].set(jnp.array([.48, 2.38, .75, .75]))
        p = TiledParticles(x, jnp.zeros_like(x), jnp.array([True, True, True, False]).reshape(x.shape[:-1]))
        species = SpeciesConfig(jnp.ones(1), jnp.ones(1), jnp.array([.5]), jnp.ones((1,3), bool))
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        p, fields, d = initialize_dynamical_relativity(p, species, fields, static, dynamic)
        frozen = fields[:7] + (fields[7][:2], fields[8])
        # One low-lapse survivor, one escape, one invalid momentum and one padded lane.
        end = p._replace(x=x.at[..., 0].set(jnp.array([.42, 2.42, .75, jnp.nan])),
                         u=p.u.at[..., 2, 0].set(jnp.inf))
        with patch.object(time_loop, "hybrid_boris_geodesic_push", return_value=(end, p)):
            for method in ("GR_direct", "esirkepov"):
                for report in (False, True):
                    result = time_loop_static_metric(p, species, frozen, static._replace(current_deposition=method),
                                                     d, return_escaped_charge=True, return_displacement=report)
                    assert jnp.array_equal(result[0].active.ravel(), jnp.array([True, False, True, False]))
                    assert result[2] == .5
                    if report:
                        assert jnp.isnan(result[3])

    def test_initial_outputs_fold_shells_without_capture(self):
        import toml
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from PyPIC3D.initialization import initialize_simulation
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        from PyPIC3D.utilities.toml_helpers import dump_parameters_to_toml

        _, dynamic = spherical_state()
        r = (jnp.arange(24)+.5)*dynamic.dx
        # A lapse gradient changes the momentum in the backward leapfrog seed.
        state = dynamic.bssn_parameters.state._replace(lapse=compact_field(.7 + .02*r**2))
        with tempfile.TemporaryDirectory() as directory:
            jnp.save(f"{directory}/x.npy", jnp.array([-.35, .3]))
            jnp.save(f"{directory}/y.npy", jnp.array([0., .4]))
            config = {"metric": {"cartoon": "spherical"}, "simulation_parameters": dict(
                solver="dynamic_metric", output_dir=directory,
                Nx=24, x_wind=2.4, Nt=1, dt=.01, lapse_deleting=False),
                "particle1": dict(name="dust", N_particles=2, charge=.5, mass=1., weight=.25,
                                  temperature=0., initial_vx=.2, initial_x=f"{directory}/x.npy",
                                  initial_y=f"{directory}/y.npy"),
                "plotting": dict(dump_particles=True, particle_dump_stride=2)}
            with patch("PyPIC3D.initialization.plot_initial_tiled_histograms") as histograms, \
                    patch("PyPIC3D.initialization.write_openpmd_initial_particles") as output, \
                    redirect_stdout(StringIO()) as log:
                _, particles, _, static, dynamic, plotting, plasma, _ = initialize_simulation(config, bssn_state=state)

            labels = ["Temperature", "Thermal Velocity", "Particle Species Plasma Frequency",
                      "Time Steps Per Plasma Period", "Particle Species Debye Length"]
            lines = [line.split(": ") for line in log.getvalue().splitlines() if line.partition(":")[0] in labels]
            assert [name for name, value in lines] == labels
            # One shell per cell. Only the second has a transverse velocity.
            T = .16**2 / (6 * (1. + .2**2))
            n = 2*.25 / (4*jnp.pi/3 * .5**3)
            omega = jnp.sqrt(4*jnp.pi * n * .5**2)
            expected = jnp.array([T, jnp.sqrt(T), omega/(2*jnp.pi), 2*jnp.pi/(.01*omega), jnp.sqrt(T)/omega])
            assert jnp.allclose(jnp.array([float(value) for name, value in lines]), expected,
                                rtol=1.e-12, atol=1.e-12)

            # The dictionary uses angular frequency and 3D RMS thermal speed.
            debye = jnp.sqrt(T)/omega
            expected = {"Theoretical Plasma Frequency": omega, "Debye Length": debye,
                        "Thermal Velocity": jnp.sqrt(3*T), "Number of Particles": 2,
                        "Temperature": T, "Radial Cells per Debye Length": debye/.1}
            dump_parameters_to_toml({}, static, dynamic, plasma, plotting, particles)
            saved = toml.load(f"{directory}/data/output.toml")["plasma_parameters"]
            for values in (plasma, saved):
                assert values.keys() == expected.keys()
                for key, value in expected.items():
                    assert jnp.isclose(values[key], value, rtol=1.e-12, atol=1.e-12)

            expected_x = jnp.array([[.35, 0., 0.], [.5, 0., 0.]])
            expected_u = jnp.array([[-.2, 0., 0.], [.12, -.16, 0.]])
            assert output.call_args.kwargs["particle_dump_stride"] == 2
            for callback in (histograms, output):
                callback.assert_called_once()
                saved = callback.call_args.args[0]
                assert jnp.array_equal(saved.active, particles.active)
                assert jnp.allclose(saved.x[saved.active], expected_x, rtol=1.e-12, atol=1.e-12)
                assert jnp.allclose(saved.u[saved.active], expected_u, rtol=1.e-12, atol=1.e-12)

    def test_initial_outputs_use_common_time_survivors_and_dump_stride(self):
        from unittest.mock import patch
        from PyPIC3D.initialization import initialize_simulation, load_particles_from_toml
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        _, dynamic = spherical_state()
        r = (jnp.arange(24)+.5)*dynamic.dx
        shift = compact_field(jnp.stack((.05*r, 0.*r, 0.*r)))
        flat = dynamic.bssn_parameters.state
        state = flat._replace(lapse=.05*flat.lapse, shift=shift)

        def load(*args):
            p, species, names, metadata = load_particles_from_toml(*args)
            x = jnp.zeros_like(p.x).at[..., :4, 0].set(jnp.array([.02, -.35, .65, 2.42]))
            u = jnp.zeros_like(p.u).at[..., 0].set(.2)
            return p._replace(x=x, u=u), species, names, metadata

        with tempfile.TemporaryDirectory() as directory:
            config = {"metric": {"cartoon": "spherical"}, "simulation_parameters": dict(
                solver="dynamic_metric", output_dir=directory,
                Nx=24, x_wind=2.4, Nt=1, dt=.01, particle_x_bc="absorbing", lapse_deleting=True),
                "particle1": dict(name="dust", N_particles=4, charge=.5, mass=1.,
                                  weight=.25, x_bc="absorbing", temperature=0., initial_vx=2.),
                "plotting": dict(dump_particles=True, particle_dump_stride=2)}
            with patch("PyPIC3D.initialization.load_particles_from_toml", load), \
                    patch("PyPIC3D.initialization.plot_initial_tiled_histograms") as histograms, \
                    patch("PyPIC3D.initialization.write_openpmd_initial_particles") as output:
                _, particles, _, _, dynamic, _, plasma, _ = initialize_simulation(config, bssn_state=state)
            assert jnp.sum(particles.active) == 2
            assert plasma["Number of Particles"] == 2
            assert plasma["Debye Length"] == 0.
            omega = jnp.sqrt(3 * (2*.25) * .5**2 / .65**3)
            assert jnp.isclose(plasma["Theoretical Plasma Frequency"], omega, rtol=1.e-12, atol=1.e-12)
            assert dynamic.bssn_parameters.punctures.charge[0] == .125
            assert dynamic.bssn_parameters.escaped_charge == .125
            assert output.call_args.kwargs["particle_dump_stride"] == 2
            for callback in (histograms, output):
                callback.assert_called_once()
                saved = callback.call_args.args[0]
                assert jnp.array_equal(saved.active, particles.active)
                assert jnp.allclose(saved.x[saved.active][:,0], jnp.array([.35, .65]), rtol=0., atol=1.e-14)
                assert jnp.allclose(saved.u[saved.active][:,0], jnp.array([-.2, .2]), rtol=0., atol=1.e-14)

    def test_driver_writes_cartoon_residuals_and_keeps_solver_metadata(self):
        from pathlib import Path
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from PyPIC3D.__main__ import run_PyPIC3D
        from PyPIC3D.diagnostics.simulation_output import write_cartoon_diagnostics
        from PyPIC3D.utilities.toml_helpers import static_parameters_for_output
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with patch("PyPIC3D.__main__.write_cartoon_diagnostics", wraps=write_cartoon_diagnostics) as flush:
                result = run_PyPIC3D({"metric": {"cartoon": "spherical"},
                    "plotting": {"plotting_interval": 3}, "simulation_parameters": dict(
                    solver="dynamic_metric", output_dir=folder,
                    current_calculation="esirkepov", Nx=24, x_wind=2.4, Nt=5, dt=.01)})
            assert [call.args[1] for call in flush.call_args_list] == [3, 5]
            static = result[0]
            assert static_parameters_for_output(static)["solver"] == "dynamic_metric"
            assert static_parameters_for_output(static)["cartoon"] == "spherical"
            for name in ("continuity_max", "yee_charge_error_max"):
                assert not (Path(folder)/"data"/(name+".txt")).exists()
            for name in ("shell_charge_error_max",
                         "max_cell_displacement", "gauss_max", "divB_max",
                         "active_charge", "puncture_charge", "escaped_charge"):
                lines = (Path(folder)/"data"/(name+".txt")).read_text().splitlines()
                assert len(lines) >= 1
                if name in ("shell_charge_error_max", "max_cell_displacement"):
                    times = jnp.array([float(line.split(",")[0]) for line in lines])
                    assert times.size == 5
                    assert jnp.allclose(times, .01 * jnp.arange(1, 6), rtol=0., atol=1.e-14)
                for line in lines:
                    assert abs(float(line.split()[-1])) < 1.e-12

    def test_metric_files_use_owned_reference_samples(self):
        from pathlib import Path
        from PyPIC3D.relativity.bssn_parameters import load_bssn_parameters_from_toml
        static, dynamic = spherical_state()
        with tempfile.TemporaryDirectory() as folder:
            entries = {"cartoon": "spherical"}
            for name in ("conformal_factor", "conformal_metric", "lapse"):
                path = Path(folder)/(name+".npy")
                jnp.save(path, getattr(dynamic.bssn_parameters.state, name)[..., 4:, :, :])
                entries[name] = str(path)
            _, bssn = load_bssn_parameters_from_toml({"metric": entries}, static, dynamic)
            assert bssn.state.lapse.shape == (28, 1, 1)
            assert bool(jnp.allclose(bssn.state.conformal_factor, 1., atol=1.e-14))

    def test_shared_loop_with_transverse_particle_motion(self):
        static, dynamic = spherical_state()
        static = static._replace(metric_backreaction=False)
        zero = empty_tiled_vector(static, dynamic)
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array((.1, .2, -.1)).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((0.,)), jnp.array((1.,)), jnp.array((.01,)), jnp.ones((1, 3), bool))
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        initial_energy = jnp.sum(particles.u**2)
        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(p, species, f, static, d))
        particles, fields, dynamic = step(particles, fields, dynamic)
        jax.block_until_ready(dynamic)
        assert bool(jnp.all(particles.x[..., 1:] == 0.))
        assert bool(jnp.isclose(jnp.sum(particles.u**2), initial_energy, rtol=1.e-12, atol=1.e-12))
        expected_r = jnp.linalg.norm(x + dynamic.dt*u/jnp.sqrt(1.+jnp.sum(u*u, axis=-1, keepdims=True)), axis=-1)
        assert bool(jnp.allclose(particles.x[..., 0], expected_r, rtol=1.e-12, atol=1.e-12))
        assert bool(jnp.allclose(dynamic.bssn_parameters.state.conformal_factor, 1., rtol=1.e-12, atol=1.e-12))
        for leaf in jax.tree.leaves((particles, fields, dynamic)):
            assert bool(jnp.all(jnp.isfinite(leaf)))
        norms = bssn_constraint_norms(particles, species, fields, static, dynamic)
        assert bool(jnp.isclose(norms['hamiltonian_l2'], 0., atol=1.e-11))
        output = build_field_output_map(fields, particles, species, static, dynamic, include_charge_density=True)
        assert output['conformal_factor'].shape == zero[0].shape
        assert bool(jnp.allclose(output['conformal_factor'], 1., atol=1.e-12))


if __name__ == "__main__":
    unittest.main()
