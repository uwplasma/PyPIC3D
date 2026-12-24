"""Exercise the complete shared split loop on analytic spherical data."""

import unittest
import tempfile
import jax
import jax.numpy as jnp

from tests.support.spherical_fixtures import spherical_state
from tests.kernel_fixtures import empty_tiled_vector
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.dynamical_relativity import initialize_dynamical_relativity
from PyPIC3D.solvers.GR_yee.time_loop_dynamical_relativity import time_loop_dynamical_relativity
from PyPIC3D.solvers.GR_yee.time_loop import time_loop_static_metric
from PyPIC3D.diagnostics.static_metric import bssn_constraint_norms
from PyPIC3D.diagnostics.output_adapters import build_field_output_map


class SphericalCouplingTests(unittest.TestCase):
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
        assert jnp.allclose(fields[7][0][0][0, 0, 0, 4:-4, 4, 4], profile, rtol=0., atol=1.e-12)

        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(p, species, f, static, d))
        _, fields, _ = step(p, fields, dynamic)
        for displacement in (fields[0], fields[7][0]):
            assert jnp.allclose(displacement[0][0, 0, 0, 4:-4, 4, 4], profile, rtol=0., atol=1.e-12)
        assert all(jnp.all(component == 0.) for component in fields[1])

    def test_neutral_lapse_deletion_at_startup_and_updated_geometry(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field, shell_integrals
        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True)
        r = (jnp.arange(static.tile_shape[0]) + .5)*dynamic.dx
        initial_lapse = compact_field(.06 + .2*r*r)
        final_lapse = compact_field(.035 + .13*r*r)
        bssn = dynamic.bssn_parameters
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=bssn.state._replace(lapse=initial_lapse)))
        radius = jnp.array((.15, .55, .95))
        x = jnp.stack((radius, 0.*radius, 0.*radius), axis=-1).reshape(1, 1, 1, 1, 3, 3)
        particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([0.]), jnp.array([1.]), jnp.array([1.e-6]), jnp.ones((1, 3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        assert jnp.array_equal(particles.active.ravel(), jnp.array([False, True, True]))

        def gauge(state, time):
            lapse = jnp.where(time >= 1.5*dynamic.dt, initial_lapse,
                              jnp.where(time < .5*dynamic.dt, initial_lapse, final_lapse))
            return lapse, state.shift, jnp.zeros_like(lapse), jnp.zeros_like(state.shift)

        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, prescribed_gauge=gauge))
        for _ in range(2):
            particles, fields, dynamic = step(particles, fields, dynamic)
            assert jnp.array_equal(particles.active.ravel(), jnp.array([False, False, True]))
            mass = particles.active * (species.mass*species.weight)[:, None]
            retained = shell_integrals(particles.x[..., 0].ravel(), mass.ravel(),
                                       static.tile_shape[0], dynamic.dx, static.shape_factor)
            assert jnp.isclose(jnp.sum(retained), 1.e-6, rtol=1.e-12, atol=0.)
            assert all(jnp.all(v == 0.) for v in fields[0])
            assert all(jnp.all(jnp.isfinite(v)) for v in jax.tree.leaves((particles, fields, dynamic)))

    def test_charged_lapse_capture_at_startup_and_geometry_switch(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, puncture_charge_transfer=True,
                                 current_deposition="esirkepov", metric_backreaction=False)
        r = (jnp.arange(static.tile_shape[0]) + .5)*dynamic.dx
        initial_lapse = compact_field(.06 + .2*r**2)
        final_lapse = compact_field(jnp.full_like(r, .05))
        bssn = dynamic.bssn_parameters
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=bssn.state._replace(lapse=initial_lapse)))
        x = jnp.array([[.35, 0., 0.], [1.55, 0., 0.]]).reshape(1,1,1,1,2,3)
        particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        q = -1.e-5
        species = SpeciesConfig(jnp.array([q]), jnp.ones(1), jnp.ones(1), jnp.zeros((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        assert jnp.array_equal(particles.active.ravel(), jnp.array([False, True]))
        assert dynamic.bssn_parameters.puncture_charge == q
        # r=.2 lies inside the first deletion site and outside the puncture shape.
        assert jnp.isclose(.2**2*fields[0][0][0,0,0,5,4,4], q, rtol=1.e-12, atol=0.)
        assert jnp.all(fields[2][0] == 0.)

        def gauge(state, time):
            lapse = jnp.where(time < .5*dt, initial_lapse, final_lapse)
            return lapse, state.shift, jnp.zeros_like(lapse), jnp.zeros_like(state.shift)

        dt = dynamic.dt
        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, prescribed_gauge=gauge, return_diagnostics=True))
        particles, fields, dynamic, diag = step(particles, fields, dynamic)
        assert not jnp.any(particles.active)
        assert dynamic.bssn_parameters.lapse_deleted_charge == 0.
        assert dynamic.bssn_parameters.puncture_charge == 2*q
        assert dynamic.bssn_parameters.escaped_charge == 0.
        # The second charge was stationary at r=1.55. Its transfer alone crosses r=1.
        face = (0,0,0,13,4,4)
        assert jnp.isclose(fields[0][0][face], q, rtol=1.e-12, atol=0.)
        assert jnp.isclose(-4*jnp.pi*(dt/2)*fields[2][0][face], q, rtol=1.e-12, atol=0.)
        assert max(diag["shell_charge_error"]) < 1.e-18
        assert max(diag["yee_charge_error"]) < 1.e-18
        assert max(diag["continuity"]) < 1.e-12
        assert diag["max_cell_displacement"] == 0.
        particles, fields, dynamic, diag = step(particles, fields, dynamic)
        assert dynamic.bssn_parameters.puncture_charge == 2*q
        assert jnp.all(fields[2][0] == 0.)
        assert jnp.isclose(fields[0][0][face], q, rtol=1.e-12, atol=0.)
        assert max(diag["continuity"]) == 0.

    def test_lapse_sink_records_both_metric_switches(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, current_deposition="esirkepov",
                                 metric_backreaction=False)
        r = (jnp.arange(static.tile_shape[0]) + .5)*dynamic.dx
        first = compact_field(.06 + .2*r**2)
        second = compact_field(jnp.full_like(r, .05))
        dt = dynamic.dt

        def gauge(state, time):
            lapse = jnp.where(time < .5*dt, first, second)
            return lapse, state.shift, jnp.zeros_like(lapse), jnp.zeros_like(state.shift)

        x = jnp.array([[.35, 0., 0.], [1.55, 0., 0.]]).reshape(1,1,1,1,2,3)
        particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([-1.]), jnp.ones(1), jnp.array([.25]), jnp.zeros((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        step = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, prescribed_gauge=gauge, return_diagnostics=True))

        particles, fields, dynamic, diag = step(particles, fields, dynamic)
        assert not jnp.any(particles.active)
        assert min(diag["continuity"]) > 0., diag
        assert min(diag["shell_charge_error"]) > 0., diag
        assert jnp.allclose(jnp.array(diag["yee_charge_error"]), jnp.array(diag["shell_charge_error"]),
                            rtol=0., atol=1.e-14)
        assert dynamic.bssn_parameters.lapse_deleted_charge == -.5
        assert dynamic.bssn_parameters.puncture_charge == dynamic.bssn_parameters.escaped_charge == 0.
        assert jnp.all(fields[2][0] == 0.)
        _, _, dynamic, diag = step(particles, fields, dynamic)
        assert dynamic.bssn_parameters.lapse_deleted_charge == -.5
        assert max(diag["shell_charge_error"]) == 0.

    def test_shell_current_history_under_uniform_lapse_change(self):
        from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric, rephase_pic_state

        static, dynamic = spherical_state()
        static = static._replace(current_deposition="esirkepov")
        x = jnp.array([.77, 0., 0.]).reshape(1,1,1,1,1,3)
        u = jnp.array([.12, 0., 0.]).reshape(x.shape)
        p = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([.25]), jnp.ones(1), jnp.ones(1), jnp.ones((1,3), bool))
        zero = empty_tiled_vector(static, dynamic)
        fields = (zero, zero, zero, zero[0], zero[0], (zero, zero), None, None, jnp.array(False))
        p, fields, dynamic = initialize_dynamical_relativity(p, species, fields, static, dynamic)
        ray = (0,0,0,slice(4,-4),4,4)
        J0 = fields[2][0][ray]
        Jy0 = fields[2][1][ray]
        assert jnp.max(jnp.abs(Jy0)) > 0.
        h = fields[7][3]
        assert jnp.max(jnp.abs(J0)) > 0.
        assert jnp.allclose(fields[7][0][0][ray], 4*jnp.pi*h*J0, rtol=1.e-13, atol=1.e-15)

        # A constant lapse change scales the coordinate velocity and therefore
        # the endpoint-weight derivative. The common-time D remains at zero.
        state = dynamic.bssn_parameters.state
        state = state._replace(lapse=.5*state.lapse)
        metric = build_bssn_metric(state, static, dynamic)
        dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(state=state))
        rephase = jax.jit(lambda p,f: rephase_pic_state(p, species, f, metric, static, dynamic))
        p, fields = rephase(p, fields)
        assert jnp.all(fields[0][0][ray] == 0.)
        assert jnp.allclose(fields[2][0][ray], .5*J0, rtol=1.e-12, atol=1.e-14)
        assert jnp.allclose(fields[2][1][ray], .5*Jy0, rtol=1.e-12, atol=1.e-14)
        assert jnp.allclose(fields[7][0][0][ray], 4*jnp.pi*h*.5*J0, rtol=1.e-12, atol=1.e-14)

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
        particles, fields, dynamic, continuity = step(particles, fields, dynamic)
        jax.block_until_ready(dynamic)
        assert bool(jnp.max(jnp.abs(dynamic.bssn_parameters.state.trace_K)) > 0.)
        assert bool(jnp.max(jnp.abs(fields[2][0])) > 0.)
        assert len(continuity["continuity"]) == 2
        assert max(continuity["yee_charge_error"]) < 1.e-18
        assert max(continuity["shell_charge_error"]) < 1.e-18
        assert float(continuity["max_cell_displacement"]) < 1.
        for leaf in jax.tree.leaves((particles, fields, dynamic, continuity)):
            assert bool(jnp.all(jnp.isfinite(leaf)))

    def test_configuration_selects_shared_loop_and_cartoon_storage(self):
        from PyPIC3D.initialization import initialize_simulation
        with tempfile.TemporaryDirectory() as directory:
            config = {"simulation_parameters": {
                "solver": "dynamic_metric_spherical_sym", "output_dir": directory,
                "particle_x_bc": "absorbing", "lapse_deleting": True,
                "Nx": 24, "x_wind": 2.4, "Nt": 1, "dt": .01}}
            loop, particles, fields, static, dynamic, *_ = initialize_simulation(config)
            assert loop is time_loop_dynamical_relativity
            assert static.solver == "dynamic_metric_spherical_sym"
            assert static.current_deposition == "GR_direct"
            assert static.particle_boundary_conditions == (2, 0, 0)
            assert static.lapse_deleting and static.lapse_threshold == .1
            assert dynamic.bssn_parameters.state.lapse.shape == (28, 1, 1)
            assert bool(jnp.isclose(dynamic.grids.center[0][1], .05, atol=1.e-14))

    def test_spherical_current_selection(self):
        from PyPIC3D.initialization import initialize_simulation

        with tempfile.TemporaryDirectory() as directory:
            params = dict(solver="dynamic_metric_spherical_sym", output_dir=directory,
                          particle_x_bc="absorbing", Nx=24, x_wind=2.4, Nt=1, dt=.01, lapse_deleting=True)
            for method, expected in (("GR_direct_deposition", "GR_direct"), ("esirkepov", "esirkepov")):
                params.update(current_calculation=method)
                _, _, _, static, *_ = initialize_simulation({"simulation_parameters": params.copy()})
                assert static.current_deposition == expected
            for invalid in (dict(current_calculation="cartoon_esirkepov"),
                            dict(current_calculation="GR_direct_deposition", puncture_charge_transfer=True),
                            dict(lapse_deleting=False, puncture_charge_transfer=True),
                            dict(filter_j="digital")):
                with self.assertRaises(ValueError):
                    initialize_simulation({"simulation_parameters": {**params, **invalid}})

    def test_shell_endpoints_with_and_without_diagnostics(self):
        from unittest.mock import patch
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        from PyPIC3D.solvers.GR_yee import time_loop

        static, dynamic = spherical_state()
        static = static._replace(lapse_deleting=True, metric_backreaction=False)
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
        # One lapse loss, one escape, one invalid momentum and one padded lane.
        end = p._replace(x=x.at[..., 0].set(jnp.array([.42, 2.42, .75, jnp.nan])),
                         u=p.u.at[..., 2, 0].set(jnp.inf))
        with patch.object(time_loop, "hybrid_boris_geodesic_push", return_value=(end, p)):
            for method in ("GR_direct", "esirkepov"):
                for report in (False, True):
                    result = time_loop_static_metric(p, species, frozen, static._replace(current_deposition=method),
                                                     d, shell_start=p, return_displacement=report)
                    assert jnp.array_equal(result[0].active.ravel(), jnp.array([False, False, True, False]))
                    assert result[-1] == (0., .5, .5)
                    if report:
                        assert jnp.isnan(result[2])

    def test_direct_startup_counts_early_lapse_deletion_once(self):
        from PyPIC3D.initialization import initialize_simulation

        with tempfile.TemporaryDirectory() as directory:
            config = {"simulation_parameters": dict(
                solver="dynamic_metric_spherical_sym", output_dir=directory,
                Nx=24, x_wind=2.4, Nt=1, dt=.01, particle_x_bc="absorbing",
                lapse_deleting=True, lapse_threshold=1.1),
                "particle1": dict(name="dust", N_particles=4, charge=.5, mass=1.,
                                  weight=.25, x_bc="absorbing", temperature=0.)}
            _, particles, _, _, dynamic, *_ = initialize_simulation(config)
            assert not jnp.any(particles.active)
            assert dynamic.bssn_parameters.lapse_deleted_charge == .5
            assert dynamic.bssn_parameters.escaped_charge == 0.

    def test_driver_writes_cartoon_residuals_and_keeps_solver_metadata(self):
        from pathlib import Path
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from PyPIC3D.__main__ import run_PyPIC3D
        from PyPIC3D.utilities.toml_helpers import static_parameters_for_output
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            result = run_PyPIC3D({"simulation_parameters": dict(
                solver="dynamic_metric_spherical_sym", output_dir=folder,
                current_calculation="esirkepov", Nx=24, x_wind=2.4, Nt=1, dt=.01)})
            static = result[0]
            assert static_parameters_for_output(static)["solver"] == "dynamic_metric_spherical_sym"
            for name in ("continuity_max", "shell_charge_error_max", "yee_charge_error_max",
                         "max_cell_displacement", "gauss_max", "divB_max", "lapse_deleted_charge"):
                lines = (Path(folder)/"data"/(name+".txt")).read_text().splitlines()
                assert len(lines) >= 1
                for line in lines:
                    assert abs(float(line.split()[-1])) < 1.e-12

    def test_metric_files_use_owned_reference_samples(self):
        from pathlib import Path
        from PyPIC3D.relativity.bssn_parameters import load_bssn_parameters_from_toml
        static, dynamic = spherical_state()
        with tempfile.TemporaryDirectory() as folder:
            entries = {}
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
