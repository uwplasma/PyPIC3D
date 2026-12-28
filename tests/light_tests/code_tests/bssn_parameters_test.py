from inspect import signature
from unittest.mock import patch

from tests.support.bssn_parameters_runtime_fixtures import (
    GR_direct_deposition,
    Path,
    bssn_to_tiles,
    build_bssn_metric,
    build_bssn_parameters,
    contextlib,
    hybrid_boris_geodesic_push,
    initialize_dynamical_relativity,
    io,
    jax,
    jnp,
    rephase_pic_state,
    runtime,
    subprocess,
    synchronize_particles,
    sys,
    tempfile,
    tiles_to_bssn,
    unittest,
)


class BSSNParametersTest(unittest.TestCase):
    def test_metric_toml_lapse_gauges(self):
        from JAX_BSSN.bssn.shift_and_lapse import evolve_lapse
        from JAX_BSSN.evolution.time_evolve import compute_bssn_rhs_with_matter
        from PyPIC3D.relativity.bssn_parameters import load_bssn_parameters_from_toml

        static, dynamic, *_ = runtime()
        state = dynamic.bssn_parameters.state
        # With unit lapse and uniform nonzero K, all three slicing rates differ.
        state = state._replace(trace_K=jnp.full_like(state.trace_K, -0.25))
        with tempfile.TemporaryDirectory() as tmpdir:
            metric = {}
            for name in ("conformal_metric", "conformal_factor", "lapse", "trace_K"):
                metric[name] = str(Path(tmpdir) / f"{name}.npy")
                jnp.save(metric[name], getattr(state, name))

            for gauge, code, rate in ((None, 0, 0.25), ("harmonic", 0, 0.25),
                                      ("1+log", 1, 0.5), ("cosmological", 2, 0.0)):
                with self.subTest(gauge=gauge):
                    if code == 2 and "mean_K" not in signature(compute_bssn_rhs_with_matter).parameters:
                        self.skipTest("Installed JAX_BSSN lacks cosmological slicing")
                    config = dict(metric) if gauge is None else dict(metric, gauge=gauge)
                    updated, bssn = load_bssn_parameters_from_toml({"metric": config}, static, dynamic)
                    params = updated.bssn_evolution_parameters
                    self.assertEqual(params.gauge, code)
                    assert jnp.allclose(evolve_lapse(bssn.state, params), rate, rtol=0., atol=1.e-13)

            non_uniform_K = jnp.linspace(0, 1, state.trace_K.size).reshape(state.trace_K.shape)
            # Check that cosmological slicing uses the mean of K, not the local value.
            jnp.save(metric["trace_K"], non_uniform_K)
            mean_K = float(jnp.mean(non_uniform_K))
            updated, bssn = load_bssn_parameters_from_toml(
                {"metric": dict(metric, gauge="cosmological")}, static, dynamic)
            params = updated.bssn_evolution_parameters
            assert jnp.allclose(evolve_lapse(bssn.state, params,), -2. * (non_uniform_K - mean_K), rtol=0., atol=1.e-14)
            # check that non-uniform K values are averaged correctly for cosmological slicing

        with self.assertRaisesRegex(ValueError, "gauge must be"):
            load_bssn_parameters_from_toml({"metric": {"gauge": "unknown"}}, static, dynamic)

    def test_cosmological_gauge_requires_updated_backend(self):
        static, dynamic, *_ = runtime()
        def old_rhs(state, params, energy_density, momentum_density, spatial_stress):
            raise AssertionError("Initialization should only inspect the RHS signature")

        with patch("JAX_BSSN.evolution.time_evolve.compute_bssn_rhs_with_matter", old_rhs):
            with self.assertRaisesRegex(ValueError, "Cosmological slicing requires an updated JAX_BSSN"):
                build_bssn_parameters(static, dynamic, evolution_parameters={"gauge": 2})
            for gauge in (0, 1):
                updated, _ = build_bssn_parameters(static, dynamic, evolution_parameters={"gauge": gauge})
                self.assertEqual(updated.bssn_evolution_parameters.gauge, gauge)

    def test_cartoon_only_preserves_flat_initial_data(self):
        from PyPIC3D.relativity.bssn_parameters import load_bssn_parameters_from_toml
        from tests.support.spherical_fixtures import spherical_state

        static, dynamic = spherical_state()
        config = {"metric": {"cartoon": "spherical"}}
        _, bssn = load_bssn_parameters_from_toml(config, static, dynamic)
        state = bssn.state
        assert jnp.all(state.lapse == 1.)
        assert jnp.all(state.conformal_factor == 1.)
        assert jnp.all(state.conformal_metric == jnp.eye(3)[:, :, None, None, None])

    def test_flat_defaults_and_dynamic_controls(self):
        # test that the default BSSN parameters are initialized 
        # correctly and that the dynamic controls are applied properly

        static, dynamic, *_ = runtime()
        assert static.cartoon is None
        parameters = dynamic.bssn_parameters
        # build a dummy set of JAX BSSN parameters to test the default values and shapes
        
        self.assertEqual(parameters.state.conformal_factor.shape, (8, 1, 1))
        # check the shape of the conformal factor array

        self.assertEqual(int(static.bssn_evolution_parameters.zero_shift), 1)
        # check that the zero_shift parameter is set to 1, thus turning off the 
        # shift vector in the BSSN evolution equations

        self.assertEqual(int(static.bssn_evolution_parameters.gauge), 0)
        # check that the gauge parameter is set to 0, indicating that the
        # harmonic slicing is being used

        self.assertEqual(float(static.bssn_evolution_parameters.x_min), float(dynamic.grids.center[0][1]))
        # check that the x_min parameter is set to the center of the grid in the x-direction

        for leaf in jax.tree.leaves(parameters):
            self.assertTrue(isinstance(leaf, jax.Array))
        # check that all leaves of the BSSN parameters are JAX arrays
        with self.assertRaisesRegex(ValueError, "C=1"):
            build_bssn_parameters(static, dynamic._replace(C=jnp.asarray(2.)))
        # check that attempting to build BSSN parameters with a non-unity value of C raises a ValueError

    def test_gravity_boundaries_and_caller_state_are_independent_of_em(self):
        static, dynamic, *_ = runtime()
        initial = dynamic.bssn_parameters
        state = initial.state._replace(trace_K=jnp.full_like(initial.state.trace_K, .03))
        evolution = static.bssn_evolution_parameters._replace(
            xl_bc=1, xr_bc=1, gauge=1, zero_shift=0, eta=.7)
        # build a initial state with a non zero trace of the extrinsic curvature 
        # and a set of evolution parameters with 1+log slicing and a non-zero shift 
        # vector evolution, and with sommerfeld boundary conditions on the left and 
        # right boundaries in the x-direction

        updated, parameters = build_bssn_parameters(static, dynamic, state=state,
                                                   evolution_parameters=evolution, time=3.)
        # check that the updated BSSN parameters have the correct state and evolution parameters

        self.assertIs(parameters.state, state)
        # check that the state of the updated BSSN parameters is the same as the input state
        self.assertEqual(static.boundary_conditions, (0, 0, 0))
        # check that the field boundary conditions in the static parameters 
        # are still set to 0, indicating that they are not affected by the 
        # BSSN evolution parameters

        self.assertEqual(int(updated.bssn_evolution_parameters.xl_bc), 1)
        self.assertEqual(int(updated.bssn_evolution_parameters.xr_bc), 1)
        # check that the sommerfeld boundary conditions are unchanged in the 
        # updated BSSN parameters, indicating that they are independent of the
        # electromagnetic field boundary conditions

        for actual, expected in zip(jax.tree.leaves(updated.bssn_evolution_parameters), jax.tree.leaves(evolution)):
            self.assertTrue(bool(jnp.array_equal(actual, expected)))
        # check that all leaves of the updated BSSN evolution parameters are equal to the input evolution parameters
        self.assertEqual(float(parameters.time), 3.)
        # check that the time of the updated BSSN parameters is set to 3, as specified in the input

    def test_ordinary_pypic_imports_do_not_require_numerical_relativity(self):

        # test the importing the ordinary PyPIC3D module does not 
        # require the optional numerical relativity module JAX_BSSN to be present

        source = '''
import sys
import importlib.abc
class NoNR(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("JAX_BSSN"):
            raise AssertionError("Ordinary PyPIC3D imported optional numerical relativity")
sys.meta_path.insert(0, NoNR())
import PyPIC3D.initialization
import PyPIC3D.utilities.parameters
import PyPIC3D.solvers.GR_yee.time_loop
assert not any(name.startswith("JAX_BSSN") for name in sys.modules)
'''
        # run a mini python script that imports the ordinary PyPIC3D module
        # and checks that the optional numerical relativity module JAX_BSSN 
        # is not imported
        result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
        # run the script in a subprocess and capture the output
        self.assertEqual(result.returncode, 0, result.stderr)
        # check the result of the subprocess run is sucessful

    def test_conducting_endpoint_and_affine_metric_guards(self):

        # check that linear extrapolation is used to fill the guard 
        # cells of the BSSN metric when the boundary conditions are 
        # non-periodic.

        static, dynamic, *_ = runtime((1, 0, 0))
        state = dynamic.bssn_parameters.state
        self.assertEqual(state.conformal_factor.shape, (9, 1, 1))
        # build a BSSN state with a conducting endpoint in the x direction

        x = jnp.arange(9, dtype=jnp.float64)[:, None, None]
        values = 1. + .01 * x
        # define a simple linear function

        self.assertTrue(bool(jnp.array_equal(tiles_to_bssn(bssn_to_tiles(values, static), static), values)))
        state = state._replace(lapse=values)
        # populate the lapse using the simple linear function

        metric = jax.jit(lambda q: build_bssn_metric(q, static, dynamic))(state)
        # build the BSSN metric using the populated lapse and fill the ghost cells
        expected = 1. + .01 * (jnp.arange(14) - 3 + .5)
        # define the expected values of the lapse in the ghost cells.

        self.assertTrue(bool(jnp.allclose(metric.D[0].lapse[0, 0, 0, :, 3, 3], expected, atol=1.e-14)))
        self.assertTrue(bool(jnp.array_equal(metric.center.gamma, jnp.broadcast_to(jnp.eye(3), metric.center.gamma.shape))))
        # check that the lapse in the ghost cells is equal to the expected values 
        # and that the spatial metric is still the identity matrix.

    def test_initial_current_and_common_particle_view(self):

        # check that the initialization deposits the initial current,
        # and correctly staggers the particle momenta for the leapfrog
        # update.

        static, dynamic, particles, species, fields = runtime()
        stored, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        # run the initialization routine and get the stored particles and fields
        self.assertTrue(bool(jnp.array_equal(stored.x, particles.x)))
        # check that the stored particle positions are equal to the input particle positions
        self.assertTrue(bool(jnp.any(fields[2][0] != 0)))
        # check that the initial current is non-zero, indicating that the initialization 
        # deposited the current correctly
        self.assertEqual(float(fields[7][3]), .005)
        # check that the time offset of the current is equal to half the time step,
        common = synchronize_particles(stored, species, fields, static, dynamic)
        # check that the synchronization method correctly re-synchronizes the particle 
        # momenta and positions to the common time.
        self.assertTrue(bool(jnp.allclose(common.u, particles.u, atol=1.e-14, rtol=0.)))
        self.assertTrue(bool(jnp.array_equal(common.x, particles.x)))
        # check that the synchronized particle momenta are equal to the input particle momenta

    def test_momentum_only_push_preserves_positions(self):

        # if the advance_positions flag is set to False,
        # the hybrid boris geodesic push should only update the particle momenta

        static, dynamic, particles, species, fields = runtime()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        # build the initial BSSN metric from the initial state

        pushed, centered = hybrid_boris_geodesic_push(
            particles, species, fields[0], fields[1], metric, static, dynamic,
            advance_positions=False)
        # run the hybrid boris geodesic push with the advance_positions flag set to False

        self.assertTrue(bool(jnp.array_equal(pushed.x, particles.x)))
        self.assertTrue(bool(jnp.array_equal(centered.x, particles.x)))
        self.assertTrue(bool(jnp.any(pushed.u != particles.u)))
        # check that the particle positions are unchanged and that the
        # particle momenta are updated

    def test_initialization_rejects_unsupported_sources_and_geometry(self):

        # check that the dynamical relativity module only allows 
        # cartesian geometry and doesn't allow external fields or PML boundaries

        static, dynamic, particles, species, fields = runtime()
        prescribed = fields[:5] + ((fields[0], fields[1]),) + fields[6:]
        # build initial fields with the current and charge density prescribed,
        # which is not supported
        with self.assertRaisesRegex(ValueError, "external fields"):
            initialize_dynamical_relativity(particles, species, prescribed, static, dynamic)
            # check that attempting to initialize with prescribed fields raises a ValueError
        for incompatible, message in (
            (static._replace(metric="flat_spherical"), "Cartesian"),
            (static._replace(pml_active=True), "PML"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                initialize_dynamical_relativity(particles, species, fields, incompatible, dynamic)
        # Open walls are supported: the collapse demos run charged species with
        # constant field and absorbing particle boundaries.
        open_box = static._replace(boundary_conditions=(3, 0, 0),
                                   particle_boundary_conditions=(2, 0, 0))
        initialize_dynamical_relativity(particles, species, fields, open_box, dynamic)

    def test_metric_rephase_preserves_common_fields_and_identity(self):
        # this method checks that changing the metric has the 
        # predicted impact on the cnetering of the fields and particles
        static, dynamic, particles, species, fields = runtime()
        particles, fields, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        # build some initial data
        same_particles, same_fields = rephase_pic_state(particles, species, fields, fields[6], static, dynamic)
        for actual, expected in zip(jax.tree.leaves((same_particles, same_fields)), jax.tree.leaves((particles, fields))):
            self.assertTrue(bool(jnp.array_equal(actual, expected)))
            # keep the metric the same and check that the rephase method 
            # doesn't change the particles or fields
        state = dynamic.bssn_parameters.state
        metric = build_bssn_metric(state._replace(lapse=1.1 * state.lapse), static, dynamic)
        # change the metric by scaling the lapse
        changed_particles, changed_fields = rephase_pic_state(particles, species, fields, metric, static, dynamic)
        self.assertTrue(bool(jnp.array_equal(changed_particles.x, particles.x)))
        self.assertTrue(bool(jnp.any(changed_particles.u != particles.u)))
        for actual, expected in zip(changed_fields[0] + changed_fields[7][2], fields[0] + fields[7][2]):
            self.assertTrue(bool(jnp.array_equal(actual, expected)))
            # check that the particle positions and the fields are unchanged, but the particle momenta are updated


    def test_native_output_uses_updated_time_and_correct_staggering(self):
        import openpmd_api as io
        from PyPIC3D.diagnostics.async_writer import (
            create_async_tiled_openpmd_field_writer, enqueue_openpmd_field_output,
        )
        from PyPIC3D.diagnostics.output_adapters import build_field_output_map

        static, dynamic, particles, species, fields = runtime()
        particles, fields, dynamic = initialize_dynamical_relativity(
            particles, species, fields, static, dynamic)
        dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(time=jnp.asarray(.7)))
        output = build_field_output_map(fields, particles, species, static, dynamic)
        with tempfile.TemporaryDirectory() as directory:
            writer = create_async_tiled_openpmd_field_writer(static, dynamic, directory)
            try:
                enqueue_openpmd_field_output(writer, output, dynamic, 0, 0)
                enqueue_openpmd_field_output(writer, output, dynamic, 2, 999)
            finally:
                writer.close()
            series = io.Series(str(Path(directory) / "fields.h5"), io.Access.read_only)
            self.assertEqual(series.iterations[0].meshes["J"].time_offset, 0.)
            iteration = series.iterations[2]
            self.assertAlmostEqual(iteration.time, .7)
            self.assertAlmostEqual(iteration.meshes["J"].time_offset, -.0025)
            self.assertEqual(iteration.meshes["B"].time_offset, 0.)
            self.assertEqual(iteration.meshes["E"].get_attribute("normalization"), "Gaussian, c=1")
            self.assertEqual(tuple(iteration.meshes["E"]["x"].position), (.5, 0., 0.))
            self.assertEqual(tuple(iteration.meshes["B"]["x"].position), (0., .5, .5))
            self.assertIn("lapse", iteration.meshes)
            values = iteration.meshes["E"]["x"].load_chunk()
            series.flush()
            values = jnp.array(values)
            jax.block_until_ready(values)
            series.close()
        self.assertEqual(values.shape, (8, 1, 1))
        self.assertTrue(bool(jnp.allclose(values, .04)))

    def test_dynamic_configuration_rejects_ignored_or_incompatible_inputs(self):
        from PyPIC3D.initialization import initialize_simulation

        cases = (
            ({"particle_pusher": "boris"}, {}, "hybrid_boris_geodesic"),
            ({"C": 2.}, {}, "C=1"),
            ({}, {"metric": {"cartoon": "unknown"}}, "cartoon"),
            ({"solver": "static_metric"}, {"metric": {"cartoon": "spherical"}}, "requires solver='dynamic_metric'"),
            ({}, {"previous_field1": {"type": 0}}, "common-time D/B"),
            ({}, {"field1": {"type": 6}}, "seeds current"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for options, blocks, message in cases:
                config = {"simulation_parameters": {
                    "solver": "dynamic_metric", "output_dir": directory,
                    "Nx": 8, "Ny": 1, "Nz": 1,
                    "x_wind": 2., "y_wind": .25, "z_wind": .25,
                    "Nt": 1, "dt": .01, **options,
                }, **blocks}
                with self.subTest(options=options, blocks=blocks):
                    with contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(ValueError, message):
                            initialize_simulation(config)

    def test_initial_field_and_particle_dumps_use_initial_bssn_time(self):
        import openpmd_api as pmd
        from PyPIC3D.diagnostics.openPMD import (
            write_openpmd_initial_fields, write_openpmd_initial_particles,
        )
        from PyPIC3D.diagnostics.output_adapters import build_field_output_map

        static, dynamic, common_particles, species, fields = runtime()
        dynamic = dynamic._replace(bssn_parameters=dynamic.bssn_parameters._replace(time=jnp.asarray(2.5)))
        particles, fields, dynamic = initialize_dynamical_relativity(
            common_particles, species, fields, static, dynamic)
        output = build_field_output_map(fields, particles, species, static, dynamic)
        with tempfile.TemporaryDirectory() as directory:
            write_openpmd_initial_fields(output, static, dynamic, directory)
            write_openpmd_initial_particles(
                common_particles, static, dynamic, directory,
                species_config=species, species_names=("test",), metric=fields[6])
            for path in ("initial_fields/initial_fields.h5", "initial_particles/test_initial_particles.h5"):
                series = pmd.Series(str(Path(directory) / "data" / path), pmd.Access.read_only)
                iteration = series.iterations[0]
                self.assertAlmostEqual(iteration.time, 2.5)
                if "J" in iteration.meshes:
                    self.assertEqual(iteration.meshes["J"].time_offset, 0.)
                series.close()


if __name__ == "__main__":
    unittest.main()
