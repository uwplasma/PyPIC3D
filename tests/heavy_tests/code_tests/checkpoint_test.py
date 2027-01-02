"""Compare resumed evolution and diagnostic histories with uninterrupted runs."""

from ast import literal_eval
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import openpmd_api as io
import toml

from PyPIC3D import __main__ as driver
from PyPIC3D.utilities.checkpoint import load_checkpoint
from tests.support.distributed.sharded_openpmd import read_particle_records, simulation_config


jax.config.update("jax_enable_x64", True)


class CheckpointEvolutionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def assert_same_state(self, actual, expected):
        self.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
        for (path, a), b in zip(jax.tree.leaves_with_path(actual), jax.tree.leaves(expected)):
            self.assertEqual(a.shape, b.shape, path)
            self.assertEqual(a.dtype, b.dtype, path)
            self.assertTrue(bool(jnp.array_equal(a, b)), path)

    def interrupt(self, config, **kwargs):
        if config.get("metric", {}).get("cartoon") == "spherical":
            # Cartoon defers overflow checks until the sample buffer drains.
            iterate = driver.CheckpointSteps.__iter__

            def interrupt_step(steps):
                for step in iterate(steps):
                    yield step
                    signal.raise_signal(signal.SIGINT)

            interrupt = patch.object(driver.CheckpointSteps, "__iter__", interrupt_step)
        else:
            # Deliver SIGINT during the first update, before the GR baseline write.
            check = driver._raise_if_tiled_particles_overflowed

            def interrupt_check(fields):
                signal.raise_signal(signal.SIGINT)
                check(fields)

            interrupt = patch.object(driver, "_raise_if_tiled_particles_overflowed", interrupt_check)

        previous = signal.getsignal(signal.SIGINT)
        with interrupt:
            with self.assertRaises(SystemExit) as stopped:
                driver.run_PyPIC3D(config, **kwargs)
        self.assertEqual(stopped.exception.code, 130)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)

    def compare_run(self, config, *, repeat=False, **kwargs):
        parameters = config["simulation_parameters"]
        checkpoint = self.root / "resumed" / "checkpoint.npz"
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            parameters["output_dir"] = str(self.root / "reference")
            reference = driver.run_PyPIC3D(config, **kwargs)
            parameters["output_dir"] = str(self.root / "resumed")
            self.interrupt(config, **kwargs)
            saved, step, energy, elapsed = load_checkpoint(checkpoint, config)
            self.assertEqual(step, 1)
            _, particles, fields, static, dynamic, plotting, _, species = saved
            self.assertNotIn("field_map", plotting)
            self.assertEqual(static.field_mesh, reference[0].field_mesh)
            if static.field_mesh.size > 1:
                for a, b in zip(jax.tree.leaves((dynamic, particles, fields, species)),
                                jax.tree.leaves((reference[1], reference[4:]))):
                    self.assertEqual(a.sharding, b.sharding)
                    self.assertEqual(a.committed, b.committed)
            with patch.object(driver, "initialize_simulation", side_effect=AssertionError("reinitialized")):
                if repeat:
                    self.interrupt(config, restart=True)
                    _, next_step, baseline, total = load_checkpoint(checkpoint, config)
                    self.assertEqual(next_step, 2)
                    self.assertGreater(total, elapsed)
                    self.assertEqual(energy, baseline)
                result = driver.run_PyPIC3D(config, restart=True)
        self.assertFalse(checkpoint.exists())
        self.assert_same_state((result[1], result[4:]), (reference[1], reference[4:]))

        original, resumed = (self.root / name / "data" for name in ("reference", "resumed"))
        self.assertEqual({p.name for p in original.glob("*.txt")}, {p.name for p in resumed.glob("*.txt")})
        for path in original.glob("*.txt"):
            rows = [literal_eval(row) for row in (resumed / path.name).read_text().splitlines()]
            expected = [literal_eval(row) for row in path.read_text().splitlines()]
            times = [t for t, _ in rows]
            self.assertEqual(times, [t for t, _ in expected])
            self.assertEqual(len(times), len(set(times)))
            self.assertTrue(bool(jnp.array_equal(jnp.asarray([v for _, v in rows]),
                                                 jnp.asarray([v for _, v in expected]))), path.name)
        return result

    @unittest.skipUnless(importlib.util.find_spec("JAX_BSSN"), "Requires JAX_BSSN")
    def test_spherical_cartoon(self):
        # Stop with one buffered sample, then again on the snapshot boundary.
        config = dict(metric=dict(cartoon="spherical"), plotting=dict(plotting_interval=2),
                      particle1=dict(name="shell", N_particles=1, initial_x=.55, initial_vx=.02,
                                     initial_vy=0., initial_vz=0., temperature=0.,
                                     charge=.01, mass=1., weight=1.e-5),
                      simulation_parameters=dict(solver="dynamic_metric", Nx=24, x_wind=2.4,
                                                 current_calculation="esirkepov", Nt=3, dt=.01))
        self.compare_run(config, repeat=True)
        data = self.root / "resumed" / "data"
        for name, steps in (("max_cell_displacement", [1, 2, 3]), ("shell_charge_error_max", [1, 2, 3]),
                            ("gauss_max", [0, 2, 3])):
            times = [float(row.split(",")[0]) for row in (data / (name + ".txt")).read_text().splitlines()]
            assert jnp.allclose(jnp.array(times), .01 * jnp.array(steps), rtol=0., atol=1.e-14)

    def test_dynamic_metric_work_energy(self):
        try:
            import JAX_BSSN
        except ModuleNotFoundError:
            self.skipTest("Optional JAX_BSSN dependency is not installed")
        config = dict(simulation_parameters=dict(
            solver="dynamic_metric", gr_work_energy_theorem=True, Nt=2, dt=.01,
            Nx=4, Ny=4, Nz=4, x_wind=4., y_wind=4., z_wind=4.),
            plotting=dict(plotting_interval=1))
        # Cancel again on the final update, immediately before the Nt endpoint.
        result = self.compare_run(config, repeat=True, field_initializers={
            "Ex": lambda x, y, z: .02 * jnp.sin(jnp.pi * x / 2)})
        self.assertEqual(int(result[1].work_energy_tracker.steps), 2)

    def test_static_metric(self):
        config = dict(simulation_parameters=dict(
            solver="static_metric", particle_pusher="hybrid_boris_geodesic",
            current_calculation="esirkepov", Nt=2, dt=.01, C=1., eps=1., mu=1.,
            Nx=4, Ny=4, Nz=4, x_wind=4., y_wind=4., z_wind=4.))
        self.compare_run(config, field_initializers={
            "Ey": lambda x, y, z: .02 * jnp.sin(jnp.pi * x / 2)})

    def test_dark_photon_pml_history(self):
        initial = self.root / "dark_E.npy"
        jnp.save(initial, jnp.full((8, 1, 1), .75))
        config = dict(simulation_parameters=dict(
            solver="dark_matter_yee", Nt=3, Nx=8, Ny=1, Nz=1, x_bc="conducting",
            x_wind=4., y_wind=1., z_wind=1., C=1., mu=1., eps=1., dark_mu=.7, sin_chi=.2),
            pml=[dict(wall="+x", thickness=3)], plotting=dict(plotting_interval=2),
            dark_field0=dict(type=0, path=str(initial)))
        self.compare_run(config)

    def test_electrostatic(self):
        config = simulation_config(self.root, None, output=False)
        config["simulation_parameters"].update(solver="electrostatic", particle_tile_nx=8)
        config["particle1"]["initial_x"] = -.8
        self.compare_run(config)

    def test_yee_collisions_and_openpmd(self):
        positions = self.root / "positions.npy"
        jnp.save(positions, jnp.array([-.8, .8]))
        config = simulation_config(self.root, positions, output=True)
        if jax.local_device_count() < 2:
            config["simulation_parameters"]["particle_tile_nx"] = 8
        config["simulation_parameters"].update(relativistic=False, Nt=5, seed=41)
        config["plotting"]["plotting_interval"] = 2
        config["collisions"] = dict(gas=dict(
            type="background_mcc", species="test beam", background_density=1000.,
            background_mass=2., elastic=dict(cross_section=1.)))
        result = self.compare_run(config, repeat=True)
        self.assertFalse(bool(jnp.array_equal(result[4].key, jax.random.PRNGKey(41))))
        for name in ("fields", "particles"):
            runs = []
            for folder in ("reference", "resumed"):
                path = self.root / folder / "data" / (name + ".h5")
                series = io.Series(str(path), io.Access.read_only)
                try:
                    self.assertEqual(list(series.iterations), [0, 2, 4])
                    iterations = [series.iterations[t] for t in series.iterations]
                    self.assertEqual([it.time for it in iterations], [0., .04, .08])
                    if name == "fields":
                        values = [it.meshes["E"]["x"].load_chunk() for it in iterations]
                        series.flush()
                        runs.append([jnp.array(v, copy=True) for v in values])
                finally:
                    series.close()
                if name == "particles":
                    runs.append([read_particle_records(path, t)[0] for t in (0, 2, 4)])
            self.assert_same_state(*runs)

    def test_cli_signals_and_completion(self):
        path = self.root / "test run.toml"
        config = dict(simulation_parameters=dict(
            output_dir=str(self.root), Nt=6, dt=.01, Nx=8, Ny=1, Nz=1,
            x_wind=4., y_wind=1., z_wind=1., C=1., eps=1., mu=1.),
            plotting=dict(plotting_interval=1, plot_openpmd_fields=True))
        path.write_text(toml.dumps(config))
        command = [sys.executable, "-m", "PyPIC3D", "--config", str(path)]
        environment = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="1")
        history = self.root / "data" / "total_energy.txt"
        previous = 0
        for sig in (signal.SIGINT, signal.SIGTERM):
            with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as process:
                try:
                    # Signal after the first new pre-update sample so startup
                    # and compilation speed do not determine the wait time.
                    deadline = time.monotonic() + 120
                    while process.poll() is None and time.monotonic() < deadline:
                        if history.exists() and len(history.read_text().splitlines()) > previous:
                            process.send_signal(sig)
                            break
                        time.sleep(.01)
                    output, _ = process.communicate(timeout=120)
                finally:
                    if process.poll() is None:
                        process.kill()
            self.assertEqual(process.returncode, 128 + sig, output)
            self.assertIn(f"PyPIC3D --restart --config '{path}'", output)
            self.assertNotIn("Simulation Complete", output)
            self.assertNotIn("Final Electric Field Energy", output)
            self.assertFalse((self.root / "data" / "output.toml").exists())
            _, step, _, elapsed = load_checkpoint(self.root / "checkpoint.npz", config)
            self.assertGreater(step, previous)
            previous = step
            if sig == signal.SIGINT:
                command.append("--restart")

        finished = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=120)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertIn("Simulation Complete", finished.stdout)
        self.assertFalse((self.root / "checkpoint.npz").exists())
        stats = toml.load(str(self.root / "data" / "output.toml"))["simulation_stats"]
        self.assertGreater(stats["total_time"], elapsed)
        self.assertEqual(stats["total_iterations"], 6)
        self.assertEqual([literal_eval(line)[0] for line in history.read_text().splitlines()],
                         [i * .01 for i in range(6)])
