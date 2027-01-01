"""Checkpoint boundaries, file integrity, timing and output protection."""

from hashlib import sha256
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from tqdm import tqdm

from PyPIC3D import __main__ as driver
from PyPIC3D.diagnostics import simulation_output
from PyPIC3D.utilities import checkpoint
from tests.kernel_fixtures import kernel_parameters
from tests.support.distributed.sharded_openpmd import simulation_config


class CheckpointStepTests(unittest.TestCase):
    def test_final_update_without_display(self):
        previous = signal.getsignal(signal.SIGINT)
        with checkpoint.CheckpointSteps(423, 424) as steps:
            for t in tqdm(steps, disable=True):
                self.assertEqual(t, 423)
                signal.raise_signal(signal.SIGINT)
                self.assertFalse(steps.cancelled)
            self.assertTrue(steps.cancelled)
            self.assertEqual(steps.signum, signal.SIGINT)
            self.assertEqual(steps.next_step, 424)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)

    def test_second_signal_uses_default_action(self):
        for second in (signal.SIGINT, signal.SIGTERM):
            previous = signal.getsignal(second)
            with self.subTest(second=second), checkpoint.CheckpointSteps(0, 2) as steps:
                signal.raise_signal(signal.SIGINT)
                with patch.object(signal, "raise_signal") as resend:
                    steps.request(second, None)
                    self.assertEqual(signal.getsignal(second), signal.SIG_DFL)
                    resend.assert_called_once_with(second)
            self.assertIs(signal.getsignal(second), previous)

    def test_started_gr_endpoint_is_never_replayed(self):
        with checkpoint.CheckpointSteps(3, 4) as steps:
            for t in steps:
                self.assertEqual(t, 3)
                signal.raise_signal(signal.SIGTERM)
                break
            self.assertFalse(steps.cancelled)

    def test_handlers_restored_on_error_and_untouched_when_disabled(self):
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            with checkpoint.CheckpointSteps(0, 2) as steps:
                for t in steps:
                    raise RuntimeError("update failed")
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)
        with checkpoint.CheckpointSteps(1, 3, enabled=False) as steps:
            self.assertIs(signal.getsignal(signal.SIGTERM), previous)
            self.assertEqual(list(steps), [1, 2])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "checkpoint.npz"
        self.data = self.root / "data"
        self.data.mkdir()
        self.config = dict(simulation_parameters=dict(output_dir=str(self.root / "unused")),
                           static_parameters=dict(output_dir=folder.name, Nt=0))
        static, dynamic = kernel_parameters(output_dir=folder.name, Nt=0, solver="static_metric")
        plotting = dict(plotting_interval=1, plot_openpmd_fields=False, plot_openpmd_particles=False,
                        field_map={"derived": lambda: None})
        self.state = (static, dynamic, plotting, {}, jax.random.key(12), (), ())

    def test_npz_header_and_array_placement(self):
        static, dynamic, plotting, plasma, key, _, species = self.state
        replicated = NamedSharding(static.field_mesh, PartitionSpec())
        fields = (jax.device_put(jnp.arange(3), replicated), jnp.full((2,), 1.25),
                  jnp.asarray([.5, 1.5], dtype=jnp.bfloat16),
                  jax.device_put(jnp.asarray(2.), jax.devices()[-1]), jnp.asarray(3.))
        plasma["nested"] = [(None, False, float("inf"))]
        state = static, dynamic, plotting, plasma, key, fields, species
        checkpoint.save_checkpoint(self.path, self.config, 0, fields[-1], state, 1.5)

        with jnp.load(self.path, allow_pickle=False) as archive:
            header = json.loads(archive["header.json"])
            self.assertEqual(header["solver"], static.solver)
            self.assertEqual(header["config"], self.config)
            self.assertEqual(set(header["versions"]), {"PyPIC3D", "jax", "jaxlib", "numpy"})
            self.assertEqual(header["versions"]["jax"], jax.__version__)
            self.assertTrue(bool(jnp.array_equal(archive["fields.0"], fields[0])))
            for name in archive.files:
                if name != "header.json":
                    self.assertFalse(archive[name].dtype.hasobject, name)

        runtime, step, energy, elapsed = checkpoint.load_checkpoint(self.path, self.config)
        _, restored_key, restored, saved_static, saved_dynamic, saved_plotting, saved_plasma, _ = runtime
        self.assertEqual((step, elapsed), (0, 1.5))
        self.assertEqual(saved_static, static)
        self.assertIs(type(saved_dynamic), type(dynamic))
        self.assertIs(type(saved_dynamic.grids), type(dynamic.grids))
        self.assertNotIn("field_map", saved_plotting)
        self.assertEqual(saved_plasma, plasma)
        self.assertEqual(restored_key.dtype, key.dtype)
        self.assertTrue(bool(jnp.array_equal(jax.random.key_data(restored_key), jax.random.key_data(key))))
        for saved, original in zip((*restored, energy), (*fields, fields[-1])):
            self.assertEqual(saved.sharding, original.sharding)
            self.assertEqual(saved.committed, original.committed)
            self.assertEqual(saved.weak_type, original.weak_type)
            self.assertEqual(saved.dtype, original.dtype)
            self.assertTrue(bool(jnp.array_equal(saved, original)))

    def test_invalid_archive_members(self):
        checkpoint.save_checkpoint(self.path, self.config, 0, None, self.state, 0.)
        with ZipFile(self.path) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}

        def check_invalid(header, error):
            # Recompute the digest to exercise validation beyond the checksum.
            with ZipFile(self.path, "w") as archive:
                for name, data in members.items():
                    if name != "header.json":
                        archive.writestr(name, data)
                archive.writestr("header.json", json.dumps(header))
            digest = sha256(self.path.read_bytes()).digest()
            with self.path.open("ab") as stream:
                stream.write(digest)
            with self.assertRaisesRegex(ValueError, error):
                checkpoint.load_checkpoint(self.path, self.config)

        header = json.loads(members["header.json"])
        header["state"]["static"]["__type__"] = "unknown.StaticParameters"
        check_invalid(header, "Unknown checkpoint record")

        header = json.loads(members["header.json"])
        header["state"]["particles"]["shape"] = [999]
        check_invalid(header, "shape or dtype")

        header = json.loads(members["header.json"])
        check_invalid(dict(header, x64=not header["x64"]), "precision")
        # A valid object-array NPY header must be rejected before any payload is read.
        description = b"{'descr': '|O', 'fortran_order': False, 'shape': (2,), }"
        members["particles.npy"] = b"\x93NUMPY\x01\x00\x76\x00" + description.ljust(117) + b"\n"
        check_invalid(header, "allow_pickle=False")
        del members["particles.npy"]
        check_invalid(header, "particles")

    def test_library_run_ignores_checkpoint_and_leaves_signals_alone(self):
        static, dynamic, plotting, plasma, particles, fields, species = self.state
        runtime = None, particles, fields, static, dynamic, plotting, plasma, species
        self.path.write_bytes(b"existing checkpoint")
        with patch.object(driver, "initialize_simulation", return_value=runtime), \
             patch.object(driver, "checkpoint_path") as path, patch.object(signal, "signal") as install:
            result = driver.run_PyPIC3D(self.config)
            self.assertIs(result[4], particles)
            with self.assertRaisesRegex(ValueError, "checkpointing=True"):
                driver.run_PyPIC3D(self.config, restart=True)
            path.assert_not_called()
            install.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"existing checkpoint")

    def test_electrostatic_restart_matches_uninterrupted_evolution(self):
        config = simulation_config(self.root / "reference", None, output=False)
        config["simulation_parameters"].update(solver="electrostatic", particle_tile_nx=8, Nt=2)
        config["particle1"]["initial_x"] = -.8
        reference = driver.run_PyPIC3D(config)

        config["simulation_parameters"]["output_dir"] = str(self.root)
        with patch.object(driver, "_raise_if_tiled_particles_overflowed",
                          side_effect=lambda fields: signal.raise_signal(signal.SIGINT)):
            with self.assertRaises(SystemExit) as stopped:
                driver.run_PyPIC3D(config, checkpointing=True)
        self.assertEqual(stopped.exception.code, 130)
        saved, step, _, _ = checkpoint.load_checkpoint(self.path, config)
        self.assertEqual(step, 1)

        with patch.object(driver, "initialize_simulation", side_effect=AssertionError("reinitialized")):
            resumed = driver.run_PyPIC3D(config, checkpointing=True, restart=True)
        # Compare particle state and fields after the second real update.
        self.assertFalse(bool(jnp.array_equal(saved[1].x, resumed[4].x)))
        self.assertEqual(jax.tree.structure(resumed[4:6]), jax.tree.structure(reference[4:6]))
        for actual, expected in zip(jax.tree.leaves(resumed[4:6]), jax.tree.leaves(reference[4:6])):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(bool(jnp.array_equal(actual, expected)))

    def test_cancel_before_first_step_and_resume_zero_steps(self):
        static, dynamic, plotting, plasma, particles, fields, species = self.state
        runtime = None, particles, fields, static, dynamic, plotting, plasma, species

        def cancel(steps, **kwargs):
            signal.raise_signal(signal.SIGTERM)
            return steps

        with patch.object(driver, "initialize_simulation", return_value=runtime), \
             patch.object(driver, "tqdm", cancel):
            with self.assertRaises(SystemExit) as error:
                driver.run_PyPIC3D(self.config, checkpointing=True)
        self.assertEqual(error.exception.code, 143)
        self.assertFalse((self.root / "unused").exists())
        self.assertTrue(self.path.exists())
        with patch.object(driver, "initialize_simulation") as fresh:
            with self.assertRaisesRegex(FileExistsError, "--restart"):
                driver.run_PyPIC3D(self.config, checkpointing=True)
            result = driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
            fresh.assert_not_called()
        self.assertTrue(bool(jnp.array_equal(jax.random.key_data(result[4]), jax.random.key_data(particles))))
        self.assertEqual(result[4].dtype, particles.dtype)
        self.assertFalse(self.path.exists())

    def test_invalid_restart_never_opens_output(self):
        history = self.data / "total_energy.txt"
        history.write_text("0., 1.\n")
        with patch.object(driver, "open_simulation_output") as writers, \
             patch.object(driver, "initialize_simulation") as fresh:
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
                driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
            checkpoint.save_checkpoint(self.path, self.config, 0, None, self.state, 0.)
            valid = self.path.read_bytes()
            with self.assertRaisesRegex(ValueError, "configuration"):
                driver.run_PyPIC3D(dict(self.config, plotting={"plotting_interval": 3}), checkpointing=True, restart=True)
            with patch.object(checkpoint, "make_field_mesh", side_effect=ValueError("insufficient devices")):
                with self.assertRaisesRegex(ValueError, "insufficient devices"):
                    driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
            for filename in ("particles.h5", "fields.h5"):
                series = self.data / filename
                series.touch()
                with self.assertRaisesRegex(ValueError, "stale checkpoint"):
                    driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
                series.unlink()
            history.write_text("0., 1.\n1., 2.\n")
            with self.assertRaisesRegex(ValueError, "stale checkpoint"):
                driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
            self.assertEqual(self.path.read_bytes(), valid)
            self.path.write_bytes(valid[:-40] + b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
            self.assertEqual(history.read_text(), "0., 1.\n1., 2.\n")
            writers.assert_not_called()
            fresh.assert_not_called()

    def test_failed_save_preserves_previous_checkpoint(self):
        checkpoint.save_checkpoint(self.path, self.config, 0, None, self.state, 0.)
        previous = self.path.read_bytes()
        with patch.object(checkpoint.ZipFile, "writestr", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                checkpoint.save_checkpoint(self.path, self.config, 0, None, self.state, 0.)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.root.glob("checkpoint.*")), [self.path])

    def test_cumulative_timing_and_failed_summary(self):
        static = self.state[0]._replace(Nt=3)
        self.config["static_parameters"]["Nt"] = 3
        checkpoint.save_checkpoint(self.path, self.config, 3, None, (static, *self.state[1:]), 120.)
        args = SimpleNamespace(config="run.toml", restart=True)
        with patch.object(driver, "load_config_file", return_value=(self.config, args)), \
             patch.object(driver, "_configure_jax_runtime"), patch.object(driver, "time") as clock, \
             patch.object(driver, "dump_parameters_to_toml") as summary:
            clock.monotonic.side_effect = [1000., 1000., 1180., 2000., 2000., 2180.]
            summary.side_effect = OSError("disk full")
            with self.assertRaisesRegex(OSError, "disk full"):
                driver.main()
            self.assertTrue(self.path.exists())
            summary.side_effect = None
            driver.main()
            self.assertFalse(self.path.exists())
            self.assertEqual(summary.call_args.args[0],
                             dict(total_time=300., total_iterations=3, time_per_iteration=100.))

    def test_failed_writer_prevents_publication(self):
        static, dynamic, plotting, plasma, particles, fields, species = self.state
        plotting["plot_openpmd_fields"] = True
        writer = Mock()
        writer.close.side_effect = OSError("write failed")

        def create_writer(*args, **kwargs):
            signal.raise_signal(signal.SIGINT)
            return writer

        runtime = None, particles, fields, static, dynamic, plotting, plasma, species
        with patch.object(driver, "initialize_simulation", return_value=runtime), \
             patch.object(simulation_output, "create_async_tiled_openpmd_field_writer", create_writer):
            with self.assertRaisesRegex(OSError, "write failed"):
                driver.run_PyPIC3D(self.config, checkpointing=True)
        writer.close.assert_called_once_with(raise_errors=True)
        self.assertFalse(self.path.exists())

    def test_unsupported_restart(self):
        with self.assertRaisesRegex(ValueError, "pair injector"):
            driver.run_PyPIC3D(self.config, checkpointing=True, restart=True, pair_injector=Mock())
        with patch.object(jax, "process_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "single process"):
                driver.run_PyPIC3D(self.config, checkpointing=True, restart=True)
