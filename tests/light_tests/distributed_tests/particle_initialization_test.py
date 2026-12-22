import os
import tempfile
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from PyPIC3D.particles.particle_initialization import load_particles_from_toml
from PyPIC3D.particles.velocity_distribution import maxwellian
from PyPIC3D.particles.particle_class import SpeciesConfig, TiledParticles
from PyPIC3D.utilities.parameters import GridParameters
from PyPIC3D.utilities.grids import build_yee_grid
from tests.kernel_fixtures import build_tiled_particles, particle_parameters_from_tile_values, particle_species


class TestTiledParticleInitialization(unittest.TestCase):
    def _write_array(self, tmpdir, name, values):
        path = os.path.join(tmpdir, name)
        np.save(path, np.asarray(values, dtype=float))
        return path

    def _particle_parameters(self, simulation_parameters, parameter_set, dynamic_values):
        return particle_parameters_from_tile_values(parameter_set, simulation_parameters, dynamic_values=dynamic_values)

    def test_direct_tiled_particles_preserve_inactive_slots_and_metadata(self):
        parameter_set = {
            "Nx": 4,
            "Ny": 2,
            "Nz": 1,
            "dx": 1.0,
            "dy": 1.0,
            "dz": 1.0,
            "dt": 0.1,
            "x_wind": 4.0,
            "y_wind": 2.0,
            "z_wind": 1.0,
        }
        simulation_parameters = {
            "particle_tile_nx": 2,
            "particle_tile_ny": 1,
            "particle_tile_nz": 1,
        }

        species = particle_species(
            name="ions",
            charge=2.0,
            mass=3.0,
            weight=4.0,
            x1=jnp.array([-1.5, 0.5, 1.5]),
            x2=jnp.array([-0.5, 0.5, 0.5]),
            x3=jnp.array([0.0, 0.0, 0.0]),
            v1=jnp.array([0.1, 0.2, 0.3]),
            v2=jnp.array([0.0, 0.0, 0.0]),
            v3=jnp.array([1.0, 2.0, 3.0]),
            update_y=False,
            active_mask=jnp.array([True, False, True]),
        )

        static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, {})
        particles, species_config = build_tiled_particles([species], static_parameters, dynamic_parameters)

        self.assertIsInstance(particles, TiledParticles)
        self.assertIsInstance(species_config, SpeciesConfig)
        self.assertEqual(particles.x.shape, (2, 2, 1, 1, 2, 3))
        self.assertEqual(int(jnp.sum(particles.active)), 2)
        self.assertFalse(hasattr(particles, "charge"))
        self.assertFalse(hasattr(particles, "mass"))
        self.assertFalse(hasattr(particles, "weight"))

        self.assertTrue(jnp.allclose(particles.x[0, 0, 0, 0, 0], jnp.array([-1.5, -0.5, 0.0])))
        self.assertTrue(jnp.allclose(particles.x[1, 1, 0, 0, 0], jnp.array([0.5, 0.5, 0.0])))
        self.assertTrue(jnp.allclose(particles.x[1, 1, 0, 0, 1], jnp.array([1.5, 0.5, 0.0])))
        self.assertTrue(jnp.allclose(particles.u[1, 1, 0, 0, 1], jnp.array([0.3, 0.0, 3.0])))

        self.assertEqual(species_config.charge.shape, (1,))
        self.assertEqual(species_config.mass.shape, (1,))
        self.assertEqual(species_config.weight.shape, (1,))
        self.assertEqual(species_config.update_x.shape, (1, 3))
        self.assertTrue(jnp.allclose(species_config.charge, jnp.array([2.0])))
        self.assertTrue(jnp.allclose(species_config.mass, jnp.array([3.0])))
        self.assertTrue(jnp.allclose(species_config.weight, jnp.array([4.0])))

        self.assertTrue(bool(species_config.update_x[0, 0]))
        self.assertFalse(bool(species_config.update_x[0, 1]))
        self.assertTrue(bool(species_config.update_x[0, 2]))

    def test_species_metadata_is_not_slot_shaped(self):
        parameter_set = {
            "Nx": 4,
            "Ny": 1,
            "Nz": 1,
            "dx": 1.0,
            "dy": 1.0,
            "dz": 1.0,
            "dt": 0.1,
            "x_wind": 4.0,
            "y_wind": 1.0,
            "z_wind": 1.0,
        }
        simulation_parameters = {
            "particle_tile_nx": 1,
            "particle_tile_ny": 1,
            "particle_tile_nz": 1,
        }
        species = [
            particle_species(
                name="electrons",
                charge=-1.0,
                mass=2.0,
                weight=0.5,
                x1=jnp.array([-1.5, -0.5]),
                x2=jnp.zeros(2),
                x3=jnp.zeros(2),
                v1=jnp.zeros(2),
                v2=jnp.zeros(2),
                v3=jnp.zeros(2),
            ),
            particle_species(
                name="ions",
                charge=2.0,
                mass=5.0,
                weight=0.25,
                x1=jnp.array([0.5, 1.5]),
                x2=jnp.zeros(2),
                x3=jnp.zeros(2),
                v1=jnp.zeros(2),
                v2=jnp.zeros(2),
                v3=jnp.zeros(2),
            ),
        ]

        static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, {})
        particles, species_config = build_tiled_particles(species, static_parameters, dynamic_parameters)

        self.assertEqual(particles.x.shape[:4], (4, 1, 1, 2))
        self.assertEqual(species_config.charge.shape, (2,))
        self.assertEqual(species_config.mass.shape, (2,))
        self.assertEqual(species_config.weight.shape, (2,))
        self.assertEqual(species_config.update_x.shape, (2, 3))

    def test_direct_tiled_particles_can_allocate_inactive_capacity_headroom(self):
        parameter_set = {
            "Nx": 4,
            "Ny": 1,
            "Nz": 1,
            "dx": 1.0,
            "dy": 1.0,
            "dz": 1.0,
            "dt": 0.1,
            "x_wind": 4.0,
            "y_wind": 1.0,
            "z_wind": 1.0,
        }
        simulation_parameters = {
            "particle_tile_nx": 2,
            "particle_tile_ny": 1,
            "particle_tile_nz": 1,
            "particle_tile_capacity_factor": 3.0,
        }
        species = particle_species(
            name="ions",
            charge=1.0,
            mass=1.0,
            weight=1.0,
            x1=jnp.array([-1.5, -0.5, 1.5]),
            x2=jnp.zeros(3),
            x3=jnp.zeros(3),
            v1=jnp.zeros(3),
            v2=jnp.zeros(3),
            v3=jnp.zeros(3),
        )

        static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, {})
        particles, species_config = build_tiled_particles([species], static_parameters, dynamic_parameters)

        self.assertEqual(particles.active.shape[-1], 6)
        self.assertEqual(int(jnp.sum(particles.active)), 3)
        self.assertEqual(species_config.charge.shape, (1,))

    def test_load_particles_from_toml_uses_tile_axes_before_species(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            x_path = self._write_array(tmpdir, "x.npy", [-1.5, 0.5, 1.5])
            y_path = self._write_array(tmpdir, "y.npy", [-0.5, 0.5, 0.5])
            z_path = self._write_array(tmpdir, "z.npy", [0.0, 0.0, 0.0])
            vx_path = self._write_array(tmpdir, "vx.npy", [0.1, 0.2, 0.3])
            vy_path = self._write_array(tmpdir, "vy.npy", [0.0, 0.0, 0.0])
            vz_path = self._write_array(tmpdir, "vz.npy", [1.0, 2.0, 3.0])

            parameter_set = {
                "Nx": 4,
                "Ny": 2,
                "Nz": 1,
                "dx": 1.0,
                "dy": 1.0,
                "dz": 1.0,
                "dt": 0.1,
                "x_wind": 4.0,
                "y_wind": 2.0,
                "z_wind": 1.0,
                "tile_shape": (2, 1, 1),
            }
            dynamic_values = {"kb": 1.0, "eps": 1.0}
            simulation_parameters = {
                "ds_per_debye": None,
                "shape_factor": 1,
                "particle_tile_nx": 2,
                "particle_tile_ny": 1,
                "particle_tile_nz": 1,
            }
            config = {
                "particle1": {
                    "name": "electrons",
                    "N_particles": 3,
                    "charge": -1.0,
                    "mass": 2.0,
                    "weight": 4.0,
                    "temperature": 1.0,
                    "initial_x": x_path,
                    "initial_y": y_path,
                    "initial_z": z_path,
                    "initial_vx": vx_path,
                    "initial_vy": vy_path,
                    "initial_vz": vz_path,
                }
            }

            static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, dynamic_values)
            particles, species_config, species_names, metadata = load_particles_from_toml(
                config,
                static_parameters,
                dynamic_parameters,
            )

            self.assertIsInstance(particles, TiledParticles)
            self.assertIsInstance(species_config, SpeciesConfig)
            self.assertEqual(species_names, ("electrons",))
            self.assertEqual(metadata[0]["name"], "electrons")
            self.assertEqual(particles.x.shape, (2, 2, 1, 1, 2, 3))
            self.assertEqual(particles.u.shape, (2, 2, 1, 1, 2, 3))

            self.assertTrue(particles.active[0, 0, 0, 0, 0])
            self.assertTrue(particles.active[1, 1, 0, 0, 0])
            self.assertTrue(particles.active[1, 1, 0, 0, 1])
            self.assertEqual(int(jnp.sum(particles.active)), 3)

            self.assertTrue(jnp.allclose(particles.x[0, 0, 0, 0, 0], jnp.array([-1.5, -0.5, 0.0])))
            self.assertTrue(jnp.allclose(particles.x[1, 1, 0, 0, 0], jnp.array([0.5, 0.5, 0.0])))
            self.assertTrue(jnp.allclose(particles.x[1, 1, 0, 0, 1], jnp.array([1.5, 0.5, 0.0])))
            self.assertTrue(jnp.allclose(particles.u[1, 1, 0, 0, 1], jnp.array([0.3, 0.0, 3.0])))

            self.assertTrue(jnp.allclose(species_config.charge, jnp.array([-1.0])))
            self.assertTrue(jnp.allclose(species_config.mass, jnp.array([2.0])))
            self.assertTrue(jnp.allclose(species_config.weight, jnp.array([4.0])))

    def test_load_particles_from_toml_assigns_tiles_from_shifted_grid_bounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            x_path = self._write_array(tmpdir, "x.npy", [1.25, 1.75, 2.25, 2.75])
            y_path = self._write_array(tmpdir, "y.npy", [0.0, 0.0, 0.0, 0.0])
            z_path = self._write_array(tmpdir, "z.npy", [2.5, 2.5, 2.5, 2.5])
            zeros_path = self._write_array(tmpdir, "zeros.npy", [0.0, 0.0, 0.0, 0.0])

            parameter_set = {
                "Nx": 4,
                "Ny": 1,
                "Nz": 1,
                "dx": 0.5,
                "dy": 1.0,
                "dz": 1.0,
                "dt": 0.1,
                "x_wind": 2.0,
                "y_wind": 1.0,
                "z_wind": 1.0,
                "tile_shape": (2, 1, 1),
            }
            dynamic_values = {"kb": 1.0, "eps": 1.0}
            simulation_parameters = {
                "ds_per_debye": None,
                "shape_factor": 1,
                "particle_tile_nx": 2,
                "particle_tile_ny": 1,
                "particle_tile_nz": 1,
            }
            grid_setup = SimpleNamespace(
                dx=0.5,
                dy=1.0,
                dz=1.0,
                x_wind=2.0,
                y_wind=1.0,
                z_wind=1.0,
                x_min=1.0,
                y_min=-0.5,
                z_min=2.0,
                Nx=4,
                Ny=1,
                Nz=1,
            )
            center_grid, vertex_grid = build_yee_grid(grid_setup)
            config = {
                "particle1": {
                    "name": "electrons",
                    "N_particles": 4,
                    "charge": -1.0,
                    "mass": 2.0,
                    "weight": 4.0,
                    "temperature": 1.0,
                    "initial_x": x_path,
                    "initial_y": y_path,
                    "initial_z": z_path,
                    "initial_vx": zeros_path,
                    "initial_vy": zeros_path,
                    "initial_vz": zeros_path,
                }
            }

            static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, dynamic_values)
            dynamic_parameters = dynamic_parameters._replace(
                grids=GridParameters(
                    vertex=vertex_grid,
                    center=center_grid,
                    tiled_vertex_grid=(),
                    tiled_center_grid=(),
                )
            )
            particles, _species_config, _species_names, _metadata = load_particles_from_toml(
                config,
                static_parameters,
                dynamic_parameters,
            )

            self.assertEqual(int(jnp.sum(particles.active[0, 0, 0, 0])), 2)
            self.assertEqual(int(jnp.sum(particles.active[1, 0, 0, 0])), 2)
            self.assertTrue(jnp.allclose(particles.x[0, 0, 0, 0, :, 0], jnp.array([1.25, 1.75])))
            self.assertTrue(jnp.allclose(particles.x[1, 0, 0, 0, :, 0], jnp.array([2.25, 2.75])))

    def test_load_particles_from_toml_preserves_interleaved_tile_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            electron_x_path = self._write_array(tmpdir, "electron_x.npy", [-1.5, 0.5, -0.5, 1.5])
            ion_x_path = self._write_array(tmpdir, "ion_x.npy", [1.5, -1.5, 0.5, -0.5])
            y_path = self._write_array(tmpdir, "y.npy", [0.0, 0.0, 0.0, 0.0])
            z_path = self._write_array(tmpdir, "z.npy", [0.0, 0.0, 0.0, 0.0])
            electron_vx_path = self._write_array(tmpdir, "electron_vx.npy", [10.0, 20.0, 30.0, 40.0])
            ion_vx_path = self._write_array(tmpdir, "ion_vx.npy", [100.0, 200.0, 300.0, 400.0])
            vy_path = self._write_array(tmpdir, "vy.npy", [0.0, 0.0, 0.0, 0.0])
            vz_path = self._write_array(tmpdir, "vz.npy", [1.0, 2.0, 3.0, 4.0])

            parameter_set = {
                "Nx": 4,
                "Ny": 1,
                "Nz": 1,
                "dx": 1.0,
                "dy": 1.0,
                "dz": 1.0,
                "dt": 0.1,
                "x_wind": 4.0,
                "y_wind": 1.0,
                "z_wind": 1.0,
                "tile_shape": (2, 1, 1),
            }
            dynamic_values = {"kb": 1.0, "eps": 1.0}
            simulation_parameters = {
                "ds_per_debye": None,
                "shape_factor": 1,
                "particle_tile_nx": 2,
                "particle_tile_ny": 1,
                "particle_tile_nz": 1,
            }
            config = {
                "particle1": {
                    "name": "electrons",
                    "N_particles": 4,
                    "charge": -1.0,
                    "mass": 2.0,
                    "weight": 4.0,
                    "temperature": 1.0,
                    "initial_x": electron_x_path,
                    "initial_y": y_path,
                    "initial_z": z_path,
                    "initial_vx": electron_vx_path,
                    "initial_vy": vy_path,
                    "initial_vz": vz_path,
                },
                "particle2": {
                    "name": "ions",
                    "N_particles": 4,
                    "charge": 1.0,
                    "mass": 3.0,
                    "weight": 5.0,
                    "temperature": 1.0,
                    "initial_x": ion_x_path,
                    "initial_y": y_path,
                    "initial_z": z_path,
                    "initial_vx": ion_vx_path,
                    "initial_vy": vy_path,
                    "initial_vz": vz_path,
                },
            }

            static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, dynamic_values)
            particles, species_config, species_names, metadata = load_particles_from_toml(
                config,
                static_parameters,
                dynamic_parameters,
            )

            self.assertEqual(species_names, ("electrons", "ions"))
            self.assertEqual(tuple(item["name"] for item in metadata), ("electrons", "ions"))
            self.assertEqual(particles.x.shape, (2, 1, 1, 2, 2, 3))
            self.assertEqual(int(jnp.sum(particles.active)), 8)

            self.assertTrue(jnp.allclose(particles.x[0, 0, 0, 0, :, 0], jnp.array([-1.5, -0.5])))
            self.assertTrue(jnp.allclose(particles.u[0, 0, 0, 0, :, 0], jnp.array([10.0, 30.0])))
            self.assertTrue(jnp.allclose(particles.x[1, 0, 0, 0, :, 0], jnp.array([0.5, 1.5])))
            self.assertTrue(jnp.allclose(particles.u[1, 0, 0, 0, :, 0], jnp.array([20.0, 40.0])))

            self.assertTrue(jnp.allclose(particles.x[0, 0, 0, 1, :, 0], jnp.array([-1.5, -0.5])))
            self.assertTrue(jnp.allclose(particles.u[0, 0, 0, 1, :, 0], jnp.array([200.0, 400.0])))
            self.assertTrue(jnp.allclose(particles.x[1, 0, 0, 1, :, 0], jnp.array([1.5, 0.5])))
            self.assertTrue(jnp.allclose(particles.u[1, 0, 0, 1, :, 0], jnp.array([100.0, 300.0])))

            self.assertTrue(jnp.allclose(species_config.charge, jnp.array([-1.0, 1.0])))
            self.assertTrue(jnp.allclose(species_config.mass, jnp.array([2.0, 3.0])))
            self.assertTrue(jnp.allclose(species_config.weight, jnp.array([4.0, 5.0])))

    def test_load_particles_from_toml_maps_update_flags_to_active_particles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            x_path = self._write_array(tmpdir, "x.npy", [0.0])
            y_path = self._write_array(tmpdir, "y.npy", [0.0])
            z_path = self._write_array(tmpdir, "z.npy", [0.0])

            parameter_set = {
                "Nx": 1,
                "Ny": 1,
                "Nz": 1,
                "dx": 1.0,
                "dy": 1.0,
                "dz": 1.0,
                "dt": 0.1,
                "x_wind": 1.0,
                "y_wind": 1.0,
                "z_wind": 1.0,
                "tile_shape": (1, 1, 1),
            }
            dynamic_values = {"kb": 1.0, "eps": 1.0}
            simulation_parameters = {
                "ds_per_debye": None,
                "shape_factor": 1,
                "particle_tile_nx": 1,
                "particle_tile_ny": 1,
                "particle_tile_nz": 1,
            }
            config = {
                "particle1": {
                    "name": "partly fixed",
                    "N_particles": 1,
                    "charge": 1.0,
                    "mass": 1.0,
                    "temperature": 0.01,
                    "initial_x": x_path,
                    "initial_y": y_path,
                    "initial_z": z_path,
                    "initial_vx": 0.0,
                    "initial_vy": 0.0,
                    "initial_vz": 0.0,
                    "update_x": True,
                    "update_y": False,
                    "update_z": True,
                }
            }

            static_parameters, dynamic_parameters = self._particle_parameters(simulation_parameters, parameter_set, dynamic_values)
            particles, species_config, species_names, metadata = load_particles_from_toml(
                config,
                static_parameters,
                dynamic_parameters,
            )

            self.assertTrue(bool(species_config.update_x[0, 0]))
            self.assertFalse(bool(species_config.update_x[0, 1]))
            self.assertTrue(bool(species_config.update_x[0, 2]))
            self.assertEqual(metadata[0]["update_x"], (True, False, True))
            self.assertNotIn("update_u", metadata[0])

    def _thermal_species(self, n_particles, temperature, **static):
        parameter_set = {"Nx": 2, "Ny": 1, "Nz": 1, "dx": 1.0, "dy": 1.0, "dz": 1.0, "dt": 0.1,
                         "x_wind": 2.0, "y_wind": 1.0, "z_wind": 1.0, "tile_shape": (2, 1, 1), **static}
        simulation_parameters = {"ds_per_debye": None, "shape_factor": 1,
                                 "particle_tile_nx": 2, "particle_tile_ny": 1, "particle_tile_nz": 1}
        config = {"particle1": {"name": "electrons", "N_particles": n_particles, "charge": -1.0,
                                "mass": 1.0, "temperature": temperature}}
        static_parameters, dynamic_parameters = self._particle_parameters(
            simulation_parameters, parameter_set, {"kb": 1.0, "eps": 1.0})
        return config, static_parameters, dynamic_parameters

    def test_thermal_draws_at_or_above_light_speed_raise(self):
        config, static_parameters, dynamic_parameters = self._thermal_species(1000, 0.3)
        with self.assertRaisesRegex(ValueError, "electrons.*not below c"):
            load_particles_from_toml(config, static_parameters, dynamic_parameters)

    def test_drift_that_reaches_light_speed_raises(self):
        config, static_parameters, dynamic_parameters = self._thermal_species(1000, 1e-6)
        config["particle1"]["initial_vx"] = 1.5
        with self.assertRaisesRegex(ValueError, "electrons.*not below c"):
            load_particles_from_toml(config, static_parameters, dynamic_parameters)

    def test_undefined_velocities_raise(self):
        config, static_parameters, dynamic_parameters = self._thermal_species(10, -1.0)
        with self.assertRaisesRegex(ValueError, "electrons.*not below c"):
            load_particles_from_toml(config, static_parameters, dynamic_parameters)

    def test_covariant_and_nonrelativistic_velocities_above_c_load(self):
        # The Kerr orbit demo starts from u_i = (0.18915, 0, 2) with c = 1.
        for static in ({"solver": "static_metric"}, {"solver": "dynamic_metric"}, {"relativistic": False}):
            with self.subTest(**static):
                config, static_parameters, dynamic_parameters = self._thermal_species(1, 0.0, **static)
                config["particle1"].update(initial_vx=0.18915, initial_vy=0.0, initial_vz=2.0)
                particles, _, _, _ = load_particles_from_toml(config, static_parameters, dynamic_parameters)
                np.testing.assert_allclose(particles.u[0, 0, 0, 0, 0], [0.18915, 0.0, 2.0])

    def test_thermal_draws_below_light_speed_are_unchanged(self):
        config, static_parameters, dynamic_parameters = self._thermal_species(20000, 0.01)
        particles, _, _, _ = load_particles_from_toml(config, static_parameters, dynamic_parameters)
        _, velocity_key = jax.random.split(jax.random.key(0))
        expected = jnp.stack(maxwellian(20000, 1.0, 0.01, 0.01, 0.01, 1.0, velocity_key), axis=-1)
        self.assertTrue(np.array_equal(np.asarray(particles.u[0, 0, 0, 0, :20000]), np.asarray(expected)))


if __name__ == "__main__":
    unittest.main()
