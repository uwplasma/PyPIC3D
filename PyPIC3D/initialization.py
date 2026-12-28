from PyPIC3D.relativity.core import GR_METRIC_SOLVERS
import os
import math
from numbers import Integral
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from PyPIC3D.relativity.field_state import densitize_vector
from PyPIC3D.collisions import load_collisions_from_toml
from PyPIC3D.particles.particle_initialization import load_particles_from_toml, print_species_parameters
from PyPIC3D.pusher.particle_push import seed_leapfrog_velocity
from PyPIC3D.particles.particle_tile_communication import shard_tiled_particles
from PyPIC3D.diagnostics.diagnostic_quantities import compute_energy_components
from PyPIC3D.diagnostics.simulation_output import print_energy
from PyPIC3D.utilities.field_helpers import add_external_fields, yee_push_fields
from PyPIC3D.utilities.plasma_quantities import build_plasma_parameters_dict
from PyPIC3D.utilities.simulation_helpers import (
    convert_to_jax_compatible,
    courant_condition,
    dark_photon_courant_condition,
    make_dir,
    particle_sanity_check,
    print_stats,
)
from PyPIC3D.utilities.toml_helpers import (
    load_external_fields_from_toml,
    load_previous_fields_from_toml,
    load_dark_fields_from_toml,
    update_parameters_from_toml,
)
from PyPIC3D.utilities.grids import (
    build_collocated_grid,
    build_tiled_yee_grids,
    build_yee_grid,
)
from PyPIC3D.diagnostics.output_adapters import build_field_output_map
from PyPIC3D.diagnostics.openPMD import (
    write_openpmd_initial_fields,
    write_openpmd_initial_particles,
)
from PyPIC3D.diagnostics.plotting import plot_initial_tiled_histograms
from PyPIC3D.boundary_conditions.ghost_cells import (
    apply_tiled_pec_boundary,
    update_tiled_ghost_cells,
)
from PyPIC3D.boundary_conditions.staggered import refresh_fields
from PyPIC3D.boundary_conditions.lapse_deleting import lapse_deleting
from PyPIC3D.solvers.electrostatic.time_loop import time_loop_electrostatic
from PyPIC3D.solvers.GR_yee.time_loop import time_loop_static_metric
from PyPIC3D.solvers.yee.time_loop import time_loop_electrodynamic
from PyPIC3D.solvers.dark_matter_yee.time_loop import time_loop_dark_photon, dark_photon_push_fields
from PyPIC3D.boundary_conditions.grid_and_stencil import (
    BC_ABSORBING,
    BC_CONDUCTING,
    BC_CONSTANT,
    BC_PERIODIC,
)
from PyPIC3D.boundary_conditions.PML import initialize_tiled_pml_state, load_pml_from_toml
from PyPIC3D.boundary_conditions.supergaussian import load_supergaussian_from_toml
from PyPIC3D.utilities.parameters import build_dynamic_parameters, build_static_parameters
from PyPIC3D.relativity.core import B_FIELD_LOCATIONS, D_FIELD_LOCATIONS
from PyPIC3D.relativity.metrics.flat import (
    initialize_flat_cartesian_metric,
    initialize_flat_cylindrical_metric,
    initialize_flat_spherical_metric,
)
from PyPIC3D.relativity.metrics.kerr_schild import (
    initialize_kerr_schild_cartesian_metric,
    initialize_kerr_schild_spherical_metric,
)


def _encode_field_bc(bc_name):
    """
    Encode field boundary condition labels into integer codes for JAX-safe storage.
    """
    bc_codes = {
        "periodic": BC_PERIODIC,
        "conducting": BC_CONDUCTING,
        "constant": BC_CONSTANT,
    }
    if bc_name not in bc_codes:
        raise ValueError(f"Unsupported field boundary condition: {bc_name}")
    return bc_codes[bc_name]


def _encode_particle_bc(bc_name):
    """
    Encode global particle boundary condition labels into integer codes.
    """
    bc_codes = {
        "periodic": BC_PERIODIC,
        "reflecting": BC_CONDUCTING,
        "absorbing": BC_ABSORBING,
    }
    if bc_name not in bc_codes:
        raise ValueError(f"Unsupported particle boundary condition: {bc_name}")
    return bc_codes[bc_name]


def validate_field_solver(solver):
    """
    Keep the active field-solver names explicit so stale configs do not silently
    fall through to a different numerical update.
    """
    supported_solvers = ("electrodynamic_yee", "electrostatic", "static_metric", "dynamic_metric", "dark_matter_yee")
    if solver not in supported_solvers:
        raise ValueError(
            f"Unsupported solver: {solver}. Use one of {supported_solvers}."
        )


def _encode_current_calculation(current_calculation):
    if current_calculation not in ("j_from_rhov", "esirkepov", "GR_direct_deposition"):
        raise ValueError(
            "Unsupported current_calculation. Use 'j_from_rhov', 'esirkepov', or 'GR_direct_deposition'."
        )
    if current_calculation == "esirkepov":
        return "esirkepov"
    if current_calculation == "GR_direct_deposition":
        return "GR_direct"
    return "direct"


def _validate_current_filter_contract(static_config):
    charge_conserving = static_config["current_calculation"] == "esirkepov"
    gr_metric = static_config["solver"] in GR_METRIC_SOLVERS
    if gr_metric and static_config["filter_j"] != "none":
        if static_config.get("metric", "flat_cartesian") not in ("flat_cartesian", "numerical"):
            raise ValueError("Matched GR filtering requires a Cartesian metric")
        if any(static_config.get(key, "periodic") != "periodic"
               for key in ("x_bc", "y_bc", "z_bc", "particle_x_bc", "particle_y_bc", "particle_z_bc")):
            raise ValueError("Matched GR filtering requires periodic field and particle boundaries")
    if charge_conserving and static_config["filter_j"] != "none" and not gr_metric:
        raise ValueError(
            "Esirkepov current filtering is not supported; use filter_j='none'. "
            "Filtering the deposited current destroys the exact discrete "
            "continuity the scheme exists to provide."
        )


def _validate_tiled_yee_configuration(static_config, dynamic_config):
    """
    Keep the first tile-native PIC path tied to the kernels that exist today.
    """

    if static_config["solver"] in GR_METRIC_SOLVERS:
        if static_config["current_calculation"] not in ("GR_direct_deposition", "esirkepov"):
            raise ValueError(
                "GR solvers require current_calculation='GR_direct_deposition' or 'esirkepov'"
            )
        if static_config["particle_pusher"] != "hybrid_boris_geodesic":
            raise ValueError("GR solvers require particle_pusher='hybrid_boris_geodesic'")
    elif static_config["current_calculation"] not in ("j_from_rhov", "esirkepov"):
        raise ValueError("Yee runtime currently supports current_calculation='j_from_rhov' or 'esirkepov'")
    if static_config["solver"] not in GR_METRIC_SOLVERS and static_config["particle_pusher"] not in ("boris", "higuera_cary"):
        raise ValueError("Yee runtime currently supports only particle_pusher='boris' or 'higuera_cary'")
    if static_config["filter_j"] not in ("none", "digital", "bilinear"):
        raise ValueError("Yee runtime currently supports only filter_j='none', filter_j='digital', or 'bilinear'")
    tile_shape = (
        int(static_config["particle_tile_nx"]),
        int(static_config["particle_tile_ny"]),
        int(static_config["particle_tile_nz"]),
    )
    grid_shape = (
        int(dynamic_config["Nx"]),
        int(dynamic_config["Ny"]),
        int(dynamic_config["Nz"]),
    )
    for cells, tile_width in zip(grid_shape, tile_shape):
        if cells % tile_width != 0:
            raise ValueError("Yee runtime requires the shared tile shape to divide Nx/Ny/Nz exactly")


def _validate_static_metric_conducting_widths(static_parameters, grid_shape):
    """
    Static-metric PEC walls need more cells than guard cells on each conducting axis.

    The edge solves and exterior reflections in ``boundary_conditions/pec.py``
    pair each wall with the nodes beside it; on an axis no wider than the halo,
    mirror images reach the opposite wall and the projection is no longer exact.
    """

    if static_parameters.solver not in GR_METRIC_SOLVERS:
        return
    g = int(static_parameters.guard_cells)
    for axis, (bc, cells) in enumerate(zip(static_parameters.boundary_conditions, grid_shape)):
        if bc == BC_CONDUCTING and int(cells) <= g:
            raise ValueError(
                f"static_metric conducting {'xyz'[axis]} boundaries need at least guard_cells + 1 = {g + 1} "
                f"cells along that axis; got N{'xyz'[axis]}={int(cells)}"
            )


_CPU_PARTICLES_PER_LOGICAL_THREAD = 128
_ACCELERATOR_PARTICLE_BATCH_TARGET = 1024


def _available_cpu_threads():
    """Return the logical CPU allocation visible to this process."""

    try:
        cpu_threads = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_threads = os.cpu_count()
    return max(1, int(cpu_threads or 1))


def _resolve_particle_batch_size(
    particles,
    requested_batch_size,
    field_mesh=None,
    *,
    platform=None,
    available_cpu_threads=None,
    local_device_count=None,
):
    """Resolve a static batch size from actual occupancy and backend parallelism.

    ``requested_batch_size`` is None for automatic sizing, or a positive integer
    already validated by ``build_static_parameters``.
    """

    tile_capacity = int(particles.active.shape[-2]) * int(particles.active.shape[-1])
    if tile_capacity == 0:
        return 1, "empty particle storage"

    if requested_batch_size is not None:
        resolved = min(int(requested_batch_size), tile_capacity)
        return resolved, f"explicit request {int(requested_batch_size)}, tile capacity {tile_capacity}"

    # Only the maximum occupancy crosses processes; never fetch the global mask.
    active_per_tile = jnp.count_nonzero(particles.active, axis=(-2, -1))
    max_active_per_tile = int(jnp.max(active_per_tile)) if active_per_tile.size else 0
    tile_count = int(active_per_tile.size)

    if tile_count <= 1:
        resolved = max(1, min(max_active_per_tile, tile_capacity))
        return resolved, f"one tile, {max_active_per_tile} active particles"

    if platform is None:
        if field_mesh is None:
            raise ValueError("field_mesh is required to resolve an automatic multi-tile particle batch size.")
        platform = str(field_mesh.devices.flat[0].platform)

    if platform == "cpu":
        if available_cpu_threads is None:
            available_cpu_threads = _available_cpu_threads()
        if local_device_count is None:
            if field_mesh is None:
                raise ValueError("field_mesh is required to determine the local CPU device count.")
            process_index = int(jax.process_index())
            local_device_count = sum(
                int(device.process_index) == process_index
                for device in field_mesh.devices.flat
            )
        available_cpu_threads = max(1, int(available_cpu_threads))
        local_device_count = max(1, int(local_device_count))
        threads_per_device = max(1, available_cpu_threads // local_device_count)
        compute_target = _CPU_PARTICLES_PER_LOGICAL_THREAD * threads_per_device
        reason = (
            f"cpu, {available_cpu_threads} logical threads / {local_device_count} local devices, "
            f"target {compute_target}, max active tile {max_active_per_tile}"
        )
    else:
        compute_target = _ACCELERATOR_PARTICLE_BATCH_TARGET
        reason = (
            f"{platform}, target {compute_target}, max active tile {max_active_per_tile}"
        )

    resolved = max(1, min(max_active_per_tile, compute_target, tile_capacity))
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        # One static batch shape is required even on differently sized hosts.
        resolved = int(min(multihost_utils.process_allgather(resolved)))
    return resolved, reason


def _apply_pml_field_boundaries(static_config, pml_config):
    """
    PML-active axes use nonwrapping field halos from initialization onward.
    """

    _, pml_x, pml_y, pml_z, _ = pml_config
    for axis, pml_axis_active in zip(("x", "y", "z"), (pml_x, pml_y, pml_z)):
        if pml_axis_active and static_config["boundary_conditions"][axis] == BC_PERIODIC:
            static_config["boundary_conditions"][axis] = BC_CONDUCTING


def _apply_supergaussian_field_boundaries(static_config, supergaussian_config):
    """
    Supergaussian-active axes use nonwrapping field halos from initialization onward.
    """

    _, sg_x, sg_y, sg_z, _ = supergaussian_config
    for axis, sg_axis_active in zip(("x", "y", "z"), (sg_x, sg_y, sg_z)):
        if sg_axis_active and static_config["boundary_conditions"][axis] == BC_PERIODIC:
            static_config["boundary_conditions"][axis] = BC_CONDUCTING


def cartoon_outer_radius(grid):
    """Read the outer face radius from the supplied grid parameters, before defaults."""
    if "x_min" in grid:
        raise ValueError("Spherical Cartoon fixes the first center at dr/2. Omit x_min.")
    if ("x_wind" in grid) == ("x_max" in grid):
        raise ValueError("Spherical Cartoon requires exactly one of x_wind or x_max.")
    radius = grid["x_wind"] if "x_wind" in grid else grid["x_max"]
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Spherical Cartoon requires a finite positive outer radius.")
    return radius


def _resolve_axis_bounds(dynamic_config, axis):
    """
    Resolve one coordinate domain before grid construction.
    """

    wind_key = f"{axis}_wind"
    min_key = f"{axis}_min"
    max_key = f"{axis}_max"

    lower = dynamic_config.get(min_key)
    upper = dynamic_config.get(max_key)
    if (lower is None) != (upper is None):
        raise ValueError(f"Both {min_key} and {max_key} must be provided together.")

    if lower is None:
        width = dynamic_config[wind_key]
        lower = -width / 2
        upper = width / 2
    else:
        width = upper - lower
        if width <= 0:
            raise ValueError(f"{max_key} must be greater than {min_key}.")

    dynamic_config[wind_key] = width
    dynamic_config[min_key] = lower
    dynamic_config[max_key] = upper


def default_parameters():
    """
    Return plotting, static, and dynamic parameter dictionaries.
    """
    plotting_parameters = {
        "plotvelocities": False,
        "plotchargedensity": False,
        "plot_openpmd_particles": False,
        "particle_dump_stride": 1,
        "plot_openpmd_fields": False,
        "plotting_interval": 10,
        "openpmd_field_queue_size": 2,
        "openpmd_particle_queue_size": 2,
        "dump_particles": False,
        "dump_fields": False,
    }

    static_parameters = {
        "name": "Default Simulation",
        "output_dir": os.getcwd(),
        "solver": "electrodynamic_yee",
        "sin_chi": 0.0,
        "dark_mu": 0.0,
        "particle_x_bc": "periodic",
        "particle_y_bc": "periodic",
        "particle_z_bc": "periodic",
        "lapse_deleting": False,
        "lapse_threshold": 0.1,
        "max_punctures": 16,
        "x_bc": "periodic",
        "y_bc": "periodic",
        "z_bc": "periodic",
        "Nt": None,
        "relativistic": True,
        "particle_pusher": "boris",
        "verbose": False,
        "GPUs": False,  # Accepted for input compatibility; JAX selects devices.
        "metric": "flat_cartesian",
        "metric_mass": 1.0,
        "metric_spin": 0.0,
        "cfl": 1.0,
        "ds_per_debye": None,
        "shape_factor": 1,
        "guard_cells": None,
        "electrostatic_schwarz_tol": 1.0e-6,
        "electrostatic_schwarz_max_iterations": 500,
        "electrostatic_local_cg_tol": 1.0e-6,
        "electrostatic_local_cg_max_iterations": 500,
        "particle_tile_nx": None,
        "particle_tile_ny": None,
        "particle_tile_nz": None,
        "particle_tile_capacity_factor": 1.0,
        "particle_batch_size": None,
        "current_calculation": "j_from_rhov",
        "filter_j": "bilinear",
        "supergaussian_active": False,
        "supergaussian_layers": (),
        "gr_work_energy_theorem": False,
        "gr_work_energy_reference": None,
        "metric_backreaction": True,
    }

    dynamic_parameters = {
        "Nx": 30,
        "Ny": 30,
        "Nz": 30,
        "x_wind": 1e-2,
        "y_wind": 1e-2,
        "z_wind": 1e-2,
        "x_min": None,
        "x_max": None,
        "y_min": None,
        "y_max": None,
        "z_min": None,
        "z_max": None,
        "t_wind": 1e-12,
        "dt": None,
        "eps": 8.85418782e-12,
        "mu": 1.25663706e-6,
        "C": 2.99792458e8,
        "kb": 1.380649e-23,
        "alpha": 1.0,
    }

    return plotting_parameters, static_parameters, dynamic_parameters


def build_static_metric_state(static_parameters, dynamic_parameters):
    metric_name = static_parameters.metric
    if metric_name == "flat_cartesian":
        return initialize_flat_cartesian_metric(static_parameters, dynamic_parameters)
    if metric_name == "flat_cylindrical":
        return initialize_flat_cylindrical_metric(static_parameters, dynamic_parameters)
    if metric_name == "flat_spherical":
        return initialize_flat_spherical_metric(static_parameters, dynamic_parameters)
    if metric_name == "kerr_schild_cartesian":
        return initialize_kerr_schild_cartesian_metric(
            static_parameters,
            dynamic_parameters,
            mass=static_parameters.metric_mass,
            spin=static_parameters.metric_spin,
        )
    if metric_name == "kerr_schild_spherical":
        return initialize_kerr_schild_spherical_metric(
            static_parameters,
            dynamic_parameters,
            mass=static_parameters.metric_mass,
            spin=static_parameters.metric_spin,
        )
    raise ValueError(
        "Unsupported static metric. Use 'flat_cartesian', 'flat_cylindrical', "
        "'flat_spherical', 'kerr_schild_cartesian', or 'kerr_schild_spherical'."
    )


def setup_write_dir(static_config, plotting_parameters):
    output_dir = static_config["output_dir"]
    os.makedirs(f"{output_dir}/data", exist_ok=True)


def initialize_simulation(toml_file, *, bssn_state=None, bssn_evolution_parameters=None,
                          field_initializers=None):
    """
    Initialize particles, fields, grids, and the timestep loop from split parameters.
    """

    config = {} if toml_file is None else toml_file
    plotting_parameters, static_config, dynamic_config = default_parameters()

    if toml_file is not None:
        static_config, dynamic_config, plotting_parameters = update_parameters_from_toml(
            toml_file,
            static_config,
            dynamic_config,
            plotting_parameters,
        )

    particle_dump_stride = plotting_parameters["particle_dump_stride"]
    if (isinstance(particle_dump_stride, bool) or not isinstance(particle_dump_stride, Integral)
            or particle_dump_stride < 1):
        raise ValueError("plotting.particle_dump_stride must be a positive integer.")

    print(f"Initializing Simulation: { static_config['name'] }\n")

    solver = static_config["solver"]
    validate_field_solver(solver)
    electrostatic = solver == "electrostatic"
    static_metric = solver == "static_metric"
    dynamic_metric = solver == "dynamic_metric"
    gr_metric = static_metric or dynamic_metric
    dark_matter = solver == "dark_matter_yee"
    distributed = jax.process_count() > 1
    if distributed and not dynamic_metric:
        raise ValueError("Multiprocess initialization currently supports solver='dynamic_metric'")
    if "metric" in config and not dynamic_metric:
        raise ValueError("[metric] initialization requires solver='dynamic_metric'")
    # The radial grid is fixed before the BSSN initial data can be loaded.
    metric_config = config.get("metric", {})
    if not isinstance(metric_config, dict):
        raise ValueError("[metric] must be a TOML table")
    static_config["cartoon"] = metric_config.get("cartoon")
    spherical = static_config["cartoon"] == "spherical"

    if static_metric:
        # Matched GR filtering constrains the metric and every field and particle
        # boundary, so it is opt-in rather than the inherited Yee default. The
        # dynamic_metric block below already does this.
        if ("filter_j" not in config.get("simulation_parameters", {})
                and "filter_j" not in config.get("static_parameters", {})):
            static_config["filter_j"] = "none"
    if static_metric and static_config["filter_j"] != "none":
        for key, block in config.items():
            if key.startswith("particle") and any(block.get(axis + "_bc", "periodic") != "periodic"
                                                  for axis in "xyz"):
                raise ValueError("Matched GR filtering requires periodic particle species boundaries")
    if dynamic_metric:
        # Common-time D/B and particle u seed one consistent PIC history.
        # Legacy history/current files would otherwise be silently discarded.
        for key, block in config.items():
            if key.startswith("previous_field"):
                raise ValueError("dynamic_metric requires common-time D/B; previous_field history is seeded internally")
            if key.startswith("field") and block.get("type") in (6, 7, 8):
                raise ValueError("dynamic_metric seeds current from common-time particles; initial J field files are unsupported")
        # The GR Maxwell/pusher kernels use Gaussian units with c=1.
        for key, value in (("C", 1.0), ("eps", 1.0), ("mu", 1.0), ("kb", 1.0)):
            if key not in config.get("simulation_parameters", {}) and key not in config.get("dynamic_parameters", {}):
                dynamic_config[key] = value
        direct = spherical and not static_config["lapse_deleting"]
        for key, value in (("particle_pusher", "hybrid_boris_geodesic"),
                           ("current_calculation", "GR_direct_deposition" if direct else "esirkepov"), ("filter_j", "none")):
            if key not in config.get("simulation_parameters", {}) and key not in config.get("static_parameters", {}):
                static_config[key] = value
    if spherical:
        supplied = {**config.get("simulation_parameters", {}), **config.get("dynamic_parameters", {})}
        radius = cartoon_outer_radius(supplied)
        dr = radius / dynamic_config["Nx"]
        # Parity fixes the inner face at r=0 and the first C node at dr/2.
        dynamic_config.update(x_wind=radius, x_min=.5*dr, x_max=radius)
        supplied.update(config.get("static_parameters", {}))
        for name, value in (("Ny", 1), ("Nz", 1)):
            if name in supplied and supplied[name] != value:
                raise ValueError("Spherical Cartoon requires Ny=Nz=1")
            dynamic_config[name] = value
        for name, value in (("guard_cells", 4), ("x_bc", "constant"),
                            ("y_bc", "periodic"), ("z_bc", "periodic"),
                            ("particle_x_bc", "absorbing")):
            if name not in supplied:
                static_config[name] = value
        for axis in ("y", "z"):
            if axis + "_min" not in supplied:
                dynamic_config[axis + "_min"] = 0.
                dynamic_config[axis + "_max"] = dr
    print(f"Using boundary conditions: x: {static_config['x_bc']}, y: {static_config['y_bc']}, z: {static_config['z_bc']}\n")
    if dark_matter:
        if any(static_config[axis + "_bc"] not in ("periodic", "conducting") for axis in "xyz"):
            raise ValueError("dark_matter_yee supports periodic or conducting field boundaries")
        if config.get("supergaussian"):
            raise ValueError("dark_matter_yee does not support supergaussian absorbers")
    elif any(key.startswith("dark_field") for key in config):
        raise ValueError("dark_field initial data requires solver='dark_matter_yee'")
    static_config["electrostatic"] = electrostatic

    if not spherical:
        _resolve_axis_bounds(dynamic_config, "x")
    _resolve_axis_bounds(dynamic_config, "y")
    _resolve_axis_bounds(dynamic_config, "z")

    Nx, Ny, Nz = dynamic_config["Nx"], dynamic_config["Ny"], dynamic_config["Nz"]
    x_wind, y_wind, z_wind = dynamic_config["x_wind"], dynamic_config["y_wind"], dynamic_config["z_wind"]
    t_wind = dynamic_config["t_wind"]

    if static_config["particle_tile_nx"] is None:
        static_config["particle_tile_nx"] = int(Nx)
    if static_config["particle_tile_ny"] is None:
        static_config["particle_tile_ny"] = int(Ny)
    if static_config["particle_tile_nz"] is None:
        static_config["particle_tile_nz"] = int(Nz)

    requested_particle_batch_size = static_config.get("particle_batch_size")
    # Particle packing needs a complete StaticParameters value, but automatic
    # sizing depends on the packed active population.  The placeholder is
    # replaced before particles are sharded or timestep kernels are compiled.
    if requested_particle_batch_size is None:
        static_config["particle_batch_size"] = 1
    _validate_current_filter_contract(static_config)

    setup_write_dir(static_config, plotting_parameters)

    dx, dy, dz = x_wind / Nx, y_wind / Ny, z_wind / Nz
    dynamic_config["dx"] = dx
    dynamic_config["dy"] = dy
    dynamic_config["dz"] = dz

    if dark_matter:
        dt = dark_photon_courant_condition(static_config, dynamic_config)
        dynamic_config["dt"] = dt
    elif dynamic_config["dt"] is not None:
        print(f"Using user defined dt: {dynamic_config['dt']}")
        dt = dynamic_config["dt"]
    else:
        dt = courant_condition(static_config["cfl"], dx, dy, dz, SimpleNamespace(**dynamic_config))
        dynamic_config["dt"] = dt

    if static_config["Nt"] is not None:
        Nt = int(static_config["Nt"])
    else:
        Nt = int(t_wind / dt)
    static_config["Nt"] = Nt

    if dynamic_config["dt"] is not None and config.get("static_parameters", {}).get("Nt") is not None:
        t_wind = dt * Nt
        print(f"Adjusting t_wind to {t_wind} based on provided dt and Nt")
        dynamic_config["t_wind"] = t_wind

    static_config["current_deposition"] = _encode_current_calculation(static_config["current_calculation"])
    static_config["current_filter"] = static_config["filter_j"]
    static_config["boundary_conditions"] = {
        "x": _encode_field_bc(static_config["x_bc"]),
        "y": _encode_field_bc(static_config["y_bc"]),
        "z": _encode_field_bc(static_config["z_bc"]),
    }
    static_config["particle_boundary_conditions"] = {
        "x": _encode_particle_bc(static_config["particle_x_bc"]),
        "y": _encode_particle_bc(static_config["particle_y_bc"]),
        "z": _encode_particle_bc(static_config["particle_z_bc"]),
    }

    raw_pml = config.get("pml", [])
    pml_active = bool(raw_pml)
    if pml_active and electrostatic:
        raise ValueError("PML is only supported for the electrodynamic_yee and dark_matter_yee solvers")
    if pml_active and gr_metric:
        raise ValueError("PML is not supported for the GR metric solvers")

    raw_supergaussian = config.get("supergaussian", [])
    supergaussian_active = bool(raw_supergaussian)
    if supergaussian_active and electrostatic:
        raise ValueError("supergaussian is not supported for the electrostatic solver")

    _validate_tiled_yee_configuration(static_config, dynamic_config)

    dynamic_setup = SimpleNamespace(**convert_to_jax_compatible(dynamic_config))
    pml_config = load_pml_from_toml(raw_pml, None, dynamic_setup)
    static_config["pml_active"] = pml_config[0]
    _apply_pml_field_boundaries(static_config, pml_config)
    supergaussian_config = load_supergaussian_from_toml(raw_supergaussian, dynamic_setup)
    static_config["supergaussian_active"] = supergaussian_config[0]
    static_config["supergaussian_layers"] = supergaussian_config[-1]
    _apply_supergaussian_field_boundaries(static_config, supergaussian_config)

    if electrostatic:
        center_grid, vertex_grid = build_collocated_grid(dynamic_setup)
    else:
        center_grid, vertex_grid = build_yee_grid(dynamic_setup)
    # The pusher and direct-current deposition paths use the legacy PyPIC3D
    # convention: "center" is the collocated/base Yee grid, while "vertex" is
    # the staggered grid used for the component offsets.

    dynamic_config["grids"] = {
        "vertex": vertex_grid,
        "center": center_grid,
    }

    static_config["Nx"] = int(Nx)
    static_config["Ny"] = int(Ny)
    static_config["Nz"] = int(Nz)
    static_parameters = build_static_parameters(static_config)
    if gr_metric:
        from PyPIC3D.relativity.filtering import validate_gr_filter

        validate_gr_filter(static_parameters)
    _validate_static_metric_conducting_widths(static_parameters, (int(Nx), int(Ny), int(Nz)))
    # PML and supergaussian layers may have made periodic axes conducting above
    tile_shape = static_parameters.tile_shape
    guard_cells = static_parameters.guard_cells

    grid_dynamic_config = convert_to_jax_compatible({
        key: value for key, value in dynamic_config.items() if key != "grids"
    })
    grid_setup = SimpleNamespace(
        **grid_dynamic_config,
        grids=SimpleNamespace(vertex=vertex_grid, center=center_grid),
    )
    tiled_center_grid, tiled_vertex_grid = build_tiled_yee_grids(static_parameters, grid_setup)
    dynamic_config["grids"]["tiled_center_grid"] = tiled_center_grid
    dynamic_config["grids"]["tiled_vertex_grid"] = tiled_vertex_grid

    dynamic_parameters = build_dynamic_parameters(dynamic_config)
    plotting_parameters = convert_to_jax_compatible(plotting_parameters)
    metric = (
        build_static_metric_state(static_parameters, dynamic_parameters)
        if static_metric
        else None
    )
    if dynamic_metric:
        from PyPIC3D.relativity.bssn_parameters import load_bssn_parameters_from_toml
        from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric

        # The evolution controls are run constants that JAX_BSSN reads concretely,
        # so the loader hands them back on static_parameters.
        static_parameters, bssn = load_bssn_parameters_from_toml(
            config, static_parameters, dynamic_parameters, state=bssn_state,
            evolution_parameters=bssn_evolution_parameters,
        )
        dynamic_parameters = dynamic_parameters._replace(bssn_parameters=bssn)
        metric = build_bssn_metric(bssn.state, static_parameters, dynamic_parameters)

    particles, species_config, particle_species_names, particle_metadata = load_particles_from_toml(
        config,
        static_parameters,
        dynamic_parameters,
    )
    effective_batch_size, batch_size_reason = _resolve_particle_batch_size(
        particles,
        requested_particle_batch_size,
        static_parameters.field_mesh,
    )
    if requested_particle_batch_size is None:
        print(
            f"Using automatic particle_batch_size {effective_batch_size} "
            f"({batch_size_reason})."
        )
    elif effective_batch_size != static_parameters.particle_batch_size:
        print(
            "Reducing particle_batch_size from "
            f"{static_parameters.particle_batch_size} to tile capacity {effective_batch_size}."
        )
    static_parameters = static_parameters._replace(
        particle_batch_size=effective_batch_size,
        collisions=load_collisions_from_toml(config, particle_species_names, species_config.weight),
    )
    particles = particles._replace(key=jax.random.PRNGKey(int(config.get("simulation_parameters", {}).get("seed", 0))))
    particles = shard_tiled_particles(particles, static_parameters)
    # Folding and capture change the saved ensemble. Keep the momenta from before the leapfrog seed.
    common_initial_particles = particles if spherical or (dynamic_metric and static_parameters.lapse_deleting) else None
    if static_metric and static_parameters.lapse_deleting:
        particles = lapse_deleting(particles, metric, static_parameters, dynamic_parameters)
    plotting_parameters = {
        **plotting_parameters,
        "particle_species_names": particle_species_names,
        "particle_species_metadata": particle_metadata,
    }

    # positions and velocities are both at t=0 here (before the leapfrog seed),
    # so the histograms use the stored positions without a half-step shift
    if not distributed and common_initial_particles is None:
        plot_initial_tiled_histograms(
            particles, particle_species_names, dynamic_parameters,
            path=f"{static_parameters.output_dir}/data",
        )

    print_stats(static_parameters, dynamic_parameters)

    if particle_metadata and not spherical:
        plasma_parameters = build_plasma_parameters_dict(static_parameters, dynamic_parameters, particle_metadata[0])
    else:
        plasma_parameters = {}

    if not distributed:
        particle_sanity_check(particles)

    if plotting_parameters["dump_particles"] and common_initial_particles is None:
        write_openpmd_initial_particles(
            particles,
            static_parameters,
            dynamic_parameters,
            static_parameters.output_dir,
            species_config=species_config,
            species_names=particle_species_names,
            metric=metric,
            particle_dump_stride=particle_dump_stride,
        )

    E, B, J, phi, rho = initialize_fields(static_parameters, dynamic_parameters)
    external_fields = (
        tuple(jax.numpy.zeros_like(comp) for comp in E),
        tuple(jax.numpy.zeros_like(comp) for comp in B),
    )

    field_components = [component for field in [E, B, J] for component in field]
    field_components, external_fields = load_external_fields_from_toml(
        field_components,
        external_fields,
        config,
        static_parameters,
        dynamic_parameters,
    )
    E, B, J = field_components[:3], field_components[3:6], field_components[6:9]
    if field_initializers:
        from PyPIC3D.utilities.distributed import tiled_field_from_initializer
        components = list(E) + list(B)
        names = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
        for index, (name, location) in enumerate(zip(names, D_FIELD_LOCATIONS + B_FIELD_LOCATIONS)):
            if name in field_initializers:
                components[index] = tiled_field_from_initializer(
                    field_initializers[name], static_parameters, dynamic_parameters, location=location)
        E, B = components[:3], components[3:]

    static_metric_state = None
    if static_metric:
        # TOML fields are physical contravariant vectors; the solver evolves
        # native densities, so convert once here and refresh the densities.
        static_metric_state = load_previous_fields_from_toml(
            (E, B),
            config,
            static_parameters,
            dynamic_parameters,
        )
        D_previous, B_previous = static_metric_state
        D_previous = refresh_fields(densitize_vector(D_previous, metric.D), static_parameters,
                                    D_FIELD_LOCATIONS, 'D', metric=metric)
        B_previous = refresh_fields(densitize_vector(B_previous, metric.B), static_parameters,
                                    B_FIELD_LOCATIONS, 'B', metric=metric)
        static_metric_state = D_previous, B_previous
        E = refresh_fields(densitize_vector(E, metric.D), static_parameters, D_FIELD_LOCATIONS, 'D', metric=metric)
        B = refresh_fields(densitize_vector(B, metric.B), static_parameters, B_FIELD_LOCATIONS, 'B', metric=metric)
        J = densitize_vector(J, metric.D)
        if static_parameters.current_filter != "none":
            from PyPIC3D.relativity.filtering import filter_gr_grid

            J = tuple(filter_gr_grid(value, static_parameters, dynamic_parameters, tiled=True)
                      for value in J)
    elif solver in ("electrodynamic_yee", "dark_matter_yee"):
        E = apply_tiled_pec_boundary(E, static_parameters)
        E = update_tiled_ghost_cells(E, static_parameters, guard_cells, location=D_FIELD_LOCATIONS)
        B = update_tiled_ghost_cells(B, static_parameters, guard_cells, location=B_FIELD_LOCATIONS)
    else:
        E = update_tiled_ghost_cells(E, static_parameters, num_guard_cells=guard_cells)
        B = update_tiled_ghost_cells(B, static_parameters, num_guard_cells=guard_cells)
    external_E, external_B = external_fields
    if static_metric:
        external_E = refresh_fields(densitize_vector(external_E, metric.D), static_parameters,
                                    D_FIELD_LOCATIONS, 'D', metric=metric)
        external_B = refresh_fields(densitize_vector(external_B, metric.B), static_parameters,
                                    B_FIELD_LOCATIONS, 'B', metric=metric)
        # the time loop adds these to refreshed D/B without refreshing the sum
    else:
        external_E = update_tiled_ghost_cells(external_E, static_parameters, num_guard_cells=guard_cells)
        external_B = update_tiled_ghost_cells(external_B, static_parameters, num_guard_cells=guard_cells)
    external_fields = (external_E, external_B)

    dark_fields = load_dark_fields_from_toml(config, static_parameters, dynamic_parameters) if dark_matter else None
    pml_state = None
    dark_pml = None
    if pml_active:
        pml_profiles = pml_config[4]
        pml_state = initialize_tiled_pml_state(static_parameters, dynamic_parameters, pml_profiles, tile_shape)
        if dark_matter:
            from PyPIC3D.solvers.dark_matter_yee.pml import initialize_dark_pml
            dark_fields, dark_pml = initialize_dark_pml(dark_fields, static_parameters, dynamic_parameters, pml_profiles)
            pml_state = pml_state, dark_pml

    if not gr_metric:
        energies = compute_energy_components(
            particles, E, B, external_fields, static_parameters, dynamic_parameters,
            species_config, dark_fields=dark_fields, dark_pml=dark_pml)
        print_energy("Initial", energies, dark_matter=dark_matter)

    if dark_matter:
        seed_E, seed_B = dark_photon_push_fields(E, B, dark_fields, external_fields, static_parameters, dynamic_parameters, dark_pml)
    elif not gr_metric and not electrostatic:
        seed_E, seed_B = yee_push_fields(E, B, external_fields, static_parameters, dynamic_parameters)
    else:
        seed_E, seed_B = add_external_fields(E, B, external_fields)
    if not dynamic_metric:
        particles = seed_leapfrog_velocity(
            particles, species_config, seed_E, seed_B,
            static_parameters, dynamic_parameters, metric=metric if static_metric else None,
        )
        print("Offset particle velocities to u^(-dt/2) for the leapfrog start")
    # every time loop advances u^{n-1/2} to u^{n+1/2} with the force at x^n, so
    # the run has to begin from a velocity that is half a step behind the
    # positions.  Starting from the configured u(0) leaves an O(dt) error in the
    # initial state and reduces the whole simulation to first order.  This is
    # done after the initial energy report so that report still shows u(0).

    if static_parameters.relativistic:
        print("Relativistic simulation")
    else:
        print("Non-relativistic simulation")
    print(f"Using {static_parameters.particle_pusher} particle pusher")

    if dynamic_metric:
        from PyPIC3D.solvers.GR_yee.time_loop_dynamical_relativity import time_loop_dynamical_relativity
        print(f"Using {solver} BSSN-PIC solver (Gaussian units, c=1)")
        evolve_loop = time_loop_dynamical_relativity
    elif static_metric:
        print(f"Using static_metric solver with {static_parameters.metric} metric")
        evolve_loop = time_loop_static_metric
    elif electrostatic:
        print("Using electrostatic solver")
        evolve_loop = time_loop_electrostatic
    elif dark_matter:
        print("Using dark_matter_yee Maxwell-Proca solver")
        evolve_loop = time_loop_dark_photon
    else:
        print("Using electrodynamic Yee solver")
        evolve_loop = time_loop_electrodynamic

    if static_config["current_calculation"] == "esirkepov":
        print("Using spherical shell Esirkepov current" if spherical else "Using Esirkepov current calculation method")
    elif static_config["current_deposition"] == "GR_direct":
        print(f"Using GR direct current calculation method with filter: {static_config['filter_j']}")
    elif static_config["current_calculation"] == "j_from_rhov":
        print(f"Using J from rhov current calculation method with filter: {static_config['filter_j']}")

    print(f"Using tiled Yee storage with tile shape: {tile_shape}")

    overflow = jnp.asarray(False)
    if dynamic_metric:
        from PyPIC3D.relativity.dynamical_relativity import initialize_dynamical_relativity
        from PyPIC3D.diagnostics.static_metric import print_bssn_constraints

        fields = (E, B, J, rho, phi, external_fields, metric, None, overflow)
        particles, fields, dynamic_parameters = initialize_dynamical_relativity(
            particles, species_config, fields, static_parameters, dynamic_parameters,
        )
        if common_initial_particles is not None:
            # Save survivors with their common-time momenta, before the backward seed.
            if spherical:
                from PyPIC3D.relativity.spherical_symmetry import fold_particles
                common_initial_particles = fold_particles(common_initial_particles)
            common_initial_particles = common_initial_particles._replace(active=particles.active)
            if spherical and particle_metadata:
                from PyPIC3D.utilities.spherical_plasma_quantities import (
                    spherical_plasma_quantities, build_spherical_plasma_parameters_dict,
                )
                n, T, vth = spherical_plasma_quantities(
                    common_initial_particles, species_config, fields[6], static_parameters, dynamic_parameters)
                plasma_parameters = build_spherical_plasma_parameters_dict(
                    common_initial_particles, species_config, dynamic_parameters, n, T, vth)
                for i, metadata in enumerate(particle_metadata):
                    print(f"\nInitializing particle species: {metadata['name']}")
                    print_species_parameters(metadata, dynamic_parameters, n[i], T[i], vth[i], spherical=True)
            if not distributed:
                plot_initial_tiled_histograms(
                    common_initial_particles, particle_species_names, dynamic_parameters,
                    path=f"{static_parameters.output_dir}/data")
            if plotting_parameters["dump_particles"]:
                write_openpmd_initial_particles(
                    common_initial_particles, static_parameters, dynamic_parameters,
                    static_parameters.output_dir, species_config=species_config,
                    species_names=particle_species_names, metric=fields[6],
                    particle_dump_stride=particle_dump_stride)
        print_bssn_constraints("Initial", particles, species_config, fields,
                               static_parameters, dynamic_parameters)
    elif static_metric:
        fields = (E, B, J, rho, phi, external_fields, metric, static_metric_state, overflow)
    elif electrostatic:
        fields = (E, B, J, rho, phi, external_fields, None, overflow)
    elif dark_matter:
        fields = (E, B, J, rho, phi, external_fields, pml_state, dark_fields, overflow)
    else:
        fields = (E, B, J, rho, phi, external_fields, pml_state, overflow)

    field_map = build_field_output_map(
        fields,
        particles,
        species_config,
        static_parameters,
        dynamic_parameters,
        include_fluid_velocity=bool(plotting_parameters["plotvelocities"]),
        include_charge_density=bool(plotting_parameters["plotchargedensity"]),
    )
    plotting_parameters = {
        **plotting_parameters,
        "field_map": field_map,
    }

    if plotting_parameters["dump_fields"]:
        write_openpmd_initial_fields(
            field_map,
            static_parameters,
            dynamic_parameters,
            static_parameters.output_dir,
            filename="initial_fields.h5",
        )

    return (
        evolve_loop,
        particles,
        fields,
        static_parameters,
        dynamic_parameters,
        plotting_parameters,
        plasma_parameters,
        species_config,
    )


def build_tiled_array(static_parameters, dynamic_parameters, dtype=jnp.float64):
    """
    Build one zero-filled tiled field component from the split geometry.
    """

    tile_nx, tile_ny, tile_nz = [int(width) for width in static_parameters.tile_shape]
    Nx = int(dynamic_parameters.Nx)
    Ny = int(dynamic_parameters.Ny)
    Nz = int(dynamic_parameters.Nz)
    g = int(static_parameters.guard_cells)
    ntx = Nx // tile_nx
    nty = Ny // tile_ny
    ntz = Nz // tile_nz
    tiled_shape = (ntx, nty, ntz, tile_nx + 2 * g, tile_ny + 2 * g, tile_nz + 2 * g)
    import numpy as np
    from jax.sharding import NamedSharding
    from PyPIC3D.boundary_conditions.ghost_cells import SCALAR_TILE_SPEC
    sharding = NamedSharding(static_parameters.field_mesh, SCALAR_TILE_SPEC)
    return jax.make_array_from_callback(
        tiled_shape, sharding,
        lambda index: np.zeros(tuple((part.stop if part.stop is not None else n)
                                    - (part.start or 0) for part, n in zip(index, tiled_shape)), dtype=dtype),
        dtype=dtype)


def initialize_fields(static_parameters, dynamic_parameters):
    """
    Initialize tiled electric, magnetic, current, potential, and charge arrays.
    """

    Ex = build_tiled_array(static_parameters, dynamic_parameters)
    Ey = build_tiled_array(static_parameters, dynamic_parameters)
    Ez = build_tiled_array(static_parameters, dynamic_parameters)

    Bx = build_tiled_array(static_parameters, dynamic_parameters)
    By = build_tiled_array(static_parameters, dynamic_parameters)
    Bz = build_tiled_array(static_parameters, dynamic_parameters)

    Jx = build_tiled_array(static_parameters, dynamic_parameters)
    Jy = build_tiled_array(static_parameters, dynamic_parameters)
    Jz = build_tiled_array(static_parameters, dynamic_parameters)

    phi = build_tiled_array(static_parameters, dynamic_parameters)
    rho = build_tiled_array(static_parameters, dynamic_parameters)

    return (Ex, Ey, Ez), (Bx, By, Bz), (Jx, Jy, Jz), phi, rho
