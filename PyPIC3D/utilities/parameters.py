from PyPIC3D.relativity.core import GR_METRIC_SOLVERS
import math
import jax.numpy as jnp
from numbers import Integral
from typing import NamedTuple, Optional

from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh


class GridParameters(NamedTuple):
    vertex: tuple
    center: tuple
    tiled_vertex_grid: tuple
    tiled_center_grid: tuple


class StaticParameters(NamedTuple):
    name: str
    output_dir: str
    Nt: int
    verbose: bool
    solver: str
    electrostatic: bool
    relativistic: bool
    particle_pusher: str
    current_deposition: str
    current_filter: str
    metric: str
    metric_mass: float
    metric_spin: float
    shape_factor: int
    guard_cells: int
    tile_shape: tuple
    electrostatic_schwarz_tol: float
    electrostatic_schwarz_max_iterations: int
    electrostatic_local_cg_tol: float
    electrostatic_local_cg_max_iterations: int
    particle_tile_capacity_factor: float
    particle_batch_size: int
    pml_active: bool
    supergaussian_active: bool
    supergaussian_layers: tuple
    boundary_conditions: tuple
    particle_boundary_conditions: tuple
    field_mesh: object
    horizon_field_cells: int = 0
    sin_chi: float = 0.0
    dark_mu: float = 0.0
    gr_work_energy_theorem: bool = False
    gr_work_energy_reference: object = None
    metric_backreaction: bool = True
    cartoon: Optional[str] = None
    lapse_deleting: bool = False
    lapse_threshold: float = 0.1
    max_punctures: int = 16
    collisions: tuple = ()
    bssn_evolution_parameters: object = None
    # JAX_BSSN's own BSSNParameters: every field is a run constant, and JAX_BSSN
    # reads several of them with int()/float() to key its cached halo operator.
    # Held static so they stay native Python scalars; jit turns every leaf of a
    # dynamic argument into a tracer regardless of how it was stored.


class DynamicParameters(NamedTuple):
    dt: jnp.ndarray
    dx: jnp.ndarray
    dy: jnp.ndarray
    dz: jnp.ndarray
    Nx: jnp.ndarray
    Ny: jnp.ndarray
    Nz: jnp.ndarray
    x_wind: jnp.ndarray
    y_wind: jnp.ndarray
    z_wind: jnp.ndarray
    C: jnp.ndarray
    eps: jnp.ndarray
    mu: jnp.ndarray
    kb: jnp.ndarray
    alpha: jnp.ndarray
    grids: GridParameters
    bssn_parameters: object = None
    work_energy_tracker: object = None


def _axis_tuple(axis_values):
    if isinstance(axis_values, tuple):
        return tuple(int(value) for value in axis_values)
    return (
        int(axis_values["x"]),
        int(axis_values["y"]),
        int(axis_values["z"]),
    )


def validate_dark_parameters(sin_chi, dark_mu):
    """Validate the dimensionless mixing and inverse-length Proca mass."""
    if not math.isfinite(float(sin_chi)) or abs(float(sin_chi)) > 1:
        raise ValueError("sin_chi must be finite and between -1 and 1")
    if not math.isfinite(float(dark_mu)) or float(dark_mu) < 0:
        raise ValueError("dark_mu must be a finite nonnegative inverse length")


def build_static_parameters(static_config):
    """
    Collect compile-time PIC choices for the timestep kernels.

    These values select numerical branches, tile layout, and boundary behavior.
    They are intended to be closed over by a jitted driver or passed through
    non-jitted Python dispatch, not traced as dynamic arrays.
    """

    static_config = dict(static_config)
    particle_bc = _axis_tuple(static_config.get("particle_boundary_conditions", (0, 0, 0)))
    if any(code not in (0, 1, 2) for code in particle_bc):
        raise ValueError("Particle boundary codes must be periodic (0), reflecting (1), or absorbing (2)")
    if static_config.get("lapse_deleting", False) and static_config.get("solver") not in GR_METRIC_SOLVERS:
        raise ValueError("lapse_deleting requires a GR metric solver")
    lapse_threshold = static_config.get("lapse_threshold", 0.1)
    if (isinstance(lapse_threshold, bool) or not math.isfinite(float(lapse_threshold))
            or float(lapse_threshold) <= 0):
        raise ValueError("lapse_threshold must be finite and positive")
    max_punctures = static_config.get("max_punctures", 16)
    if isinstance(max_punctures, bool) or not isinstance(max_punctures, Integral) or max_punctures < 1:
        raise ValueError("max_punctures must be a positive integer")
    cartoon = static_config.get("cartoon")
    if cartoon not in (None, "spherical"):
        raise ValueError("[metric] cartoon must be 'spherical' or omitted")
    if cartoon == "spherical":
        if static_config.get("solver") != "dynamic_metric":
            raise ValueError("Spherical Cartoon requires solver='dynamic_metric'")
        max_punctures = 1
    if static_config.get("gr_work_energy_theorem", False) and static_config.get("solver") != "dynamic_metric":
        raise ValueError("GR work-energy theorem requires solver='dynamic_metric'")
    energy_reference = static_config.get("gr_work_energy_reference")
    if energy_reference is not None and (
            isinstance(energy_reference, bool) or not math.isfinite(float(energy_reference))
            or float(energy_reference) <= 0):
        raise ValueError("gr_work_energy_reference must be finite and positive")
    validate_dark_parameters(static_config.get("sin_chi", 0.0), static_config.get("dark_mu", 0.0))
    if static_config.get("solver") == "dark_matter_yee":
        if any(bc not in (0, 1) for bc in _axis_tuple(static_config["boundary_conditions"])):
            raise ValueError("dark_matter_yee supports periodic or conducting field boundaries")
        if static_config.get("supergaussian_active"):
            raise ValueError("dark_matter_yee does not support supergaussian absorbers")
    horizon_cells = static_config.get('horizon_field_cells', 0)
    if isinstance(horizon_cells, bool) or not isinstance(horizon_cells, Integral) or horizon_cells < 0:
        raise ValueError('horizon_field_cells must be a nonnegative integer')
    if horizon_cells and (static_config.get('solver') != 'static_metric'
                          or static_config.get('metric') != 'kerr_schild_spherical'):
        raise ValueError('Horizon field layers require the spherical Kerr-Schild solver')
    hybrid = (static_config.get("solver") in GR_METRIC_SOLVERS or
              static_config.get("particle_pusher") == "hybrid_boris_geodesic")
    if static_config.get("guard_cells") is None:
        static_config["guard_cells"] = 3 if hybrid else 2
    guard_cells = int(static_config["guard_cells"])
    if guard_cells < 1:
        raise ValueError("Tiled fields require at least one guard cell.")
    if hybrid and guard_cells < 3:
        raise ValueError("Hybrid Hermite particle metrics require guard_cells >= 3")
    if "tile_shape" in static_config:
        tile_shape = tuple(int(width) for width in static_config["tile_shape"])
    else:
        tile_shape = (
            int(static_config["particle_tile_nx"]),
            int(static_config["particle_tile_ny"]),
            int(static_config["particle_tile_nz"]),
        )
    particle_batch_size = static_config.get("particle_batch_size", 1)
    if (isinstance(particle_batch_size, bool) or not isinstance(particle_batch_size, Integral)
            or particle_batch_size <= 0):
        raise ValueError("particle_batch_size must be a positive integer.")

    field_mesh = static_config.get("field_mesh")
    if field_mesh is None:
        tile_grid_shape = (
            int(static_config["Nx"]) // tile_shape[0],
            int(static_config["Ny"]) // tile_shape[1],
            int(static_config["Nz"]) // tile_shape[2],
        )
        field_mesh = make_field_mesh(tile_grid_shape)

    return StaticParameters(
        name=static_config.get("name", "Default Simulation"),
        output_dir=static_config.get("output_dir", "."),
        Nt=int(static_config.get("Nt", 0)),
        verbose=bool(static_config.get("verbose", False)),
        solver=static_config.get("solver", "electrodynamic_yee"),
        electrostatic=bool(static_config.get("electrostatic", False)),
        relativistic=bool(static_config.get("relativistic", True)),
        particle_pusher=static_config.get("particle_pusher", "boris"),
        current_deposition=static_config.get("current_deposition", "direct"),
        current_filter=static_config.get("current_filter", "none"),
        metric=static_config.get("metric", "flat_cartesian"),
        metric_mass=float(static_config.get("metric_mass", 1.0)),
        metric_spin=float(static_config.get("metric_spin", 0.0)),
        shape_factor=int(static_config["shape_factor"]),
        guard_cells=guard_cells,
        tile_shape=tile_shape,
        electrostatic_schwarz_tol=float(static_config.get("electrostatic_schwarz_tol", 1.0e-6)),
        electrostatic_schwarz_max_iterations=int(static_config.get("electrostatic_schwarz_max_iterations", 500)),
        electrostatic_local_cg_tol=float(static_config.get("electrostatic_local_cg_tol", 1.0e-6)),
        electrostatic_local_cg_max_iterations=int(static_config.get("electrostatic_local_cg_max_iterations", 500)),
        particle_tile_capacity_factor=float(static_config.get("particle_tile_capacity_factor", 1.0)),
        particle_batch_size=int(particle_batch_size),
        pml_active=bool(static_config.get("pml_active", False)),
        supergaussian_active=bool(static_config.get("supergaussian_active", False)),
        supergaussian_layers=tuple(static_config.get("supergaussian_layers", ())),
        boundary_conditions=_axis_tuple(static_config["boundary_conditions"]),
        particle_boundary_conditions=particle_bc,
        field_mesh=field_mesh,
        horizon_field_cells=int(horizon_cells),
        sin_chi=float(static_config.get("sin_chi", 0.0)),
        dark_mu=float(static_config.get("dark_mu", 0.0)),
        gr_work_energy_theorem=bool(static_config.get("gr_work_energy_theorem", False)),
        gr_work_energy_reference=None if energy_reference is None else float(energy_reference),
        cartoon=cartoon,
        metric_backreaction=bool(static_config.get("metric_backreaction", True)),
        lapse_deleting=bool(static_config.get("lapse_deleting", False)),
        lapse_threshold=float(lapse_threshold),
        max_punctures=int(max_punctures),
    )


def build_dynamic_parameters(dynamic_config, extra_dynamic_config=None):
    """
    Collect scalar/grid data that can move through JAX as a PyTree.
    """

    if extra_dynamic_config is None:
        extra_dynamic_config = {}

    grids = dynamic_config["grids"]
    if hasattr(grids, "_asdict"):
        grids = grids._asdict()
    grids = GridParameters(
        vertex=grids["vertex"],
        center=grids["center"],
        tiled_vertex_grid=grids["tiled_vertex_grid"],
        tiled_center_grid=grids["tiled_center_grid"],
    )

    return DynamicParameters(
        dt=jnp.asarray(dynamic_config["dt"]),
        dx=jnp.asarray(dynamic_config["dx"]),
        dy=jnp.asarray(dynamic_config["dy"]),
        dz=jnp.asarray(dynamic_config["dz"]),
        Nx=jnp.asarray(dynamic_config["Nx"]),
        Ny=jnp.asarray(dynamic_config["Ny"]),
        Nz=jnp.asarray(dynamic_config["Nz"]),
        x_wind=jnp.asarray(dynamic_config["x_wind"]),
        y_wind=jnp.asarray(dynamic_config["y_wind"]),
        z_wind=jnp.asarray(dynamic_config["z_wind"]),
        C=jnp.asarray(dynamic_config.get("C", extra_dynamic_config.get("C", 1.0))),
        eps=jnp.asarray(dynamic_config.get("eps", extra_dynamic_config.get("eps", 1.0))),
        mu=jnp.asarray(dynamic_config.get("mu", extra_dynamic_config.get("mu", 1.0))),
        kb=jnp.asarray(dynamic_config.get("kb", extra_dynamic_config.get("kb", 1.0))),
        alpha=jnp.asarray(dynamic_config.get("alpha", extra_dynamic_config.get("alpha", 1.0))),
        grids=grids,
        bssn_parameters=dynamic_config.get("bssn_parameters"),
        work_energy_tracker=dynamic_config.get("work_energy_tracker"),
    )


def _output_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return tuple(_output_value(entry) for entry in value)
    if isinstance(value, list):
        return [_output_value(entry) for entry in value]
    if isinstance(value, dict):
        return {key: _output_value(entry) for key, entry in value.items()}
    return value


def static_parameters_for_output(static_parameters):
    skip = {"field_mesh", "collisions", "bssn_evolution_parameters"}
    static_items = static_parameters._asdict()
    if static_parameters.solver in GR_METRIC_SOLVERS:
        from PyPIC3D.relativity.interpolate_metric import RECONSTRUCTION
        static_items["particle_metric_reconstruction"] = RECONSTRUCTION
    result = {
        key: _output_value(value)
        for key, value in static_items.items()
        if key not in skip
    }
    if static_parameters.bssn_evolution_parameters is not None:
        result["bssn_evolution_parameters"] = {
            key: _output_value(value) for key, value
            in static_parameters.bssn_evolution_parameters._asdict().items()
        }
    return result


def dynamic_parameters_for_output(dynamic_parameters):
    skip = {"grids", "bssn_parameters", "work_energy_tracker"}
    dynamic_items = dynamic_parameters._asdict()
    result = {
        key: _output_value(value)
        for key, value in dynamic_items.items()
        if key not in skip
    }
    if dynamic_parameters.bssn_parameters is not None:
        bssn = dynamic_parameters.bssn_parameters
        result["bssn_parameters"] = {
            "time": _output_value(bssn.time),
            "units": "geometrized Gaussian, G=c=1",
        }
    return result
