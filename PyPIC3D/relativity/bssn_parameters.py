"""Numerical-relativity state carried by the dynamical PIC parameters."""

from typing import NamedTuple
from inspect import signature
import math
from numbers import Integral, Real

import jax
import jax.numpy as jnp

from JAX_BSSN.bssn.variables import BSSNParameters as BSSNEvolutionParameters
from JAX_BSSN.bssn.variables import BSSNVariables


class BSSNParameters(NamedTuple):
    """Evolved geometry, NR controls, and coordinate time.

    There is no coupling constant. PyPIC3D and JAX_BSSN share one Cartesian
    chart and one geometrized Gaussian unit system, so matter projections are
    handed over unscaled; ``static_parameters.metric_backreaction`` turns them
    off instead of scaling them.
    """

    state: object
    time: object
    punctures: object = None
    escaped_charge: object = 0.0


BSSN_FACE_NAMES = ("xl_bc", "xr_bc", "yl_bc", "yr_bc", "zl_bc", "zr_bc")


def _face_code(name, value):
    """Normalize one [metric] face entry to the JAX_BSSN code 0 or 1."""
    if isinstance(value, str) and value in ("periodic", "sommerfeld"):
        return {"periodic": 0, "sommerfeld": 1}[value]
    if isinstance(value, Integral) and not isinstance(value, bool) and value in (0, 1):
        return int(value)
    raise ValueError(f"[metric] {name} must be 'periodic', 'sommerfeld', 0, or 1")


def load_bssn_parameters_from_toml(config, static_parameters, dynamic_parameters,
                                  *, state=None, evolution_parameters=None):
    """Read native ``[metric]`` initial arrays and gauge/evolution controls.

    Every omitted or literal-false state entry creates a zero array. Files
    contain global C-node arrays without guards, with tensor components first.
    The conformal factor is W, so physical gamma_ij = gamma_tilde_ij / W**2.
    No state projection, field densitization, or leapfrog seeding occurs here.

    With no ``[metric]`` table or only a ``cartoon`` key, preserve the flat
    default, ``[bssn_parameters]`` table, and Python overrides.

    Returns ``(static_parameters, bssn)``: the evolution controls are run
    constants that JAX_BSSN reads concretely, so they ride on the static
    parameters rather than through jit as traced leaves.
    """
    metric_config = config.get("metric", {})
    if not isinstance(metric_config, dict):
        raise ValueError("[metric] must be a TOML table")
    if metric_config.get("cartoon", static_parameters.cartoon) != static_parameters.cartoon:
        raise ValueError("[metric] cartoon must match the initialized grid")

    # Geometry alone does not supply initial data or override a Python state.
    if "metric" not in config or metric_config.keys() == {"cartoon"}:
        legacy = dict(config.get("bssn_parameters", {}))
        time = legacy.pop("time", 0.0)
        return build_bssn_parameters(
            static_parameters, dynamic_parameters, state=state,
            evolution_parameters=(legacy if evolution_parameters is None else evolution_parameters),
            time=time,
        )

    if "bssn_parameters" in config or state is not None or evolution_parameters is not None:
        raise ValueError("[metric] cannot be combined with [bssn_parameters], bssn_state, "
                         "or bssn_evolution_parameters; use one initialization source")

    state_names = BSSNVariables._fields
    boundary_names = BSSN_FACE_NAMES
    numeric_names = ("time", "eta", "kappa", "nu", "g", "mad_q")
    derived_names = {"dx", "dt", "x_min", "y_min", "z_min"}
    forbidden = set(metric_config) & derived_names
    if forbidden:
        raise ValueError(f"[metric] {', '.join(sorted(forbidden))} are derived from the PIC grid and timestep")
    allowed = set(state_names + boundary_names + numeric_names + ("gauge", "zero_shift", "cartoon"))
    unknown = set(metric_config) - allowed
    if unknown:
        raise ValueError(f"Unknown [metric] keys: {', '.join(sorted(unknown))}")

    controls = {}
    for name in numeric_names:
        if name in metric_config:
            value = metric_config[name]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"[metric] {name} must be a finite real number")
            controls[name] = value
    if "gauge" in metric_config:
        gauge = metric_config["gauge"]
        gauge_codes = {"harmonic": 0, "1+log": 1, "cosmological": 2}
        if not isinstance(gauge, str) or gauge not in gauge_codes:
            raise ValueError("[metric] gauge must be 'harmonic', '1+log', or 'cosmological'")
        controls["gauge"] = gauge_codes[gauge]
    if "zero_shift" in metric_config:
        if not isinstance(metric_config["zero_shift"], bool):
            raise ValueError("[metric] zero_shift must be a boolean")
        # JAX_BSSN freezes the supplied shift; it does not replace it by zero.
        controls["zero_shift"] = int(metric_config["zero_shift"])
    for name in boundary_names:
        if name not in metric_config:
            continue
        controls[name] = _face_code(name, metric_config[name])

    time = controls.pop("time", 0.0)
    if static_parameters.field_mesh.size > 1:
        # Each process reads only its addressable tiles from native files.
        sources = {name: metric_config.get(name, False) for name in state_names}
        for name, value in sources.items():
            if value is not False and not isinstance(value, str):
                raise ValueError(f"[metric] {name} must be an initialization filename or literal false")
        static_parameters, parameters = build_bssn_parameters(
            static_parameters, dynamic_parameters, state=sources,
            evolution_parameters=controls, time=time)
        state = parameters.state
        from JAX_BSSN.parallel import map_tiled, owned_mask
        from PyPIC3D.relativity.dynamical_relativity import bssn_tile_layout
        mask = map_tiled(lambda value, params: owned_mask(value.shape, params),
                         state.conformal_factor, static_parameters.bssn_evolution_parameters,
                         bssn_tile_layout(static_parameters))
        if not all(bool(jnp.all(jnp.where(mask, jnp.isfinite(v), True))) for v in state):
            raise ValueError("[metric] initial geometry must contain finite values")
        if not bool(jnp.all(jnp.where(mask, state.conformal_factor > 0, True))):
            raise ValueError("[metric] conformal_factor must contain positive W")
        gamma = jnp.moveaxis(state.conformal_metric, (0, 1), (-2, -1))
        symmetric = jnp.isclose(gamma, jnp.swapaxes(gamma, -2, -1), rtol=1.e-12, atol=1.e-12)
        if not bool(jnp.all(jnp.where(mask[..., None, None], symmetric, True))):
            raise ValueError("[metric] conformal_metric must be symmetric")
        if not bool(jnp.all(jnp.where(mask[..., None], jnp.linalg.eigvalsh(gamma) > 0, True))):
            raise ValueError("[metric] conformal_metric must be positive definite")
        return static_parameters, parameters

    # Keep the established serial global-array input contract.

    static_parameters, parameters = build_bssn_parameters(
        static_parameters, dynamic_parameters,
        evolution_parameters=controls, time=time,
    )
    spherical = static_parameters.cartoon == "spherical"
    values = []
    for name, template in zip(state_names, parameters.state):
        shape = template.shape[:-3] + (template.shape[-3] - 4, 1, 1) if spherical else template.shape
        path = metric_config.get(name, False)
        if path is False:
            value = jnp.zeros(shape, dtype=jnp.float64)
        elif isinstance(path, str):
            value = jnp.load(path, allow_pickle=False)
            if not hasattr(value, "dtype") or not jnp.issubdtype(value.dtype, jnp.number) or jnp.iscomplexobj(value):
                raise ValueError(f"[metric] {name} must contain a real numeric array")
            if value.shape != shape:
                raise ValueError(f"[metric] {name} has shape {value.shape}; expected {shape} "
                                 "on global C nodes without guards")
            value = jnp.asarray(value, dtype=jnp.float64)
        else:
            raise ValueError(f"[metric] {name} must be an initialization filename or literal false")
        if not bool(jnp.all(jnp.isfinite(value))):
            raise ValueError(f"[metric] {name} must contain finite values")
        if spherical:
            from PyPIC3D.relativity.spherical_symmetry import compact_field
            value = compact_field(value[..., :, 0, 0])
        values.append(value)
    state = BSSNVariables(*values)

    # Zero defaults are literal data, not requests for identity/one fallbacks.
    # Check the geometry before determinant normalization and inversion can
    # obscure an omitted geometry file with floors or NaNs.
    if not bool(jnp.all(state.conformal_factor > 0)):
        raise ValueError("[metric] conformal_factor must contain positive W; omitted/false creates zeros")
    gamma = jnp.moveaxis(state.conformal_metric, (0, 1), (-2, -1))
    if not bool(jnp.allclose(gamma, jnp.swapaxes(gamma, -2, -1), rtol=1.e-12, atol=1.e-12)):
        raise ValueError("[metric] conformal_metric must be symmetric")
    if not bool(jnp.all(jnp.linalg.eigvalsh(gamma) > 0)):
        raise ValueError("[metric] conformal_metric must be positive definite; omitted/false creates zeros")
    return static_parameters, parameters._replace(state=state)


def build_bssn_parameters(static_parameters, dynamic_parameters, *, state=None,
                          evolution_parameters=None, time=0.0, tiled=None):
    """Build flat initial geometry unless the caller supplies BSSN variables.

    Tiled geometry shares the PIC device mesh and owned C nodes. BSSN has
    one spatial spacing; unresolved periodic axes need not share it.
    The default flat state is not a matter constraint solve.
    """
    tile_counts = dynamic_parameters.grids.tiled_center_grid[0].shape[:3]
    spherical = static_parameters.cartoon == "spherical"
    shape = tuple(count * width + (bc == 1) for count, width, bc in zip(
        tile_counts, static_parameters.tile_shape, static_parameters.boundary_conditions))
    if spherical:
        if static_parameters.field_mesh.size != 1 or tuple(tile_counts) != (1, 1, 1) or shape[1:] != (1, 1):
            raise ValueError("Spherical Cartoon requires one device and Nx x 1 x 1 physical cells")
        if static_parameters.shape_factor not in (1, 2):
            raise ValueError("Spherical Cartoon supports linear or quadratic particle shapes")
        if static_parameters.guard_cells != 4:
            raise ValueError("Spherical Cartoon requires four PIC support guards")
        if static_parameters.current_deposition not in ("direct", "GR_direct", "esirkepov") or static_parameters.current_filter != "none":
            raise ValueError("Cartoon requires unfiltered direct or esirkepov current")
        if static_parameters.boundary_conditions != (3, 0, 0):
            raise ValueError("Spherical Cartoon uses constant outer x and periodic support y/z field codes")
        if static_parameters.particle_boundary_conditions != (2, 0, 0):
            raise ValueError("Spherical Cartoon requires an absorbing outer x particle boundary and periodic support codes")
        if static_parameters.supergaussian_active or static_parameters.gr_work_energy_theorem:
            raise ValueError("Cartoon currently excludes absorbers and Cartesian work-energy budgets")
        shape = (shape[0] + 4, 1, 1)
        first = tuple(float(axis[1]) for axis in dynamic_parameters.grids.center)
        dx = float(dynamic_parameters.dx)
        if any(abs(a - b) > 1.e-12 * dx for a, b in zip(first, (.5*dx, 0., 0.))):
            raise ValueError("Spherical PIC C nodes must start at (dx/2, 0, 0)")
        if any(abs(float(h) - dx) > 1.e-12 * dx for h in (dynamic_parameters.dy, dynamic_parameters.dz)):
            raise ValueError("Cartoon support spacing must equal the radial spacing")
    spacings = (dynamic_parameters.dx, dynamic_parameters.dy, dynamic_parameters.dz)
    active_spacings = [float(spacing) for spacing, size in zip(spacings, shape) if size > 1]
    dx = active_spacings[0] if active_spacings else float(dynamic_parameters.dx)
    if any(abs(spacing - dx) > 1.e-12 * abs(dx) for spacing in active_spacings):
        raise ValueError("BSSN requires equal spacing on all resolved Cartesian axes")
    if any(float(value) != 1.0 for value in (dynamic_parameters.C, dynamic_parameters.eps, dynamic_parameters.mu)):
        raise ValueError("Dynamical relativity requires normalized C=1, eps=1, mu=1")
    tiled = static_parameters.field_mesh.size > 1 if tiled is None else tiled
    if not jax.config.x64_enabled:
        raise ValueError("Dynamical relativity requires jax_enable_x64=True")

    if evolution_parameters is None or isinstance(evolution_parameters, dict):
        overrides = {} if evolution_parameters is None else evolution_parameters
        origins = tuple(axis[1] for axis in dynamic_parameters.grids.center)
        evolution_parameters = BSSNEvolutionParameters(
            dx=dx, dt=dynamic_parameters.dt, zero_shift=1, gauge=0,
            x_min=origins[0], y_min=origins[1], z_min=origins[2])
        if spherical:
            evolution_parameters = evolution_parameters._replace(
                x_min=-3.5*dx, y_min=-4*dx, z_min=-4*dx, xr_bc=1)
        evolution_parameters = evolution_parameters._replace(**overrides)
    if evolution_parameters.gauge == 2:
        from JAX_BSSN.evolution.time_evolve import compute_bssn_rhs_with_matter

        # Before the stage-mean API, JAX_BSSN evolved every nonzero gauge as 1+log.
        if "mean_K" not in signature(compute_bssn_rhs_with_matter).parameters:
            raise ValueError("Cosmological slicing requires an updated JAX_BSSN with gauge 2 support")
    if abs(float(evolution_parameters.dx) - dx) > 1.e-12 * abs(dx):
        raise ValueError("BSSN and PIC spatial spacings must agree")
    if float(evolution_parameters.dt) != float(dynamic_parameters.dt):
        raise ValueError("BSSN and PIC macro timesteps must agree")
    if static_parameters.current_filter != "none":
        from PyPIC3D.relativity.filtering import validate_gr_filter

        validate_gr_filter(static_parameters)
        if any(int(getattr(evolution_parameters, name)) != 0
               for name in ("xl_bc", "xr_bc", "yl_bc", "yr_bc", "zl_bc", "zr_bc")):
            raise ValueError("Matched GR filtering requires all six BSSN boundaries to be periodic")

    # Native Python scalars, the inverse of an asarray sweep: these are run
    # constants carried on static_parameters, JAX_BSSN reads several of them with
    # int()/float(), and an array leaf would make StaticParameters unhashable and
    # so unusable as a static jit argument.
    evolution_parameters = jax.tree.map(
        lambda value: value.item() if hasattr(value, "item") else value,
        evolution_parameters)
    if tiled:
        from JAX_BSSN.parallel import initialize_tiled_bssn
        from PyPIC3D.relativity.dynamical_relativity import bssn_tile_layout

        layout = bssn_tile_layout(static_parameters)
        if not hasattr(state, "conformal_factor") or state.conformal_factor.ndim != 6:
            state = initialize_tiled_bssn(state, evolution_parameters, layout)
        else:
            expected = tuple(tile_counts) + tuple(width + 2 * layout["guard_cells"]
                                                  for width in static_parameters.tile_shape)
            if state.conformal_factor.shape != expected:
                raise ValueError("Tiled BSSN state must match the shared PIC tiles and geometry guard depth")
    else:
        if state is None:
            zero = jnp.zeros(shape, dtype=jnp.float64)
            identity = jnp.broadcast_to(jnp.eye(3)[:, :, None, None, None], (3, 3) + shape)
            state = BSSNVariables(identity, jnp.ones_like(zero), jnp.zeros_like(identity),
                                  zero, jnp.zeros((3,) + shape), jnp.ones_like(zero),
                                  jnp.zeros((3,) + shape))
        elif state.conformal_factor.shape != shape:
            raise ValueError("BSSN state must match the physical PIC center-node allocation")

    if spherical:
        from JAX_BSSN.cartoon.spherical_symmetry.reconstruction import validate_cartoon_grid
        validate_cartoon_grid(state, evolution_parameters)

    static_parameters = static_parameters._replace(
        bssn_evolution_parameters=evolution_parameters)
    zero_charge = jnp.zeros((), dtype=state.lapse.dtype)
    return static_parameters, BSSNParameters(state, jnp.asarray(time), escaped_charge=zero_charge)
