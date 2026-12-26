"""BSSN geometry exchange and time levels for the dynamical PIC solver."""

import jax
import jax.numpy as jnp

from JAX_BSSN.bssn.geometry import W_FLOOR_VALUE
from JAX_BSSN.evolution.time_evolve import enforce_algebraic_constraints
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_ABSORBING, BC_CONSTANT, BC_PERIODIC
from PyPIC3D.boundary_conditions.staggered import refresh_fields
from PyPIC3D.deposition.GR_direct_deposition import GR_direct_deposition
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.relativity.filtering import filter_gr_grid
from PyPIC3D.pusher.hybrid_boris_geodesic import hybrid_boris_geodesic_push
from PyPIC3D.relativity.core import Metric, YeeMetric, D_FIELD_LOCATIONS, B_FIELD_LOCATIONS
from PyPIC3D.relativity.field_interpolation import location_interpolate
from PyPIC3D.relativity.field_state import densitize_vector
from PyPIC3D.solvers.GR_yee.curved_maxwell import (
    compute_covariant_E, compute_covariant_H, update_D, update_B,
)
from PyPIC3D.utilities.field_helpers import add_external_fields


def bssn_tile_layout(static_parameters):
    """Share PIC ownership and devices, with enough halo for C-to-Yee transfer."""
    from JAX_BSSN.parallel import TileLayout

    endpoints = tuple(bc == 1 for bc in static_parameters.boundary_conditions)
    # An owned upper endpoint occupies one of the nominal upper ghost slots.
    guard = max(4 + int(any(endpoints)), static_parameters.guard_cells + 1)
    # A layout is the cache key of the halo sweep, so every field must be hashable.
    return TileLayout(mesh=static_parameters.field_mesh,
                      tile_shape=tuple(static_parameters.tile_shape),
                      guard_cells=guard, upper_endpoints=endpoints)


def resize_bssn_halos(values, static_parameters, dynamic_parameters, *, exterior="linear",
                      boundary_conditions=None):
    """Retain owned C samples and exchange their BSSN-depth halos locally."""
    from JAX_BSSN.parallel import refresh_tiled_field

    layout = bssn_tile_layout(static_parameters)
    old_guard = (values.shape[-3] - static_parameters.tile_shape[0]) // 2
    difference = layout.guard_cells - old_guard
    if difference > 0:
        values = jnp.pad(values, ((0, 0),) * (values.ndim - 3) + ((difference, difference),) * 3)
    elif difference < 0:
        trim = -difference
        values = values[..., trim:-trim, trim:-trim, trim:-trim]
    parameters = static_parameters.bssn_evolution_parameters
    if boundary_conditions is not None:
        boundary = tuple(int(bc != 0) for bc in boundary_conditions)
        parameters = parameters._replace(xl_bc=boundary[0], xr_bc=boundary[0],
                                          yl_bc=boundary[1], yr_bc=boundary[1],
                                          zl_bc=boundary[2], zr_bc=boundary[2])
    return refresh_tiled_field(values, parameters, layout, exterior=exterior)


def crop_bssn_halos(values, static_parameters, *, extra_guard=0):
    """Select the Yee guard depth from existing local BSSN C-node tiles."""
    old_guard = (values.shape[-3] - static_parameters.tile_shape[0]) // 2
    trim = old_guard - static_parameters.guard_cells - extra_guard
    if trim < 0:
        raise ValueError("BSSN geometry needs one more guard than the Yee fields")
    return values if trim == 0 else values[..., trim:-trim, trim:-trim, trim:-trim]


def bssn_to_tiles(values, static_parameters, *, boundary_conditions=None, extra_guard=0):
    """Return C-node tiles, cropping local halos when geometry is already tiled.

    Global input keeps its periodic or linear exterior sampling contract.
    Leading tensor indices are retained. Conducting axes include their final
    C endpoint; the tile width still counts cells, not both endpoints.
    """
    if values.ndim >= 6:
        return crop_bssn_halos(values, static_parameters, extra_guard=extra_guard)

    boundaries = (static_parameters.boundary_conditions if boundary_conditions is None
                  else boundary_conditions)
    shape = values.shape[-3:]
    leading = values.ndim - 3
    guard = static_parameters.guard_cells + extra_guard
    for direction, (size, width, bc) in enumerate(zip(shape, static_parameters.tile_shape, boundaries)):
        count = (size - (static_parameters.boundary_conditions[direction] == 1)) // width
        index = jnp.arange(count)[:, None] * width + jnp.arange(-guard, width + guard)[None, :]
        axis = leading + 2 * direction
        if bc == 0:
            values = jnp.take(values, index % size, axis=axis)
        else:
            sampled = jnp.take(values, jnp.clip(index, 0, size - 1), axis=axis)
            if size > 1:
                left = jnp.take(values, 1, axis=axis) - jnp.take(values, 0, axis=axis)
                right = jnp.take(values, size - 1, axis=axis) - jnp.take(values, size - 2, axis=axis)
                left = jnp.expand_dims(left, (axis, axis + 1))
                right = jnp.expand_dims(right, (axis, axis + 1))
                dimensions = [1] * sampled.ndim
                dimensions[axis:axis + 2] = index.shape
                sampled = (sampled + jnp.minimum(index, 0).reshape(dimensions) * left
                           + jnp.maximum(index - size + 1, 0).reshape(dimensions) * right)
            values = sampled
    order = tuple(range(leading)) + tuple(leading + i for i in (0, 2, 4, 1, 3, 5))
    return jnp.transpose(values, order)


def tiles_to_bssn(values, static_parameters):
    """Gather owned C samples into a global array, retaining tensor indices."""
    if static_parameters.solver == "dynamic_metric_spherical_sym":
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        g, nr = static_parameters.guard_cells, static_parameters.tile_shape[0]
        return compact_field(values[..., 0, 0, 0, g:g+nr, g, g])
    counts = values.shape[-6:-3]
    tile_indices, local_indices = [], []
    for count, width, bc in zip(counts, static_parameters.tile_shape, static_parameters.boundary_conditions):
        index = jnp.arange(count * width + (bc == 1))
        tile = jnp.minimum(index // width, count - 1)
        tile_indices.append(tile)
        local_indices.append(index - tile * width + static_parameters.guard_cells)
    tx, ty, tz = tile_indices
    ix, iy, iz = local_indices
    return values[(Ellipsis, tx[:, None, None], ty[None, :, None], tz[None, None, :],
                   ix[:, None, None], iy[None, :, None], iz[None, None, :])]


def build_bssn_metric(state, static_parameters, dynamic_parameters):
    """Sample conformal geometry at Yee sites before deriving physical tensors."""
    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"

    def geometry_tiles(value):
        if state.conformal_factor.ndim == 6:
            from JAX_BSSN.parallel import refresh_tiled_field
            # The established C-to-Yee exterior follows the EM domain, which
            # can differ from the BSSN evolution boundary codes.
            boundaries = tuple(int(bc != 0) for bc in static_parameters.boundary_conditions)
            parameters = static_parameters.bssn_evolution_parameters._replace(
                xl_bc=boundaries[0], xr_bc=boundaries[0],
                yl_bc=boundaries[1], yr_bc=boundaries[1],
                zl_bc=boundaries[2], zr_bc=boundaries[2])
            value = refresh_tiled_field(value, parameters, bssn_tile_layout(static_parameters))
            return crop_bssn_halos(value, static_parameters, extra_guard=1)
        return bssn_to_tiles(value, static_parameters, extra_guard=1)

    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import reconstruct_metric
    else:
        W = geometry_tiles(state.conformal_factor)
        lapse = geometry_tiles(state.lapse)
        shift = geometry_tiles(state.shift)
        conformal = geometry_tiles(state.conformal_metric)

    def sample(location):
        if spherical:
            w, alpha, beta, gamma = reconstruct_metric(state, dynamic_parameters, location)
        else:
            # The extra halo supplies the upper neighbour of the outer metric guard.
            def transfer(value):
                return location_interpolate(value, ("C", "C", "C"), location)[..., 1:-1, 1:-1, 1:-1]

            w, alpha = transfer(W), transfer(lapse)
            beta = jnp.stack(tuple(transfer(shift[i]) for i in range(3)), axis=-1)
            gamma = jnp.stack(tuple(jnp.stack(tuple(transfer(conformal[i, j]) for j in range(3)))
                                    for i in range(3)))
            gamma = jnp.moveaxis(gamma, (0, 1), (-2, -1))

        # Interpolation need not preserve the unit conformal determinant.
        w = jnp.maximum(w, W_FLOOR_VALUE)
        gamma = gamma * jnp.linalg.det(gamma)[..., None, None] ** (-1.0 / 3.0)
        physical = gamma / w[..., None, None] ** 2
        inverse = jnp.linalg.inv(gamma) * w[..., None, None] ** 2
        return Metric(alpha, beta, physical, inverse, w**-3)

    return YeeMetric(tuple(sample(location) for location in D_FIELD_LOCATIONS),
                     tuple(sample(location) for location in B_FIELD_LOCATIONS),
                     sample(("C", "C", "C")), sample(("V", "V", "V")))


def synchronize_particles(particles, species, fields, static_parameters, dynamic_parameters):
    """View u at the integer position time without changing the stored leapfrog."""
    if not particles.active.size:
        return particles
    half_dt = fields[7][3]
    push_D, push_B = add_external_fields(fields[0], fields[7][2], fields[5])
    common, _ = hybrid_boris_geodesic_push(
        particles, species, push_D, push_B, fields[6], static_parameters,
        dynamic_parameters._replace(dt=half_dt / 2), advance_positions=False)
    return common


def synchronized_magnetic_field(before, after, static_parameters, dynamic_parameters):
    """Reconstruct endpoint B from retained history using the native operator."""
    D, B = before[:2]
    previous_D, previous_B, _, _, absorber = before[7]
    metric = before[6]
    magnetic_absorber = None if absorber is None else absorber[1]
    half_D = tuple((value + old) / 2 for value, old in zip(D, previous_D))
    integer_B = update_B(
        compute_covariant_E(half_D, B, metric),
        tuple((value + old) / 2 for value, old in zip(B, previous_B)),
        metric, static_parameters, dynamic_parameters, dynamic_parameters.dt,
        absorber=magnetic_absorber)
    midpoint_D = tuple((value + new) / 2 for value, new in zip(D, after[0]))
    return update_B(compute_covariant_E(midpoint_D, after[1], metric), integer_B,
                    metric, static_parameters, dynamic_parameters, dynamic_parameters.dt,
                    absorber=magnetic_absorber)


def initialize_dynamical_relativity(particles, species, fields, static_parameters,
                                   dynamic_parameters, *, absorber=None):
    """Initialize on the host from common-time physical fields and momenta.

    The macro timestep is dt; the native PIC history spacing is h=dt/2.
    Runtime field slot 7 is (previous_D, previous_B, synchronized_B, h, absorber).
    Densitization is an input conversion, never part of a subsequent metric switch.
    """
    if any(bool(jnp.any(value != 0)) for vector in fields[5] for value in vector):
        raise ValueError("Dynamical relativity does not support prescribed external fields")

    if static_parameters.pml_active:
        raise ValueError("Dynamical relativity does not support PML")
    if static_parameters.metric not in ("numerical", "flat_cartesian"):
        raise ValueError("Dynamical relativity requires a Cartesian numerical metric")

    bssn = dynamic_parameters.bssn_parameters
    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    tracking_punctures = static_parameters.lapse_deleting
    if tracking_punctures:
        from PyPIC3D.relativity.punctures import (
            initialize_punctures, capture_particles,
            puncture_history_current, check_puncture_status,
        )
    if static_parameters.current_filter != "none":
        from PyPIC3D.relativity.filtering import validate_gr_filter

        validate_gr_filter(static_parameters)
        if any(int(getattr(static_parameters.bssn_evolution_parameters, name)) != 0
               for name in ("xl_bc", "xr_bc", "yl_bc", "yr_bc", "zl_bc", "zr_bc")):
            raise ValueError("Matched GR filtering requires all six BSSN boundaries to be periodic")
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import prepare_state, fold_particles, particle_boundary, shell_charge
        state = prepare_state(bssn.state)
        particles = fold_particles(particles)
        bounded = particle_boundary(particles, static_parameters, dynamic_parameters)
        escaped = particles.active & ~bounded.active
        bssn = bssn._replace(escaped_charge=bssn.escaped_charge + shell_charge(escaped, species))
        particles = bounded
        if bool(jnp.any(species.update_x != species.update_x[:, :1])):
            raise ValueError("Spherical position updates must enable all Cartesian directions together")
        if any(bool(jnp.any(v != 0)) for v in fields[1]):
            raise ValueError("Regular spherical Maxwell data require B=0 (no magnetic monopole)")
    elif bssn.state.conformal_factor.ndim == 6:
        from JAX_BSSN.parallel import prepare_tiled_state
        state = prepare_tiled_state(bssn.state, static_parameters.bssn_evolution_parameters,
                                    bssn_tile_layout(static_parameters))
    else:
        state = enforce_algebraic_constraints(bssn.state)
    dynamic_parameters = dynamic_parameters._replace(bssn_parameters=bssn._replace(state=state))
    metric = build_bssn_metric(state, static_parameters, dynamic_parameters)
    if tracking_punctures:
        punctures = initialize_punctures(state, static_parameters, dynamic_parameters,
                                        punctures=bssn.punctures, metric=metric)
        initial_particles = particles
        particles, punctures, owners = capture_particles(
            particles, species, static_parameters, dynamic_parameters, punctures)
        bssn = bssn._replace(state=state, punctures=punctures)
        dynamic_parameters = dynamic_parameters._replace(bssn_parameters=bssn)
        check_puncture_status(punctures)
    # Initial sources and the backward momentum seed use only retained matter.
    D, B, _, rho, phi, external, _, _, overflow = fields
    D = densitize_vector(D, metric.D)
    B = densitize_vector(B, metric.B)
    external = (densitize_vector(external[0], metric.D), densitize_vector(external[1], metric.B))
    da, ba = (None, None) if absorber is None else absorber
    D = refresh_fields(D, static_parameters, D_FIELD_LOCATIONS, "D", metric, da)
    B = refresh_fields(B, static_parameters, B_FIELD_LOCATIONS, "B", metric, ba)
    h = dynamic_parameters.dt / 2
    native_parameters = dynamic_parameters._replace(dt=h)
    zero = tuple(jnp.zeros_like(value) for value in D)
    transfer = zero
    if tracking_punctures:
        # Input D belongs to the original particle ensemble. Relocate captured
        # charge at the initial time before constructing the staggered history.
        captured = particles._replace(active=owners >= 0)
        capture_species = species._replace(update_x=jnp.ones_like(species.update_x))
        transfer = Esirkepov_current(initial_particles, captured, capture_species, zero,
                                     static_parameters, native_parameters)
    shell_method = spherical and static_parameters.current_deposition == "esirkepov"
    if shell_method:
        from PyPIC3D.relativity.spherical_symmetry import shell_current
        transfer = shell_current(transfer, particles, escaped, species, static_parameters, native_parameters)
    elif tracking_punctures:
        transfer = tuple(filter_gr_grid(value, static_parameters, native_parameters, tiled=True)
                         for value in transfer)

    if tracking_punctures or shell_method:
        D = tuple(value - 4 * jnp.pi * h * source for value, source in zip(D, transfer))
        D = refresh_fields(D, static_parameters, D_FIELD_LOCATIONS, "D", metric, da)

    current = zero
    if particles.active.size:
        if not spherical:
            current = GR_direct_deposition(particles, species, zero, metric,
                                           static_parameters, native_parameters)
        push_D, push_B = add_external_fields(D, B, external)
        particles, _ = hybrid_boris_geodesic_push(
            particles, species, push_D, push_B, metric, static_parameters,
            native_parameters._replace(dt=-h / 2), advance_positions=False)
    if tracking_punctures and not spherical:
        source = puncture_history_current(punctures, metric, zero,
                                          static_parameters, native_parameters)
        current = tuple(a + b for a, b in zip(current, source))

    E = compute_covariant_E(D, B, metric)
    H = compute_covariant_H(D, B, metric, solver=static_parameters.solver)
    # With B = H = 0 the spherical update needs only D and the new trajectory current.
    previous_D = zero if spherical else update_D(D, H, current, metric, static_parameters, native_parameters, -h, absorber=da)
    staggered_B = update_B(E, B, metric, static_parameters, native_parameters, -h / 2, absorber=ba)
    previous_B = update_B(E, B, metric, static_parameters, native_parameters, -1.5 * h, absorber=ba)
    history = (previous_D, previous_B, B, h, absorber)
    fields = (D, staggered_B, current, rho, phi, external, metric, history, overflow)
    if static_parameters.gr_work_energy_theorem:
        from PyPIC3D.diagnostics.gr_work_energy_theorem import initialize_tracker
        tracker = initialize_tracker(particles, species, fields, static_parameters, dynamic_parameters)
        dynamic_parameters = dynamic_parameters._replace(work_energy_tracker=tracker)
    return particles, fields, dynamic_parameters


def rephase_pic_state(particles, species, fields, new_metric, static_parameters,
                     dynamic_parameters, *, synchronized_particles=None, punctures=None):
    """Align staggered PIC data with a changed frozen metric generator.

    Common-time x, u, D and B are held fixed while evaluating both generators.
    Corrections at offsets -h/2, -h and -3h/2 preserve second-order Strang
    centering. The current correction includes the instantaneous metric change
    in coordinate velocity; it is not a new charge-conserving deposit. Direct
    currents retain the matched coupling filter in both generators. Particle
    gathers use that same filter without smoothing stored fields or geometry.
    Spherical symmetry only requires momentum rephasing.
    Cartesian punctures supply their motion current to both history generators. Capture
    is handled by the following PIC interval, not by a metric change.
    """
    D, B, current, rho, phi, external, old_metric, history, overflow = fields
    previous_D, previous_B, common_B, h, absorber = history
    da, ba = (None, None) if absorber is None else absorber
    native_parameters = dynamic_parameters._replace(dt=h)
    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    tracking_punctures = static_parameters.lapse_deleting
    if tracking_punctures:
        from PyPIC3D.relativity.punctures import puncture_history_current

        if punctures is None:
            raise ValueError("Dynamical lapse deletion requires punctures for history currents")
    # Capture belongs to the next physical deposit, never the history correction.
    common_particles = (synchronize_particles(particles, species, fields, static_parameters, dynamic_parameters)
                        if synchronized_particles is None else synchronized_particles)
    if static_parameters.lapse_deleting:
        common_particles = common_particles._replace(active=common_particles.active & particles.active)
        # Supplied midpoint momenta predate the metric switch and may contain
        # particles removed by an earlier boundary event.
    zero = tuple(jnp.zeros_like(value) for value in D)
    generators = []
    for metric in (old_metric, new_metric):
        source = zero
        pushed_u = common_particles.u
        if particles.active.size:
            if not spherical:
                source = GR_direct_deposition(common_particles, species, zero, metric,
                                              static_parameters, native_parameters)
            push_D, push_B = add_external_fields(D, common_B, external)
            pushed, _ = hybrid_boris_geodesic_push(
                common_particles, species, push_D, push_B, metric,
                static_parameters, native_parameters, advance_positions=False)
            pushed_u = pushed.u
        if tracking_punctures and not spherical:
            puncture_source = puncture_history_current(
                punctures, metric, zero, static_parameters, native_parameters, centered=True)
            source = tuple(a + b for a, b in zip(source, puncture_source))
        E = compute_covariant_E(D, common_B, metric)
        H = compute_covariant_H(D, common_B, metric, solver=static_parameters.solver)
        next_D = update_D(D, H, source, metric, static_parameters, native_parameters, h, absorber=da)
        next_B = update_B(E, common_B, metric, static_parameters, native_parameters, h, absorber=ba)
        generators.append((next_D, next_B, source, pushed_u))
    old, new = generators
    delta_D = tuple(n - o for n, o in zip(new[0], old[0]))
    delta_B = tuple(n - o for n, o in zip(new[1], old[1]))
    particles = particles._replace(u=particles.u - 0.5 * (new[3] - old[3]))
    B = tuple(value - 0.5 * delta for value, delta in zip(B, delta_B))
    previous_D = tuple(value - delta for value, delta in zip(previous_D, delta_D))
    previous_B = tuple(value - 1.5 * delta for value, delta in zip(previous_B, delta_B))
    current = tuple(value + (n - o) for value, n, o in zip(current, new[2], old[2]))

    D = refresh_fields(D, static_parameters, D_FIELD_LOCATIONS, "D", new_metric, da)
    B = refresh_fields(B, static_parameters, B_FIELD_LOCATIONS, "B", new_metric, ba)
    previous_D = refresh_fields(previous_D, static_parameters, D_FIELD_LOCATIONS, "D", new_metric, da)
    previous_B = refresh_fields(previous_B, static_parameters, B_FIELD_LOCATIONS, "B", new_metric, ba)
    common_B = refresh_fields(common_B, static_parameters, B_FIELD_LOCATIONS, "B", new_metric, ba)
    history = (previous_D, previous_B, common_B, h, absorber)
    result = particles, (D, B, current, rho, phi, external, new_metric, history, overflow)
    return result
