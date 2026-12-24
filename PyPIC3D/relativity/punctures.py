"""Advected black-hole charge clouds and their charge-conserving PIC current."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.grid_and_stencil import compute_particle_anchor
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.deposition.rho import compute_rho
from PyPIC3D.particles.particle_class import SpeciesConfig, TiledParticles
from PyPIC3D.relativity.filtering import filter_gr_grid, validate_gr_filter
from PyPIC3D.relativity.interpolate_metric import interpolate_hermite, particle_active_axes
from PyPIC3D.utilities.grids import grid_domain_bounds


class Punctures(NamedTuple):
    """Persistent JAX slots; charge is signed macrocharge in the PIC chart."""

    charge: jax.Array
    position: jax.Array
    active: jax.Array
    overflow: object = False

    def time_evolve(self, metric, static, dynamic):
        """Advance dx/dt=-beta by midpoint RK2 in one frozen-metric PIC step.

        Keep the endpoint unwrapped until its trajectory current is deposited.
        The two PIC half-steps retain the coupled Strang scheme's second order.
        """
        grid = tuple(axis[0, 0, 0] for axis in dynamic.grids.tiled_center_grid)
        axes = particle_active_axes((1, 1, 1), static.tile_shape)
        origin = jnp.asarray([axis[static.guard_cells] for axis in grid])

        def velocity(position):
            sample = jnp.where(self.active[:, None], position, origin)
            sample = wrap_puncture_positions(sample, static, dynamic)
            beta = interpolate_hermite(metric.center.shift[0, 0, 0], sample,
                                       grid, axes, (static.guard_cells,) * 3)
            return jnp.where(self.active[:, None], -beta, 0.)

        v0 = velocity(self.position)
        midpoint = self.position + 0.5 * dynamic.dt * v0
        endpoint = self.position + dynamic.dt * velocity(midpoint)
        return self._replace(position=endpoint)


def wrap_puncture_positions(position, static, dynamic):
    """Wrap only resolved periodic axes, leaving transverse motion intact."""
    axes = particle_active_axes((1, 1, 1), static.tile_shape)
    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if axes[axis] and static.boundary_conditions[axis] == 0:
            position = position.at[..., axis].set(
                lower + jnp.mod(position[..., axis] - lower, upper - lower))
    return position


def _detector_state(state, static):
    """Remove the one tile's BSSN halos, retaining owned upper C endpoints."""
    if state.lapse.ndim == 3:
        return state
    from PyPIC3D.relativity.dynamical_relativity import crop_bssn_halos, tiles_to_bssn

    return state._replace(
        lapse=tiles_to_bssn(crop_bssn_halos(state.lapse, static), static),
        shift=tiles_to_bssn(crop_bssn_halos(state.shift, static), static))


def validate_puncture_setup(static, dynamic):
    """Reject layouts or source choices that cannot conserve this charge cloud."""
    if (static.field_mesh.devices.size != 1
            or dynamic.grids.tiled_center_grid[0].shape[:3] != (1, 1, 1)):
        raise ValueError("Moving punctures require one Cartesian tile on one device")
    if static.metric not in ("flat_cartesian", "numerical"):
        raise ValueError("Moving punctures require a Cartesian metric")
    if static.current_deposition != "esirkepov":
        raise ValueError("Lapse-deleting dynamical relativity requires Esirkepov current")
    validate_gr_filter(static)


def check_puncture_status(punctures):
    """Report fixed-capacity overflow at the host boundary."""
    if punctures is None:
        return
    if bool(jax.device_get(punctures.overflow)):
        raise RuntimeError("Puncture capacity exceeded; increase max_punctures")


def initialize_punctures(state, static, dynamic, punctures=None, *, metric=None):
    """Seed fixed slots before JIT. Cartoon uses the reconstructed Yee metric."""
    from JAX_BSSN.utilities import identify_punctures

    validate_puncture_setup(static, dynamic)
    if static.solver == "dynamic_metric_spherical_sym":
        if punctures is None:
            zero = jnp.zeros(1, dtype=state.lapse.dtype)
            punctures = Punctures(zero, jnp.zeros((1, 3), zero.dtype), jnp.zeros(1, bool))
        elif punctures.active.shape != (1,) or bool(jnp.any(punctures.position != 0.)):
            raise ValueError("Spherical Cartoon requires one stationary puncture at the origin")
    if punctures is not None:
        charge = jnp.where(punctures.active, punctures.charge, 0.)
        position = jnp.where(punctures.active[:, None], punctures.position, 0.)
        position = wrap_puncture_positions(position, static, dynamic)
        punctures = punctures._replace(charge=charge, position=position)
        return discover_punctures(punctures, state, static, dynamic, metric=metric)
    capacity = static.max_punctures
    positions, count = identify_punctures(
        _detector_state(state, static), static.lapse_threshold,
        static.bssn_evolution_parameters, max_punctures=capacity)
    active = jnp.arange(capacity) < count
    return Punctures(jnp.zeros(capacity, dtype=positions.dtype),
                     jnp.where(active[:, None], positions, 0.), active,
                     count > capacity)


def discover_punctures(punctures, state, static, dynamic, *, metric=None):
    """Add unrepresented regions without snapping or removing existing tracks.

    The upstream region labels keep a moving minimum inside an existing region
    from creating a second puncture. Each track represents only the region of
    its closest qualifying node in a one-cell neighborhood; distinct diagonal
    regions remain eligible for discovery. Disappearing and coalescing regions
    retain their slots.
    """
    if static.solver == "dynamic_metric_spherical_sym":
        from JAX_BSSN.evolution.derivatives import divergence_3d

        # Sample the first physical C node. The compact BSSN ray alone lacks
        # the transverse derivatives of the shift, already reconstructed here.
        g = static.guard_cells
        shift = metric.center.shift[0, 0, 0, :2*g+1]
        div_beta = divergence_3d(jnp.moveaxis(shift, -1, 0), dynamic.dx)[g, g, g]
        detected = (state.lapse[g, 0, 0] < static.lapse_threshold) & (div_beta > 0.)
        return punctures._replace(active=punctures.active | detected)

    from JAX_BSSN.utilities import puncture_regions

    state = _detector_state(state, static)
    # Region identity cannot be recovered from minimum positions alone.
    labels, roots, representative, periodic = puncture_regions(
        state, static.lapse_threshold, static.bssn_evolution_parameters)
    missing_label = labels.size
    parameters = static.bssn_evolution_parameters
    origin = jnp.asarray((parameters.x_min, parameters.y_min, parameters.z_min))

    # Search a one-cell neighborhood around each track in grid coordinates.
    position = jnp.where(punctures.active[:, None], punctures.position, origin)
    grid_position = (position - origin) / parameters.dx
    nearest_node = jnp.floor(grid_position + .5).astype(jnp.int32)
    offset_axes = [jnp.arange(-1, 2) if n > 1 else jnp.zeros(1, jnp.int32)
                   for n in labels.shape]
    offsets = jnp.stack(jnp.meshgrid(*offset_axes, indexing="ij"), axis=-1).reshape((-1, 3))
    neighbors = nearest_node[:, None, :] + offsets
    valid = jnp.broadcast_to(punctures.active[:, None], neighbors.shape[:-1])
    valid &= jnp.all(jnp.isfinite(position), axis=-1)[:, None]

    # Wrap periodic neighbors; clip open-boundary indices for safe gathers
    # while keeping those out-of-domain nodes excluded by the validity mask.
    for axis, size in enumerate(labels.shape):
        if size == 1:
            neighbors = neighbors.at[..., axis].set(0)
        else:
            inside = (neighbors[..., axis] >= 0) & (neighbors[..., axis] < size)
            valid &= periodic[axis] | inside
            neighbors = neighbors.at[..., axis].set(jnp.where(
                periodic[axis], jnp.mod(neighbors[..., axis], size),
                jnp.clip(neighbors[..., axis], 0, size - 1)))
    neighbor_labels = labels[neighbors[..., 0], neighbors[..., 1], neighbors[..., 2]]

    # Match the closest qualifying node using periodic minimum-image distances.
    distance = grid_position[:, None, :] - neighbors
    for axis, size in enumerate(labels.shape):
        if size == 1:
            distance = distance.at[..., axis].set(0.)
        else:
            delta = distance[..., axis]
            distance = distance.at[..., axis].set(jnp.where(
                periodic[axis], delta - size * jnp.floor(delta / size + .5), delta))
    squared_distance = jnp.where(valid & (neighbor_labels < missing_label),
                                 jnp.sum(distance**2, axis=-1), jnp.inf)
    closest = squared_distance == jnp.min(squared_distance, axis=1, keepdims=True)
    # Equal-distance candidates are resolved by the smallest flattened index.
    flat_index = ((neighbors[..., 0] * labels.shape[1] + neighbors[..., 1])
                  * labels.shape[2] + neighbors[..., 2])
    selected_node = jnp.min(jnp.where(closest & jnp.isfinite(squared_distance),
                                      flat_index, missing_label), axis=1)
    safe_node = jnp.minimum(selected_node, labels.size - 1)
    selected_label = jnp.where(selected_node < missing_label,
                               labels.ravel()[safe_node], missing_label)
    # The extra sentinel entry absorbs unmatched tracks without marking a root.
    represented = jnp.zeros(labels.size + 1, bool).at[selected_label].set(True)

    # Assign new roots to free slots in their existing flattened/slot order.
    new_roots = roots.ravel() & ~represented[:-1]
    new_count = jnp.sum(new_roots)
    free_count = jnp.sum(~punctures.active)
    capacity = punctures.active.size
    new_root_indices = jnp.nonzero(new_roots, size=capacity, fill_value=missing_label)[0]
    # representative includes a sentinel entry; clip padding before unraveling.
    indices = jnp.stack(jnp.unravel_index(
        jnp.minimum(representative[new_root_indices], labels.size - 1), labels.shape), axis=-1)
    positions = origin + parameters.dx * indices
    free_slots = jnp.nonzero(~punctures.active, size=capacity, fill_value=capacity)[0]
    n_insert = jnp.minimum(new_count, free_count)

    def insert(i, tracker):
        slot = free_slots[i]
        return tracker._replace(charge=tracker.charge.at[slot].set(0.),
                                position=tracker.position.at[slot].set(positions[i]),
                                active=tracker.active.at[slot].set(True))

    punctures = jax.lax.fori_loop(0, n_insert, insert, punctures)
    return punctures._replace(overflow=punctures.overflow | (new_count > free_count))


def capture_particles(particles, species, static, dynamic, punctures):
    """Capture particles sharing an active puncture's deposition cell.

    Return inactive captured slots at their owner's nearest periodic image,
    the updated signed charges, and owner indices (-1 for retained particles).
    The caller retains the original activity for the final endpoint deposit.
    """
    spherical = static.solver == "dynamic_metric_spherical_sym"
    radial_origin = static.guard_cells if spherical else None
    valid = punctures.active & jnp.all(jnp.isfinite(punctures.position), axis=-1)
    position = jnp.where(particles.active[..., None], particles.x, 0.)
    owners = jnp.where(valid[:, None], punctures.position, 0.)
    wrapped = wrap_puncture_positions(position, static, dynamic)
    wrapped_owners = wrap_puncture_positions(owners, static, dynamic)
    distance = position[..., None, :] - owners
    same_cell = jnp.broadcast_to(valid, distance.shape[:-1])

    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if static.tile_shape[axis] == 1:
            distance = distance.at[..., axis].set(0.)
            continue
        grid = dynamic.grids.tiled_center_grid[axis][0, 0, 0]
        cell = compute_particle_anchor(wrapped[..., axis], grid, static.shape_factor,
                                       radial_origin=radial_origin)
        owner_cell = compute_particle_anchor(wrapped_owners[:, axis], grid, static.shape_factor,
                                             radial_origin=radial_origin)
        if static.boundary_conditions[axis] == 0:
            cell = jnp.mod(cell, static.tile_shape[axis])
            owner_cell = jnp.mod(owner_cell, static.tile_shape[axis])
            width = upper - lower
            distance = distance.at[..., axis].set(
                distance[..., axis] - width * jnp.floor(distance[..., axis] / width + .5))
        same_cell &= cell[..., None] == owner_cell

    # argmin selects the first slot when eligible owners are equidistant.
    owner = jnp.argmin(jnp.where(same_cell, jnp.sum(distance**2, axis=-1), jnp.inf), axis=-1)
    captured = particles.active & jnp.any(same_cell, axis=-1)
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import finite_shells
        # A failed orbit must remain visible to the displacement diagnostics.
        captured &= finite_shells(particles)
    charge = jnp.where(captured, (species.charge * species.weight)[None, None, None, :, None], 0.)
    added_charge = jnp.zeros_like(punctures.charge).at[owner.ravel()].add(charge.ravel())
    punctures = punctures._replace(charge=punctures.charge + added_charge)

    # Use the exact origin for Cartoon. On periodic grids deposit to the
    # nearest image so the trajectory stays contiguous across a seam.
    endpoint = owners[owner]
    if not spherical:
        center = jnp.mean(jnp.asarray(grid_domain_bounds(dynamic)), axis=1)
        displacement = endpoint - position
        displacement = wrap_puncture_positions(displacement + center, static, dynamic) - center
        endpoint = position + displacement
    particles = particles._replace(
        x=jnp.where(captured[..., None], endpoint, particles.x),
        active=particles.active & ~captured)
    return particles, punctures, jnp.where(captured, owner, -1)


def _point_charge_particles(position, charge, active):
    """Wrap flat point charges as one-slot pseudo-species for the PIC kernels.

    Each entry is its own species, so the per-species charge array carries its
    signed macrocharge directly and neither weight nor mass takes part.
    """
    shape = (1, 1, 1, charge.size, 1, 3)
    position = position.reshape(shape)
    particles = TiledParticles(position, jnp.zeros_like(position),
                               active.reshape(shape[:-1]))
    one = jnp.ones_like(charge)
    species = SpeciesConfig(charge, one, one, jnp.ones((charge.size, 3), bool))
    return particles, species


@partial(jax.jit, static_argnames="static")
def puncture_current(punctures, endpoint, J, static, dynamic):
    """Deposit motion of the charge present at the interval start.

    Newly captured charge arrives through each particle's final endpoint
    deposit. Puncture motion obeys the ordinary one-anchor-crossing assumption.
    """
    endpoint = endpoint.position if isinstance(endpoint, Punctures) else endpoint
    center = jnp.mean(jnp.asarray(grid_domain_bounds(dynamic)), axis=1)
    active = (punctures.active & (punctures.charge != 0.)
              & jnp.all(jnp.isfinite(punctures.position) & jnp.isfinite(endpoint), axis=-1))
    start = jnp.where(active[:, None], punctures.position, center)
    finish = jnp.where(active[:, None], endpoint, center)
    charge = jnp.where(active, punctures.charge, 0.)

    # Deposit unwrapped trajectories in the start point's periodic chart.
    image = wrap_puncture_positions(start, static, dynamic) - start
    old, species = _point_charge_particles(start + image, charge, active)
    new, _ = _point_charge_particles(finish + image, charge, active)
    current = Esirkepov_current(old, new, species, J, static, dynamic)
    return tuple(filter_gr_grid(value, static, dynamic, tiled=True) for value in current)


def puncture_history_current(punctures, metric, J, static, dynamic, *, centered=False):
    """Finite-interval current for initial and rephased Maxwell histories."""
    if centered:
        start = punctures.time_evolve(metric, static, dynamic._replace(dt=-dynamic.dt / 2))
        endpoint = punctures.time_evolve(metric, static, dynamic._replace(dt=dynamic.dt / 2))
    else:
        start = punctures.time_evolve(metric, static, dynamic._replace(dt=-dynamic.dt))
        endpoint = punctures
    return puncture_current(start, endpoint, J, static, dynamic)


def puncture_charge_density(punctures, rho, static, dynamic):
    """Deposit the same C-node charge shape and matched filter as particles."""
    if punctures is None:
        return jnp.zeros_like(rho)
    origin = jnp.asarray([axis[1] for axis in dynamic.grids.center])
    position = jnp.where(punctures.active[:, None], punctures.position, origin)
    position = wrap_puncture_positions(position, static, dynamic)
    particles, species = _point_charge_particles(
        position, jnp.where(punctures.active, punctures.charge, 0.), punctures.active)
    # compute_rho already applies the shared GR source filter.
    return compute_rho(particles, species, rho, static, dynamic)
