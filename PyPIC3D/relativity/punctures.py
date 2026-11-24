"""Advected black-hole charge clouds and their charge-conserving PIC current."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.lapse_deleting import lapse_deleting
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


def initialize_punctures(state, static, dynamic, punctures=None):
    """Allocate fixed slots before JIT and seed them with the upstream detector."""
    from JAX_BSSN.utilities import identify_punctures

    validate_puncture_setup(static, dynamic)
    if punctures is not None:
        charge = jnp.where(punctures.active, punctures.charge, 0.)
        position = jnp.where(punctures.active[:, None], punctures.position, 0.)
        position = wrap_puncture_positions(position, static, dynamic)
        punctures = punctures._replace(charge=charge, position=position)
        return discover_punctures(punctures, state, static, dynamic)
    capacity = static.max_punctures
    positions, count = identify_punctures(
        _detector_state(state, static), static.lapse_threshold,
        static.bssn_evolution_parameters, max_punctures=capacity)
    active = jnp.arange(capacity) < count
    return Punctures(jnp.zeros(capacity, dtype=positions.dtype),
                     jnp.where(active[:, None], positions, 0.), active,
                     count > capacity)


def discover_punctures(punctures, state, static, dynamic):
    """Add unrepresented regions without snapping or removing existing tracks.

    The upstream region labels keep a moving minimum inside an existing region
    from creating a second puncture. Each track represents only the region of
    its closest qualifying node in a one-cell neighborhood; distinct diagonal
    regions remain eligible for discovery. Disappearing and coalescing regions
    retain their slots.
    """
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


def apply_lapse_deletion(particles, species, metric, static, dynamic, punctures):
    """Transfer each newly deleted macrocharge to its nearest active puncture.

    Retain particles until a puncture can own their charge. The saved owner is
    also the destination of the capture current, even if tracks later move.

    The capture tuple contains (removed, charge, position, owner_index), with
    signed macrocharge, the deletion position, and -1 for unassigned owners.
    """
    deletion_candidate = lapse_deleting(particles, metric, static, dynamic)
    requested = particles.active & ~deletion_candidate.active
    valid_owners = punctures.active & jnp.all(jnp.isfinite(punctures.position), axis=-1)
    safe_positions = jnp.where(valid_owners[:, None], punctures.position, 0.)

    # Choose the nearest owner using only resolved axes and periodic distances.
    distance = jnp.where(particles.active[..., None], particles.x, 0.)[..., None, :] - safe_positions
    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if static.tile_shape[axis] == 1:
            distance = distance.at[..., axis].set(0.)
        elif static.boundary_conditions[axis] == 0:
            width = upper - lower
            distance = distance.at[..., axis].set(
                distance[..., axis] - width * jnp.floor(distance[..., axis] / width + .5))
    owner_index = jnp.argmin(jnp.where(valid_owners, jnp.sum(distance**2, axis=-1), jnp.inf), axis=-1)

    # Transfer signed macrocharge only when an owner is available.
    removed = requested & jnp.any(valid_owners)
    weighted_charge = species.charge * species.weight
    charge = jnp.where(removed, weighted_charge[None, None, None, :, None], 0.)
    captured = jnp.zeros_like(punctures.charge).at[owner_index.ravel()].add(charge.ravel())
    punctures = punctures._replace(charge=punctures.charge + captured)
    surviving = particles._replace(active=particles.active & ~removed)
    capture = (removed, charge, particles.x, jnp.where(removed, owner_index, -1))
    return surviving, punctures, capture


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
def puncture_current(punctures, endpoint, J, static, dynamic, *, captures=()):
    """Return densitized Esirkepov current for motion and charge transfer.

    ``punctures`` is the interval-start state before all supplied captures.
    Every captured charge travels from its deletion position to its owner's
    endpoint. Filtering is applied once after the raw paths have been summed.

    Every path is assumed to cross at most one cell, the same condition
    particles satisfy under CFL, and nothing checks it at runtime. The
    assumption also covers capture transfers, whose length is set by the
    lapse-deletion geometry rather than by ``dt``.
    """
    endpoint = endpoint.position if isinstance(endpoint, Punctures) else endpoint
    center = jnp.mean(jnp.asarray(grid_domain_bounds(dynamic)), axis=1)

    # Collect the existing cloud motion and each captured charge's trajectory.
    positions = [punctures.position]
    endpoints = [endpoint]
    charges = [jnp.where(punctures.active, punctures.charge, 0.)]
    for removed, charge, position, owner in captures:
        if not removed.size:
            continue
        assigned = removed & (owner >= 0)
        start = jnp.where(assigned[..., None], position, center)
        displacement = endpoint[jnp.clip(owner, 0, endpoint.shape[0] - 1)] - start
        # Centered wrapping selects the minimum image on resolved periodic axes.
        displacement = wrap_puncture_positions(displacement + center, static, dynamic) - center
        positions.append(start.reshape(-1, 3))
        endpoints.append((start + displacement).reshape(-1, 3))
        charges.append(jnp.where(assigned, charge, 0.).reshape(-1))

    # Keep inactive paths finite before the deposition kernels compute indices.
    charge = jnp.concatenate(charges)
    start, finish = jnp.concatenate(positions), jnp.concatenate(endpoints)
    charge = jnp.where(jnp.all(jnp.isfinite(start) & jnp.isfinite(finish), axis=-1), charge, 0.)
    active = charge != 0.
    start = jnp.where(active[:, None], start, center)
    finish = jnp.where(active[:, None], finish, center)

    # A single anchor-cell crossing is all the five-node stencil's rolled old
    # weights can represent, and the periodic image keeps a seam-crossing pair
    # contiguous so the halo fold returns the overshoot to the far wall.
    image = wrap_puncture_positions(start, static, dynamic) - start
    old, species = _point_charge_particles(start + image, charge, active)
    new, _ = _point_charge_particles(finish + image, charge, active)

    # Esirkepov batches these paths itself and folds their halos once.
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
