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
    out_of_bounds: object = False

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
        invalid = (_puncture_out_of_bounds(self.position, self.active, static, dynamic)
                   | _puncture_out_of_bounds(midpoint, self.active, static, dynamic)
                   | _puncture_out_of_bounds(endpoint, self.active, static, dynamic))
        return self._replace(position=endpoint, out_of_bounds=self.out_of_bounds | invalid)


def wrap_puncture_positions(position, static, dynamic):
    """Wrap only resolved periodic axes, leaving transverse motion intact."""
    axes = particle_active_axes((1, 1, 1), static.tile_shape)
    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if axes[axis] and static.boundary_conditions[axis] == 0:
            position = position.at[..., axis].set(
                lower + jnp.mod(position[..., axis] - lower, upper - lower))
    return position


def _puncture_out_of_bounds(position, active, static, dynamic):
    outside = ~jnp.all(jnp.isfinite(position), axis=-1)
    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if static.tile_shape[axis] > 1 and static.boundary_conditions[axis] != 0:
            outside |= (position[..., axis] < lower) | (position[..., axis] > upper)
    return jnp.any(active & outside)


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
    parameters = static.bssn_evolution_parameters
    for axis, names in enumerate((("xl_bc", "xr_bc"), ("yl_bc", "yr_bc"), ("zl_bc", "zr_bc"))):
        if static.tile_shape[axis] == 1:
            continue
        periodic = static.boundary_conditions[axis] == 0
        if ((static.particle_boundary_conditions[axis] == 0) != periodic
                or any((getattr(parameters, name) == 0) != periodic for name in names)):
            raise ValueError("Punctures require matching periodic axes in BSSN, fields, and particles")


def check_puncture_status(punctures):
    """Report fixed-capacity overflow and domain exits at the host boundary."""
    if punctures is None:
        return
    if bool(jax.device_get(punctures.overflow)):
        raise RuntimeError("Puncture capacity exceeded; increase max_punctures")
    if bool(jax.device_get(punctures.out_of_bounds)):
        raise RuntimeError("Puncture trajectory left the supported domain; charge has been retained")


def initialize_punctures(state, static, dynamic, punctures=None):
    """Allocate fixed slots before JIT and seed them with the upstream detector."""
    from JAX_BSSN.utilities.puncture_detector import identify_punctures

    validate_puncture_setup(static, dynamic)
    if punctures is not None:
        punctures = punctures._replace(
            charge=jnp.where(punctures.active, punctures.charge, 0.),
            position=jnp.where(punctures.active[:, None], punctures.position, 0.),
            out_of_bounds=punctures.out_of_bounds | _puncture_out_of_bounds(
                punctures.position, punctures.active, static, dynamic))
        punctures = punctures._replace(position=wrap_puncture_positions(
            punctures.position, static, dynamic))
        return discover_punctures(punctures, state, static, dynamic)
    capacity = static.max_punctures
    positions, count = identify_punctures(
        _detector_state(state, static), static.lapse_threshold,
        static.bssn_evolution_parameters, max_punctures=capacity)
    active = jnp.arange(capacity) < count
    return Punctures(jnp.zeros(capacity, dtype=positions.dtype),
                     jnp.where(active[:, None], positions, 0.), active,
                     count > capacity, jnp.asarray(False))


def discover_punctures(punctures, state, static, dynamic):
    """Add unrepresented regions without snapping or removing existing tracks.

    The upstream region labels keep a moving minimum inside an existing region
    from creating a second puncture. Each track represents only the region of
    its closest qualifying node in a one-cell neighborhood; distinct diagonal
    regions remain eligible for discovery. Disappearing and coalescing regions
    retain their slots.
    """
    from JAX_BSSN.utilities.puncture_detector import _puncture_regions

    state = _detector_state(state, static)
    # Upstream's private region helper is needed for identity, which cannot be
    # recovered reliably from the public detector's minimum positions alone.
    labels, roots, representative, periodic = _puncture_regions(
        state, static.lapse_threshold, static.bssn_evolution_parameters)
    parameters = static.bssn_evolution_parameters
    origin = jnp.asarray((parameters.x_min, parameters.y_min, parameters.z_min))
    position = jnp.where(punctures.active[:, None], punctures.position, origin)
    center = jnp.floor((position - origin) / parameters.dx + .5).astype(jnp.int32)
    offset_axes = [jnp.arange(-1, 2) if n > 1 else jnp.zeros(1, jnp.int32)
                   for n in labels.shape]
    offsets = jnp.stack(jnp.meshgrid(*offset_axes, indexing="ij"), axis=-1).reshape((-1, 3))
    neighbors = center[:, None, :] + offsets
    valid = jnp.broadcast_to(punctures.active[:, None], neighbors.shape[:-1])
    valid &= jnp.all(jnp.isfinite(position), axis=-1)[:, None]
    for axis, size in enumerate(labels.shape):
        if size == 1:
            neighbors = neighbors.at[..., axis].set(0)
        else:
            inside = (neighbors[..., axis] >= 0) & (neighbors[..., axis] < size)
            valid &= periodic[axis] | inside
            neighbors = neighbors.at[..., axis].set(jnp.where(
                periodic[axis], jnp.mod(neighbors[..., axis], size),
                jnp.clip(neighbors[..., axis], 0, size - 1)))
    nearby = labels[neighbors[..., 0], neighbors[..., 1], neighbors[..., 2]]
    distance = (position[:, None, :] - origin) / parameters.dx - neighbors
    for axis, size in enumerate(labels.shape):
        if size == 1:
            distance = distance.at[..., axis].set(0.)
        else:
            delta = distance[..., axis]
            distance = distance.at[..., axis].set(jnp.where(
                periodic[axis], delta - size * jnp.floor(delta / size + .5), delta))
    squared_distance = jnp.where(valid & (nearby < labels.size),
                                 jnp.sum(distance**2, axis=-1), jnp.inf)
    closest = squared_distance == jnp.min(squared_distance, axis=1, keepdims=True)
    flat_index = (neighbors[..., 0] * labels.shape[1] + neighbors[..., 1]) * labels.shape[2] + neighbors[..., 2]
    selected_node = jnp.min(jnp.where(closest & jnp.isfinite(squared_distance),
                                      flat_index, labels.size), axis=1)
    selected_label = jnp.where(selected_node < labels.size,
                               labels.ravel()[jnp.minimum(selected_node, labels.size - 1)], labels.size)
    represented = jnp.zeros(labels.size + 1, bool).at[selected_label].set(True)
    new_roots = roots.ravel() & ~represented[:-1]
    new_count = jnp.sum(new_roots)
    free_count = jnp.sum(~punctures.active)
    capacity = punctures.active.size
    selected = jnp.nonzero(new_roots, size=capacity, fill_value=labels.size)[0]
    indices = jnp.stack(jnp.unravel_index(
        jnp.minimum(representative[selected], labels.size - 1), labels.shape), axis=-1)
    positions = origin + parameters.dx * indices
    free = jnp.nonzero(~punctures.active, size=capacity, fill_value=capacity)[0]

    def insert(i, tracker):
        def activate(value):
            return value._replace(charge=value.charge.at[free[i]].set(0.),
                                  position=value.position.at[free[i]].set(positions[i]),
                                  active=value.active.at[free[i]].set(True))
        return jax.lax.cond(i < jnp.minimum(new_count, free_count), activate,
                            lambda value: value, tracker)

    punctures = jax.lax.fori_loop(0, capacity, insert, punctures)
    return punctures._replace(overflow=punctures.overflow | (new_count > free_count))


def apply_lapse_deletion(particles, species, metric, static, dynamic, punctures):
    """Transfer each newly deleted macrocharge to its nearest active puncture.

    Retain particles until a puncture can own their charge. The saved owner is
    also the destination of the capture current, even if tracks later move.
    """
    surviving = lapse_deleting(particles, metric, static, dynamic)
    requested = particles.active & ~surviving.active
    owners = punctures.active & jnp.all(jnp.isfinite(punctures.position), axis=-1)
    safe_positions = jnp.where(owners[:, None], punctures.position, 0.)
    distance = jnp.where(particles.active[..., None], particles.x, 0.)[..., None, :] - safe_positions
    for axis, (lower, upper) in enumerate(grid_domain_bounds(dynamic)):
        if static.tile_shape[axis] == 1:
            distance = distance.at[..., axis].set(0.)
        elif static.boundary_conditions[axis] == 0:
            width = upper - lower
            distance = distance.at[..., axis].set(
                distance[..., axis] - width * jnp.floor(distance[..., axis] / width + .5))
    owner = jnp.argmin(jnp.where(owners, jnp.sum(distance**2, axis=-1), jnp.inf), axis=-1)
    removed = requested & jnp.any(owners)
    charge = jnp.where(removed, (species.charge * species.weight)[None, None, None, :, None], 0.)
    captured = jnp.zeros_like(punctures.charge).at[owner.ravel()].add(charge.ravel())
    punctures = punctures._replace(charge=punctures.charge + captured)
    surviving = particles._replace(active=particles.active & ~removed)
    capture = (removed, charge, particles.x, jnp.where(removed, owner, -1))
    return surviving, punctures, capture


@partial(jax.jit, static_argnames="static")
def puncture_current(punctures, endpoint, J, static, dynamic, *, captures=()):
    """Return densitized Esirkepov current for motion and charge transfer.

    ``punctures`` is the interval-start state before all supplied captures.
    Every captured charge travels from its deletion position to its owner's
    endpoint. Filtering is applied once after the raw paths have been summed.
    """
    endpoint = endpoint.position if isinstance(endpoint, Punctures) else endpoint
    center = jnp.mean(jnp.asarray(grid_domain_bounds(dynamic)), axis=1)
    positions = [punctures.position]
    endpoints = [endpoint]
    charges = [jnp.where(punctures.active, punctures.charge, 0.)]
    for removed, charge, position, owner in captures:
        if not removed.size:
            continue
        assigned = removed & (owner >= 0)
        start = jnp.where(assigned[..., None], position, center)
        displacement = endpoint[jnp.clip(owner, 0, endpoint.shape[0] - 1)] - start
        displacement = wrap_puncture_positions(displacement + center, static, dynamic) - center
        positions.append(start.reshape(-1, 3))
        endpoints.append((start + displacement).reshape(-1, 3))
        charges.append(jnp.where(assigned, charge, 0.).reshape(-1))
    charge = jnp.concatenate(charges)
    start, finish = jnp.concatenate(positions), jnp.concatenate(endpoints)
    charge = jnp.where(jnp.all(jnp.isfinite(start) & jnp.isfinite(finish), axis=-1), charge, 0.)
    start = jnp.where((charge != 0.)[:, None], start, center)
    finish = jnp.where((charge != 0.)[:, None], finish, center)
    zero = tuple(jnp.zeros_like(value) for value in J)

    # Five-node Esirkepov stencils permit one anchor-cell crossing per segment.
    # Each segment uses the full interval dt, so their divergences telescope.
    spacing = jnp.asarray((dynamic.dx, dynamic.dy, dynamic.dz))
    resolved = jnp.asarray(particle_active_axes((1, 1, 1), static.tile_shape))
    cells = jnp.where(resolved, jnp.abs(finish - start) / spacing, 0.)
    segments = jnp.maximum(1, jnp.floor(jnp.max(cells)).astype(jnp.int32) + 1)

    # Bound the five-node stencil arrays independently of capture capacity.
    # Padding carries no charge and stays at a finite point inside the grid.
    batch_size = min(int(static.particle_batch_size), charge.size)
    n_batches = (charge.size + batch_size - 1) // batch_size
    padding = n_batches * batch_size - charge.size
    start = jnp.concatenate((start, jnp.broadcast_to(center, (padding, 3))))
    finish = jnp.concatenate((finish, jnp.broadcast_to(center, (padding, 3))))
    charge = jnp.pad(charge, (0, padding))
    one = jnp.ones(batch_size, dtype=charge.dtype)
    update_axes = jnp.ones((batch_size, 3), bool)
    shape = (1, 1, 1, batch_size, 1, 3)

    def deposit_segment(i, total):
        def deposit_batch(batch_index, total):
            offset = batch_index * batch_size
            batch_start = jax.lax.dynamic_slice_in_dim(start, offset, batch_size)
            batch_finish = jax.lax.dynamic_slice_in_dim(finish, offset, batch_size)
            batch_charge = jax.lax.dynamic_slice_in_dim(charge, offset, batch_size)

            def deposit(total):
                old_x = batch_start + (batch_finish - batch_start) * (i / segments)
                new_x = batch_start + (batch_finish - batch_start) * ((i + 1) / segments)
                image = wrap_puncture_positions(old_x, static, dynamic) - old_x
                old_x, new_x = (old_x + image).reshape(shape), (new_x + image).reshape(shape)
                active = (batch_charge != 0.).reshape(shape[:-1])
                old = TiledParticles(old_x, jnp.zeros_like(old_x), active)
                new = TiledParticles(new_x, jnp.zeros_like(new_x), active)
                species = SpeciesConfig(batch_charge, one, one, update_axes)
                # Each fresh batch is folded by Esirkepov; do not refold the sum.
                current = Esirkepov_current(old, new, species, zero, static, dynamic)
                return tuple(a + b for a, b in zip(total, current))

            return jax.lax.cond(jnp.any(batch_charge != 0.), deposit,
                                lambda total: total, total)

        return jax.lax.fori_loop(0, n_batches, deposit_batch, total)

    current = jax.lax.cond(jnp.any(charge != 0.),
                           lambda _: jax.lax.fori_loop(0, segments, deposit_segment, zero),
                           lambda _: zero, None)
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
    position = position.reshape((1, 1, 1, punctures.active.size, 1, 3))
    particles = TiledParticles(position, jnp.zeros_like(position),
                               punctures.active.reshape(position.shape[:-1]))
    one = jnp.ones_like(punctures.charge)
    species = SpeciesConfig(jnp.where(punctures.active, punctures.charge, 0.), one,
                            one, jnp.ones((one.size, 3), bool))
    # compute_rho already applies the shared GR source filter.
    return compute_rho(particles, species, rho, static, dynamic)
