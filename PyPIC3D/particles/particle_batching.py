"""Fixed-shape active-particle batch selection for JAX kernels."""

import jax
import jax.numpy as jnp

TILE_AXES = ("particle_tile_x", "particle_tile_y", "particle_tile_z")


def prepare_particle_batches(active, configured_batch_size):
    """Build the fixed-shape active-index array for one particle tile."""

    particle_capacity = active.size
    batch_size = min(int(configured_batch_size), particle_capacity)
    active_flat = active.reshape(-1)
    active_indices = jnp.nonzero(
        active_flat,
        size=particle_capacity,
        fill_value=0,
    )[0]
    n_active = jnp.count_nonzero(active_flat)

    return particle_capacity, batch_size, active_indices, n_active


def particle_batch_indices(active_indices, n_active, batch_index, batch_size):
    """Select one fixed-size batch and identify its physical entries."""

    active_offsets = batch_index * batch_size + jnp.arange(batch_size)
    valid = active_offsets < n_active
    safe_offsets = jnp.minimum(
        active_offsets,
        jnp.maximum(n_active - 1, 0),
    )
    particle_indices = active_indices[safe_offsets]

    return particle_indices, valid


def number_of_particle_batches(n_active, batch_size):
    """Return the number of fixed-size batches required for active entries."""

    if batch_size == 0:
        return jnp.asarray(0, dtype=n_active.dtype)
    return (n_active + batch_size - 1) // batch_size


def loop_particle_batches(body, carry, n_active, batch_size, particle_capacity, axis_names=()):
    """Apply ``carry = body(batch_index, carry)`` to every batch holding active entries.

    The trip count is the static ``ceil(particle_capacity / batch_size)`` so that
    reverse-mode differentiation works; batches past the active count are skipped
    with ``lax.cond``. Under ``vmap`` over tiles pass the vmap ``axis_names``: the
    bound becomes the maximum over tiles, which keeps the skip a real branch.
    """

    if particle_capacity == 0:
        return carry
    n_batches = number_of_particle_batches(n_active, batch_size)
    if axis_names:
        n_batches = jax.lax.pmax(n_batches, axis_names)

    def step(carry, batch_index):
        return jax.lax.cond(batch_index < n_batches, body, lambda _, c: c, batch_index, carry), None

    return jax.lax.scan(step, carry, jnp.arange(-(-particle_capacity // batch_size)))[0]
