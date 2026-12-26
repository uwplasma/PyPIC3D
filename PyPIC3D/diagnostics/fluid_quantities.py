import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.ghost_cells import (
    BC_TYPE_PARTICLE,
    fold_tiled_ghost_cells,
    particle_vector_reflecting_parity,
    update_tiled_ghost_cells,
)
from PyPIC3D.deposition.shapes import center_stencil


def fluid_velocity(
        particles,
        species_config,
        field,
        direction,
        static_parameters,
        dynamic_parameters,
):

    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import shell_center_stencil, radial_shape_stencil, shell_volumes
        if direction != 0:
            return jnp.zeros_like(field)

    dx, dy, dz = dynamic_parameters.dx, dynamic_parameters.dy, dynamic_parameters.dz
    shape_factor = static_parameters.shape_factor
    # unpack grid and tile parameters
    g = static_parameters.guard_cells
    tiled_grid = dynamic_parameters.grids.tiled_center_grid
    # get the grid for the tiles
    ntx, nty, ntz = field.shape[:3]
    active_axes = tuple(n * width > 1 for n, width in zip(field.shape[:3], static_parameters.tile_shape))
    # get the number of tiles in each dimension and determine which axes are active
    species_weight = species_config.weight

    def deposit_one_tile(x_tile, u_tile, active_tile, tx, ty, tz):
        position = x_tile.reshape(-1, 3)
        u = u_tile[..., direction].reshape(-1)
        active = active_tile.reshape(-1)
        weight = jnp.broadcast_to(species_weight[:, None], active_tile.shape).reshape(-1)

        if spherical:
            # Reflect the number evenly and the radial velocity moment oddly.
            radius = jnp.where(active, position[:, 0], 0.)
            weight = jnp.where(active, weight, 0.)
            flux = weight * jnp.where(active, u, 0.)
            stencil = shell_center_stencil(radius, dx, shape_factor, g)
            _, odd_weights = radial_shape_stencil(radius, dx, shape_factor, parity=-1.)
            velocity_weight_tile = jnp.zeros(field.shape[3:], jnp.result_type(weight, odd_weights))
            velocity_numerator_tile = jnp.zeros(field.shape[3:], jnp.result_type(flux, odd_weights))
        else:
            grid = tuple(axis[tx, ty, tz] for axis in tiled_grid)
            stencil = center_stencil(position, grid, (dx, dy, dz), shape_factor, active_axes, g)
            weight = active.astype(position.dtype) * weight
            velocity_numerator_tile = jnp.zeros_like(field[0, 0, 0])
            velocity_weight_tile = jnp.zeros_like(field[0, 0, 0])

        (xpts, wx), (ypts, wy), (zpts, wz) = stencil

        for i in range(xpts.shape[0]):
            for j in range(ypts.shape[0]):
                for k in range(zpts.shape[0]):
                    ix = xpts[i]
                    iy = ypts[j]
                    iz = zpts[k]
                    shape_weight = wx[i] * wy[j] * wz[k]
                    particle_weight = weight * shape_weight
                    moment = flux * odd_weights[i] if spherical else particle_weight * u
                    velocity_numerator_tile = velocity_numerator_tile.at[ix, iy, iz].add(
                        moment,
                        mode="drop",
                    )
                    velocity_weight_tile = velocity_weight_tile.at[ix, iy, iz].add(
                        particle_weight,
                        mode="drop",
                    )
        # deposit the velocity moment and its matching shape weight on the same stencil

        return velocity_numerator_tile, velocity_weight_tile

    tx, ty, tz = jnp.meshgrid(
        jnp.arange(ntx),
        jnp.arange(nty),
        jnp.arange(ntz),
        indexing="ij",
    )
    # build the tile index arrays for each dimension

    deposit_velocity = deposit_one_tile
    deposit_velocity = jax.vmap(deposit_velocity, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0)
    deposit_velocity = jax.vmap(deposit_velocity, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0)
    deposit_velocity = jax.vmap(deposit_velocity, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0)
    # vectorize the deposit_one_tile function over the tile indices using jax.vmap

    velocity_numerator, velocity_weight = deposit_velocity(particles.x, particles.u, particles.active, tx, ty, tz)
    # deposit the velocity numerator and denominator for all tiles

    if spherical:
        nr = static_parameters.tile_shape[0]
        ray = (0, 0, 0, slice(g, g+nr), g, g)
        volume = shell_volumes(nr, dx)
        number = velocity_weight[ray] / volume
        flux = velocity_numerator[ray] / volume
        mean = jnp.where(number != 0., flux / jnp.where(number != 0., number, 1.), 0.)
        return jnp.zeros_like(field).at[ray].set(mean.astype(field.dtype))

    velocity_numerator = fold_tiled_ghost_cells(
        velocity_numerator,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
        reflecting_parity=particle_vector_reflecting_parity(direction),
    )
    velocity_weight = fold_tiled_ghost_cells(
        velocity_weight,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
    )
    # transfer guard-cell deposits into adjacent tiles or reflect them at a
    # physical wall with the parity of the deposited moment

    velocity_numerator = update_tiled_ghost_cells(
        velocity_numerator,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
        reflecting_parity=particle_vector_reflecting_parity(direction),
    )
    velocity_weight = update_tiled_ghost_cells(
        velocity_weight,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
    )
    # refresh halos from the completed interiors using the particle boundary conditions

    occupied = velocity_weight > 0.0
    field = jnp.where(occupied, velocity_numerator / jnp.where(occupied, velocity_weight, 1.0), 0.0)
    # compute the local fluid velocity and leave cells with no deposited particle weight at zero

    return field


def compute_velocity_field(particles, field, direction, static_parameters, dynamic_parameters, species_config=None):

    return fluid_velocity(
        particles,
        species_config,
        field,
        int(direction),
        static_parameters,
        dynamic_parameters,
    )
