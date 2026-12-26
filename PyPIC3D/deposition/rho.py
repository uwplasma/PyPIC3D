from PyPIC3D.relativity.core import GR_METRIC_SOLVERS
from functools import partial

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.ghost_cells import (
    BC_TYPE_PARTICLE,
    fold_tiled_ghost_cells,
    update_tiled_ghost_cells,
)
from PyPIC3D.deposition.shapes import center_stencil
from PyPIC3D.particles.particle_batching import (
    TILE_AXES,
    loop_particle_batches,
    particle_batch_indices,
    prepare_particle_batches,
)
from PyPIC3D.utilities.filters import tiled_digital_filter


@partial(jax.jit, static_argnames="static_parameters")
def compute_rho(
        particles,
        species_config,
        rho,
        static_parameters,
        dynamic_parameters,
):
    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    dx, dy, dz = dynamic_parameters.dx, dynamic_parameters.dy, dynamic_parameters.dz
    shape_factor = static_parameters.shape_factor
    # unpack grid and tile parameters
    g = static_parameters.guard_cells
    tiled_grid = dynamic_parameters.grids.tiled_center_grid
    # get the grid for the tiles
    ntx, nty, ntz = rho.shape[:3]
    active_axes = tuple(n * width > 1 for n, width in zip(rho.shape[:3], static_parameters.tile_shape))
    # get the number of tiles in each dimension and determine which axes are active

    species_weighted_charge = species_config.charge * species_config.weight
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import shell_center_stencil, shell_volumes

        # Accumulate charge before dividing by the radius-dependent volume.
        dtype = jnp.result_type(species_weighted_charge, particles.x, dx)
        rho_template = jnp.zeros(rho.shape[3:], dtype=dtype)
    else:
        species_weighted_charge = species_weighted_charge / (dx * dy * dz)
        rho_template = jnp.zeros_like(rho[0, 0, 0])

    def deposit_one_tile(x_tile, active_tile, tx, ty, tz):
        particle_capacity, batch_size, active_indices, n_active = prepare_particle_batches(
            active_tile,
            static_parameters.particle_batch_size,
        )
        if particle_capacity == 0:
            return rho_template

        x_flat = x_tile.reshape(-1, 3)
        slots_per_species = active_tile.shape[-1]

        grid = tuple(axis[tx, ty, tz] for axis in tiled_grid)
        # get the grid coordinates for the current tile

        def deposit_batch(batch_index, rho_tile):
            particle_indices, valid = particle_batch_indices(
                active_indices,
                n_active,
                batch_index,
                batch_size,
            )

            x_batch = x_flat[particle_indices]
            species_indices = particle_indices // slots_per_species
            q_batch = species_weighted_charge[species_indices]
            dq = jnp.where(valid, q_batch, jnp.zeros_like(q_batch))

            if spherical:
                stencil = shell_center_stencil(x_batch[:, 0], dx, shape_factor, g)
            else:
                stencil = center_stencil(x_batch, grid, (dx, dy, dz), shape_factor, active_axes, g)
            (xpts, x_weights_node), (ypts, y_weights_node), (zpts, z_weights_node) = stencil

            for i in range(xpts.shape[0]):
                for j in range(ypts.shape[0]):
                    for k in range(zpts.shape[0]):
                        rho_tile = rho_tile.at[
                            xpts[i],
                            ypts[j],
                            zpts[k],
                        ].add(
                            dq * x_weights_node[i] * y_weights_node[j] * z_weights_node[k],
                            mode="drop",
                        )
            # deposit the charge density for each stencil point in the tile

            return rho_tile

        return loop_particle_batches(deposit_batch, rho_template, n_active, batch_size, particle_capacity, TILE_AXES)



    tx, ty, tz = jnp.meshgrid(
        jnp.arange(ntx),
        jnp.arange(nty),
        jnp.arange(ntz),
        indexing="ij",
    )
    # build the tile index arrays for each dimension

    deposit_charge = deposit_one_tile
    deposit_charge = jax.vmap(deposit_charge, in_axes=(0, 0, 0, 0, 0), axis_name=TILE_AXES[2])
    deposit_charge = jax.vmap(deposit_charge, in_axes=(0, 0, 0, 0, 0), axis_name=TILE_AXES[1])
    deposit_charge = jax.vmap(deposit_charge, in_axes=(0, 0, 0, 0, 0), axis_name=TILE_AXES[0])
    # vectorize the deposit_one_tile function over the tile indices using jax.vmap

    deposited = deposit_charge(particles.x, particles.active, tx, ty, tz)
    if spherical:
        # Origin shares were reflected in the stencil. Discard only outer overlap.
        nr = static_parameters.tile_shape[0]
        ray = (0, 0, 0, slice(g, g + nr), g, g)
        density = deposited[ray] / shell_volumes(nr, dx)
        return jnp.zeros_like(rho).at[ray].set(density.astype(rho.dtype))

    rho = fold_tiled_ghost_cells(
        deposited,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
    )
    # fold charge deposited into tile ghost cells back to the owner interiors

    if (static_parameters.solver in GR_METRIC_SOLVERS
            and static_parameters.current_filter != "none"):
        from PyPIC3D.relativity.filtering import filter_gr_grid

        # Coordinate charge and densitized current use the identical periodic
        # convolution, preserving the Esirkepov continuity equation.
        return filter_gr_grid(rho, static_parameters, dynamic_parameters, tiled=True)

    def filter(rho):
        return tiled_digital_filter(
            rho,
            dynamic_parameters.alpha,
            static_parameters,
            bc_type=BC_TYPE_PARTICLE,
        )

    rho = jax.lax.cond(
        static_parameters.current_filter == "digital",
        filter,
        lambda rho: update_tiled_ghost_cells(
            rho,
            static_parameters,
            g,
            bc_type=BC_TYPE_PARTICLE,
        ),
        rho,
    )
    # apply an additional digital filter to the charge density if specified in the static parameters


    
    return rho
