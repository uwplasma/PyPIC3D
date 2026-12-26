from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from PyPIC3D.boundary_conditions.ghost_cells import (
    BC_TYPE_PARTICLE,
    fold_tiled_ghost_cells,
    update_tiled_ghost_cells,
)
from PyPIC3D.boundary_conditions.grid_and_stencil import (
    collapse_tiled_axis_stencil,
    prepare_particle_axis_stencil,
)
from PyPIC3D.deposition.shapes import get_first_order_weights, get_second_order_weights
from PyPIC3D.particles.particle_batching import (
    loop_particle_batches,
    particle_batch_indices,
    prepare_particle_batches,
)
from PyPIC3D.relativity.core import D_FIELD_LOCATIONS, contravariant_three_velocity
from PyPIC3D.relativity.interpolate_metric import interpolate_metric, safe_inactive_positions
from PyPIC3D.relativity.filtering import filter_gr_grid, particle_metric


@partial(jax.jit, static_argnames="static_parameters")
def GR_direct_deposition(
    particles,
    species_config,
    J,
    metric,
    static_parameters,
    dynamic_parameters,
):
    """
    Deposit midpoint current in the supplied 3+1 metric.

    ``particles.u`` stores covariant spatial components ``u_i``.  Deposition,
    ghost folding, and filtering operate on, and return, the conformal current
    of the densitized Maxwell update

        sqrt(gamma) J^i = (q / d^3x) * S(x) * (alpha v^i - beta^i).

    For folded shells, accumulate q dr/dt on radial faces before dividing
    by the staggered shell volumes and reconstructing Cartesian support.
    """

    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    if spherical:
        from PyPIC3D.pusher.hybrid_boris_geodesic import coordinate_velocity
        from PyPIC3D.relativity.spherical_symmetry import (
            radial_metric_grid, refresh_vector, shell_integrals, shell_volumes,
        )

    center_metric = particle_metric(metric, static_parameters, dynamic_parameters)
    tile_shape = tuple(int(width) for width in static_parameters.tile_shape)
    g = int(static_parameters.guard_cells)
    tiled_grid = dynamic_parameters.grids.tiled_center_grid
    grid = dynamic_parameters.grids.center
    dx = dynamic_parameters.dx
    dy = dynamic_parameters.dy
    dz = dynamic_parameters.dz

    Jx_tiles, Jy_tiles, Jz_tiles = J
    ntx, nty, ntz = Jx_tiles.shape[:3]
    tile_nx, tile_ny, tile_nz = tile_shape
    local_Nx = tile_nx + 2 * g
    local_Ny = tile_ny + 2 * g
    local_Nz = tile_nz + 2 * g
    shape_factor = static_parameters.shape_factor

    reduced_x = int(tile_nx) == 1 and int(ntx) == 1
    reduced_y = int(tile_ny) == 1 and int(nty) == 1
    reduced_z = int(tile_nz) == 1 and int(ntz) == 1

    local_bc = 2
    species_weighted_charge = species_config.charge * species_config.weight

    def deposit_particle_batch(position, u_cov, valid, species_indices, current,
                               tx, ty, tz, center_grid, tile_metric, parameters):
        grid, (dx, dy, dz), species_weighted_charge, update_x = parameters
        active_axes = (not reduced_x, not reduced_y, not reduced_z)
        # Padded entries must remain finite in both the metric and shape stencils.
        position = safe_inactive_positions(position, valid, center_grid, active_axes, g)
        x, y, z = (position[:, axis] for axis in range(3))
        u_cov = jnp.where(valid[:, None], u_cov, 0.)
        active = valid.astype(x.dtype)
        q = jnp.where(valid, species_weighted_charge[species_indices], 0.)
        update_x1 = update_x[species_indices, 0]
        update_x2 = update_x[species_indices, 1]
        update_x3 = update_x[species_indices, 2]
        if spherical:
            tile_metric, center_grid = radial_metric_grid(tile_metric, center_grid, g)

        metric_at_particles = interpolate_metric(
            tile_metric,
            position,
            center_grid,
            static_parameters.metric,
            active_axes,
            (g, 0, 0) if spherical else (g, g, g),
            derivatives=False,
        )
        if spherical:
            # Only the radial face current is independent. Mask the complete
            # coordinate velocity, including the shift, for frozen species.
            vr = coordinate_velocity(u_cov, metric_at_particles)[:, 0]
            vr = jnp.where(valid & update_x1, vr, 0.)
            radial = shell_integrals(x, q * vr, tile_nx, dx, shape_factor, offset=1., parity=-1.)
            return (current[0] + radial,)

        dq = q / (dx * dy * dz)
        v_con = contravariant_three_velocity(u_cov, metric_at_particles.gamma_inv)
        source_velocity = metric_at_particles.lapse[:, jnp.newaxis] * v_con - metric_at_particles.shift
        vx = source_velocity[:, 0]
        vy = source_velocity[:, 1]
        vz = source_velocity[:, 2]

        x_grid, y_grid, z_grid = grid

        x, _, deltax_node, xpts_node = prepare_particle_axis_stencil(
            x,
            x_grid,
            x_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_nx * dx,
            ghost_cells=True,
        )
        _, _, deltax_face, xpts_face = prepare_particle_axis_stencil(
            x,
            x_grid + 0.5 * dx,
            x_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_nx * dx,
            ghost_cells=True,
        )
        y, _, deltay_node, ypts_node = prepare_particle_axis_stencil(
            y,
            y_grid,
            y_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_ny * dy,
            ghost_cells=True,
        )
        _, _, deltay_face, ypts_face = prepare_particle_axis_stencil(
            y,
            y_grid + 0.5 * dy,
            y_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_ny * dy,
            ghost_cells=True,
        )
        z, _, deltaz_node, zpts_node = prepare_particle_axis_stencil(
            z,
            z_grid,
            z_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_nz * dz,
            ghost_cells=True,
        )
        _, _, deltaz_face, zpts_face = prepare_particle_axis_stencil(
            z,
            z_grid + 0.5 * dz,
            z_grid.shape[0],
            shape_factor,
            local_bc,
            wind=tile_nz * dz,
            ghost_cells=True,
        )
        # Center- and vertex-located quantities need independent anchors.

        x_weights_node, y_weights_node, z_weights_node = jax.lax.cond(
            shape_factor == 1,
            lambda _: get_first_order_weights(deltax_node, deltay_node, deltaz_node, dx, dy, dz),
            lambda _: get_second_order_weights(deltax_node, deltay_node, deltaz_node, dx, dy, dz),
            operand=None,
        )
        x_weights_face, y_weights_face, z_weights_face = jax.lax.cond(
            shape_factor == 1,
            lambda _: get_first_order_weights(deltax_face, deltay_face, deltaz_face, dx, dy, dz),
            lambda _: get_second_order_weights(deltax_face, deltay_face, deltaz_face, dx, dy, dz),
            operand=None,
        )

        xpts_node = jnp.asarray(xpts_node)
        ypts_node = jnp.asarray(ypts_node)
        zpts_node = jnp.asarray(zpts_node)
        xpts_face = jnp.asarray(xpts_face)
        ypts_face = jnp.asarray(ypts_face)
        zpts_face = jnp.asarray(zpts_face)
        x_local_offset = tx * tile_nx - (g - 1)
        y_local_offset = ty * tile_ny - (g - 1)
        z_local_offset = tz * tile_nz - (g - 1)
        xpts_node = xpts_node - x_local_offset
        xpts_face = xpts_face - x_local_offset
        ypts_node = ypts_node - y_local_offset
        ypts_face = ypts_face - y_local_offset
        zpts_node = zpts_node - z_local_offset
        zpts_face = zpts_face - z_local_offset
        x_weights_node = jnp.asarray(x_weights_node)
        y_weights_node = jnp.asarray(y_weights_node)
        z_weights_node = jnp.asarray(z_weights_node)
        x_weights_face = jnp.asarray(x_weights_face)
        y_weights_face = jnp.asarray(y_weights_face)
        z_weights_face = jnp.asarray(z_weights_face)

        xpts_node, x_weights_node = collapse_tiled_axis_stencil(
            xpts_node, x_weights_node, local_Nx, reduced_x, g
        )
        xpts_face, x_weights_face = collapse_tiled_axis_stencil(
            xpts_face, x_weights_face, local_Nx, reduced_x, g
        )
        ypts_node, y_weights_node = collapse_tiled_axis_stencil(
            ypts_node, y_weights_node, local_Ny, reduced_y, g
        )
        ypts_face, y_weights_face = collapse_tiled_axis_stencil(
            ypts_face, y_weights_face, local_Ny, reduced_y, g
        )
        zpts_node, z_weights_node = collapse_tiled_axis_stencil(
            zpts_node, z_weights_node, local_Nz, reduced_z, g
        )
        zpts_face, z_weights_face = collapse_tiled_axis_stencil(
            zpts_face, z_weights_face, local_Nz, reduced_z, g
        )

        tile_Jx, tile_Jy, tile_Jz = current

        for i in range(xpts_node.shape[0]):
            for j in range(ypts_node.shape[0]):
                for k in range(zpts_node.shape[0]):
                    tile_Jx = tile_Jx.at[xpts_face[i], ypts_node[j], zpts_node[k]].add(
                        active * update_x1 * dq * vx * x_weights_face[i] * y_weights_node[j] * z_weights_node[k],
                        mode="drop",
                    )
                    tile_Jy = tile_Jy.at[xpts_node[i], ypts_face[j], zpts_node[k]].add(
                        active * update_x2 * dq * vy * x_weights_node[i] * y_weights_face[j] * z_weights_node[k],
                        mode="drop",
                    )
                    tile_Jz = tile_Jz.at[xpts_node[i], ypts_node[j], zpts_face[k]].add(
                        active * update_x3 * dq * vz * x_weights_node[i] * y_weights_node[j] * z_weights_face[k],
                        mode="drop",
                    )

        return tile_Jx, tile_Jy, tile_Jz

    def deposit_owned_tile(x, u, active, coordinates, geometry, parameters):
        center_grid = tuple(axis[0, 0, 0] for axis in coordinates)
        tile_metric = jax.tree.map(lambda value: value[0, 0, 0], geometry)
        tile_index = tuple(jax.lax.axis_index(axis) for axis in ("tile_x", "tile_y", "tile_z"))
        active_tile = active[0, 0, 0]
        capacity, batch_size, active_indices, n_active = prepare_particle_batches(
            active_tile, static_parameters.particle_batch_size,
        )
        if spherical:
            current = (jnp.zeros(tile_nx, dtype=dx.dtype),)
        else:
            current = tuple(jnp.zeros(value.shape[3:], dtype=value.dtype) for value in J)
        if capacity == 0:
            return tuple(value[None, None, None] for value in current)

        x_flat = x[0, 0, 0].reshape(-1, 3)
        u_flat = u[0, 0, 0].reshape(-1, 3)
        slots_per_species = active_tile.shape[-1]

        def deposit_batch(batch_index, current):
            indices, valid = particle_batch_indices(
                active_indices, n_active, batch_index, batch_size,
            )
            return deposit_particle_batch(
                x_flat[indices], u_flat[indices], valid, indices // slots_per_species,
                current, *tile_index, center_grid, tile_metric, parameters,
            )

        # Bound the Hermite gather by particle_batch_size and retain raw tile
        # currents until the single halo fold and matched filter below.
        current = loop_particle_batches(deposit_batch, current, n_active, batch_size, capacity)
        return tuple(value[None, None, None] for value in current)

    # Interpolation reads only the metric and coordinates on this device.
    # The global tile index still anchors the unchanged deposition stencil.
    layout = P("tile_x", "tile_y", "tile_z")
    parameters = (grid, (dx, dy, dz), species_weighted_charge, species_config.update_x)
    current = jax.shard_map(
        deposit_owned_tile, mesh=static_parameters.field_mesh, check_vma=False,
        in_specs=(layout, layout, layout, layout, layout, P()), out_specs=layout)(
            particles.x, particles.u, particles.active, tiled_grid, center_metric, parameters)

    if spherical:
        # Direct deposition uses face-centered shell volumes, not flux areas.
        radial = current[0][0, 0, 0] / shell_volumes(tile_nx, dx, offset=1.)
        return refresh_vector(J, static_parameters, D_FIELD_LOCATIONS, profile=radial)

    conformal_J = fold_tiled_ghost_cells(
        current,
        static_parameters,
        g,
        bc_type=BC_TYPE_PARTICLE,
    )

    if static_parameters.current_filter == "none":
        return update_tiled_ghost_cells(
            conformal_J, static_parameters, g, bc_type=BC_TYPE_PARTICLE)
    return tuple(filter_gr_grid(value, static_parameters, dynamic_parameters, tiled=True)
                 for value in conformal_J)
