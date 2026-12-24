
from PyPIC3D.relativity.core import DYNAMIC_METRIC_SOLVERS
from typing import NamedTuple

import jax
import jax.numpy as jnp

from PyPIC3D.relativity.field_state import physical_fields, physical_vector, synchronized_physical_fields
from PyPIC3D.diagnostics.static_metric import total_charge_density
from PyPIC3D.diagnostics.fluid_quantities import compute_velocity_field
from PyPIC3D.particles.particle_class import TiledParticles
from PyPIC3D.utilities.grids import grid_domain_bounds


class ParticleOutputRecord(NamedTuple):
    name: str
    species_index: int
    x: jnp.ndarray
    x_diagnostic: jnp.ndarray
    u: jnp.ndarray
    charge: jnp.ndarray
    mass: jnp.ndarray
    weight: jnp.ndarray


def _is_tiled_scalar(field):
    return getattr(field, "ndim", 0) == 6


def _is_tiled_vector(field):
    return (
        isinstance(field, (list, tuple))
        and len(field) == 3
        and _is_tiled_scalar(field[0])
    )


def _tile_shape_from_static_parameters(static_parameters):
    return tuple(int(width) for width in static_parameters.tile_shape)


def _guard_depth_from_static_parameters(static_parameters):
    return int(static_parameters.guard_cells)


def assemble_tiled_scalar_field(field_tiles, static_parameters, tile_shape, num_guard_cells=2):
    """
    Assemble compact field tiles back into one global ghost-celled field.

    This compatibility helper is for serial output and test references.
    The shared MPI writer consumes addressable tile chunks directly and
    does not call this global assembly path.
    """

    field_tiles = jnp.asarray(jax.device_get(field_tiles))
    tile_nx, tile_ny, tile_nz = [int(width) for width in tile_shape]
    g = int(num_guard_cells)
    ntx, nty, ntz = field_tiles.shape[:3]
    Nx = int(ntx) * tile_nx
    Ny = int(nty) * tile_ny
    Nz = int(ntz) * tile_nz

    field = jnp.zeros((Nx + 2, Ny + 2, Nz + 2), dtype=field_tiles.dtype)

    for tx in range(ntx):
        for ty in range(nty):
            for tz in range(ntz):
                tile_with_one_guard = field_tiles[
                    tx,
                    ty,
                    tz,
                    g - 1:g + tile_nx + 1,
                    g - 1:g + tile_ny + 1,
                    g - 1:g + tile_nz + 1,
                ]
                ix = tx * tile_nx
                iy = ty * tile_ny
                iz = tz * tile_nz
                field = field.at[ix:ix + tile_nx + 2, iy:iy + tile_ny + 2, iz:iz + tile_nz + 2].set(tile_with_one_guard)

    return field


def assemble_tiled_vector_field(field_tiles, static_parameters, tile_shape, num_guard_cells=2):
    """
    Assemble tiled vector-field components into ordinary ghost-celled arrays.
    """

    return tuple(assemble_tiled_scalar_field(component, static_parameters, tile_shape, num_guard_cells) for component in field_tiles)


def scalar_field_for_output(field, static_parameters):
    """
    Return an ordinary ghost-celled scalar field for file formats.

    This preserves the legacy serial writer contract. The shared MPI
    writer consumes tile-major arrays without this conversion.
    """

    if not _is_tiled_scalar(field):
        return field

    tile_shape = _tile_shape_from_static_parameters(static_parameters)
    g = _guard_depth_from_static_parameters(static_parameters)
    return assemble_tiled_scalar_field(field, static_parameters, tile_shape, num_guard_cells=g)


def vector_field_for_output(field, static_parameters):
    """
    Return ordinary ghost-celled vector components for file formats.
    """

    if not _is_tiled_vector(field):
        return field

    tile_shape = _tile_shape_from_static_parameters(static_parameters)
    g = _guard_depth_from_static_parameters(static_parameters)
    return assemble_tiled_vector_field(field, static_parameters, tile_shape, num_guard_cells=g)


def particle_three_velocity(particles, center_metric, static_parameters, dynamic_parameters):
    """Sample the metric and convert covariant momenta on their owning tiles."""
    from jax.sharding import PartitionSpec as P
    from PyPIC3D.relativity.interpolate_metric import (
        interpolate_metric, particle_active_axes, safe_inactive_positions,
    )
    from PyPIC3D.relativity.core import contravariant_three_velocity

    g = static_parameters.guard_cells
    active_axes = particle_active_axes(particles.active.shape[:3], static_parameters.tile_shape)
    layout = P("tile_x", "tile_y", "tile_z")

    def one_tile(x, u, active, metric, grid):
        x, u, active = x[0, 0, 0], u[0, 0, 0], active[0, 0, 0]
        metric = jax.tree.map(lambda a: a[0, 0, 0], metric)
        grid = tuple(a[0, 0, 0] for a in grid)
        x = safe_inactive_positions(x, active, grid, active_axes, g)
        sampled = interpolate_metric(
            metric, x, grid, static_parameters.metric, active_axes, (g, g, g), derivatives=False)
        velocity = contravariant_three_velocity(jnp.where(active[..., None], u, 0.0), sampled.gamma_inv)
        return jnp.where(active[..., None], velocity, 0.0)[None, None, None]

    # Metric gathers stay inside a device's local tile. Indexing a global
    # metric by vmapped tile IDs would replicate the full metric during output.
    return jax.shard_map(one_tile, mesh=static_parameters.field_mesh,
                         in_specs=(layout, layout, layout, layout, layout), out_specs=layout)(
        particles.x, particles.u, particles.active, center_metric,
        dynamic_parameters.grids.tiled_center_grid)


def build_field_output_map(
        fields,
        particles,
        species_config,
        static_parameters,
        dynamic_parameters,
        include_fluid_velocity=False,
        include_charge_density=False,
):
    """
    Select the tiled mesh quantities written by field diagnostics.

    E, B, and J are the default output contract. Charge density and fluid
    velocity are only calculated when explicitly requested. For dynamical
    lapse deletion, rho is the total physical charge density of live particles
    and punctures.
    """

    dynamic_metric = getattr(static_parameters, "solver", None) in DYNAMIC_METRIC_SOLVERS
    if getattr(static_parameters, "solver", None) == "static_metric":
        fields = physical_fields(fields)
    E, B, J, rho, *_rest = fields
    if dynamic_metric:
        E, B = synchronized_physical_fields(fields)
        J = physical_vector(J, fields[6].D)
    field_map = {
        "E": E,
        "B": B,
        "J": J,
    }
    if dynamic_metric:
        from PyPIC3D.relativity.dynamical_relativity import bssn_to_tiles, crop_bssn_halos

        state = dynamic_parameters.bssn_parameters.state
        transfer = crop_bssn_halos if state.conformal_factor.ndim == 6 else bssn_to_tiles
        if static_parameters.solver == "dynamic_metric_spherical_sym":
            from PyPIC3D.relativity.spherical_symmetry import reconstruct_field
            axes = tuple(axis[0, 0, 0] for axis in dynamic_parameters.grids.tiled_center_grid)
            x, y, z = axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :]
            state = state._replace(**{
                name: reconstruct_field(getattr(state, name), x, y, z, dynamic_parameters.dx,
                                        1. if name in ("conformal_factor", "lapse", "conformal_metric") else 0.)
                for name in state._fields})
            transfer = lambda value, static: value[None, None, None]
        for name in ("conformal_factor", "trace_K", "lapse"):
            field_map[name] = transfer(getattr(state, name), static_parameters)
        for name in ("conformal_connection", "shift"):
            field_map[name] = tuple(transfer(getattr(state, name)[i], static_parameters)
                                    for i in range(3))
        for name in ("conformal_metric", "traceless_K"):
            for i in range(3):
                for j in range(i, 3):
                    field_map[f"{name}_{'xyz'[i]}{'xyz'[j]}"] = transfer(
                        getattr(state, name)[i, j], static_parameters)
    if getattr(static_parameters, "solver", None) == "dark_matter_yee":
        from PyPIC3D.solvers.dark_matter_yee.dark_photon_fields import synchronized_dark_fields
        dark_E, dark_A, dark_phi, dark_B = synchronized_dark_fields(
            fields[7], static_parameters, dynamic_parameters, None if fields[6] is None else fields[6][1],
        )
        field_map.update(dark_E=dark_E, dark_A=dark_A, dark_phi=dark_phi, dark_B=dark_B)

    if include_charge_density:
        field_map["rho"] = total_charge_density(
            particles,
            species_config,
            rho,
            static_parameters,
            dynamic_parameters,
        )
        if dynamic_metric:
            field_map["rho"] = field_map["rho"] / fields[6].center.sqrt_gamma

    if include_fluid_velocity:
        if dynamic_metric:
            from PyPIC3D.relativity.dynamical_relativity import synchronize_particles

            particles = synchronize_particles(particles, species_config, fields,
                                               static_parameters, dynamic_parameters)
            particles = particles._replace(u=particle_three_velocity(
                particles, fields[6].center, static_parameters, dynamic_parameters))
        velocity_template = J[0]
        if static_parameters.solver == "dynamic_metric_spherical_sym":
            from PyPIC3D.relativity.spherical_symmetry import fluid_velocity
            field_map["fluid_velocity"] = fluid_velocity(
                particles, species_config, velocity_template, static_parameters, dynamic_parameters)
        else:
            field_map["fluid_velocity"] = tuple(
                compute_velocity_field(
                    particles,
                    velocity_template,
                    direction,
                    static_parameters,
                    dynamic_parameters,
                    species_config=species_config,
                )
                for direction in range(3)
            )

    return field_map


def field_map_for_output(field_map, static_parameters):
    """
    Assemble only the selected tile-major fields at the synchronous I/O boundary.
    """

    output_map = {}

    for name, field in field_map.items():
        is_vector = isinstance(field, (list, tuple)) and len(field) == 3
        if is_vector:
            output_map[name] = vector_field_for_output(field, static_parameters)
        else:
            output_map[name] = scalar_field_for_output(field, static_parameters)

    return output_map


def _axis_diagnostic_position(x, u, dt, axis_min, axis_max, bc):
    x_diagnostic = x - u * dt / 2

    if int(jnp.asarray(bc).item()) == 0:
        wind = axis_max - axis_min
        x_diagnostic = jnp.where(
            x_diagnostic > axis_max,
            x_diagnostic - wind,
            jnp.where(x_diagnostic < axis_min, x_diagnostic + wind, x_diagnostic),
        )

    return x_diagnostic


def _diagnostic_position(x, u, static_parameters, dynamic_parameters):
    particle_bc = static_parameters.particle_boundary_conditions
    dt = dynamic_parameters.dt
    x_bounds, y_bounds, z_bounds = grid_domain_bounds(dynamic_parameters)
    x_diagnostic = _axis_diagnostic_position(x[:, 0], u[:, 0], dt, x_bounds[0], x_bounds[1], particle_bc[0])
    y_diagnostic = _axis_diagnostic_position(x[:, 1], u[:, 1], dt, y_bounds[0], y_bounds[1], particle_bc[1])
    z_diagnostic = _axis_diagnostic_position(x[:, 2], u[:, 2], dt, z_bounds[0], z_bounds[1], particle_bc[2])

    return jnp.stack((x_diagnostic, y_diagnostic, z_diagnostic), axis=-1)


def particles_for_output(particles, species_config=None, species_names=None, static_parameters=None, dynamic_parameters=None):
    """
    Flatten fixed-capacity tiled particle storage for diagnostics.
    """

    if not isinstance(particles, TiledParticles):
        raise TypeError("Particle output requires TiledParticles runtime storage.")
    use_diagnostic_positions = static_parameters is not None and dynamic_parameters is not None

    n_species = particles.active.shape[3]
    output_particles = []

    for species_index in range(n_species):
        active = particles.active[:, :, :, species_index, :].reshape(-1)

        x = particles.x[:, :, :, species_index, :, :].reshape(-1, 3)[active]
        u = particles.u[:, :, :, species_index, :, :].reshape(-1, 3)[active]
        n_active = int(jnp.sum(active))
        charge = jnp.full((n_active,), species_config.charge[species_index])
        mass = jnp.full((n_active,), species_config.mass[species_index])
        weight = jnp.full((n_active,), species_config.weight[species_index])

        if species_names is None:
            name = f"species_{species_index}"
        else:
            name = species_names[species_index]

        output_particles.append(
            ParticleOutputRecord(
                name=name,
                species_index=species_index,
                x=x,
                x_diagnostic=(
                    _diagnostic_position(x, u, static_parameters, dynamic_parameters)
                    if use_diagnostic_positions
                    else x
                ),
                u=u,
                charge=charge,
                mass=mass,
                weight=weight,
            )
        )

    return output_particles
