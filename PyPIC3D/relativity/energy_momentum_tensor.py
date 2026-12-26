"""Eulerian PIC and electromagnetic sources for the BSSN equations.

The returned tuple is ``(rho, S_i, S_ij)`` on the BSSN C nodes, with
component axes first. These are physical densities, including particle rest
mass, in geometrized Gaussian units with G=c=1. BSSN receives them unscaled:
both codes share one Cartesian chart and one unit system, so no conversion
factor exists. ``static_parameters.metric_backreaction`` is the only control;
when it is off ``compute_energy_momentum_tensor`` returns zeros, leaving the
geometry a test vacuum. The leaf functions stay physical either way.
"""

from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from PyPIC3D.boundary_conditions.ghost_cells import BC_TYPE_PARTICLE, fold_tiled_ghost_cells
from PyPIC3D.deposition.shapes import center_stencil
from PyPIC3D.particles.particle_batching import (
    loop_particle_batches,
    particle_batch_indices,
    prepare_particle_batches,
)
from PyPIC3D.relativity.core import B_FIELD_LOCATIONS, D_FIELD_LOCATIONS, covariant_lorentz_factor
from PyPIC3D.relativity.filtering import binomial_source_filter, filter_gr_grid, particle_metric
from PyPIC3D.relativity.interpolate_metric import (
    interpolate_metric,
    particle_active_axes,
    safe_inactive_positions,
)


@partial(jax.jit, static_argnames=("static_parameters", "tiled"))
def electromagnetic_moments(displacement, magnetic, static_parameters, *, tiled=False):
    """Average native density products onto BSSN C nodes.

    D and B must be synchronized in time and have refreshed halos. Products
    are formed before averaging the eight shared Yee corners, retaining the
    energy of fields whose cell-centered mean vanishes. ``tiled=True`` keeps
    the PIC tile layout and guards; the coupled source path extends those
    guards to the BSSN depth before contracting with stage geometry.
    """
    from PyPIC3D.relativity.dynamical_relativity import tiles_to_bssn

    transfer = (lambda value: value) if tiled else (lambda value: tiles_to_bssn(value, static_parameters))
    shape = displacement[0].shape if tiled else tiles_to_bssn(displacement[0], static_parameters).shape
    dd = jnp.zeros((3, 3) + shape, dtype=displacement[0].dtype)
    bb = jnp.zeros_like(dd)
    db = jnp.zeros_like(dd)

    for corner in product((0, 1), repeat=3):
        d = jnp.stack(tuple(
            transfer(jnp.roll(
                value,
                tuple(c if loc == "V" else 0 for c, loc in zip(corner, location)),
                axis=(3, 4, 5),
            ))
            for value, location in zip(displacement, D_FIELD_LOCATIONS)
        ))
        b = jnp.stack(tuple(
            transfer(jnp.roll(
                value,
                tuple(c if loc == "V" else 0 for c, loc in zip(corner, location)),
                axis=(3, 4, 5),
            ))
            for value, location in zip(magnetic, B_FIELD_LOCATIONS)
        ))
        dd = dd + jnp.einsum("i...,j...->ij...", d, d) / 8.0
        bb = bb + jnp.einsum("i...,j...->ij...", b, b) / 8.0
        db = db + jnp.einsum("i...,j...->ij...", d, b) / 8.0
    return dd, bb, db


@jax.jit
def compute_electromagnetic_energy_momentum(moments, bssn_state):
    """Contract fixed density moments with the current BSSN stage geometry."""
    from JAX_BSSN.bssn.geometry import W_FLOOR_VALUE

    dd, bb, db = moments
    W = jnp.maximum(bssn_state.conformal_factor, W_FLOOR_VALUE)
    conformal = bssn_state.conformal_metric
    determinant = jnp.linalg.det(jnp.moveaxis(conformal, (0, 1), (-2, -1)))
    conformal = conformal * determinant ** (-1.0 / 3.0)

    q = dd + bb
    contraction = jnp.einsum("ij...,ij...->...", conformal, q)
    rho = W**4 * contraction / (8.0 * jnp.pi)
    momentum = W**3 * jnp.stack((
        db[1, 2] - db[2, 1],
        db[2, 0] - db[0, 2],
        db[0, 1] - db[1, 0],
    )) / (4.0 * jnp.pi)
    stress = W**2 * (
        0.5 * conformal * contraction
        - jnp.einsum("ik...,jl...,kl...->ij...", conformal, conformal, q)
    ) / (4.0 * jnp.pi)
    return rho, momentum, stress


@partial(jax.jit, static_argnames="static_parameters")
def compute_particle_energy_momentum(
    particles, species_config, metric, static_parameters, dynamic_parameters,
):
    """Deposit synchronized particles as physical rho, S_i and S_ij.

    Positions and covariant momenta must refer to the same time. Deposit
    ``m*w*(Gamma, u_i, u_i*u_j/Gamma)/d^3x`` with the configured CIC/TSC
    shape, fold tile ghosts, then divide by the destination proper volume.
    Neutral and position-frozen species still contribute their rest mass.
    Gamma uses the same filtered particle metric as the pusher. Spatial
    source filtering is applied once, after adding PIC and EM contributions
    in compute_energy_momentum_tensor; destination volumes remain unfiltered.
    """
    from PyPIC3D.relativity.dynamical_relativity import tiles_to_bssn, resize_bssn_halos

    bssn = dynamic_parameters.bssn_parameters
    tiled = bssn is not None and bssn.state.conformal_factor.ndim == 6
    if not particles.active.size:
        template = (bssn.state.conformal_factor if tiled
                    else tiles_to_bssn(metric.center.sqrt_gamma, static_parameters))
        rho = jnp.zeros_like(template)
        return rho, jnp.zeros((3,) + rho.shape, rho.dtype), jnp.zeros((3, 3) + rho.shape, rho.dtype)

    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import (
            compact_field, radial_metric_grid, shell_integrals, shell_volumes,
        )

    g = int(static_parameters.guard_cells)
    tile_shape = tuple(int(width) for width in static_parameters.tile_shape)
    local_shape = tuple(width + 2 * g for width in tile_shape)
    tile_counts = particles.active.shape[:3]
    active_axes = particle_active_axes(tile_counts, tile_shape)
    spacing = (dynamic_parameters.dx, dynamic_parameters.dy, dynamic_parameters.dz)
    weighted_mass = species_config.mass * species_config.weight
    if not spherical:
        weighted_mass = weighted_mass / (dynamic_parameters.dx * dynamic_parameters.dy * dynamic_parameters.dz)
    tiled_grid = dynamic_parameters.grids.tiled_center_grid
    stress_indices = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    particle_center = particle_metric(metric, static_parameters, dynamic_parameters)

    def deposit_one_tile(x_tile, u_tile, active_tile, grid, tile_metric, weighted_mass, spacing):
        capacity, batch_size, active_indices, n_active = prepare_particle_batches(
            active_tile, static_parameters.particle_batch_size,
        )
        if spherical:
            nr, dx = tile_shape[0], spacing[0]
            moments = jnp.zeros((4, nr), dtype=dx.dtype)
            sample_metric, sample_grid = radial_metric_grid(tile_metric, grid, g)
            inactive_indices = (g, 0, 0)
        else:
            moments = jnp.zeros((10,) + local_shape, dtype=u_tile.dtype)
            sample_metric, sample_grid = tile_metric, grid
            inactive_indices = (g, g, g)
        if capacity == 0:
            return moments

        x = x_tile.reshape(-1, 3)
        u = u_tile.reshape(-1, 3)
        slots_per_species = active_tile.shape[-1]

        def deposit_batch(batch_index, moments):
            indices, valid = particle_batch_indices(
                active_indices, n_active, batch_index, batch_size,
            )
            position = safe_inactive_positions(x[indices], valid, grid, active_axes, g)
            u_cov = jnp.where(valid[:, None], u[indices], 0.0)
            sampled = interpolate_metric(
                sample_metric, position, sample_grid, static_parameters.metric,
                active_axes, inactive_indices, derivatives=False,
            )
            Gamma = covariant_lorentz_factor(u_cov, sampled.gamma_inv)
            mass = jnp.where(valid, weighted_mass[indices // slots_per_species], 0.0)

            if spherical:
                # Average the two tangential stresses before depositing. Only
                # radial momentum changes sign under reflection at the origin.
                r = position[:, 0]
                ur, uy, uz = u_cov.T
                even = jnp.stack((mass*Gamma, mass*ur**2/Gamma,
                                  mass*(uy**2 + uz**2)/(2*Gamma)))
                order = static_parameters.shape_factor
                return moments + jnp.vstack((
                    shell_integrals(r, even, nr, dx, order),
                    shell_integrals(r, mass*ur, nr, dx, order, parity=-1.),
                ))

            particle_moments = jnp.stack((
                Gamma, u_cov[:, 0], u_cov[:, 1], u_cov[:, 2],
                *(u_cov[:, i] * u_cov[:, j] / Gamma for i, j in stress_indices),
            )) * mass[None, :]

            (ix, wx), (iy, wy), (iz, wz) = center_stencil(
                position, grid, spacing, static_parameters.shape_factor, active_axes, g)

            for i in range(ix.shape[0]):
                for j in range(iy.shape[0]):
                    for k in range(iz.shape[0]):
                        shape_weight = wx[i] * wy[j] * wz[k]
                        moments = moments.at[:, ix[i], iy[j], iz[k]].add(
                            particle_moments * shape_weight[None, :], mode="drop",
                        )
            return moments

        return loop_particle_batches(deposit_batch, moments, n_active, batch_size, capacity)

    def deposit_owned_tile(x, u, active, grid, metric, weighted_mass, spacing):
        grid = tuple(axis[0, 0, 0] for axis in grid)
        metric = jax.tree.map(lambda value: value[0, 0, 0], metric)
        moments = deposit_one_tile(x[0, 0, 0], u[0, 0, 0], active[0, 0, 0],
                                   grid, metric, weighted_mass, spacing)
        return moments[None, None, None]

    # Sampling must see only this device's metric and coordinate tile. A
    # global vmap of indexed tile gathers can replicate the full geometry.
    layout = P("tile_x", "tile_y", "tile_z")
    # Replicated constants also enter the manual mesh before particle indexing.
    moments = jax.shard_map(
        deposit_owned_tile, mesh=static_parameters.field_mesh, check_vma=False,
        in_specs=(layout, layout, layout, layout, layout, P(), P()), out_specs=layout)(
            particles.x, particles.u, particles.active, tiled_grid, particle_center, weighted_mass, spacing)
    moments = jnp.moveaxis(moments, 3, 0)

    if spherical:
        # Shell integrals are still extensive. Use the destination stage metric once.
        nr = tile_shape[0]
        proper_volume = shell_volumes(nr, spacing[0]) * metric.center.sqrt_gamma[0, 0, 0, g:g+nr, g, g]
        rho, Srr, Stt, Sr = moments[:, 0, 0, 0] / proper_volume
        zero = jnp.zeros_like(rho)
        momentum = jnp.stack((Sr, zero, zero))
        stress = jnp.stack((jnp.stack((Srr, zero, zero)),
                            jnp.stack((zero, Stt, zero)), jnp.stack((zero, zero, Stt))))
        return compact_field(rho), compact_field(momentum), compact_field(stress)

    # All ten moments live on C nodes. A tensor component is odd at a wall
    # exactly when that wall normal occurs an odd number of times in its indices.
    indices = ((), (0,), (1,), (2,)) + stress_indices
    parity = tuple(tuple((-1) ** component.count(axis) for axis in range(3))
                   for component in indices)
    moments = fold_tiled_ghost_cells(
        moments, static_parameters, g, bc_type=BC_TYPE_PARTICLE,
        location=(("C", "C", "C"),) * 10, reflecting_parity=parity,
    )
    moments = moments / metric.center.sqrt_gamma[None, ...]
    moments = (resize_bssn_halos(moments, static_parameters, dynamic_parameters) if tiled
               else tiles_to_bssn(moments, static_parameters))
    rho = moments[0]
    momentum = moments[1:4]
    stress = jnp.stack((
        jnp.stack((moments[4], moments[5], moments[6])),
        jnp.stack((moments[5], moments[7], moments[8])),
        jnp.stack((moments[6], moments[8], moments[9])),
    ))
    return rho, momentum, stress


@partial(jax.jit, static_argnames=("static_parameters", "source_filter"))
def compute_energy_momentum_tensor(
    particles, species_config, moments, bssn_state, static_parameters, dynamic_parameters,
    *, source_filter="none",
):
    """Build stage sources and filter their total coordinate densities once.

    The same synchronized particles and native EM products are re-evaluated
    in each RK geometry. Filtering sqrt(gamma)*(rho,S_i,S_ij), then dividing
    by the raw stage volume, preserves periodic integrated source components.
    Native EM products precede filtering so grid-scale field energy remains.
    ``source_filter='binomial'`` selects source-only electrovacuum smoothing,
    with replicated isolated edges, independently of matched PIC filtering.

    These are the projections handed to BSSN, so a disabled
    ``metric_backreaction`` returns exact zeros rather than physical densities.
    Diagnostics that must stay physical use the leaf functions instead.
    """
    if source_filter not in ("none", "binomial"):
        raise ValueError("source_filter must be 'none' or 'binomial'")
    if source_filter != "none":
        if static_parameters.current_filter != "none":
            raise ValueError("Source-only and matched filtering cannot be combined")
        if particles.active.size:
            raise ValueError("Source-only filtering requires empty particle storage")
        if static_parameters.metric not in ("flat_cartesian", "numerical"):
            raise ValueError("Source-only filtering requires a Cartesian metric")
    if not static_parameters.metric_backreaction:
        rho = jnp.zeros_like(bssn_state.conformal_factor)
        return rho, jnp.zeros((3,) + rho.shape, rho.dtype), jnp.zeros((3, 3) + rho.shape, rho.dtype)

    tiled = bssn_state.conformal_factor.ndim == 6
    if tiled:
        from PyPIC3D.relativity.dynamical_relativity import resize_bssn_halos
        moments = tuple(resize_bssn_halos(value, static_parameters, dynamic_parameters)
                        for value in moments)
    em = compute_electromagnetic_energy_momentum(moments, bssn_state)
    total = em
    if particles.active.size:
        from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric

        metric = build_bssn_metric(bssn_state, static_parameters, dynamic_parameters)
        pic = compute_particle_energy_momentum(
            particles, species_config, metric, static_parameters, dynamic_parameters,
        )
        total = tuple(particle + field for particle, field in zip(pic, em))
    if static_parameters.current_filter == "none" and source_filter == "none":
        return total

    from JAX_BSSN.bssn.geometry import W_FLOOR_VALUE

    volume = jnp.maximum(bssn_state.conformal_factor, W_FLOOR_VALUE)**-3
    rho, momentum, stress = total
    components = jnp.stack((rho, *momentum,
                            stress[0, 0], stress[0, 1], stress[0, 2],
                            stress[1, 1], stress[1, 2], stress[2, 2]))
    if source_filter == "binomial":
        components = binomial_source_filter(
            volume * components, static_parameters.boundary_conditions,
            static_parameters=static_parameters if tiled else None,
            dynamic_parameters=dynamic_parameters if tiled else None) / volume
    else:
        filter_parameters = static_parameters
        if tiled:
            from PyPIC3D.relativity.dynamical_relativity import bssn_tile_layout
            filter_parameters = static_parameters._replace(
                guard_cells=bssn_tile_layout(static_parameters).guard_cells)
        components = filter_gr_grid(volume * components, filter_parameters, dynamic_parameters,
                                    tiled=tiled) / volume
    stress = jnp.stack((
        jnp.stack((components[4], components[5], components[6])),
        jnp.stack((components[5], components[7], components[8])),
        jnp.stack((components[6], components[8], components[9])),
    ))
    return components[0], components[1:4], stress
