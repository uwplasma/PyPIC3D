"""Spherical Cartoon geometry, shell sources, and particle frame rotations.

BSSN stores four parity ghosts followed by positive half-cell radii. PIC
keeps its tiled Yee arrays: only the positive radial D profile is independent;
the remaining samples are Cartesian support for curls and particle gathers.
Particles represent complete shells, with their full covariant momentum.
"""

import jax
import jax.numpy as jnp

from JAX_BSSN.cartoon.interpolation import lagrange6_nonperiodic
from JAX_BSSN.cartoon.spherical_symmetry.reconstruction import (
    CARTOON_GHOST_CELLS, radial_interpolate, transformation_matrix, enforce_spherical_symmetry,
    reconstruct_cartoon_support, project_cartoon_rhs,
)
from JAX_BSSN.cartoon.symmetry import reflect
from JAX_BSSN.evolution.time_evolve import (
    enforce_algebraic_constraints, compute_bssn_rhs_with_matter,
)
from PyPIC3D.deposition.shapes import get_axis_weights
from PyPIC3D.relativity.core import D_FIELD_LOCATIONS, location_grid


def fold_particles(particles):
    """Rotate a trial Cartesian position and covector back onto +x."""
    x = jnp.where(particles.active[..., None], particles.x, 0.)
    radius = jnp.linalg.norm(x, axis=-1)
    # At the origin keep the incoming frame until the next displacement.
    direction = jnp.where((radius > 0)[..., None], x, jnp.array((1., 0., 0.)))
    rotation = transformation_matrix(*jnp.moveaxis(direction, -1, 0))
    u = jnp.einsum("ij..., ...i->...j", rotation, particles.u)
    position = jnp.stack((radius, jnp.zeros_like(radius), jnp.zeros_like(radius)), axis=-1)
    return particles._replace(
        x=jnp.where(particles.active[..., None], position, particles.x),
        u=jnp.where(particles.active[..., None], u, particles.u))


def finite_shells(particles):
    """A failed orbit must stay visible, even below the lapse cutoff."""
    return jnp.all(jnp.isfinite(particles.x) & jnp.isfinite(particles.u), axis=-1)


def particle_boundary(particles, static, dynamic):
    """Absorb shells that leave the outer radial face after folding."""
    radius_max = static.tile_shape[0] * dynamic.dx
    escaped = finite_shells(particles) & (particles.x[..., 0] > radius_max)
    return particles._replace(active=particles.active & ~escaped)


def prepare_state(state):
    # Spherical projection changes the determinant and trace, so it precedes
    # algebraic projection, just as in JAX_BSSN's spherical RK4 stepper.
    return enforce_algebraic_constraints(enforce_spherical_symmetry(state))


def compact_field(positive):
    """Attach four parity ghosts to scalar, vector, or tensor radial data."""
    rank = positive.ndim - 1
    parity = jnp.array((-1., 1., 1.))
    if rank == 0:
        parity = 1.
    elif rank == 2:
        parity = parity[:, None] * parity[None, :]
    return reflect(positive, parity, axis=-1, count=4)[..., :, None, None]


def extend_profile(positive, dx, *, offset, asymptotic=0., power=1):
    """Continue a radial profile through the PIC outer guards and interpolation stencil."""
    edge = (positive.shape[-1] - 1 + offset) * dx
    outside = edge + dx * jnp.arange(1, 9)
    tail = asymptotic + (positive[..., -1:] - asymptotic) * (edge / outside)**power
    return jnp.concatenate((positive, tail), axis=-1)


def sample_profile(positive, radius, dx, *, parity=1., asymptotic=0.):
    """Interpolate half-cell BSSN samples with their radial parity."""
    extended = extend_profile(positive, dx, offset=.5, asymptotic=asymptotic)
    return radial_interpolate(extended, radius, dx, parity, asymptotic)


def reconstruct_field(field, x, y, z, dx, asymptotic=0.):
    """Rotate independent radial/tangential profiles onto Cartesian support."""
    x, y, z = jnp.broadcast_arrays(x, y, z)
    radius = jnp.sqrt(x*x + y*y + z*z)
    profile = field[..., 4:, 0, 0]
    rank = field.ndim - 3
    if rank == 0:
        return sample_profile(profile, radius, dx, asymptotic=asymptotic)

    safe_x = jnp.where(radius > 0., x, 1.)
    rotation = transformation_matrix(safe_x, y, z)
    if rank == 1:
        radial = sample_profile(profile[0], radius, dx, parity=-1.)
        return rotation[:, 0] * radial
    radial = sample_profile(profile[0, 0], radius, dx, asymptotic=asymptotic)
    tangential = sample_profile(.5 * (profile[1, 1] + profile[2, 2]), radius, dx, asymptotic=asymptotic)
    # Smooth tensors are isotropic at the origin. Avoid an arbitrary radial
    # frame there when interpolation leaves a small rr-tt truncation error.
    radial = jnp.where(radius > 0., radial, tangential)
    identity = jnp.eye(3).reshape((3, 3) + (1,) * radius.ndim)
    return identity * tangential + jnp.einsum("i...,j...->ij...", rotation[:, 0], rotation[:, 0]) * (radial - tangential)


def reconstruct_metric(state, dynamic, location):
    """Sample conformal fields directly at the requested Yee coordinates."""
    axes = location_grid(dynamic.grids.tiled_center_grid, dynamic.grids.tiled_vertex_grid, location)
    x, y, z = (axis[0, 0, 0] for axis in axes)
    x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]

    W = reconstruct_field(state.conformal_factor, x, y, z, dynamic.dx, 1.)
    lapse = reconstruct_field(state.lapse, x, y, z, dynamic.dx, 1.)
    beta = jnp.moveaxis(reconstruct_field(state.shift, x, y, z, dynamic.dx), 0, -1)
    conformal = reconstruct_field(state.conformal_metric, x, y, z, dynamic.dx, 1.)
    conformal = jnp.moveaxis(conformal, (0, 1), (-2, -1))
    return tuple(value[None, None, None] for value in (W, lapse, beta, conformal))


def refresh_vector(vector, static, locations, *, magnetic=False, profile=None):
    """Fill Cartesian Yee support from the authoritative radial profile.

    Currents supply the deposited profile directly. For D the positive
    x faces already contain the updated radial values.
    A regular spherical magnetic field is zero (no magnetic monopole).
    Electric/current profiles are densities in a Cartesian chart: rotations
    have unit determinant and require no additional metric rescaling.
    """
    if magnetic:
        return tuple(jnp.zeros_like(value) for value in vector)
    g, nr = static.guard_cells, static.tile_shape[0]
    dx = static.bssn_evolution_parameters.dx
    if profile is None:
        profile = vector[0][0, 0, 0, g:g+nr, g, g]
    else:
        profile = jnp.asarray(profile, dtype=vector[0].dtype)

    # The x faces lie at integer radii. Odd reflection places the origin at
    # index g in the interpolation stencil and at g-1 in the Yee array.
    extended = extend_profile(profile, dx, offset=1., power=2)
    signed = jnp.concatenate((-extended[:g][::-1], jnp.zeros_like(profile[:1]), extended))

    # In cell units the first center is (1/2, 0, 0). Each vertex is half
    # a cell farther along its axis.
    transverse = jnp.arange(-g, g+1)
    center = (jnp.arange(-g, nr+g) + .5, transverse, transverse)
    vertex = tuple(axis + .5 for axis in center)
    result = []
    for i, location in enumerate(locations):
        x, y, z = (axis*dx for axis in location_grid(center, vertex, location))
        y, z = jnp.meshgrid(y, z, indexing="ij")
        if i == 0:
            # Only the x faces contain the known ray at y = z = 0.
            column = y.size // 2
            y, z = jnp.delete(y, column), jnp.delete(z, column)

        # Interpolate and rotate at this component's own staggered faces.
        x, y, z = x[:, None], y.ravel(), z.ravel()
        radius = jnp.sqrt(x*x + y*y + z*z)
        radial = lagrange6_nonperiodic(signed, radius/dx + g)
        rotation = transformation_matrix(x, y, z)
        component = rotation[i, 0] * radial
        if i == 0:
            ray = signed[1:1+x.size, None]
            component = jnp.concatenate((component[:, :column], ray, component[:, column:]), axis=1)
        result.append(component.reshape(vector[i].shape))
    return tuple(result)


def radial_shape_stencil(radius, dx, shape_order, *, offset=.5, parity=1.):
    """Reflect CIC/TSC shares across the regular origin with component parity."""
    q = radius / dx - offset
    anchor = jnp.floor(q + (0.5 if shape_order == 2 else 0.)).astype(jnp.int32)
    weights = get_axis_weights((q - anchor)*dx, dx, shape_order)
    index = anchor[None, ...] + jnp.arange(-1, 2).reshape((3,) + (1,)*radius.ndim)
    weights = weights * jnp.where(index < 0, parity, 1.)
    index = jnp.where(index < 0, -index - (1 if offset == .5 else 2), index)
    return index, weights


def shell_center_stencil(radius, dx, shape_order, g):
    """Place reflected shell shares on the single physical ray of a PIC tile."""
    index, weights = radial_shape_stencil(radius, dx, shape_order)
    transverse = jnp.full((1, radius.size), g), jnp.ones_like(weights[:1])
    return (index + g, weights), transverse, transverse


def shell_integrals(radius, values, nr, dx, shape_order, *, offset=.5, parity=1.):
    """Sum particle weights in each shell using the reflected CIC/TSC stencil."""
    index, weights = radial_shape_stencil(radius, dx, shape_order, offset=offset,
                                         parity=parity)
    result = jnp.zeros(values.shape[:-1] + (nr,), jnp.result_type(values, weights))
    for k in range(3):
        target = jnp.where((index[k] >= 0) & (index[k] < nr), index[k], nr)
        result = result.at[..., target].add(values * weights[k], mode="drop")
    return result


def shell_volumes(nr, dx, offset=.5):
    """Coordinate volumes around radial centers or staggered faces."""
    r = (jnp.arange(nr) + offset)*dx
    return 4*jnp.pi/3 * ((r + .5*dx)**3 - jnp.maximum(r - .5*dx, 0.)**3)


def deposit_profile(radius, values, nr, dx, shape_order, *, offset=.5, parity=1.):
    """Convert deposited shell integrals to densities per coordinate volume."""
    result = shell_integrals(radius, values, nr, dx, shape_order, offset=offset, parity=parity)
    return result / shell_volumes(nr, dx, offset)


def radial_metric_grid(metric, grid, g):
    """Restrict a local center metric and its coordinates to the folded particle ray."""
    x, y, z = grid
    center = jax.tree.map(lambda a: a[:, g:g+1, g:g+1], metric)
    return center, (x, y[g:g+1], z[g:g+1])


def shell_charge(mask, species):
    """Signed charge of whole shells, including any overlap with the outer face."""
    counts = jnp.sum(mask, axis=(0, 1, 2, 4))
    return jnp.sum(counts * species.charge * species.weight)


def shell_flux_current(flux, template, static, dynamic):
    """Convert charge per unit time through each sphere to a densitized Yee current."""
    faces = (1 + jnp.arange(static.tile_shape[0]))*dynamic.dx
    radial = flux/(4*jnp.pi*faces**2)
    return refresh_vector(template, static, D_FIELD_LOCATIONS, profile=radial)


def shell_current(current, particles, escaped, species, static, dynamic):
    """Convert the Cartesian Esirkepov deposit to flux through spherical faces."""
    g, nr = static.guard_cells, static.tile_shape[0]
    flux = current[0][0, 0, 0, g:g+nr, g, g] * dynamic.dy * dynamic.dz

    def escape_flux(flux):
        # The endpoint deposit already moved the shell past the outer face.
        # Transport only the portion of its shape still overlapping the grid.
        radius = jnp.where(escaped, particles.x[..., 0], 0.)
        q = escaped * (species.charge * species.weight)[:, None]
        Q = shell_integrals(radius.ravel(), q.ravel(), nr, dynamic.dx, static.shape_factor)
        return flux + jnp.cumsum(Q) / dynamic.dt

    flux = jax.lax.cond(jnp.any(escaped), escape_flux, lambda f: f, flux)
    return shell_flux_current(flux, current, static, dynamic)


def reconstruct_sources(state, parameters, *profiles):
    """Reconstruct the same Cartesian support for evolution and constraint checks."""
    support = reconstruct_cartoon_support(state, parameters)
    # Interpolating components independently loses determinant and trace constraints.
    support = enforce_algebraic_constraints(support)
    x = (jnp.arange(state.lapse.shape[0]) - 3.5)[:, None, None] * parameters.dx
    transverse = (jnp.arange(9) - 4) * parameters.dx
    y, z = transverse[None, :, None], transverse[None, None, :]
    sources = tuple(reconstruct_field(v, x, y, z, parameters.dx) for v in profiles)
    return support, sources


def gravity_rhs(state, parameters, rho, momentum, stress):
    slicing = {}
    if parameters.gauge == 2:
        from JAX_BSSN.bssn.shift_and_lapse import curvature_volume_integrals

        # Use this RK stage's physical shells before reconstructing Cartesian support.
        g = CARTOON_GHOST_CELLS
        K = state.trace_K[g:]
        W = state.conformal_factor[g:]
        metric = enforce_spherical_symmetry(state).conformal_metric[:, :, g:]
        edges = jnp.arange(K.shape[0]+1, dtype=K.dtype)*parameters.dx
        # The common 4π/3 cancels in the proper-volume mean.
        weights = jnp.diff(edges**3)[:, None, None]
        integral_K, volume = curvature_volume_integrals(K, W, metric, weights)
        slicing["mean_K"] = integral_K/volume

    support, sources = reconstruct_sources(state, parameters, rho, momentum, stress)
    rhs = compute_bssn_rhs_with_matter(support, parameters, *sources, **slicing)
    return project_cartoon_rhs(rhs)
