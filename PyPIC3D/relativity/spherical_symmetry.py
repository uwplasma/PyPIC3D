"""Spherical Cartoon geometry, shell sources, and particle frame rotations.

BSSN stores four parity ghosts followed by positive half-cell radii. PIC
keeps its tiled Yee arrays: only the positive radial D profile is independent;
the remaining samples are Cartesian support for curls and particle gathers.
Particles represent complete shells, with their full covariant momentum.
"""

import jax
import jax.numpy as jnp

from JAX_BSSN.cartoon.interpolation import lagrange6_nonperiodic
from JAX_BSSN.bssn.geometry import W_FLOOR_VALUE
from JAX_BSSN.cartoon.spherical_symmetry.reconstruction import (
    radial_interpolate, transformation_matrix, enforce_spherical_symmetry,
    reconstruct_cartoon_support, project_cartoon_rhs,
)
from JAX_BSSN.cartoon.symmetry import reflect
from JAX_BSSN.evolution.time_evolve import (
    enforce_algebraic_constraints, compute_bssn_rhs_with_matter,
)
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.deposition.shapes import get_axis_weights
from PyPIC3D.relativity.core import (
    Metric, YeeMetric, D_FIELD_LOCATIONS, B_FIELD_LOCATIONS,
    covariant_lorentz_factor, location_grid,
)
from PyPIC3D.relativity.interpolate_metric import interpolate_metric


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


def sample_profile(positive, radius, dx, *, offset=.5, parity=1., asymptotic=0., power=1):
    """Use JAX_BSSN interpolation on half-cell or integer-radius samples.

    Extend the same asymptotic continuation through the PIC outer guards.
    Integer-radius odd vectors have an explicit zero at the origin; mirroring
    a half-cell stencil there would displace the parity boundary by dx/2.
    """
    edge = (positive.shape[-1] - 1 + offset) * dx
    outside = edge + dx * jnp.arange(1, 9)
    tail = asymptotic + (positive[..., -1:] - asymptotic) * (edge / outside)**power
    extended = jnp.concatenate((positive, tail), axis=-1)
    if offset == .5:
        return radial_interpolate(extended, radius, dx, parity, asymptotic)
    origin = jnp.zeros_like(extended[..., :1])
    signed = jnp.concatenate((parity * extended[..., :4][..., ::-1], origin, extended), axis=-1)
    return lagrange6_nonperiodic(signed, radius / dx + 4., axis=-1)


def reconstruct_field(field, x, y, z, dx, asymptotic=0.):
    """Rotate independent radial/tangential profiles onto Cartesian support."""
    x, y, z = jnp.broadcast_arrays(x, y, z)
    radius = jnp.sqrt(x*x + y*y + z*z)
    safe_x = jnp.where(radius > 0., x, 1.)
    rotation = transformation_matrix(safe_x, y, z)
    profile = field[..., 4:, 0, 0]
    rank = field.ndim - 3
    if rank == 0:
        return sample_profile(profile, radius, dx, asymptotic=asymptotic)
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


def build_metric(state, static, dynamic):
    """Reconstruct conformal geometry at each actual Yee sampling location."""
    def sample(location):
        axes = location_grid(dynamic.grids.tiled_center_grid, dynamic.grids.tiled_vertex_grid, location)
        x, y, z = (axis[0, 0, 0] for axis in axes)
        x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]
        W = jnp.maximum(reconstruct_field(state.conformal_factor, x, y, z, dynamic.dx, 1.), W_FLOOR_VALUE)
        lapse = reconstruct_field(state.lapse, x, y, z, dynamic.dx, 1.)
        beta = jnp.moveaxis(reconstruct_field(state.shift, x, y, z, dynamic.dx), 0, -1)
        conformal = jnp.moveaxis(reconstruct_field(state.conformal_metric, x, y, z, dynamic.dx, 1.), (0, 1), (-2, -1))
        conformal = conformal * jnp.linalg.det(conformal)[..., None, None]**(-1./3.)
        gamma = conformal / W[..., None, None]**2
        inverse = jnp.linalg.inv(conformal) * W[..., None, None]**2
        return Metric(*(value[None, None, None] for value in (lapse, beta, gamma, inverse, W**-3)))
    return YeeMetric(tuple(sample(loc) for loc in D_FIELD_LOCATIONS),
                     tuple(sample(loc) for loc in B_FIELD_LOCATIONS),
                     sample(("C", "C", "C")), sample(("V", "V", "V")))


def refresh_vector(vector, static, locations, *, magnetic=False):
    """Fill Cartesian Yee support from the authoritative radial profile.

    A regular spherical magnetic field is zero (no magnetic monopole).
    Electric/current profiles are densities in a Cartesian chart: rotations
    have unit determinant and require no additional metric rescaling.
    """
    if magnetic:
        return tuple(jnp.zeros_like(value) for value in vector)
    g, nr = static.guard_cells, static.tile_shape[0]
    dx = static.bssn_evolution_parameters.dx
    profile = vector[0][0, 0, 0, g:g+nr, g, g]
    result = []
    for i, location in enumerate(locations):
        axes = tuple((jnp.arange(n + 2*g) - g + (.5 if a == 0 else 0.) + .5*(loc == "V")) * dx
                     for a, (n, loc) in enumerate(zip(static.tile_shape, location)))
        x, y, z = jnp.broadcast_arrays(axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :])
        radius = jnp.sqrt(x*x + y*y + z*z)
        radial = sample_profile(profile, radius, dx, offset=1., parity=-1., power=2)
        direction = (x, y, z)[i] / jnp.where(radius > 0., radius, 1.)
        result.append((radial * direction)[None, None, None])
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


def shell_integrals(radius, values, nr, dx, shape_order, *, offset=.5, parity=1.):
    """Sum particle weights in each shell using the reflected CIC/TSC stencil."""
    index, weights = radial_shape_stencil(radius, dx, shape_order, offset=offset,
                                         parity=parity)
    result = jnp.zeros(values.shape[:-1] + (nr,), jnp.result_type(values, weights))
    for k in range(3):
        target = jnp.where((index[k] >= 0) & (index[k] < nr), index[k], nr)
        result = result.at[..., target].add(values * weights[k], mode="drop")
    return result


def deposit_profile(radius, values, nr, dx, shape_order, *, offset=.5, parity=1.):
    """Convert deposited shell integrals to densities per coordinate volume."""
    result = shell_integrals(radius, values, nr, dx, shape_order, offset=offset, parity=parity)
    r = (jnp.arange(nr) + offset)*dx
    volume = 4*jnp.pi/3 * ((r + .5*dx)**3 - jnp.maximum(r - .5*dx, 0.)**3)
    return result / volume


def sample_particles(particles, metric, static, dynamic):
    x = particles.x.reshape(-1, 3)
    active = particles.active.reshape(-1)
    x = jnp.where(active[:, None], x, jnp.array((.5*dynamic.dx, 0., 0.)))
    grid = tuple(axis[0, 0, 0] for axis in dynamic.grids.tiled_center_grid)
    geometry = jax.tree.map(lambda v: v[0, 0, 0], metric.center)
    sampled = interpolate_metric(geometry, x, grid, static.metric, (True, True, True),
                                 (static.guard_cells,)*3, derivatives=False)
    u = jnp.where(active[:, None], particles.u.reshape(-1, 3), 0.)
    return x, u, sampled


def shell_charge(mask, species):
    """Signed charge of whole shells, including any overlap with the outer face."""
    counts = jnp.sum(mask, axis=(0, 1, 2, 4))
    return jnp.sum(counts * species.charge * species.weight)


def charge_density(particles, species, template, static, dynamic):
    q = jnp.broadcast_to((species.charge * species.weight)[:, None], particles.active.shape[-2:]).reshape(-1)
    q = jnp.where(particles.active.reshape(-1), q, 0.)
    radius = jnp.where(particles.active.reshape(-1), particles.x[..., 0].reshape(-1), 0.)
    rho = deposit_profile(radius, q, static.tile_shape[0], dynamic.dx, static.shape_factor)
    if static.puncture_charge_transfer:
        rho += deposit_profile(jnp.zeros(1), jnp.atleast_1d(dynamic.bssn_parameters.puncture_charge),
                               static.tile_shape[0], dynamic.dx, static.shape_factor)
    g = static.guard_cells
    result = jnp.zeros_like(template)
    return result.at[0, 0, 0, g:g+static.tile_shape[0], g, g].set(rho)


def fluid_velocity(particles, species, template, static, dynamic):
    """Shell number-weighted radial mean of already converted three-velocity."""
    active = particles.active.reshape(-1)
    radius = jnp.where(active, particles.x[..., 0].reshape(-1), 0.)
    weight = jnp.broadcast_to(species.weight[:, None], particles.active.shape[-2:]).reshape(-1)
    weight = jnp.where(active, weight, 0.)
    value = jnp.where(active, weight*particles.u[..., 0].reshape(-1), 0.)
    number = deposit_profile(radius, weight, static.tile_shape[0], dynamic.dx, static.shape_factor)
    flux = deposit_profile(radius, value, static.tile_shape[0], dynamic.dx, static.shape_factor, parity=-1.)
    mean = jnp.where(number != 0., flux/jnp.where(number != 0., number, 1.), 0.)
    g = static.guard_cells
    radial = jnp.zeros_like(template).at[0, 0, 0, g:-g, g, g].set(mean)
    return radial, jnp.zeros_like(template), jnp.zeros_like(template)


def shell_flux_current(flux, template, static, dynamic, *, initial_D=False):
    """Convert charge per unit time through each sphere to a densitized Yee current."""
    g, nr = static.guard_cells, static.tile_shape[0]
    dr = dynamic.dx
    faces = (1 + jnp.arange(nr))*dr
    radial = flux/(4*jnp.pi*faces**2)
    ray = (0, 0, 0, slice(g, g+nr), g, g)
    zero = jnp.zeros_like(template[0])
    native = zero.at[ray].set(radial)
    Jx, Jy, Jz = refresh_vector((native, zero, zero), static, D_FIELD_LOCATIONS)
    if initial_D:
        # The startup transfer is applied directly to the already refreshed D.
        return Jx, Jy, Jz

    # The origin carries zero flux. On the ray the four transverse faces
    # contribute equally to div J by odd parity and y/z symmetry.
    volume = 4*jnp.pi/3*jnp.diff(faces**3, prepend=0.)
    div_shell = jnp.diff(flux, prepend=0.)/volume
    dJx_dx = jnp.diff(radial, prepend=0.)/dr
    transverse = .25*dr*(div_shell - dJx_dx)
    Jx = Jx.at[ray].set(radial)
    Jy = Jy.at[ray].set(transverse).at[0, 0, 0, g:g+nr, g-1, g].set(-transverse)
    Jz = Jz.at[ray].set(transverse).at[0, 0, 0, g:g+nr, g, g-1].set(-transverse)
    return Jx, Jy, Jz


def shell_transfer_flux(start, pushed, bounded, end, species, static, dynamic):
    """Transport the remaining endpoint charge to the outer face or the puncture."""
    nr = static.tile_shape[0]
    # A lapse mask at a geometry switch can remove a shell before the push.
    radius = jnp.where(pushed.active, pushed.x[..., 0], start.x[..., 0])
    lost = start.active & ~end.active & finite_shells(pushed)
    escaped = lost & ~bounded.active & (radius > nr*dynamic.dx)
    captured = lost & ~escaped & static.puncture_charge_transfer
    transfer = shell_charge(captured, species)
    removed = escaped | captured

    def event_flux(_):
        # Only the in-domain part of an escaping shape still needs transport.
        r = jnp.where(removed, radius, 0.)
        q = removed*(species.charge*species.weight)[:, None]
        Q = shell_integrals(r.ravel(), q.ravel(), nr, dynamic.dx, static.shape_factor)
        if static.puncture_charge_transfer:
            # Both reflected CIC and TSC place the origin charge in shell zero.
            Q = Q.at[0].add(-transfer)
        return jnp.cumsum(Q)/dynamic.dt

    flux = jax.lax.cond(jnp.any(removed), event_flux,
                        lambda _: jnp.zeros(nr, dtype=start.x.dtype), operand=None)
    return flux, transfer, shell_charge(escaped, species)


def shell_trajectory_current(start, pushed, bounded, end, species, template, static, dynamic):
    """Wrap the standard 1D Esirkepov deposit on the folded radial trajectory."""
    # Keep the same active slots at both endpoints of the physical push.
    # Inactive coordinates may contain NaNs even when their charge is zero.
    active = pushed.active
    old = start._replace(active=active, x=jnp.where(active[..., None], start.x, 0.))
    new = pushed._replace(x=jnp.where(active[..., None], pushed.x, 0.))
    Jx, _, _ = Esirkepov_current(old, new, species, template, static, dynamic)

    # Recover the charge rate through each Cartesian face before dividing
    # by spherical face area. Transfers may span many cells independently.
    g = static.guard_cells
    motion = Jx[0, 0, 0, g:-g, g, g]*dynamic.dy*dynamic.dz
    events, captured, escaped = shell_transfer_flux(start, pushed, bounded, end, species, static, dynamic)
    current = shell_flux_current(motion + events, template, static, dynamic)
    return current, captured, escaped


def shell_history_current(particles, species, template, metric, static, dynamic):
    """Instantaneous trajectory-current limit for leapfrog seeding and metric rephasing."""
    x, u, geometry = sample_particles(particles, metric, static, dynamic)
    Gamma = covariant_lorentz_factor(u, geometry.gamma_inv)
    velocity = geometry.lapse*jnp.einsum("...j,...j->...", geometry.gamma_inv[:, 0], u)/Gamma - geometry.shift[:, 0]
    charge = jnp.broadcast_to((species.charge*species.weight)[:, None], particles.active.shape)
    moving = particles.active & species.update_x[:, 0, None]
    def deposited(radius):
        return shell_integrals(radius, (charge*particles.active).ravel(), static.tile_shape[0],
                               dynamic.dx, static.shape_factor)
    _, rate = jax.jvp(deposited, (x[:, 0],), (jnp.where(moving.ravel(), velocity, 0.),))
    return shell_flux_current(-jnp.cumsum(rate), template, static, dynamic)


def direct_current(particles, species, template, metric, static, dynamic):
    x, u, geometry = sample_particles(particles, metric, static, dynamic)
    Gamma = covariant_lorentz_factor(u, geometry.gamma_inv)
    velocity = geometry.lapse * jnp.einsum("...j,...j->...", geometry.gamma_inv[:, 0], u) / Gamma - geometry.shift[:, 0]
    charge = jnp.broadcast_to((species.charge * species.weight)[:, None], particles.active.shape[-2:]).reshape(-1)
    moving = jnp.broadcast_to(species.update_x[:, 0, None], particles.active.shape[-2:]).reshape(-1)
    value = jnp.where(particles.active.reshape(-1) & moving, charge * velocity, 0.)
    radial = deposit_profile(x[:, 0], value, static.tile_shape[0], dynamic.dx, static.shape_factor,
                             offset=1., parity=-1.)
    current = tuple(jnp.zeros_like(v) for v in template)
    g = static.guard_cells
    current = (current[0].at[0, 0, 0, g:g+static.tile_shape[0], g, g].set(radial), *current[1:])
    return refresh_vector(current, static, D_FIELD_LOCATIONS)


def particle_sources(particles, species, metric, static, dynamic):
    x, u, geometry = sample_particles(particles, metric, static, dynamic)
    Gamma = covariant_lorentz_factor(u, geometry.gamma_inv)
    mass = jnp.broadcast_to((species.mass * species.weight)[:, None], particles.active.shape[-2:]).reshape(-1)
    mass = jnp.where(particles.active.reshape(-1), mass, 0.)
    # Only radial momentum changes sign across the origin.
    nr, dx, order = static.tile_shape[0], dynamic.dx, static.shape_factor
    g = static.guard_cells
    volume_factor = metric.center.sqrt_gamma[0, 0, 0, g:g+nr, g, g]
    even = jnp.stack((mass*Gamma, mass*u[:, 0]**2/Gamma,
                      mass*(u[:, 1]**2 + u[:, 2]**2)/(2*Gamma)))
    rho, Srr, Stt = deposit_profile(x[:, 0], even, nr, dx, order) / volume_factor
    Sr = deposit_profile(x[:, 0], mass*u[:, 0], nr, dx, order, parity=-1.) / volume_factor

    zero = jnp.zeros_like(rho)
    momentum = jnp.stack((Sr, zero, zero))
    stress = jnp.stack((jnp.stack((Srr, zero, zero)),
                        jnp.stack((zero, Stt, zero)), jnp.stack((zero, zero, Stt))))
    return compact_field(rho), compact_field(momentum), compact_field(stress)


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
    support, sources = reconstruct_sources(state, parameters, rho, momentum, stress)
    return project_cartoon_rhs(compute_bssn_rhs_with_matter(support, parameters, *sources))
