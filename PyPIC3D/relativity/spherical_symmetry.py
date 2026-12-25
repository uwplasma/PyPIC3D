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
    CARTOON_GHOST_CELLS, radial_interpolate, transformation_matrix, enforce_spherical_symmetry,
    reconstruct_cartoon_support, project_cartoon_rhs,
)
from JAX_BSSN.cartoon.symmetry import reflect
from JAX_BSSN.evolution.time_evolve import (
    enforce_algebraic_constraints, compute_bssn_rhs_with_matter,
)
from PyPIC3D.deposition.shapes import get_axis_weights
from PyPIC3D.particles.particle_batching import (
    loop_particle_batches, particle_batch_indices, prepare_particle_batches,
)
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


def sample_particles(particles, metric, static, dynamic):
    """Sample one batch of folded shells on the positive x ray."""
    x = particles.x.reshape(-1, 3)
    active = particles.active.reshape(-1)
    x = jnp.where(active[:, None], x, jnp.array((.5*dynamic.dx, 0., 0.)))
    u = jnp.where(active[:, None], particles.u.reshape(-1, 3), 0.)

    # Only the pusher needs off-axis midpoints and transverse derivatives.
    g = static.guard_cells
    x_grid, y_grid, z_grid = (axis[0, 0, 0] for axis in dynamic.grids.tiled_center_grid)
    grid = x_grid, y_grid[g:g+1], z_grid[g:g+1]
    geometry = jax.tree.map(lambda v: v[0, 0, 0, :, g:g+1, g:g+1], metric.center)
    sampled = interpolate_metric(geometry, x, grid, static.metric, (True, False, False),
                                 (g, 0, 0), derivatives=False)
    return x, u, sampled


def deposit_shell_batches(particles, metric, static, dynamic, deposit, total):
    """Accumulate shell integrals before volume normalization or flux reconstruction."""
    capacity, batch_size, active_indices, n_active = prepare_particle_batches(
        particles.active, static.particle_batch_size)
    x = particles.x.reshape(-1, 3)
    u = particles.u.reshape(-1, 3)
    slots_per_species = particles.active.shape[-1]

    def deposit_batch(batch_index, total):
        indices, valid = particle_batch_indices(active_indices, n_active, batch_index, batch_size)
        batch = particles._replace(x=x[indices], u=u[indices], active=valid)
        position, momentum, geometry = sample_particles(batch, metric, static, dynamic)
        # Padded lanes repeat the last live slot and must carry zero mass or charge.
        return total + deposit(position[:, 0], momentum, geometry, indices // slots_per_species, valid)

    return loop_particle_batches(deposit_batch, total, n_active, batch_size, capacity)


def shell_charge(mask, species):
    """Signed charge of whole shells, including any overlap with the outer face."""
    counts = jnp.sum(mask, axis=(0, 1, 2, 4))
    return jnp.sum(counts * species.charge * species.weight)


def charge_density(particles, species, template, static, dynamic):
    q = jnp.broadcast_to((species.charge * species.weight)[:, None], particles.active.shape[-2:]).reshape(-1)
    q = jnp.where(particles.active.reshape(-1), q, 0.)
    radius = jnp.where(particles.active.reshape(-1), particles.x[..., 0].reshape(-1), 0.)
    rho = deposit_profile(radius, q, static.tile_shape[0], dynamic.dx, static.shape_factor)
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


def radial_charge_velocity(species, index, valid, u, geometry):
    """Signed macrocharge and radial coordinate velocity of a folded batch."""
    Gamma = covariant_lorentz_factor(u, geometry.gamma_inv)
    velocity = geometry.lapse*jnp.einsum("...j,...j->...", geometry.gamma_inv[:, 0], u)/Gamma - geometry.shift[:, 0]
    charge = jnp.where(valid, (species.charge*species.weight)[index], 0.)
    return charge, jnp.where(valid & species.update_x[index, 0], velocity, 0.)


def shell_history_current(particles, species, template, metric, static, dynamic):
    """Instantaneous trajectory-current limit for leapfrog seeding and metric rephasing."""
    nr = static.tile_shape[0]

    def deposit(radius, u, geometry, index, valid):
        charge, velocity = radial_charge_velocity(species, index, valid, u, geometry)

        def deposited(r):
            return shell_integrals(r, charge, nr, dynamic.dx, static.shape_factor)

        _, rate = jax.jvp(deposited, (radius,), (velocity,))
        return rate

    rate = deposit_shell_batches(particles, metric, static, dynamic, deposit, jnp.zeros(nr, dynamic.dx.dtype))
    return shell_flux_current(-jnp.cumsum(rate), template, static, dynamic)


def direct_current(particles, species, template, metric, static, dynamic):
    nr = static.tile_shape[0]

    def deposit(radius, u, geometry, index, valid):
        charge, velocity = radial_charge_velocity(species, index, valid, u, geometry)
        return shell_integrals(radius, charge*velocity, nr, dynamic.dx, static.shape_factor,
                               offset=1., parity=-1.)

    current = deposit_shell_batches(particles, metric, static, dynamic, deposit, jnp.zeros(nr, dynamic.dx.dtype))
    radial = current / shell_volumes(nr, dynamic.dx, offset=1.)
    return refresh_vector(template, static, D_FIELD_LOCATIONS, profile=radial)


def particle_sources(particles, species, metric, static, dynamic):
    nr, dx, order = static.tile_shape[0], dynamic.dx, static.shape_factor
    g = static.guard_cells

    def deposit(radius, u, geometry, index, valid):
        Gamma = covariant_lorentz_factor(u, geometry.gamma_inv)
        mass = jnp.where(valid, (species.mass*species.weight)[index], 0.)
        # Only radial momentum changes sign across the origin.
        even = jnp.stack((mass*Gamma, mass*u[:, 0]**2/Gamma,
                          mass*(u[:, 1]**2 + u[:, 2]**2)/(2*Gamma)))
        return jnp.vstack((shell_integrals(radius, even, nr, dx, order),
                           shell_integrals(radius, mass*u[:, 0], nr, dx, order, parity=-1.)))

    moments = deposit_shell_batches(particles, metric, static, dynamic, deposit, jnp.zeros((4, nr), dx.dtype))
    proper_volume = shell_volumes(nr, dx) * metric.center.sqrt_gamma[0, 0, 0, g:g+nr, g, g]
    rho, Srr, Stt, Sr = moments / proper_volume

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
