"""Initial per-species and combined plasma estimates for spherical Cartoon."""

import jax.numpy as jnp

from PyPIC3D.utilities.plasma_quantities import vth_to_T


def spherical_plasma_quantities(particles, species, metric, static, dynamic):
    """Estimate mean density, temperature and one-dimensional thermal speed at t=0."""
    g, nr = static.guard_cells, static.tile_shape[0]
    active = particles.active[0, 0, 0]
    radius = jnp.where(active, particles.x[0, 0, 0, ..., 0], 0.)
    u = jnp.where(active[..., None], particles.u[0, 0, 0], 0.)
    count = jnp.sum(active, axis=1)

    # All species share the sphere bounded by the last active shell. Clip
    # the final cell at that radius before weighting by the proper volume.
    edge = jnp.max(radius, initial=0.)
    faces = jnp.minimum(jnp.arange(nr + 1) * dynamic.dx, edge)
    sqrt_gamma = metric.center.sqrt_gamma[0, 0, 0, g:g+nr, g, g]
    volume = (4*jnp.pi/3) * jnp.sum(sqrt_gamma * jnp.diff(faces**3))
    # A population entirely at the origin has no measurable volume.
    n = count * species.weight / jnp.where(volume == 0., jnp.inf, volume)

    # On the reference ray the metric is diagonal. Use the cell-center
    # orthonormal frame to convert covariant u_i to physical three-velocity.
    cell = jnp.minimum((radius / dynamic.dx).astype(jnp.int32), nr - 1)
    gamma_inv = metric.center.gamma_inv[0, 0, 0, g:g+nr, g, g]
    u_hat = u * jnp.sqrt(jnp.diagonal(gamma_inv, axis1=-2, axis2=-1))[cell]
    v = u_hat / jnp.sqrt(1. + jnp.sum(u_hat**2, axis=-1, keepdims=True))

    # Remove each species' radial drift within each cell. The transverse
    # components represent an angular distribution with zero mean.
    index = jnp.arange(count.size)[:, None], cell
    shells = jnp.zeros((count.size, nr), v.dtype)
    occupancy = shells.at[index].add(active)
    drift = shells.at[index].add(v[..., 0]) / jnp.maximum(occupancy, 1.)
    spread = (v[..., 0] - drift[index])**2 + v[..., 1]**2 + v[..., 2]**2
    vth = jnp.sqrt(jnp.sum(jnp.where(active, spread, 0.), axis=1) / (3 * jnp.maximum(count, 1)))
    T = vth_to_T(vth, species.mass, dynamic.kb)
    return n, T, vth


def build_spherical_plasma_parameters_dict(particles, species, dynamic, n, T, vth):
    """Combine the per-species startup moments in Gaussian units."""
    total_density = jnp.sum(n)
    if total_density == 0.:
        return {}

    # All species share one volume, so density fractions weight the thermal
    # moments by represented particle number, including frozen backgrounds.
    fraction = n / total_density
    temperature = jnp.sum(fraction * T)
    thermal_velocity = jnp.sqrt(3 * jnp.sum(fraction * vth**2))

    # Only mobile charges respond. The dictionary uses angular frequency.
    responding = (n > 0.) & (species.charge != 0.) & species.update_x[:, 0]
    coupling = jnp.where(responding, 4*jnp.pi * n * species.charge**2, 0.)
    omega = jnp.sqrt(jnp.sum(coupling / species.mass))
    if not jnp.any(responding):
        debye = jnp.inf
    elif jnp.any(responding & (T == 0.)):
        debye = 0.
    else:
        kT = jnp.where(responding, dynamic.kb * T, 1.)
        debye = 1 / jnp.sqrt(jnp.sum(coupling / kT))

    return {
        "Theoretical Plasma Frequency": omega,
        "Debye Length": debye,
        "Thermal Velocity": thermal_velocity,
        "Number of Particles": jnp.count_nonzero(particles.active),
        "Temperature": temperature,
        "Radial Cells per Debye Length": debye / dynamic.dx,
    }
