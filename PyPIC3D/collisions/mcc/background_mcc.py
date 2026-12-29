import jax
import jax.numpy as jnp
import numpy as np

E_CHARGE = 1.602176634e-19
MCC_PROCESSES = ("elastic", "back", "charge_exchange", "excitation", "ionization")


def _cross_section(value):
    """Read a cross section sigma(E) as an (energy, sigma) lookup table.

    Args:
        value (float | str | list): A constant cross section [m^2], the path of a
            two-column (energy [eV], sigma [m^2]) text file with ``#`` comments, or an
            inline ``[[eV, m^2], ...]`` table.

    Returns:
        tuple[tuple, tuple]: Energies [eV] and cross sections [m^2], linearly interpolated
        during the run and held at the end values outside the table.
    """
    if isinstance(value, (int, float)):
        return (0.0, 1.0e30), (float(value), float(value))
    table = np.loadtxt(value, comments="#", ndmin=2) if isinstance(value, str) else np.asarray(value, float)
    return tuple(table[:, 0].tolist()), tuple(table[:, 1].tolist())


def _isotropic(key, n):
    """Draw random unit vectors uniformly distributed over the sphere.

    Args:
        key (jax.Array): JAX PRNG key.
        n (int): Number of vectors.

    Returns:
        jnp.ndarray: Unit vectors, shape ``(n, 3)``.
    """
    d = jax.random.normal(key, (n, 3))
    return d / jnp.linalg.norm(d, axis=-1, keepdims=True)


def _insert(x, u, active, s, mask, xn, un):
    """Place masked new particles into free slots of species s; report overflow.

    Args:
        x (jnp.ndarray): Tile positions, shape ``(species, slots, 3)`` (m).
        u (jnp.ndarray): Tile velocities, shape ``(species, slots, 3)`` (m/s).
        active (jnp.ndarray): Tile occupancy flags, shape ``(species, slots)``.
        s (int): Index of the species that receives the new particles.
        mask (jnp.ndarray): Which candidate particles to create, shape ``(slots,)``.
        xn (jnp.ndarray): Candidate positions, shape ``(slots, 3)`` (m).
        un (jnp.ndarray): Candidate velocities, shape ``(slots, 3)`` (m/s).

    Returns:
        tuple: Updated ``(x, u, active)`` and a flag that is True when some new
        particles found no free slot and were dropped.
    """
    free_first = jnp.argsort(active[s], stable=True)
    rank = jnp.cumsum(mask) - 1
    ok = mask & (rank < jnp.sum(~active[s]))
    slot = jnp.where(ok, free_first[jnp.clip(rank, 0, mask.shape[0] - 1)], mask.shape[0])
    x = x.at[s, slot].set(xn, mode="drop")
    u = u.at[s, slot].set(un, mode="drop")
    return x, u, active.at[s, slot].set(True, mode="drop"), jnp.any(mask & ~ok)


def _mcc(key, x, u, active, spec, species_config, dyn):
    """Background-gas Monte Carlo collisions for one tile and one projectile species.

    Args:
        key (jax.Array): JAX PRNG key for this tile and spec.
        x (jnp.ndarray): Tile positions, shape ``(species, slots, 3)`` (m).
        u (jnp.ndarray): Tile velocities, shape ``(species, slots, 3)`` (m/s).
        active (jnp.ndarray): Tile occupancy flags, shape ``(species, slots)``.
        spec (tuple): ``("mcc", species, background_density, background_temperature,
            background_mass, processes)`` from :func:`load_collisions_from_toml`.
        species_config (SpeciesConfig): Per-species charge, mass and macro-particle weight.
        dyn: Dynamic parameters; uses ``dt`` and ``kb``.

    Returns:
        tuple: Updated ``(x, u, active)`` and a flag that is True when ionization
        products did not fit in the free slots.
    """
    _, s, n_gas, t_gas, M, processes = spec
    S, m = u.shape[1], species_config.mass[s]
    keys = jax.random.split(key, 5 + 2 * len(processes))
    vn = jnp.sqrt(dyn.kb * t_gas / M) * jax.random.normal(keys[0], (S, 3))
    g = u[s] - vn
    gn = jnp.linalg.norm(g, axis=-1)
    mu = m * M / (m + M)
    energy = 0.5 * mu * gn**2 / E_CHARGE

    # Forbidden channels must contribute to neither the total rate nor process selection.
    nu = []
    for ptype, cost, e, sig, _, _ in processes:
        sigma = jnp.interp(energy, jnp.asarray(e), jnp.asarray(sig))
        if ptype in ("excitation", "ionization"):
            sigma = jnp.where(energy >= cost, sigma, 0.0)
        nu.append(n_gas * sigma * gn)

    nu_cum = jnp.cumsum(jnp.stack(nu), axis=0)
    hit = active[s] & (jax.random.uniform(keys[1], (S,)) < -jnp.expm1(-nu_cum[-1] * dyn.dt))
    # Skip zero-width intervals even when the draw is exactly zero.
    draw = jax.random.uniform(keys[2], (S,)) * nu_cum[-1]
    which = jnp.sum(draw >= nu_cum, axis=0)
    vcm = (m * u[s] + M * vn) / (m + M)
    new_u, overflow, births = u[s], jnp.asarray(False), []
    for k, (ptype, cost, _, _, se, si) in enumerate(processes):
        sel = hit & (which == k)

        left = gn**2 - 2 * cost * E_CHARGE / mu
        g_after = jnp.where(left > 0, jnp.sqrt(jnp.where(left > 0, left, 1.0)), 0.0)[:, None]

        if ptype == "charge_exchange":
            v = vn
        elif ptype == "back":
            v = vcm - M / (m + M) * g
        elif ptype == "ionization":
            g_after = g_after / jnp.sqrt(2.0)
            # remaining energy shared equally by the scattered and ejected electrons
            v = vn + g_after * _isotropic(keys[5 + 2 * k], S)
            births += [(se, sel, vn + g_after * _isotropic(keys[6 + 2 * k], S)), (si, sel, vn)]
        else:
            v = vcm + M / (m + M) * g_after * _isotropic(keys[5 + 2 * k], S)
            # elastic and excitation scatter isotropically in the centre-of-mass frame
        new_u = jnp.where(sel[:, None], v, new_u)
    u = u.at[s].set(new_u)
    for target, mask, un in births:
        x, u, active, full = _insert(x, u, active, target, mask, x[s], un)
        overflow = overflow | full
    return x, u, active, overflow
