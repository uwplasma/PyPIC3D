import jax
import jax.numpy as jnp


def _rotate(g, cos_t, key):
    """Rotate vectors g by polar angle acos(cos_t) about g, with uniform azimuth.

    Args:
        g (jnp.ndarray): Relative velocities, shape ``(n, 3)`` (m/s).
        cos_t (jnp.ndarray): Cosine of the scattering angle for each vector, shape ``(n,)``.
        key (jax.Array): JAX PRNG key for the azimuthal angle.

    Returns:
        jnp.ndarray: Rotated vectors with the same magnitudes as g, shape ``(n, 3)``.
    """
    gn = jnp.linalg.norm(g, axis=-1, keepdims=True)
    n = g / jnp.maximum(gn, 1e-300)
    a = jnp.where(jnp.abs(n[:, :1]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]))
    e1 = jnp.cross(n, a)
    e1 = e1 / jnp.maximum(jnp.linalg.norm(e1, axis=-1, keepdims=True), 1e-300)
    e2 = jnp.cross(n, e1)
    phi = jax.random.uniform(key, cos_t.shape, maxval=2 * jnp.pi)[:, None]
    sin_t = jnp.sqrt(jnp.maximum(1 - cos_t**2, 0.0))[:, None]
    return gn * (cos_t[:, None] * n + sin_t * (jnp.cos(phi) * e1 + jnp.sin(phi) * e2))


def _nanbu_cos(s, r):
    """Sample cos(theta) from Nanbu's distribution with <cos theta> = exp(-s) (See Perez 2012).

    Args:
        s (jnp.ndarray): Accumulated scattering parameter of each pair over one step;
            s < 0.1 uses the small-angle limit and s >= 6 is isotropic.
        r (jnp.ndarray): Uniform random numbers in (0, 1], same shape as s.

    Returns:
        jnp.ndarray: Cosine of the scattering angle in [-1, 1], same shape as s.
    """
    inv_a = 0.0056958 + s * (0.9560202 + s * (-0.508139 + s * (0.47913906 + s * (-0.12788975 + s * 0.02389567))))
    a = jnp.where(s < 3, 1 / jnp.maximum(inv_a, 1e-12), 3 * jnp.exp(-s))
    cos_t = 1 + jnp.log(r + (1 - r) * jnp.exp(-2 * a)) / a
    cos_t = jnp.where(s < 0.1, 1 + s * jnp.log(r), jnp.where(s < 6, cos_t, 2 * r - 1))
    return jnp.clip(cos_t, -1.0, 1.0)


def _binary(key, x, u, active, spec, species_config, dyn):
    """Takizuka-Abe collisions for one tile and one species pair.

    Args:
        key (jax.Array): JAX PRNG key for this tile and spec.
        x (jnp.ndarray): Tile positions, shape ``(species, slots, 3)`` (m).
        u (jnp.ndarray): Tile velocities, shape ``(species, slots, 3)`` (m/s).
        active (jnp.ndarray): Tile occupancy flags, shape ``(species, slots)``.
        spec (tuple): ``("binary", a, b, coulomb_log)``; a == b collides a species with itself.
        species_config (SpeciesConfig): Per-species charge, mass and macro-particle weight.
        dyn: Dynamic parameters; uses ``dx``, ``dy``, ``dz``, ``dt`` and ``eps``.

    Returns:
        jnp.ndarray: Updated tile velocities, shape ``(species, slots, 3)``.
    """
    _, sa, sb, coulomb_log = spec
    intra = sa == sb
    pick = (lambda v: v[sa]) if intra else (lambda v: jnp.concatenate((v[sa], v[sb])))
    xs, us, act = pick(x), pick(u), pick(active)
    tag = jnp.arange(xs.shape[0]) >= u.shape[1]
    L = xs.shape[0]
    cell = jnp.floor(xs / jnp.stack((dyn.dx, dyn.dy, dyn.dz))).astype(jnp.int32)
    k_sort, k_round = jax.random.split(key)
    order = jnp.lexsort((jax.random.uniform(k_sort, (L,)), tag, cell[:, 2], cell[:, 1], cell[:, 0], ~act))
    # sort active particles by cell, then species, then randomly within each cell
    c, t, a = cell[order], tag[order], act[order]
    new = jnp.concatenate((jnp.array([True]), jnp.any(c[1:] != c[:-1], -1) | (a[1:] != a[:-1])))
    seg, pos = jnp.cumsum(new) - 1, jnp.arange(L)
    start = jax.ops.segment_min(pos, seg, L)
    na = jax.ops.segment_sum((a & ~t).astype(jnp.int32), seg, L)
    nb = jax.ops.segment_sum((a & t).astype(jnp.int32), seg, L)
    if intra:
        npairs = na // 2 + 2 * ((na % 2 == 1) & (na >= 3))
    else:
        npairs = jnp.where(jnp.minimum(na, nb) > 0, jnp.maximum(na, nb), 0)
    cum = jnp.cumsum(npairs)
    s = jnp.minimum(jnp.searchsorted(cum, pos, side="right"), L - 1)
    valid = pos < cum[-1]
    p, n_a, n_b, st = pos - (cum[s] - npairs[s]), na[s], nb[s], start[s]
    # enumerate pairs cell by cell: pair p of a cell maps to positions (i, j) and a round
    wa, wb = species_config.weight[sa], species_config.weight[sb]
    ma, mb = species_config.mass[sa], species_config.mass[sb]
    volume = dyn.dx * dyn.dy * dyn.dz
    if intra:
        m, last = n_a // 2, n_a - 1
        i = jnp.where(p < m, 2 * p, jnp.where(p == m, last - 1, last))
        j = jnp.where(p < m, 2 * p + 1, jnp.where(p == m, last, last - 2))
        rnd = jnp.where(p < m, 0, p - m + 1)
        density = wa * n_a / volume * jnp.where((n_a % 2 == 1) & (p >= m - 1), 0.5, 1.0)
        # odd cells collide their last three particles pairwise at half weight (Takizuka-Abe)
    else:
        lo, hi = jnp.maximum(jnp.minimum(n_a, n_b), 1), jnp.maximum(jnp.maximum(n_a, n_b), 1)
        i, j, rnd = p % jnp.maximum(n_a, 1), n_a + p % jnp.maximum(n_b, 1), p // lo
        density = jnp.maximum(wa, wb) * n_a * n_b / (hi * volume)
        # each particle of the larger group collides once; weights corrected by rejection below
    i = order[jnp.where(valid, st + i, 0)]
    j = order[jnp.where(valid, st + j, 0)]
    mu = ma * mb / (ma + mb)
    coef = (species_config.charge[sa] * species_config.charge[sb]) ** 2 * density * coulomb_log * dyn.dt / (
        8 * jnp.pi * dyn.eps**2 * mu**2)
    wmax = jnp.maximum(wa, wb)

    def round_(k, us):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(k_round, k), 3)
        g = us[i] - us[j]
        var = coef / jnp.maximum(jnp.linalg.norm(g, axis=-1), 1e-300) ** 3
        cos_t = _nanbu_cos(2 * var, jax.random.uniform(k1, var.shape, minval=1e-300))
        # s = 2 <delta^2> is the Takizuka-Abe small-angle limit of <1 - cos(theta)>
        dg = _rotate(g, cos_t, k2) - g
        r = jax.random.uniform(k3, var.shape)
        sel = valid & (rnd == k)
        us = us.at[i].add(jnp.where(sel & (r < wb / wmax), mb / (ma + mb), 0.0)[:, None] * dg)
        return us.at[j].add(-jnp.where(sel & (r < wa / wmax), ma / (ma + mb), 0.0)[:, None] * dg)

    us = jax.lax.fori_loop(0, jnp.max(jnp.where(valid, rnd + 1, 0)), round_, us)
    return u.at[sa].set(us[: u.shape[1]]) if intra else u.at[sa].set(us[: u.shape[1]]).at[sb].set(us[u.shape[1]:])
