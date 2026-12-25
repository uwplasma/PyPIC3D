"""
Particle collisions on tiled particle storage.

``binary``         Coulomb collisions between particles sharing a cell (intra-
                   and inter-species): Takizuka-Abe pairing and variance, with
                   Nanbu's angular distribution as in Smilei (Perez 2012), which
                   stays accurate for large per-step scattering.
``background_mcc`` Monte Carlo collisions with a uniform Maxwellian neutral gas
                   (elastic, back, charge_exchange, excitation, ionization) as
                   in WarpX's background MCC module. Ionization products are
                   created with their own species' macro-particle weight, so both
                   must share the projectile's weight; the loader enforces this.

Velocities are treated non-relativistically; ``particles.u`` holds 3-velocity.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from .binary.binary_collisions import _binary
from .mcc.background_mcc import MCC_PROCESSES, _cross_section, _mcc


def load_collisions_from_toml(config, species_names, species_weights=None):
    """Translate ``[collisions.<name>]`` tables into hashable static specs.

    Args:
        config (dict): Parsed TOML configuration; only its ``collisions`` tables are read.
        species_names (list[str]): Particle species names in species-index order, used to
            turn the ``species`` and ``product_species`` names into indices.
        species_weights (sequence[float] | None): Macro-particle weight of each species in
            species-index order. When given, ionization products are checked against it.

    Returns:
        tuple: One spec per table, ``("binary", a, b, coulomb_log)`` or
        ``("mcc", species, background_density, background_temperature, background_mass, processes)``
        with ``processes`` a tuple of ``(name, threshold_eV, energies_eV, sigmas_m2, product_a, product_b)``.
        Empty when the configuration has no collisions.
    """
    index = {name: i for i, name in enumerate(species_names)}
    specs = []
    for name, c in config.get("collisions", {}).items():
        species = [index[s] for s in np.atleast_1d(c["species"])]
        if c["type"] == "binary":
            specs.append(("binary", species[0], species[-1], float(c.get("coulomb_log", 10.0))))
        elif c["type"] == "background_mcc":
            processes = []
            for p in (p for p in MCC_PROCESSES if p in c):
                energy, sigma = _cross_section(c[p]["cross_section"])
                products = [index[s] for s in c[p].get("product_species", [])]
                if p == "ionization":
                    # One event makes one real pair per real projectile and weight is per
                    # species, so unequal weights would create charge from nothing.
                    w = [] if species_weights is None else [float(species_weights[i]) for i in (species[0], *products)]
                    if len(products) != 2 or any(not math.isclose(v, w[0], rel_tol=1e-9) for v in w[1:]):
                        raise ValueError(f"[collisions.{name}.ionization] product_species must name two "
                                         f"species sharing the weight of {species_names[species[0]]}")
                products = products + [-1, -1]
                processes.append((p, float(c[p].get("energy", 0.0)), energy, sigma, products[0], products[1]))
            specs.append(("mcc", species[0], float(c["background_density"]),
                          float(c.get("background_temperature", 0.0)), float(c["background_mass"]), tuple(processes)))
        else:
            raise ValueError(f"Unknown collision type for {name}: {c['type']}")
    return tuple(specs)


def apply_collisions(particles, species_config, static_parameters, dynamic_parameters):
    """Apply every configured collision operator to all tiles.

    Called right after the velocity push, so collisions act on ``u^{n+1/2}`` at ``x^n``.

    Args:
        particles (TiledParticles): Tile-major particles; ``particles.key`` must be a PRNG key.
        species_config (SpeciesConfig): Per-species charge, mass and macro-particle weight.
        static_parameters (StaticParameters): Uses ``collisions``, the specs from
            :func:`load_collisions_from_toml`.
        dynamic_parameters (DynamicParameters): Uses ``dx``, ``dy``, ``dz``, ``dt``, ``eps`` and ``kb``.

    Returns:
        tuple: Updated particles with an advanced ``key``, and a flag that is True when
        ionization products overflowed a tile.
    """
    specs = static_parameters.collisions
    if not specs:
        return particles, jnp.asarray(False)
    if particles.key is None:
        raise ValueError("Collisions need TiledParticles.key (a jax.random.PRNGKey).")
    key, sub = jax.random.split(particles.key)
    tiles = particles.x.shape[:3]
    keys = jax.random.split(sub, int(np.prod(tiles))).reshape(tiles + (-1,))

    def tile(k, x, u, active):
        overflow = jnp.asarray(False)
        for n, spec in enumerate(specs):
            kn = jax.random.fold_in(k, n)
            if spec[0] == "binary":
                u = _binary(kn, x, u, active, spec, species_config, dynamic_parameters)
            else:
                x, u, active, full = _mcc(kn, x, u, active, spec, species_config, dynamic_parameters)
                overflow = overflow | full
        return x, u, active, overflow

    x, u, active, overflow = jax.vmap(jax.vmap(jax.vmap(tile)))(keys, particles.x, particles.u, particles.active)
    return particles._replace(x=x, u=u, active=active, key=key), jnp.any(overflow)
