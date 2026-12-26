from PyPIC3D.collisions.mcc.background_mcc import E_CHARGE
from tests.support.collisions_runtime_fixtures import (
    jnp,
    load_collisions_from_toml,
    make_config,
    make_particles,
    run,
    unittest,
)


class TestCollisions(unittest.TestCase):
    def test_mcc_inelastic_thresholds(self):
        # These equal masses give 3, 12 and 27 eV, with exact equality at 12 eV.
        mass = 12 * E_CHARGE
        config = make_config(mass=(mass, mass))
        particles = make_particles(n=10)
        u = jnp.zeros_like(particles.u).at[0, 0, 0, 0, :3, 0].set(jnp.array([1., 2., 3.]))
        particles = particles._replace(u=u, active=particles.active.at[..., 1, :].set(False))

        for process in ("excitation", "ionization"):
            for sigma in (1e-19, [[0., 1e-19], [30., 2e-19]]):
                with self.subTest(process=process, sigma=sigma):
                    channel = {"energy": 12., "cross_section": sigma}
                    if process == "ionization":
                        channel["product_species"] = ["e", "i"]
                    gas = {"type": "background_mcc", "species": "e", "background_mass": mass,
                           "background_density": 1e30, process: channel}
                    specs = load_collisions_from_toml({"collisions": {"gas": gas}}, ("e", "i"), config.weight)
                    after, overflow = run(specs, particles, config)

                    # Saturated collision probability for the 12 and 27 eV particles only.
                    assert not overflow
                    assert jnp.array_equal(after.u[..., 0, 0, :], u[..., 0, 0, :])
                    assert jnp.all(jnp.any(after.u[..., 0, 1:3, :] != u[..., 0, 1:3, :], axis=-1))
                    births = 2 if process == "ionization" else 0
                    assert after.active[..., 0, :].sum() == 3 + births
                    assert after.active[..., 1, :].sum() == births

    def test_mcc_blocked_channel_leaves_charge_exchange_unchanged(self):
        particles = make_particles(species=1)
        config = make_config(mass=(9.1e-31,), charge=(-1.6e-19,))
        gas = ("mcc", 0, 3e22, 0., 6.6e-26)
        cx = ("charge_exchange", 0., (0., 1e9), (1e-19, 1e-19), -1, -1)
        blocked = ("excitation", 15., (0., 1e9), (1e-16, 1e-16), -1, -1)
        # Keep the process count fixed so both runs split the same number of PRNG keys.
        zero_sigma = ("excitation", 15., (0., 1e9), (0., 0.), -1, -1)
        control, _ = run((gas + ((cx, zero_sigma),),), particles, config)
        mixed, _ = run((gas + ((cx, blocked),),), particles, config)
        hits = jnp.all(control.u == 0., axis=-1)
        assert 0 < hits.sum() < particles.active.sum()
        assert jnp.array_equal(mixed.u, control.u)

    def moments(self, particles, config):
        m = config.mass[None, None, None, :, None, None] * particles.active[..., None]
        return jnp.sum(m * particles.u, axis=(0, 1, 2, 3, 4)), jnp.sum(m * particles.u**2)

    def test_binary_conserves_momentum_and_energy(self):
        config = make_config()
        particles = make_particles()
        specs = (("binary", 0, 0, 10.0), ("binary", 0, 1, 10.0), ("binary", 1, 1, 10.0))
        after, _ = run(specs, particles, config, steps=3)
        p0, e0 = self.moments(particles, config)
        p1, e1 = self.moments(after, config)
        self.assertTrue(jnp.allclose(p0, p1, rtol=1e-10, atol=1e-30 + 1e-10 * float(jnp.abs(p0).max())))
        self.assertAlmostEqual(float(e1 / e0), 1.0, places=10)
        self.assertFalse(jnp.allclose(after.u, particles.u))
        self.assertTrue(jnp.array_equal(after.u[..., -7:, :], particles.u[..., -7:, :]))

    def test_mcc_heavy_elastic_preserves_speed_and_charge_exchange_takes_neutral(self):
        config = make_config()
        particles = make_particles(species=1)
        elastic = (("mcc", 0, 1.0e30, 0.0, 1.0e10, (("elastic", 0.0, (0.0, 1e30), (1e-19, 1e-19), -1, -1),)),)
        after, _ = run(elastic, particles, make_config(mass=(9.1e-31,), charge=(-1.6e-19,)))
        speed = lambda p: jnp.linalg.norm(p.u, axis=-1)
        self.assertTrue(jnp.allclose(speed(after), speed(particles), rtol=1e-12))
        self.assertFalse(jnp.allclose(after.u, particles.u))
        cx = (("mcc", 0, 1.0e30, 0.0, 1.0e-26, (("charge_exchange", 0.0, (0.0, 1e30), (1e-19, 1e-19), -1, -1),)),)
        after, _ = run(cx, particles, make_config(mass=(1e-26,), charge=(1.6e-19,)))
        self.assertTrue(jnp.allclose(after.u[after.active], 0.0))


if __name__ == "__main__":
    unittest.main()
