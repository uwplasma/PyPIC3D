from tests.support.code_lapse_deleting_dynamic_fixtures import (
    LapseDeletingDynamicTestsFixtures,
    build_bssn_metric,
    compute_particle_energy_momentum,
    dynamic_lapse_state,
    initialize_dynamical_relativity,
    jax,
    jnp,
    rephase_pic_state,
    synchronize_particles,
    time_loop_dynamical_relativity,
    unittest,
)


class LapseDeletingDynamicTests(LapseDeletingDynamicTestsFixtures, unittest.TestCase):

    def test_low_lapse_with_zero_shift_leaves_particles_active(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state(varying_lapse=True)
        initial, _, dynamic = initialize_dynamical_relativity(particles, species, fields, static, dynamic)
        assert jnp.array_equal(initial.active, particles.active)
        assert not jnp.any(dynamic.bssn_parameters.punctures.active)

    def test_initial_sources_and_histories_exclude_captured_particles(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state(varying_lapse=True)
        # The lapse minimum at x=4 has positive shift divergence and zero velocity.
        phase = 2 * jnp.pi * jnp.arange(8)[:, None, None] / 8
        bssn = dynamic.bssn_parameters
        shift = bssn.state.shift.at[0].set(-.1*jnp.sin(phase))
        dynamic = dynamic._replace(bssn_parameters=bssn._replace(state=bssn.state._replace(shift=shift)))
        surviving = particles.active.at[..., 1].set(False)
        reference_particles = particles._replace(active=surviving)
        expected_p, expected_f, expected_d = initialize_dynamical_relativity(
            reference_particles, species, fields,
            static._replace(lapse_deleting=False), dynamic)
        actual_p, actual_f, actual_d = initialize_dynamical_relativity(
            particles, species, fields, static, dynamic)

        self.assertTrue(bool(jnp.array_equal(actual_p.active, surviving)))
        assert jnp.isclose(jnp.sum(actual_d.bssn_parameters.punctures.charge), .004, rtol=0., atol=1.e-15)
        self.assert_tree_close(actual_f, expected_f)
        self.assertTrue(bool(jnp.any(actual_f[2][0] != 0.)))
        common = synchronize_particles(actual_p, species, actual_f, static, actual_d)
        actual_sources = compute_particle_energy_momentum(
            common, species, actual_f[6], static, actual_d)
        expected_common = synchronize_particles(
            expected_p, species, expected_f, static, expected_d)
        expected_sources = compute_particle_energy_momentum(
            expected_common, species, expected_f[6], static, expected_d)
        self.assert_tree_close(actual_sources, expected_sources)

    def test_metric_rephase_preserves_particles_from_both_common_time_paths(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state()
        particles, fields, dynamic = initialize_dynamical_relativity(
            particles, species, fields, static, dynamic)
        common = synchronize_particles(particles, species, fields, static, dynamic)
        phase = 2 * jnp.pi * jnp.arange(8)[:, None, None] / 8
        from PyPIC3D.relativity.punctures import discover_punctures
        bssn = dynamic.bssn_parameters
        changed_state = bssn.state._replace(lapse=.15 + .1 * jnp.cos(phase),
                                             shift=bssn.state.shift.at[0].set(-.1*jnp.sin(phase)))
        tracker = discover_punctures(bssn.punctures, changed_state, static, dynamic)
        assert jnp.any(tracker.active)
        metric = build_bssn_metric(changed_state, static, dynamic)

        for supplied in (False, True):
            with self.subTest(synchronized_particles=supplied):
                expected = rephase_pic_state(
                    particles, species, fields, metric,
                    static._replace(lapse_deleting=False), dynamic,
                    synchronized_particles=common if supplied else None)
                advance = jax.jit(lambda p, f: rephase_pic_state(
                    p, species, f, metric, static, dynamic, punctures=tracker,
                    synchronized_particles=common if supplied else None))
                actual_p, actual_f = advance(particles, fields)
                assert jnp.array_equal(actual_p.active, particles.active)
                self.assert_tree_close(actual_f, expected[1])
                self.assert_tree_close(actual_p, expected[0])

    def test_final_discovery_captures_on_next_pic_interval(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state()
        species = species._replace(update_x=jnp.zeros_like(species.update_x))
        particles, fields, dynamic = initialize_dynamical_relativity(
            particles, species, fields, static, dynamic)
        phase = 2 * jnp.pi * jnp.arange(8)[:, None, None] / 8
        dt = dynamic.dt

        def prescribed_gauge(state, time):
            lapse = jnp.where(time < dt / 2, 1., .15 + .1*jnp.cos(phase))
            shift = state.shift.at[0].set(-.1*jnp.sin(phase))
            return lapse, shift, jnp.zeros_like(lapse), jnp.zeros_like(shift)

        advance = jax.jit(lambda p, f, d: time_loop_dynamical_relativity(
            p, species, f, static, d, prescribed_gauge=prescribed_gauge))
        updated_p, updated_f, updated_d = advance(particles, fields, dynamic)
        assert jnp.all(updated_p.active)
        assert jnp.sum(updated_d.bssn_parameters.punctures.active) == 1
        assert jnp.all(updated_d.bssn_parameters.punctures.charge == 0.)
        assert jnp.isclose(updated_d.bssn_parameters.time, dt, rtol=0., atol=1.e-15)
        second_p, second_f, second_d = advance(updated_p, updated_f, updated_d)
        assert jnp.array_equal(second_p.active.ravel(), jnp.array([True, False]))
        assert jnp.isclose(jnp.sum(second_d.bssn_parameters.punctures.charge), .004, rtol=0., atol=1.e-15)
        for value in jax.tree.leaves((second_p, second_f, second_d)):
            assert jnp.all(jnp.isfinite(value))


if __name__ == "__main__":
    unittest.main()
