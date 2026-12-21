from tests.support.dynamical_relativity_runtime_fixtures import (
    coupled_state,
    jax,
    jnp,
    rephase_pic_state,
    time_loop_dynamical_relativity,
    unittest,
)


class DynamicalRelativityTests(unittest.TestCase):
    def test_identical_metric_preserves_every_history_sample(self):
        static, dynamic, particles, species, fields = coupled_state(particles=True)
        p, f = jax.jit(lambda p, f: rephase_pic_state(
            p, species, f, f[6], static, dynamic,
        ))(particles, fields)
        for actual, expected in zip(jax.tree_util.tree_leaves((p, f)),
                                    jax.tree_util.tree_leaves((particles, fields))):
            self.assertTrue(bool(jnp.array_equal(actual, expected)))

    def test_reverse_mode_gradient_through_coupled_particle_step(self):
        # Batches of three slots for eight particles, the last one padded. The
        # particles sit 0.23 cells from the nearest grid point and move about
        # 0.005 cells, so the shapes are smooth in both parameters.
        static, dynamic, particles, species, fields = coupled_state(
            particles=True, backreaction=True, varying_geometry=True)
        static = static._replace(particle_batch_size=3)
        bssn = dynamic.bssn_parameters

        def scalar(params):
            trace_K, momentum = params
            state = bssn.state._replace(trace_K=trace_K * bssn.state.trace_K)
            d = dynamic._replace(bssn_parameters=bssn._replace(state=state))
            p, f, d = time_loop_dynamical_relativity(
                particles._replace(u=momentum * particles.u), species, fields, static, d)
            return (jnp.sum(p.u ** 2) + jnp.sum(p.x[..., 0] ** 2) + jnp.sum(f[0][0] ** 2)
                    + jnp.sum(d.bssn_parameters.state.trace_K ** 2))

        f, h = jax.jit(scalar), 1e-5
        grad = jax.jit(jax.grad(scalar))(jnp.ones(2))
        for i in range(2):
            e = h * jnp.eye(2)[i]
            fd = (f(1 + e) - f(1 - e)) / (2 * h)
            self.assertLess(abs(float(grad[i] - fd)), 1e-7 * abs(float(fd)))


if __name__ == "__main__":
    unittest.main()
