from PyPIC3D.deposition.rho import compute_rho
from PyPIC3D.diagnostics.static_metric import divergence
from PyPIC3D.relativity.punctures import Punctures, puncture_charge_density
from PyPIC3D.solvers.GR_yee.time_loop import time_loop_static_metric
from tests.support.code_lapse_deleting_dynamic_fixtures import (
    LapseDeletingDynamicTestsFixtures,
    build_bssn_metric,
    dynamic_lapse_state,
    initialize_dynamical_relativity,
    jnp,
    rephase_pic_state,
    synchronize_particles,
    unittest,
)


class LapseDeletingDynamicTests(LapseDeletingDynamicTestsFixtures, unittest.TestCase):

    def test_particle_capture_preserves_discrete_continuity(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state()
        species = species._replace(charge=-species.charge)
        q = species.charge * species.weight

        # One PIC half-step in a uniform shift moves the previously captured charge too.
        dynamic = dynamic._replace(dt=dynamic.dt / 2)
        state = dynamic.bssn_parameters.state
        state = state._replace(shift=state.shift.at[0].set(-.1))
        metric = build_bssn_metric(state, static, dynamic)
        fields = fields[:6] + (metric,) + fields[7:]
        g = static.guard_cells
        interior = (Ellipsis,) + (slice(g, -g),) * 3
        nodes = dynamic.grids.tiled_center_grid[0][0, 0, 0]

        def total_rho(p, punctures):
            live = compute_rho(p, species, fields[3], static, dynamic)
            captured = puncture_charge_density(punctures, fields[3], static, dynamic)
            return (live + captured)[interior]

        # The left edge of the capture cell is a node for CIC and a midpoint for TSC.
        for shape, edge in ((1, nodes[g+4]), (2, nodes[g+4] - .5 * dynamic.dx)):
            static = static._replace(shape_factor=shape)
            position = jnp.array([[edge + .3 * dynamic.dx, 0., 0.]])
            punctures = Punctures(-.5 * q, position, jnp.array([True]))

            # Start inside the cell or just outside it so the push crosses the edge.
            for timing, offset in (("before", .1), ("after", -.001)):
                with self.subTest(shape_factor=shape, capture=timing):
                    x = particles.x.at[..., 1, 0].set(edge + offset * dynamic.dx)
                    old = particles._replace(x=x)
                    new, updated, endpoint = time_loop_static_metric(
                        old, species, fields, static, dynamic, punctures=punctures)

                    surviving = old.active.at[..., 1].set(False)
                    self.assertTrue(bool(jnp.array_equal(new.active, surviving)))
                    self.assertTrue(bool(jnp.array_equal(endpoint.charge, punctures.charge + q)))
                    self.assertGreater(float(endpoint.position[0, 0]), float(position[0, 0]))

                    drhodt = (total_rho(new, endpoint) - total_rho(old, punctures)) / dynamic.dt
                    divJ = divergence(updated[2], dynamic)[interior]
                    residual = jnp.max(jnp.abs(drhodt + divJ))
                    max_val = jnp.maximum(jnp.max(jnp.abs(drhodt)), jnp.max(jnp.abs(divJ)))
                    self.assertGreater(max_val, 1e-13)
                    self.assertLessEqual(residual, 1e-13)

    def test_supplied_common_time_state_cannot_reactivate_an_inactive_particle(self):
        static, dynamic, particles, species, fields = dynamic_lapse_state()
        particles, fields, dynamic = initialize_dynamical_relativity(
            particles, species, fields, static, dynamic)
        common = synchronize_particles(particles, species, fields, static, dynamic)
        particles = particles._replace(active=particles.active.at[..., 1].set(False))
        changed_state = dynamic.bssn_parameters.state._replace(
            lapse=dynamic.bssn_parameters.state.lapse * .8)
        metric = build_bssn_metric(changed_state, static, dynamic)
        actual = rephase_pic_state(
            particles, species, fields, metric, static, dynamic, synchronized_particles=common, 
            punctures=dynamic.bssn_parameters.punctures)
        expected = rephase_pic_state(
            particles, species, fields, metric, static._replace(lapse_deleting=False), dynamic,
            synchronized_particles=common._replace(active=particles.active), punctures=dynamic.bssn_parameters.punctures)
        self.assertTrue(bool(jnp.array_equal(actual[0].active, particles.active)))
        self.assert_tree_close(actual[1], expected[1])


if __name__ == "__main__":
    unittest.main()
