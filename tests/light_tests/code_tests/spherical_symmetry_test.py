"""Spherical frame changes, shell deposition, and Cartesian support."""

import unittest
from unittest.mock import patch
import jax
import jax.numpy as jnp

from tests.kernel_fixtures import empty_tiled_vector
from PyPIC3D.deposition.rho import compute_rho
from PyPIC3D.deposition.GR_direct_deposition import GR_direct_deposition
from PyPIC3D.diagnostics.fluid_quantities import compute_velocity_field
from tests.support.spherical_fixtures import spherical_state
from PyPIC3D.particles.particle_class import TiledParticles, SpeciesConfig
from PyPIC3D.relativity.energy_momentum_tensor import compute_particle_energy_momentum
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric
from PyPIC3D.relativity.spherical_symmetry import (
    fold_particles, deposit_profile, refresh_vector, radial_metric_grid,
)
from PyPIC3D.relativity.core import B_FIELD_LOCATIONS, D_FIELD_LOCATIONS, location_grid
from PyPIC3D.relativity.interpolate_metric import interpolate_metric
from PyPIC3D.utilities.spherical_plasma_quantities import (
    build_spherical_plasma_parameters_dict, spherical_plasma_quantities,
)


class SphericalSymmetryTests(unittest.TestCase):
    def test_fold_preserves_radial_and_tangential_momentum(self):
        x = jnp.array(((3., 4., 0.), (-2., 0., 0.), (0., 0., 0.), (9., 8., 7.)))
        u = jnp.array(((.2, .7, .3), (-.4, .2, .1), (.2, .3, .4), (1., 2., 3.)))
        particles = TiledParticles(x, u, jnp.array((True, True, True, False)))
        folded = jax.jit(fold_particles)(particles)
        assert bool(jnp.allclose(folded.x[:3], jnp.array(((5., 0., 0.), (2., 0., 0.), (0., 0., 0.))), atol=1.e-14))
        assert bool(jnp.allclose(jnp.sum(folded.u**2, axis=-1), jnp.sum(u**2, axis=-1), rtol=1.e-14, atol=1.e-14))
        assert bool(jnp.allclose(folded.u[:2, 0], jnp.sum(x[:2]*u[:2], axis=-1)/jnp.linalg.norm(x[:2], axis=-1), atol=1.e-14))
        assert bool(jnp.array_equal(folded.x[-1], x[-1]))
        assert bool(jnp.array_equal(folded.u[-1], u[-1]))

    def test_fold_eager_jit_and_angular_momentum(self):
        x = jnp.array(((.03, -.04, .02), (-.01, 0., 0.), (0., 0., 0.)))
        u = jnp.array(((.2, .3, -.1), (-.4, .1, .2), (.2, .3, .4)))
        particles = TiledParticles(x, u, jnp.ones(3, bool))
        eager = fold_particles(particles)
        compiled = jax.jit(fold_particles)(particles)
        for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled)):
            assert bool(jnp.allclose(a, b, rtol=1.e-13, atol=1.e-14))
        angular = jnp.sum(jnp.cross(x, u)**2, axis=-1)
        assert bool(jnp.allclose(eager.x[:, 0]**2*jnp.sum(eager.u[:, 1:]**2, axis=-1),
                                angular, rtol=1.e-13, atol=1.e-14))
        assert bool(jnp.allclose(eager.u[-1], u[-1], atol=1.e-14))

    def test_radial_metric_gather_matches_cartesian_on_folded_ray(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state(nr=24, dx=.025)
        r = (jnp.arange(24) + .5)*dynamic.dx
        radial = jnp.exp(.4*r**2)
        diagonal = jnp.stack((radial, radial**(-.5), radial**(-.5)))
        state = dynamic.bssn_parameters.state._replace(
            lapse=compact_field(.7 + .2*r**2),
            shift=compact_field(jnp.stack((.13*r, 0.*r, 0.*r))),
            conformal_factor=compact_field(.8 + .01*r**2),
            conformal_metric=compact_field(diagonal[:, None]*jnp.eye(3)[..., None]))
        metric = build_bssn_metric(state, static, dynamic)

        x = jnp.zeros((301, 3)).at[:, 0].set(jnp.linspace(0., 24*dynamic.dx, 301))
        center = jax.tree.map(lambda v: v[0, 0, 0], metric.center)
        grid = tuple(axis[0, 0, 0] for axis in dynamic.grids.tiled_center_grid)
        ray, axes = radial_metric_grid(center, grid, static.guard_cells)
        sampled = interpolate_metric(ray, x, axes, static.metric, (True, False, False),
                                     (static.guard_cells, 0, 0), derivatives=False)
        reference = interpolate_metric(center, x, grid, static.metric, (True, True, True),
                                       (static.guard_cells,)*3, derivatives=False)
        for actual, expected in zip(jax.tree.leaves(sampled), jax.tree.leaves(reference)):
            assert jnp.allclose(actual, expected, rtol=1.e-12, atol=1.e-12)

    def test_batched_shell_deposits_match_single_batch(self):
        static, dynamic = spherical_state()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        zero = empty_tiled_vector(static, dynamic)
        # Seven live shells cross species boundaries and leave a partial last batch.
        r = jnp.array([[.01, .43, jnp.nan, .78], [jnp.nan, 1.25, 1.26, jnp.nan],
                       [.45, jnp.nan, 2.39, jnp.nan]]).reshape(1, 1, 1, 3, 4)
        x = jnp.stack((r, 0.*r, 0.*r), axis=-1)
        u = jnp.stack((.2 - .1*r, .3*r, -.2*r), axis=-1)
        particles = TiledParticles(x, u, jnp.isfinite(r))
        species = SpeciesConfig(jnp.array([1., 2., -1.]), jnp.array([2., 1., 3.]),
                                jnp.array([.25, .3, .4]), jnp.ones((3, 3), bool).at[1].set(False))

        def deposits(p, params):
            return (compute_particle_energy_momentum(p, species, metric, params, dynamic),
                    GR_direct_deposition(p, species, zero, metric, params, dynamic))

        # Numerical agreement alone would also pass with an unbatched 3D gather.
        def check_gather(geometry, position, grid, name, axes, indices, *, derivatives):
            assert position.shape[0] == small.particle_batch_size
            assert axes == (True, False, False)
            assert geometry.lapse.shape[1:] == (1, 1)
            assert indices == (static.guard_cells, 0, 0)
            return interpolate_metric(geometry, position, grid, name, axes, indices, derivatives=derivatives)

        compiled = jax.jit(deposits, static_argnums=1)
        for order in (1, 2):
            full = static._replace(shape_factor=order, particle_batch_size=r.size)
            small = full._replace(particle_batch_size=3)
            reference = compiled(particles, full)
            with patch("PyPIC3D.relativity.energy_momentum_tensor.interpolate_metric", check_gather), patch(
                    "PyPIC3D.deposition.GR_direct_deposition.interpolate_metric", check_gather):
                actual = compiled(particles, small)
            for value, expected in zip(jax.tree.leaves(actual), jax.tree.leaves(reference)):
                assert jnp.allclose(value, expected, rtol=1.e-12, atol=1.e-12)

            # Frozen shells still source gravity but carry no current.
            frozen = particles._replace(active=particles.active & ~species.update_x[:, 0, None])
            (rho, _, _), direct = compiled(frozen, small)
            assert jnp.max(rho) > 0.
            assert all(jnp.all(v == 0.) for v in direct)

        inactive = particles._replace(active=jnp.zeros_like(particles.active))
        empty = jax.tree.map(lambda v: v[:, :, :, :, :0], particles)
        for p in (inactive, empty):
            assert all(jnp.all(v == 0.) for v in jax.tree.leaves(compiled(p, small)))

    def test_grouped_shell_moments_match_independent_deposits(self):
        static, dynamic = spherical_state()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        r = jnp.array([.01, .75, 2.39, .5])
        x = jnp.stack((r, 0.*r, 0.*r), axis=-1).reshape(1,1,1,1,4,3)
        u = jnp.array([.3, .4, -.2])
        p = TiledParticles(x, jnp.broadcast_to(u, x.shape), (x[..., 0] != .5))
        species = SpeciesConfig(jnp.zeros(1), jnp.array([2.]), jnp.array([.25]), jnp.ones((1,3), bool))
        mass = .5*p.active.ravel()
        Gamma = jnp.sqrt(1. + u @ u)
        for order in (1, 2):
            rho, momentum, stress = compute_particle_energy_momentum(p, species, metric, static._replace(shape_factor=order), dynamic)
            for component, weight, parity in ((rho, Gamma, 1.), (momentum[0], u[0], -1.),
                                               (stress[0,0], u[0]**2/Gamma, 1.),
                                               (stress[1,1], (u[1]**2 + u[2]**2)/(2*Gamma), 1.)):
                expected = deposit_profile(r, mass*weight, 24, dynamic.dx, order, parity=parity)
                assert jnp.allclose(component[4:,0,0], expected, rtol=1.e-12, atol=1.e-13)
            assert jnp.array_equal(stress[2,2], stress[1,1])
            assert jnp.all(momentum[1:] == 0.)
            assert jnp.all(stress[jnp.triu_indices(3, 1)] == 0.)

    def test_shell_proper_volume_occurs_once(self):
        static, dynamic = spherical_state()
        state = dynamic.bssn_parameters.state
        state = state._replace(conformal_factor=jnp.full_like(state.conformal_factor, .5))
        metric = build_bssn_metric(state, static, dynamic)
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array((.2, .3, .4)).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((2.,)), jnp.array((3.,)), jnp.array((.1,)), jnp.ones((1, 3), bool))
        rho, momentum, stress = jax.jit(lambda p: compute_particle_energy_momentum(p, species, metric, static, dynamic))(particles)
        edges = jnp.arange(25)*dynamic.dx
        proper_volume = 8.*4*jnp.pi/3*(edges[1:]**3 - edges[:-1]**3)
        Gamma = jnp.sqrt(1. + .25*jnp.sum(u*u))
        assert bool(jnp.isclose(jnp.sum(rho[4:, 0, 0]*proper_volume), .3*Gamma, rtol=1.e-12, atol=1.e-12))
        assert bool(jnp.isclose(jnp.sum(momentum[0, 4:, 0, 0]*proper_volume), .3*.2, rtol=1.e-12, atol=1.e-12))
        assert bool(jnp.isclose(jnp.sum(stress[0, 0, 4:, 0, 0]*proper_volume), .3*.2**2/Gamma, rtol=1.e-12, atol=1.e-12))

    def test_particle_initialization_uses_the_reference_ray_and_shell_weights(self):
        from PyPIC3D.particles.particle_initialization import load_particles_from_toml
        static, dynamic = spherical_state()
        config = {"particle1": dict(name="shells", charge=0., mass=1., N_particles=16,
                                   temperature=0., weight=.25)}
        particles, species, *_ = load_particles_from_toml(config, static, dynamic)
        assert bool(jnp.all(particles.x[..., 1:] == 0.))
        assert bool(jnp.all((particles.x[..., 0] >= 0.) & (particles.x[..., 0] <= 2.4)))
        assert bool(jnp.all(species.weight == .25))
        del config["particle1"]["weight"]
        config["particle1"]["number_density"] = 1.
        with self.assertRaisesRegex(ValueError, "shell weight"):
            load_particles_from_toml(config, static, dynamic)

    def test_shell_update_flags(self):
        from PyPIC3D.particles.particle_initialization import load_particles_from_toml

        static, dynamic = spherical_state()
        block = dict(name="shells", charge=1., mass=1., N_particles=2, temperature=0., weight=.25)
        config = {"particle1": block, "particle2": dict(block, update_x=True),
                  "particle3": dict(block, update_x=False)}
        _, species, *_ = load_particles_from_toml(config, static, dynamic)
        assert jnp.array_equal(species.update_x, jnp.array([[True]*3, [True]*3, [False]*3]))

        for key in ("update_y", "update_z"):
            for value in (True, False):
                config = {"particle1": dict(block, update_x=value, **{key: value})}
                with self.assertRaisesRegex(ValueError, key):
                    load_particles_from_toml(config, static, dynamic)

        config = {"particle1": dict(block, update_x=False, update_y=True, update_z=False)}
        _, species, *_ = load_particles_from_toml(config, static._replace(cartoon=None), dynamic)
        assert jnp.array_equal(species.update_x, jnp.array([[False, True, False]]))

    def test_startup_plasma_averages_stop_at_last_active_shell(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        r = jnp.array([[.12, .17, jnp.nan], [.16, .37, .37], [jnp.nan]*3]).reshape(1, 1, 1, 3, 3)
        x = jnp.stack((r, 0.*r, 0.*r), axis=-1)
        u = jnp.array([[[-1., 2., 2.], [1., 2., 2.], [jnp.nan]*3],
                       [[.5, 0., 0.], [-.3, 0., 0.], [-.3, 0., 0.]],
                       [[jnp.nan]*3]*3]).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.isfinite(r))
        species = SpeciesConfig(jnp.array([-1., 1., 1.]), jnp.array([2., 3., 4.]),
                                jnp.array([.25, 2., 1.]), jnp.ones((3, 3), bool))

        for nr in (24, 32):
            static, dynamic = spherical_state(nr)
            # The first two cells have eight times their coordinate volume.
            W = jnp.where(jnp.arange(nr) < 2, .5, 1.)
            state = dynamic.bssn_parameters.state._replace(conformal_factor=compact_field(W))
            metric = build_bssn_metric(state, static, dynamic)
            n, T, vth = spherical_plasma_quantities(particles, species, metric, static, dynamic)
            volume = 4*jnp.pi/3 * (8*.2**3 + .37**3 - .2**3)
            assert jnp.allclose(n, jnp.array([.5, 6., 0.])/volume, rtol=1.e-12, atol=1.e-12)
            # The first species has |u_hat|² = 9/4. The second is cold
            # despite opposite radial drifts in its two occupied cells.
            expected = jnp.array([9./13./3., 0., 0.])
            assert jnp.allclose(vth, jnp.sqrt(expected), rtol=1.e-12, atol=1.e-12)
            assert jnp.allclose(T, species.mass*expected/dynamic.kb, rtol=1.e-12, atol=1.e-12)

    def test_combined_plasma_response_and_thermal_averages(self):
        _, dynamic = spherical_state()
        dynamic = dynamic._replace(kb=jnp.array(2.))
        # Opposite mobile charges, a neutral gas, a frozen charge and an empty species.
        active = jnp.array([True, True, True, True, False]).reshape(1, 1, 1, 5, 1)
        x = jnp.zeros(active.shape + (3,))
        particles = TiledParticles(x, x, active)
        species = SpeciesConfig(jnp.array([1., -2., 0., 3., 1.]), jnp.array([1., 4., 2., 1., 1.]),
                                jnp.array([2., 1., 3., 4., 1.]), jnp.ones((5, 3), bool).at[3].set(False))
        n = jnp.array([2., 1., 3., 4., 0.])
        T = jnp.array([.01, .08, .03, 0., 0.])
        vth = jnp.sqrt(dynamic.kb*T/species.mass)
        values = build_spherical_plasma_parameters_dict(particles, species, dynamic, n, T, vth)
        omega = jnp.sqrt(4*jnp.pi * (2. + 4./4.))
        debye = 1 / jnp.sqrt(4*jnp.pi * (2./.02 + 4./.16))
        assert values["Number of Particles"] == 4
        assert jnp.isclose(values["Theoretical Plasma Frequency"], omega, rtol=1.e-12, atol=1.e-12)
        assert jnp.isclose(values["Debye Length"], debye, rtol=1.e-12, atol=1.e-12)
        assert jnp.isclose(values["Temperature"], .019, rtol=1.e-12, atol=1.e-12)
        assert jnp.isclose(values["Thermal Velocity"], jnp.sqrt(.051), rtol=1.e-12, atol=1.e-12)

        frozen = species._replace(update_x=jnp.zeros_like(species.update_x))
        background = build_spherical_plasma_parameters_dict(particles, frozen, dynamic, n, T, vth)
        assert background["Theoretical Plasma Frequency"] == 0.
        assert background["Debye Length"] == background["Radial Cells per Debye Length"] == jnp.inf
        assert background["Temperature"] == values["Temperature"]
        assert background["Thermal Velocity"] == values["Thermal Velocity"]

    def test_cold_dust_response_is_independent_of_species_partition(self):
        static, dynamic = spherical_state()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        for bands in (1, 4):
            r = jnp.array([.1, .2, .4, .8]).reshape(1, 1, 1, bands, -1)
            x = jnp.stack((r, 0.*r, 0.*r), axis=-1)
            particles = TiledParticles(x, jnp.zeros_like(x), jnp.ones_like(r, bool))
            weights = jnp.array([.25]) if bands == 1 else jnp.array([.01, .09, .2, .7])
            species = SpeciesConfig(jnp.ones(bands), 2*jnp.ones(bands), weights, jnp.ones((bands, 3), bool))
            moments = spherical_plasma_quantities(particles, species, metric, static, dynamic)
            values = build_spherical_plasma_parameters_dict(particles, species, dynamic, *moments)
            assert values["Number of Particles"] == 4
            assert jnp.isclose(values["Theoretical Plasma Frequency"], jnp.sqrt(3/(2*.8**3)),
                               rtol=1.e-12, atol=1.e-12)
            assert values["Debye Length"] == values["Radial Cells per Debye Length"] == 0.
            assert values["Temperature"] == values["Thermal Velocity"] == 0.

        for p in (particles._replace(active=jnp.zeros_like(r, bool)), particles._replace(x=jnp.zeros_like(x))):
            moments = spherical_plasma_quantities(p, species, metric, static, dynamic)
            assert build_spherical_plasma_parameters_dict(p, species, dynamic, *moments) == {}

    def test_shell_charge_integral_including_origin_shapes(self):
        radius = jnp.array((0., .01, .05, .17, .61, 1.2))
        charge = jnp.array((1., -.2, .5, 2., .8, -.3))
        edges = jnp.arange(25)*.1
        volume = 4*jnp.pi/3*(edges[1:]**3 - edges[:-1]**3)
        for order in (1, 2):
            rho = jax.jit(lambda r, q: deposit_profile(r, q, 24, .1, order))(radius, charge)
            assert bool(jnp.isclose(jnp.sum(rho*volume), jnp.sum(charge), rtol=1.e-13, atol=1.e-13))

    def test_charge_and_velocity_use_reflected_center_stencils(self):
        static, dynamic = spherical_state()
        g, nr = static.guard_cells, static.tile_shape[0]
        dx = dynamic.dx
        ray = (0, 0, 0, slice(g, g+nr), g, g)
        zero = empty_tiled_vector(static, dynamic)[0]
        radius = dx*jnp.array([[0., .25, 4., nr-.01], [4., 4.5, nr, jnp.nan]])
        x = jnp.stack((radius, 0.*radius, 0.*radius), -1)[None, None, None]
        velocity = jnp.array([[.1, .4, .3, -.1], [-.5, .2, .7, jnp.nan]])
        u = jnp.stack((velocity, .2*velocity, -.3*velocity), -1)[None, None, None]
        p = TiledParticles(x, u, jnp.isfinite(x[..., 0]))
        species = SpeciesConfig(jnp.array([1., -1.]), jnp.ones(2), jnp.array([2., 3.]),
                                jnp.ones((2, 3), bool))
        r = jnp.nan_to_num(radius).ravel()
        w = jnp.where(jnp.isfinite(radius), species.weight[:, None], 0.)
        q = (species.charge[:, None]*w).ravel()
        flux = (w*jnp.nan_to_num(velocity)).ravel()

        for order in (1, 2):
            params = static._replace(shape_factor=order, particle_batch_size=3)
            rho = compute_rho(p, species, zero, params, dynamic)
            expected = deposit_profile(r, q, nr, dx, order)
            assert jnp.allclose(rho, zero.at[ray].set(expected), rtol=1.e-13, atol=1.e-13)

            number = deposit_profile(r, w.ravel(), nr, dx, order)
            radial = deposit_profile(r, flux, nr, dx, order, parity=-1.)
            mean = radial/jnp.where(number != 0., number, 1.)
            vx, vy, vz = (compute_velocity_field(p, zero, i, params, dynamic, species)
                          for i in range(3))
            assert jnp.allclose(vx, zero.at[ray].set(mean), rtol=1.e-13, atol=1.e-13)
            assert jnp.all(vy == 0.) and jnp.all(vz == 0.)
            if order == 1:
                # The origin contributes zero flux, the quarter-cell shell half its flux.
                assert jnp.isclose(vx[ray][0], .1, rtol=0., atol=1.e-14)
                assert jnp.isclose(rho[ray][0]*4*jnp.pi*dx**3/3, 4., rtol=0., atol=1.e-14)

    def test_direct_current_uses_odd_face_shares_and_shifted_velocity(self):
        static, dynamic = spherical_state()
        g, nr = static.guard_cells, static.tile_shape[0]
        dx = dynamic.dx
        zero = empty_tiled_vector(static, dynamic)
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        center = metric.center
        metric = metric._replace(center=center._replace(
            lapse=jnp.full_like(center.lapse, .8), shift=center.shift.at[..., 0].set(.05)))

        # Include a frozen species in a nonzero shift and a shell near the outer face.
        radius = dx*jnp.array([[0., .25, nr-.25], [1., 2., 3.]])
        x = jnp.stack((radius, 0.*radius, 0.*radius), -1)[None, None, None]
        u = jnp.array([.2, .3, -.4])
        particles = TiledParticles(x, jnp.broadcast_to(u, x.shape), jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array([2., -1.]), jnp.ones(2), jnp.array([.3, .4]),
                                jnp.ones((2, 3), bool).at[1].set(False))
        vr = .8*u[0]/jnp.sqrt(1. + u @ u) - .05
        for order in (1, 2):
            params = static._replace(shape_factor=order, particle_batch_size=2)
            current = GR_direct_deposition(particles, species, zero, metric, params, dynamic)
            expected = deposit_profile(radius[0], jnp.full(3, .6*vr), nr, dx, order,
                                       offset=1., parity=-1.)
            radial = current[0][0, 0, 0, g:g+nr, g, g]
            assert jnp.allclose(radial, expected, rtol=1.e-12, atol=1.e-13)
            # At dr/4 the surviving weight on face dr is 1/4 for both shapes.
            volume = 4*jnp.pi/3*((1.5*dx)**3 - (.5*dx)**3)
            assert jnp.isclose(radial[0]*volume, .25*.6*vr, rtol=1.e-12, atol=1.e-13)
            assert current[0][0, 0, 0, g-1, g, g] == 0.

    def test_direct_current_continuity_and_gauss_refine(self):
        from PyPIC3D.diagnostics.static_metric import divergence
        errors = []
        for nr in (32, 64, 128):
            dx = 4./nr
            static, dynamic = spherical_state(nr, dx)
            radius = 1.+(jnp.arange(8192)+.5)/8192
            density = ((radius-1.)*(2.-radius))**4
            charge = 4*jnp.pi*radius**2*density/8192
            velocity, dt = .1*radius, .2*dx
            before = deposit_profile(radius, charge, nr, dx, 2)
            after = deposit_profile(radius+dt*velocity, charge, nr, dx, 2)
            radial = deposit_profile(radius+.5*dt*velocity, charge*velocity,
                                     nr, dx, 2, offset=1., parity=-1.)
            zero = empty_tiled_vector(static, dynamic)
            current = refresh_vector((zero[0].at[0, 0, 0, 4:-4, 4, 4].set(radial), *zero[1:]),
                                     static, D_FIELD_LOCATIONS)
            divJ = divergence(current, dynamic)[0, 0, 0, 4:-4, 4, 4]
            residual = (after-before)/dt + divJ
            errors.append(jnp.sqrt(jnp.mean(residual**2)))
            # D_new = D_old - 4*pi*dt*J: direct current changes Gauss by
            # exactly the continuity defect, rather than preserving it.
            delta_gauss = -4*jnp.pi*dt*divJ - 4*jnp.pi*(after-before)
            assert bool(jnp.allclose(delta_gauss, -4*jnp.pi*dt*residual, rtol=1.e-12, atol=1.e-15))
        assert float(errors[0]/errors[1]) > 2.8
        assert float(errors[1]/errors[2]) > 2.8
        assert float(errors[-1]) > 1.e-8  # This is not a charge-conserving deposit.

    def test_flat_metric_on_all_support_locations(self):
        static, dynamic = spherical_state()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        for sample in (*metric.D, *metric.B, metric.center, metric.vertex):
            assert bool(jnp.allclose(sample.gamma, jnp.eye(3), rtol=1.e-13, atol=1.e-13))
            assert bool(jnp.allclose(sample.lapse, 1., rtol=1.e-13, atol=1.e-13))
            assert bool(jnp.all(jnp.isfinite(sample.gamma)))

    def test_metric_samples_curved_profiles_at_native_yee_locations(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field

        static, dynamic = spherical_state()
        g = static.guard_cells
        r = (jnp.arange(static.tile_shape[0]) + .5)*dynamic.dx
        radial = 1. + .2*r**2
        diagonal = jnp.stack((radial, radial**(-.5), radial**(-.5)))
        state = dynamic.bssn_parameters.state._replace(
            lapse=compact_field(.7 + .2*r**2),
            shift=compact_field(jnp.stack((.13*r, 0.*r, 0.*r))),
            conformal_factor=compact_field(.8 + .01*r**2),
            conformal_metric=compact_field(diagonal[:, None]*jnp.eye(3)[..., None]))
        metric = build_bssn_metric(state, static, dynamic)

        # A second center-to-face average would shift the quadratic lapse.
        locations = (*D_FIELD_LOCATIONS, *B_FIELD_LOCATIONS, ("C",)*3, ("V",)*3)
        for sample, location in zip((*metric.D, *metric.B, metric.center, metric.vertex), locations):
            grid = location_grid(dynamic.grids.tiled_center_grid, dynamic.grids.tiled_vertex_grid, location)
            point = (g+5, g+1, g-1)
            xyz = jnp.stack([axis[0, 0, 0, i] for axis, i in zip(grid, point)])
            index = (0, 0, 0, *point)
            radius2 = xyz @ xyz
            assert jnp.isclose(sample.lapse[index], .7 + .2*radius2, rtol=1.e-12, atol=1.e-13)
            assert jnp.allclose(sample.shift[index], .13*xyz, rtol=1.e-12, atol=1.e-13)
            assert jnp.isclose(sample.sqrt_gamma[index], (.8 + .01*radius2)**-3, rtol=1.e-12, atol=1.e-13)
            assert jnp.allclose(sample.gamma @ sample.gamma_inv, jnp.eye(3), rtol=1.e-12, atol=1.e-13)
            assert jnp.allclose(jnp.linalg.det(sample.gamma), sample.sqrt_gamma**2, rtol=1.e-12, atol=1.e-13)

    def test_cosmological_lapse_uses_current_physical_shells(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field, gravity_rhs

        static, dynamic = spherical_state(nr=12)
        state = dynamic.bssn_parameters.state
        params = static.bssn_evolution_parameters
        r = jnp.arange(12) + .5
        K = -.5 + .02*r
        W = 1. + .01*r
        # The spherical projection uses yy for both tangential entries.
        tangential = 1. + .002*r**2
        metric = state.conformal_metric.at[1, 1].set(compact_field(tangential))
        state = state._replace(trace_K=compact_field(K), conformal_factor=compact_field(W),
                               conformal_metric=metric)
        sources = tuple(jnp.zeros_like(v) for v in (state.lapse, state.shift, state.traceless_K))

        def lapse_rhs(stage, gauge):
            rhs = gravity_rhs(stage, params._replace(gauge=gauge), *sources)
            # Sommerfeld replaces the last RHS value, but its shell contributes to the mean.
            return rhs.lapse[4:-1, 0, 0]

        cosmological = jax.jit(lambda stage: lapse_rhs(stage, 2))
        weights = (3*r**2 + .25)*tangential/W**3
        for profile in (K, K.at[-1].add(.3)):
            stage = state._replace(trace_K=compact_field(profile))
            mean = jnp.sum(weights*profile)/jnp.sum(weights)
            expected = -2*(profile[:-1] - mean)
            assert jnp.allclose(cosmological(stage), expected, rtol=0., atol=2.e-12)
            stage = stage._replace(trace_K=stage.trace_K.at[:4].set(100.))
            assert jnp.allclose(cosmological(stage), expected, rtol=0., atol=2.e-12)
        assert jnp.allclose(lapse_rhs(state, 1), -2*K[:-1], rtol=0., atol=2.e-12)

    def test_gravity_rhs_projects_interpolated_support_constraints(self):
        from PyPIC3D.relativity import spherical_symmetry as spherical
        static, dynamic = spherical_state()
        parameters = static.bssn_evolution_parameters
        state = dynamic.bssn_parameters.state
        r = (jnp.arange(24)+.5)*dynamic.dx
        radial, tangential = jnp.exp(.4*r*r), jnp.exp(-.2*r*r)
        diagonal = jnp.eye(3)[..., None]
        metric = diagonal*jnp.stack((radial, tangential, tangential))[:, None, :]
        A = metric*jnp.stack((.2*r*r, -.1*r*r, -.1*r*r))[:, None, :]
        state = state._replace(conformal_metric=spherical.compact_field(metric),
                               traceless_K=spherical.compact_field(A))

        def algebraic_errors(support):
            gamma = jnp.moveaxis(support.conformal_metric, (0, 1), (-2, -1))
            A = jnp.moveaxis(support.traceless_K, (0, 1), (-2, -1))
            trace = jnp.einsum("...ij,...ij->...", jnp.linalg.inv(gamma), A)
            return jnp.max(jnp.abs(jnp.linalg.det(gamma)-1.)), jnp.max(jnp.abs(trace))

        # The compact state satisfies both constraints, but independent
        # interpolation of its nonlinear components does not preserve them.
        for error in algebraic_errors(state):
            assert float(error) < 1.e-13
        support = spherical.reconstruct_cartoon_support(state, parameters)
        for error in algebraic_errors(support):
            assert float(error) > 1.e-8

        def check_support(support, *sources):
            determinant_error, trace_error = algebraic_errors(support)
            # Return the full-support maxima in scalar slots so the subsequent
            # projection onto the radial axis cannot hide off-axis violations.
            return support._replace(lapse=jnp.full_like(support.lapse, determinant_error),
                                    trace_K=jnp.full_like(support.trace_K, trace_error))

        rho, momentum, stress = (jnp.zeros_like(v) for v in
                                 (state.lapse, state.shift, state.traceless_K))
        rhs = lambda state: spherical.gravity_rhs(state, parameters, rho, momentum, stress)
        with patch.object(spherical, "compute_bssn_rhs_with_matter", side_effect=check_support):
            for result in (rhs(state), jax.jit(rhs)(state)):
                assert bool(jnp.allclose(result.lapse, 0., rtol=0., atol=1.e-13))
                assert bool(jnp.allclose(result.trace_K, 0., rtol=0., atol=1.e-13))

    def test_refresh_preserves_radial_faces_exactly(self):
        static, dynamic = spherical_state(nr=64, dx=.025)
        g, nr = static.guard_cells, static.tile_shape[0]
        ray = (0, 0, 0, slice(g, g+nr), g, g)
        # A nonbinary dx can move the interpolation coordinate off an integer.
        profile = jnp.sin(1.2*jnp.arange(nr))
        zero = empty_tiled_vector(static, dynamic)
        vector = (zero[0].at[ray].set(profile), *zero[1:])
        refresh = jax.jit(lambda v: refresh_vector(v, static, D_FIELD_LOCATIONS))
        result = refresh(vector)
        assert jnp.array_equal(result[0][ray], profile)
        assert jnp.array_equal(refresh(result)[0][ray], profile)
        assert jnp.allclose(result[0][0, 0, 0, :g-1, g, g], -profile[:g-1][::-1], rtol=0., atol=1.e-14)
        assert result[0][0, 0, 0, g-1, g, g] == 0.
        outer = nr + jnp.arange(1, g+1)
        assert jnp.allclose(result[0][0, 0, 0, -g:, g, g], profile[-1]*(nr/outer)**2, rtol=0., atol=1.e-14)

    def test_radial_vector_at_native_yee_coordinates(self):
        static, dynamic = spherical_state()
        vector = empty_tiled_vector(static, dynamic)
        center, vertex = dynamic.grids.tiled_center_grid, dynamic.grids.tiled_vertex_grid
        faces = vertex[0][0, 0, 0, 4:-4]
        refresh = jax.jit(lambda v: refresh_vector(v, static, D_FIELD_LOCATIONS))
        # For Jr = r³ the projection leaves a factor of r², so using a common
        # radius for the three staggerings fails even with the correct direction.
        for power in (1, 3):
            native = vector[0].at[0, 0, 0, 4:-4, 4, 4].set(faces**power)
            result = refresh((native, *vector[1:]))
            for i in range(3):
                axes = [(vertex if a == i else center)[a][0, 0, 0] for a in range(3)]
                x, y, z = jnp.meshgrid(*axes, indexing="ij")
                expected = (x, y, z)[i]
                if power == 3:
                    expected = expected * (x*x + y*y + z*z)
                # Stay inside the polynomial part of the profile, including r = 0.
                assert jnp.allclose(result[i][0, 0, 0, 1:16, 2:7, 2:7], expected[1:16, 2:7, 2:7],
                                    rtol=1.e-12, atol=1.e-12)

    def test_tangential_stress_and_radial_direct_current(self):
        static, dynamic = spherical_state()
        metric = build_bssn_metric(dynamic.bssn_parameters.state, static, dynamic)
        x = jnp.array((.75, 0., 0.)).reshape(1, 1, 1, 1, 1, 3)
        u = jnp.array((.2, .3, .4)).reshape(x.shape)
        particles = TiledParticles(x, u, jnp.ones(x.shape[:-1], bool))
        species = SpeciesConfig(jnp.array((2.,)), jnp.array((3.,)), jnp.array((.1,)), jnp.ones((1, 3), bool))
        rho, momentum, stress = compute_particle_energy_momentum(particles, species, metric, static, dynamic)
        assert bool(jnp.array_equal(stress[1, 1], stress[2, 2]))
        assert bool(jnp.all(momentum[1:] == 0.))
        assert bool(jnp.all(stress[0, 1] == 0.))
        edges = jnp.arange(25)*dynamic.dx
        volume = 4*jnp.pi/3*(edges[1:]**3 - edges[:-1]**3)
        Gamma = jnp.sqrt(1. + .2**2 + .3**2 + .4**2)
        assert bool(jnp.isclose(jnp.sum(rho[4:, 0, 0]*volume), .3*Gamma, rtol=1.e-12, atol=1.e-12))
        assert bool(jnp.isclose(jnp.sum(stress[1, 1, 4:, 0, 0]*volume), .3*(.3**2+.4**2)/(2*Gamma), rtol=1.e-12, atol=1.e-12))
        current = GR_direct_deposition(particles, species, empty_tiled_vector(static, dynamic), metric, static, dynamic)
        assert bool(jnp.all(jnp.isfinite(current[0])))
        assert bool(jnp.allclose(current[1][0, 0, 0, :, 3, 4],
                                -current[1][0, 0, 0, :, 4, 4], rtol=1.e-13, atol=1.e-13))

    def test_off_axis_midpoint_sees_radial_lapse_gradient(self):
        from PyPIC3D.relativity.spherical_symmetry import compact_field
        static, dynamic = spherical_state()
        r = (jnp.arange(24)+.5)*dynamic.dx
        state = dynamic.bssn_parameters.state._replace(lapse=compact_field(1.+.02*r*r))
        metric = build_bssn_metric(state, static, dynamic)
        local = jax.tree.map(lambda v: v[0, 0, 0], metric.center)
        grid = tuple(v[0, 0, 0] for v in dynamic.grids.tiled_center_grid)
        position = jnp.array((.75, .03, -.02))
        sample = interpolate_metric(local, position, grid, "numerical", (True, True, True), (4, 4, 4))
        assert bool(jnp.isclose(sample.lapse, 1.+.02*jnp.sum(position**2), rtol=1.e-12, atol=1.e-12))
        assert bool(jnp.allclose(sample.grad_lapse, .04*position, rtol=1.e-10, atol=1.e-12))


if __name__ == "__main__":
    unittest.main()
