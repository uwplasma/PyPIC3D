"""Transverse geodesic forces and Cartesian midpoint motion in Cartoon symmetry."""

import unittest

import jax
import jax.numpy as jnp

from tests.kernel_fixtures import empty_tiled_vector
from tests.support.spherical_fixtures import spherical_state
from PyPIC3D.particles.particle_class import SpeciesConfig, TiledParticles
from PyPIC3D.pusher.hybrid_boris_geodesic import coordinate_velocity, hybrid_boris_geodesic_push
from PyPIC3D.relativity import spherical_symmetry
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric
from PyPIC3D.relativity.interpolate_metric import interpolate_metric


def neutral_particles(x, u):
    x = x.reshape(1, 1, 1, 1, -1, 3)
    particles = TiledParticles(x, u.reshape(x.shape), jnp.ones(x.shape[:-1], bool))
    species = SpeciesConfig(jnp.zeros(1), jnp.ones(1), jnp.ones(1), jnp.ones((1, 3), bool))
    return particles, species


class CartoonMetricTests(unittest.TestCase):
    def test_transverse_force_near_origin(self):
        x = jnp.array([[0., 0., 0.], [1.e-7, 0., 0.], [1.e-5, 0., 0.]])
        u = jnp.broadcast_to(jnp.array([.35, .28, 0.]), x.shape)
        p, species = neutral_particles(x, u)

        s, d = spherical_state()
        r = (.5 + jnp.arange(s.tile_shape[0]))*d.dx
        gamma = jnp.eye(3)[..., None] * jnp.exp(-.2*r**2)
        gamma = gamma.at[0, 0].set(jnp.exp(.4*r**2))
        state = d.bssn_parameters.state._replace(conformal_metric=spherical_symmetry.compact_field(gamma))
        metric = jax.jit(lambda q: build_bssn_metric(q, s, d))(state)
        zero = empty_tiled_vector(s, d)
        kick, _ = hybrid_boris_geodesic_push(p, species, zero, zero, metric, s, d, advance_positions=False)

        # On the ray, d_y gamma^xy = -.6 x + O(x^3) for this unit-determinant metric.
        du = (kick.u.reshape(u.shape) - u)/d.dt
        Gamma = jnp.sqrt(1. + jnp.sum(u**2, axis=1))
        expected = .6*x[:, 0]*u[:, 0]*u[:, 1]/Gamma
        assert jnp.allclose(du[:, 1], expected, rtol=2.e-3, atol=1.e-13)

    def test_torque_convergence_in_nonuniform_shift(self):
        # Halfway between radial nodes the Hermite value of this cubic is exact.
        R = .5
        x = jnp.array([[R, 0., 0.], [R, 0., 0.]])
        u = jnp.array([[.35, 0., 0.], [.35, .28, -.19]])
        p, species = neutral_particles(x, u)

        beta = jnp.array([R*(.1 + .2*R**2), 0., 0.])
        v = u/jnp.sqrt(1. + jnp.sum(u**2, axis=1, keepdims=True)) - beta

        for dx in (.1, .05, .025):
            s, d = spherical_state(nr=32, dx=dx)
            r = (.5 + jnp.arange(s.tile_shape[0]))*dx
            radial = r*(.1 + .2*r**2)
            shift = spherical_symmetry.compact_field(jnp.stack((radial, 0.*r, 0.*r)))
            state = d.bssn_parameters.state._replace(shift=shift)
            metric = jax.jit(lambda q: build_bssn_metric(q, s, d))(state)
            zero = empty_tiled_vector(s, d)

            def push(dt):
                out, _ = hybrid_boris_geodesic_push(p, species, zero, zero, metric, s, d._replace(dt=dt))
                return out.u.reshape(u.shape)

            # Opposite kicks cancel the quadratic midpoint term for this linear force.
            du = (push(d.dt) - push(-d.dt))/(2*d.dt)
            torque = jnp.cross(v, u) + jnp.cross(x, du)
            # The centered Hermite slopes of beta^y and beta^z each add .2 dx^2.
            assert jnp.allclose(torque, .2*dx**2*jnp.cross(x, u), rtol=0., atol=1.e-13)

    def test_cartesian_midpoint_in_curved_metric(self):
        x = jnp.array([.5, 0., 0.])
        u = jnp.array([.35, .28, -.19])
        p, species = neutral_particles(x, u)

        s, d = spherical_state()
        d = d._replace(dt=.1)
        nr = s.tile_shape[0]
        r = (.5 + jnp.arange(nr))*d.dx
        compact = spherical_symmetry.compact_field
        lapse = .95 + .1*r**2
        shift = jnp.stack((r*(.1 + .2*r**2), 0.*r, 0.*r))
        gamma = jnp.broadcast_to(jnp.eye(3), r.shape+(3, 3)).at[..., 0, 0].add(.2*r**2)
        state = d.bssn_parameters.state._replace(
            lapse=compact(lapse), shift=compact(shift),
            conformal_metric=compact(jnp.moveaxis(gamma, (-2, -1), (0, 1))))
        metric = jax.jit(lambda q: build_bssn_metric(q, s, d))(state)
        zero = empty_tiled_vector(s, d)
        args = (p, species, zero, zero, metric, s, d)
        end, mid = hybrid_boris_geodesic_push(*args)
        kick, _ = hybrid_boris_geodesic_push(*args, advance_positions=False)
        assert jnp.array_equal(kick.x, p.x)
        assert jnp.allclose(end.u, kick.u, rtol=0., atol=1.e-14)
        assert jnp.array_equal(mid.u, end.u)

        center = jax.tree.map(lambda a: a[0, 0, 0], metric.center)
        grid = tuple(a[0, 0, 0] for a in d.grids.tiled_center_grid)

        def sample(q):
            return interpolate_metric(center, q, grid, s.metric, (True, True, True),
                                      (4, 4, 4), derivatives=False)

        u_half = kick.u.reshape(3)
        half = x + .5*d.dt*coordinate_velocity(u_half, sample(x))
        assert jnp.allclose(mid.x.reshape(3), half, rtol=0., atol=1.e-14)
        assert half[1] > 1.e-3 and half[2] < -1.e-3

        expected = x + d.dt*coordinate_velocity(u_half, sample(half))
        assert jnp.allclose(end.x.reshape(3), expected, rtol=0., atol=1.e-13)

    def test_flat_midpoint_at_and_across_origin(self):
        x = jnp.array([[.001, 0., 0.], [0., 0., 0.], [0., 0., 0.], [.4, 0., 0.]])
        u = jnp.array([[-.75, 0., 0.], [0., 0., 0.], [0., 0., .3], [.3, .4, -.2]])
        p, species = neutral_particles(x, u)
        v = u/jnp.sqrt(1. + jnp.sum(u**2, axis=1, keepdims=True))
        s, d = spherical_state()
        metric = jax.jit(lambda q: build_bssn_metric(q, s, d))(d.bssn_parameters.state)
        zero = empty_tiled_vector(s, d)
        end, mid = hybrid_boris_geodesic_push(p, species, zero, zero, metric, s, d)
        assert mid.x.reshape(x.shape)[0, 0] < 0.
        assert jnp.allclose(mid.x.reshape(x.shape), x+.5*d.dt*v, rtol=0., atol=1.e-14)
        assert jnp.allclose(end.x.reshape(x.shape), x+d.dt*v, rtol=0., atol=1.e-14)
        assert jnp.allclose(end.u, p.u, rtol=0., atol=1.e-14)
