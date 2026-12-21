"""Transverse geodesic forces and Cartesian midpoint motion in Cartoon symmetry."""

import unittest

import jax
import jax.numpy as jnp

from tests.kernel_fixtures import empty_tiled_vector
from tests.light_tests.code_tests.spherical_symmetry_test import spherical_state
from PyPIC3D.particles.particle_class import SpeciesConfig, TiledParticles
from PyPIC3D.pusher.hybrid_boris_geodesic import (
    coordinate_velocity, geodesic_acceleration, hybrid_boris_geodesic_push,
)
from PyPIC3D.relativity import spherical_symmetry
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric
from PyPIC3D.relativity.interpolate_metric import ParticleMetric, spherical_metric_derivatives, interpolate_metric


def neutral_particles(x, u):
    x = x.reshape(1, 1, 1, 1, -1, 3)
    particles = TiledParticles(x, u.reshape(x.shape), jnp.ones(x.shape[:-1], bool))
    species = SpeciesConfig(jnp.zeros(1), jnp.ones(1), jnp.ones(1), jnp.ones((1, 3), bool))
    return particles, species


class CartoonMetricTests(unittest.TestCase):
    def test_spherical_gradients_and_torque(self):
        x = jnp.array([.5, 0., 0.])
        G = jnp.diag(jnp.array([1.2, .9, .9]))
        metric = ParticleMetric(
            jnp.array(.8), jnp.array([.075, 0., 0.]), jnp.linalg.inv(G), G,
            1./jnp.sqrt(jnp.linalg.det(G)), jnp.ones(3), jnp.eye(3), jnp.ones((3, 3, 3)))
        origin = spherical_metric_derivatives(metric, jnp.zeros(3))
        for old, new in zip(metric, origin):
            assert jnp.array_equal(old, new)

        sample = spherical_metric_derivatives(metric, x)
        assert jnp.array_equal(sample.grad_lapse, jnp.array([1., 0., 0.]))
        assert jnp.allclose(sample.grad_shift, jnp.diag(jnp.array([1., .15, .15])), rtol=0., atol=1.e-14)
        assert jnp.array_equal(sample.grad_gamma_inv[0], metric.grad_gamma_inv[0])
        for i in (1, 2):
            expected = jnp.zeros((3, 3)).at[0, i].set(.6).at[i, 0].set(.6)
            assert jnp.allclose(sample.grad_gamma_inv[i], expected, rtol=0., atol=1.e-14)

        for u in (jnp.array([.35, 0., 0.]), jnp.array([.35, .28, -.19])):
            v = coordinate_velocity(u, sample)
            du = geodesic_acceleration(u, sample)
            assert jnp.allclose(jnp.cross(v, u) + jnp.cross(x, du), 0., rtol=0., atol=1.e-13)
            assert du[0] == geodesic_acceleration(u, metric)[0]

    def test_hybrid_push_in_nonuniform_shift(self):
        # Halfway between radial nodes the Hermite value of this cubic is exact.
        R = .5
        x = jnp.array([[R, 0., 0.], [R, 0., 0.]])
        u = jnp.array([[.35, 0., 0.], [.35, .28, -.19]])
        p, species = neutral_particles(x, u)

        s, d = spherical_state()
        nr = s.tile_shape[0]
        r = (.5 + jnp.arange(nr))*d.dx
        radial = r*(.1 + .2*r**2)
        shift = spherical_symmetry.compact_field(jnp.stack((radial, 0.*r, 0.*r)))
        beta = jnp.array([R*(.1 + .2*R**2), 0., 0.])

        state = d.bssn_parameters.state._replace(shift=shift)
        metric = jax.jit(lambda q: build_bssn_metric(q, s, d))(state)
        zero = empty_tiled_vector(s, d)

        def push(dt):
            out, _ = hybrid_boris_geodesic_push(p, species, zero, zero, metric, s, d._replace(dt=dt))
            return out.u.reshape(u.shape)

        # With flat spatial metric and unit lapse the force is linear in u.
        # Opposite kicks cancel the quadratic midpoint term exactly.
        du = (push(d.dt) - push(-d.dt))/(2*d.dt)
        v = u/jnp.sqrt(1. + jnp.sum(u**2, axis=1, keepdims=True)) - beta
        torque = jnp.cross(v, u) + jnp.cross(x, du)
        assert jnp.allclose(torque, 0., rtol=0., atol=1.e-13)

    def test_cartesian_midpoint_against_rotated_geometry(self):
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
            return interpolate_metric(center, q, grid, s.metric, (True, False, False),
                                      (4, 4, 4), derivatives=False)

        u_half = kick.u.reshape(3)
        half = x + .5*d.dt*coordinate_velocity(u_half, sample(x))
        assert jnp.allclose(mid.x.reshape(3), half, rtol=0., atol=1.e-14)
        assert jnp.all(abs(half[1:]) > 1.e-3)

        # Independently rotate the geometry, keeping the momentum Cartesian.
        R = jnp.linalg.norm(half)
        g = sample(jnp.array([R, 0., 0.]))
        n = half/R
        beta = g.shift[0]*n
        G = g.gamma_inv[1, 1]*jnp.eye(3) + (g.gamma_inv[0, 0]-g.gamma_inv[1, 1])*jnp.outer(n, n)
        expected = x + d.dt*coordinate_velocity(u_half, g._replace(shift=beta, gamma_inv=G))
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
