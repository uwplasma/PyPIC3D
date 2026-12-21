"""Compiled Hamiltonian solves on a Cartesian slice without particles."""

import unittest

import jax
import jax.numpy as jnp

from tests.support.bssn_parameters_runtime_fixtures import runtime
from PyPIC3D.relativity.hamiltonian import (
    hamiltonian_residual, newton_step, solve_hamiltonian_constraint,
)


class HamiltonianTest(unittest.TestCase):
    def test_scan_and_fori_loop(self):
        static, dynamic, *_ = runtime()
        params = static.bssn_evolution_parameters
        flat = dynamic.bssn_parameters.state
        cells = (slice(None), 0, 0)

        # With flat geometry and zero traceless curvature, H = 2 K^2/3 - 16 pi rho.
        def trial(K):
            return flat._replace(trace_K=K[:, None, None]), jnp.full_like(K, 1/(24*jnp.pi))

        def boundary(K, H):
            return H.at[-1].set(K[-1] - 2.)

        def residual(K):
            return hamiltonian_residual(K, params, trial, boundary, cells)

        @jax.jit
        def solve(initial):
            result, history = solve_hamiltonian_constraint(
                initial, params, trial, boundary, cells=cells, max_iterations=10)
            carry = (initial, residual(initial), 0, False, 0.)
            final = jax.lax.fori_loop(0, 10, lambda i, c: newton_step(c, residual), carry)
            return result, history, final

        exact = jnp.ones(8).at[-1].set(2.)
        solution, history, (values, error, count, failed, _) = solve(jnp.full(8, .25))
        assert history["converged"] and not failed
        assert 0 < count == history["iterations"] < 10
        assert jnp.allclose(solution, exact, atol=1.e-9, rtol=0.)
        assert jnp.allclose(solution, values, atol=1.e-13, rtol=0.)
        assert jnp.max(jnp.abs(error)) < 1.e-9
        assert jnp.all(history["linear_residual"][:count] < 1.e-12)
        assert jnp.all(jnp.diff(history["residual"][:count+1]) < 0.)

        solution, history, final = solve(exact)
        assert history["converged"] and history["iterations"] == final[2] == 0
        assert jnp.array_equal(solution, exact)

        # At K = 0 the interior Jacobian vanishes despite a nonzero source.
        singular = jnp.zeros(8).at[-1].set(2.)
        solution, history, final = solve(singular)
        assert not history["converged"] and final[3]
        assert history["iterations"] == final[2] == 1
        assert jnp.array_equal(solution, singular) and jnp.array_equal(final[0], singular)

        _, history, final = solve(exact.at[0].set(jnp.nan))
        assert not history["converged"] and final[3]
        assert history["iterations"] == final[2] == 0

    def test_failed_correction_keeps_last_accepted_state(self):
        def residual(x):
            return x - 1.

        initial = jnp.zeros(3)
        carry = (initial, residual(initial), 0, False, 0.)

        # A zero preconditioned residual can hide a large physical residual.
        def step(_, state):
            return newton_step(state, residual, preconditioner=lambda x: jnp.zeros_like)

        x, error, count, failed, linear_error = jax.lax.fori_loop(0, 5, step, carry)
        assert failed and count == 1
        assert jnp.array_equal(x, initial) and jnp.array_equal(error, residual(initial))
        assert jnp.isclose(linear_error, jnp.sqrt(3.), atol=1.e-14, rtol=0.)

        # No positive step is admissible, even though the linear solve succeeds.
        x, error, count, failed, linear_error = newton_step(
            carry, residual, valid=lambda candidate: jnp.all(candidate <= 0.))
        assert failed and count == 1 and linear_error < 1.e-14
        assert jnp.array_equal(x, initial) and jnp.array_equal(error, residual(initial))
