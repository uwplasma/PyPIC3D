"""Newton–Krylov initial data for the JAX_BSSN Hamiltonian constraint."""

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres

from JAX_BSSN.bssn.constraints import compute_hamiltonian_constraint


def hamiltonian_residual(values, params, trial, boundary, cells=...):
    """Evaluate the geometric constraint on the physical cells and add sources.

    trial(values) supplies the BSSN state with derivative support and the
    Eulerian energy density on cells. boundary(values, H) assembles the
    physical and boundary equations in the shape of the unknowns.
    """
    state, rho = trial(values)
    H = compute_hamiltonian_constraint(state, params)[cells] - 16*jnp.pi*rho
    return boundary(values, H)


def newton_step(carry, residual, *, valid=None, preconditioner=None, tolerance=1.e-9):
    """Take one damped Newton step, suitable for either scan or fori_loop.

    The carry is (values, residual vector, iteration, failed, linear error).
    Start with (x, residual(x), 0, False, 0.). The last two entries report
    a rejected correction and the unpreconditioned linear residual norm.
    """
    values, error, iteration, failed, last_linear_error = carry
    norm = jnp.max(jnp.abs(error))
    failed = failed | ~jnp.isfinite(norm)

    def advance():
        # Differentiate through the full matter and boundary response.
        _, tangent = jax.linearize(residual, values)
        inverse = None if preconditioner is None else preconditioner(values)
        correction, _ = gmres(tangent, -error, M=inverse, tol=1.e-8, atol=1.e-13,
                              restart=40, maxiter=40, solve_method="incremental")

        # GMRES monitors a preconditioned norm. Check J dx = -F directly.
        linear_error = jnp.linalg.norm(tangent(correction) + error)
        threshold = jnp.maximum(1.e-8*jnp.linalg.norm(error), 1.e-13)
        solved = jnp.isfinite(linear_error) & (linear_error <= threshold)

        def backtrack(state):
            step, _, _, _ = state
            candidate = values + step*correction
            admissible = jnp.all(jnp.isfinite(candidate))
            if valid is not None:
                admissible &= valid(candidate)
            trial_error = jax.lax.cond(admissible, residual, lambda _: error, candidate)
            accepted = jnp.max(jnp.abs(trial_error)) < norm
            return .5*step, candidate, trial_error, accepted

        def searching(state):
            step, _, _, accepted = state
            # Try the full correction and at most 19 halvings.
            return solved & ~accepted & (step >= .5**19)

        _, candidate, trial_error, accepted = jax.lax.while_loop(
            searching, backtrack, (1., values, error, False))
        return (jnp.where(accepted, candidate, values),
                jnp.where(accepted, trial_error, error),
                iteration + 1, ~accepted, linear_error)

    unchanged = (values, error, iteration, failed, last_linear_error)
    return jax.lax.cond((norm >= tolerance) & ~failed, advance, lambda: unchanged)


def solve_hamiltonian_constraint(initial, params, trial, boundary, *, cells=...,
                                 valid=None, preconditioner=None, tolerance=1.e-9,
                                 max_iterations=20):
    """Solve H = 0 and the caller's boundary equations on a fixed grid.

    See hamiltonian_residual for the trial and boundary functions. Optional
    valid(x) checks physical admissibility before each residual evaluation.
    preconditioner(x) returns an approximate inverse acting on a vector.

    Return the unknowns and fixed-size diagnostics. The residual history
    includes the initial norm. Read through index iterations, and check
    converged outside the compiled loop before using the solution.
    """
    def residual(values):
        return hamiltonian_residual(values, params, trial, boundary, cells)

    def step(carry, _):
        carry = newton_step(carry, residual, valid=valid, preconditioner=preconditioner,
                            tolerance=tolerance)
        _, error, _, _, linear_error = carry
        return carry, (jnp.max(jnp.abs(error)), linear_error)

    admissible = jnp.all(jnp.isfinite(initial))
    if valid is not None:
        admissible &= valid(initial)
    error = jax.lax.cond(admissible, residual, lambda x: jnp.full_like(x, jnp.inf), initial)
    carry = (initial, error, 0, ~admissible, 0.)
    final, (norms, linear_errors) = jax.lax.scan(step, carry, None, length=max_iterations)
    values, final_error, iterations, failed, _ = final
    converged = ~failed & (jnp.max(jnp.abs(final_error)) < tolerance)
    history = jnp.concatenate((jnp.max(jnp.abs(error))[None], norms))
    return values, dict(residual=history, linear_residual=linear_errors,
                        iterations=iterations, converged=converged)
