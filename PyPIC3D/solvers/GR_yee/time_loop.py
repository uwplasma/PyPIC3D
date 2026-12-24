import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.lapse_deleting import lapse_deleting
from PyPIC3D.deposition.GR_direct_deposition import GR_direct_deposition
from PyPIC3D.deposition.Esirkepov import Esirkepov_current
from PyPIC3D.diagnostics.static_metric import step_diagnostics
from PyPIC3D.particles.particle_tile_communication import refresh_tiled_particle_tiles
from PyPIC3D.pusher.hybrid_boris_geodesic import hybrid_boris_geodesic_push
from PyPIC3D.relativity.core import DYNAMIC_METRIC_SOLVERS
from PyPIC3D.relativity.filtering import filter_gr_grid, validate_gr_filter
from PyPIC3D.utilities.field_helpers import add_external_fields

from .curved_maxwell import compute_covariant_E, compute_covariant_H, update_B, update_D


__all__ = ["time_loop_static_metric"]


def time_loop_static_metric(
    particles,
    species_config,
    fields,
    static_parameters,
    dynamic_parameters,
    return_diagnostics=False,
    current_transform=None,
    *,
    return_displacement=False,
    return_escaped_charge=False,
    absorber=None,
    pair_injector=None,
    injection_key=None,
    step=0,
    injection_interval_steps=1,
    punctures=None,
):
    """
    Advance a tiled PIC system in a prescribed 3+1 metric.

    The D/B/J slots, external D/B and previous D/B are native densities
    ``sqrt(gamma) V^i``; the particle push divides by the grid-node volumes.
    The particle velocity slot stores covariant spatial components ``u_i``.
    An optional ``current_transform`` may apply a compatible filter to the
    densitized current. Its caller must use the same commuting transform for
    deposited charge when checking Gauss's law; arbitrary current-only
    smoothing is not valid.
    An optional pair_injector(particles, species, fields, static, dynamic,
    key, event) returns (particles, next_key, (requested, inserted)). Injection runs
    before the push at step zero and every injection_interval_steps thereafter.
    Pass step and injection_key as JAX inputs; close over the callable and interval.
    Enabled calls append (next_key, counts) to the usual outputs. The caller must
    reject any nonzero requested - inserted counts on the host.
    E/H use target-site lapse-metric coefficients and unlimited upstream
    reconstruction of the shift cross products, with velocity -beta. At least
    two guards are required. Native curls and time staggering are unchanged.
    Empty particle storage skips the particle push, particle deposition,
    current transform, and particle tile communication.
    For dynamical lapse deletion, ``punctures`` appends the updated tracker to
    the usual outputs. Captured particles deposit their final trajectory
    directly to the puncture endpoint before their slots become inactive.
    Optional escaped charge and physical displacement follow the tracker.
    """

    if static_parameters.guard_cells < 2:
        raise ValueError("Upstream shift reconstruction requires guard_cells >= 2")
    validate_gr_filter(static_parameters)
    if current_transform is not None and static_parameters.current_filter != "none":
        raise ValueError("Use either matched GR filter_j or current_transform, not both")

    if pair_injector is not None:
        if static_parameters.solver != "static_metric":
            raise ValueError("Pair injection requires solver='static_metric'")
        if injection_key is None or injection_interval_steps < 1:
            raise ValueError("Pair injection requires an RNG key and a positive step interval")

        def inject(_):
            return pair_injector(
                particles, species_config, fields, static_parameters,
                dynamic_parameters, injection_key, step // injection_interval_steps)

        def skip(_):
            zero = jnp.zeros(particles.active.shape[:3], dtype=jnp.int32)
            return particles, injection_key, (zero, zero)

        particles, injection_key, injection_counts = jax.lax.cond(
            step % injection_interval_steps == 0, inject, skip, operand=None)

    D_n, B_n_minushalf, J_n_minushalf, rho, phi, external_fields, metric, previous_fields, overflow_previous = fields
    # unpack the fixed-metric field state

    # Save the unwrapped start positions and activity for the final deposit,
    # including particles captured before the push.
    particles_n = particles

    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    tracking_punctures = static_parameters.solver in DYNAMIC_METRIC_SOLVERS and static_parameters.lapse_deleting
    escaped_charge = 0.
    max_cell_displacement = jnp.array(0.)
    if tracking_punctures:
        from PyPIC3D.relativity.punctures import (
            capture_particles, puncture_current, wrap_puncture_positions,
        )
        if punctures is None:
            raise ValueError("Dynamical lapse deletion requires the puncture tracker for this PIC interval")
        if current_transform is not None:
            raise ValueError("Puncture sources require the matched GR current filter")
        puncture_start = punctures
        particles, punctures, start_owner = capture_particles(
            particles, species_config, static_parameters, dynamic_parameters, punctures)
        endpoint = punctures if spherical else punctures.time_evolve(metric, static_parameters, dynamic_parameters)
        # Pre-push captures follow their owner's full interval displacement.
        capture_position = particles.x + (endpoint.position - punctures.position)[jnp.maximum(start_owner, 0)]
    elif static_parameters.lapse_deleting:
        particles = lapse_deleting(particles, metric, static_parameters, dynamic_parameters)
        particles_n = particles
    # Capture before gathering forces; retain the preceding physical current.

    d_absorber, b_absorber = (None, None) if absorber is None else absorber

    D_n_minusone, B_n_minusthreehalves = previous_fields
    # unpack the previous fixed-metric field state.  Every D and B arrives with
    # refreshed halos and walls from update_D/B or initialization.

    D_n_minushalf = tuple( 0.5 * (D_n[i] + D_n_minusone[i]) for i in range(3) )
    B_n_minusone = tuple( 0.5 * (B_n_minushalf[i] + B_n_minusthreehalves[i]) for i in range(3) )
    # compute the centered fields for the current time step

    E_n_minusonehalf = compute_covariant_E(
        D_n_minushalf, B_n_minushalf, metric)
    # compute the covariant electric field from the centered displacement and magnetic fields

    B_n = update_B(E_n_minusonehalf, B_n_minusone, metric, static_parameters, dynamic_parameters, dynamic_parameters.dt, absorber=b_absorber)
    # update the densitized magnetic field using the centered displacement field

    diagnostic_start = particles
    diagnostic_end = particles
    if particles.active.size:
        push_D, push_B = add_external_fields(D_n, B_n, external_fields)
        # Evolved and external fields have already been refreshed.
        particles, centered_particles = hybrid_boris_geodesic_push(
            particles, species_config, push_D, push_B, metric,
            static_parameters, dynamic_parameters,
        )

        # Measure the physical push, before folding or moving a capture endpoint.
        if return_displacement or return_diagnostics:
            spacing = jnp.array((dynamic_parameters.dx, dynamic_parameters.dy, dynamic_parameters.dz))
            displacement = jnp.abs(particles.x - diagnostic_start.x) / spacing
            max_cell_displacement = jnp.max(jnp.where(diagnostic_start.active[..., None], displacement, 0.))

        if spherical:
            from PyPIC3D.relativity.spherical_symmetry import (
                finite_shells, fold_particles, particle_boundary, shell_charge, shell_current,
            )
            particles = fold_particles(particles)
            if return_displacement or return_diagnostics:
                if static_parameters.current_deposition == "esirkepov":
                    # A diagonal push can move farther in radius than along any one axis.
                    dr = jnp.abs(particles.x[..., 0] - diagnostic_start.x[..., 0])
                    radial = jnp.max(jnp.where(diagnostic_start.active, dr / dynamic_parameters.dx, 0.))
                    max_cell_displacement = jnp.maximum(max_cell_displacement, radial)
                invalid = jnp.any(diagnostic_start.active & ~finite_shells(particles))
                max_cell_displacement = jnp.where(invalid, jnp.nan, max_cell_displacement)
            # Keep the outer endpoints for deposition, then retire escaping slots.
            bounded = particle_boundary(particles, static_parameters, dynamic_parameters)
            escaped = particles.active & ~bounded.active
            escaped_charge = shell_charge(escaped, species_config)

        diagnostic_end = particles
        deposition_particles = particles
        deposition_species = species_config
        if tracking_punctures:
            particles, endpoint, end_owner = capture_particles(
                particles, species_config, static_parameters, dynamic_parameters, endpoint)
            particles = particles._replace(x=jnp.where(
                (start_owner >= 0)[..., None], capture_position, particles.x))
            captured = (start_owner >= 0) | (end_owner >= 0)
            # Capture changes the charge shape even on a species-frozen axis.
            # Surviving trajectories retain the original position masks.
            update_x = species_config.update_x[None, None, None, :, None, :]
            deposition_particles = particles._replace(
                x=jnp.where(update_x | captured[..., None], particles.x, particles_n.x),
                active=particles_n.active)
            deposition_species = species_config._replace(update_x=jnp.ones_like(species_config.update_x))

        if static_parameters.current_deposition == "esirkepov":
            # Endpoint deposition must precede wrapping and full-step migration.
            # Midpoint particles are only needed by direct deposition.
            centered_overflow = False
            J_n_plushalf = Esirkepov_current(
                particles_n, deposition_particles, deposition_species, J_n_minushalf,
                static_parameters, dynamic_parameters,
            )
            if spherical:
                J_n_plushalf = shell_current(J_n_plushalf, diagnostic_end, escaped, species_config,
                                            static_parameters, dynamic_parameters)
            else:
                J_n_plushalf = tuple(filter_gr_grid(
                    value, static_parameters, dynamic_parameters, tiled=True) for value in J_n_plushalf)
        else:
            if spherical:
                centered_particles = fold_particles(centered_particles)
                centered_overflow = False
            else:
                centered_particles, centered_overflow = refresh_tiled_particle_tiles(
                    centered_particles, static_parameters, dynamic_parameters,
                )
            J_n_plushalf = GR_direct_deposition(
                centered_particles, species_config, J_n_minushalf,
                metric, static_parameters, dynamic_parameters,
            )
        if current_transform is not None:
            J_n_plushalf = current_transform(J_n_plushalf)
    else:
        # Storage shape is static under JIT, so vacuum runs never trace the
        # particle kernels. Retain the preceding puncture source when present.
        J_n_plushalf = tuple(jnp.zeros_like(component) for component in J_n_minushalf)
        if not tracking_punctures:
            J_n_minushalf = J_n_plushalf
        centered_overflow = False

    boundary_diagnostics = None
    if return_diagnostics:
        boundary_diagnostics = step_diagnostics(diagnostic_start, diagnostic_end, J_n_plushalf, species_config,
                                                static_parameters, dynamic_parameters)
        boundary_diagnostics = boundary_diagnostics._replace(
            invalid_push=boundary_diagnostics.invalid_push | ~(max_cell_displacement <= 1. + 1.e-12))
    fullstep_overflow = False
    if spherical and particles.active.size:
        particles = particles._replace(active=particles.active & ~escaped)
    elif particles.active.size:
        particles, fullstep_overflow = refresh_tiled_particle_tiles(
            particles,
            static_parameters,
            dynamic_parameters,
        )
        if not tracking_punctures:
            particles = lapse_deleting(particles, metric, static_parameters, dynamic_parameters)
        # Capture endpoints have already deposited, before wrapping and migration.
    overflow = overflow_previous | centered_overflow | fullstep_overflow
    # apply boundaries and restore full-step tile ownership for the next push while preserving all overflow events

    if tracking_punctures and spherical:
        punctures = endpoint
    elif tracking_punctures:
        source = puncture_current(puncture_start, endpoint, J_n_minushalf,
                                  static_parameters, dynamic_parameters)
        J_n_plushalf = tuple(a + b for a, b in zip(J_n_plushalf, source))
        # Deposit with unwrapped endpoints, then restore the periodic chart.
        punctures = endpoint._replace(position=wrap_puncture_positions(
            endpoint.position, static_parameters, dynamic_parameters))


    E_n = compute_covariant_E(
        D_n, B_n, metric)
    # compute the covariant electric field from the updated displacement and magnetic fields
    H_n = compute_covariant_H(
        D_n, B_n, metric, solver=static_parameters.solver)
    # compute the covariant magnetic field from the updated displacement and magnetic fields

    B_n_plushalf = update_B(E_n, B_n_minushalf, metric, static_parameters, dynamic_parameters, dynamic_parameters.dt, absorber=b_absorber)
    # update the densitized magnetic field using the updated displacement field

    J_n = tuple( 0.5 * (J_n_plushalf[i] + J_n_minushalf[i]) for i in range(3))
    # compute the centered current for the current time step

    D_n_plushalf = update_D(D_n_minushalf, H_n, J_n, metric, static_parameters, dynamic_parameters, dynamic_parameters.dt, absorber=d_absorber)
    # update the densitized displacement field using the updated magnetic field and current

    H_n_plushalf = compute_covariant_H(
        D_n_plushalf, B_n_plushalf, metric, solver=static_parameters.solver)
    # compute the covariant magnetic field from the updated displacement and magnetic fields

    D_n_plusone = update_D(D_n, H_n_plushalf, J_n_plushalf, metric, static_parameters, dynamic_parameters, dynamic_parameters.dt, absorber=d_absorber)
    # update the densitized displacement field using the updated magnetic field and current


    previous_fields = (D_n, B_n_minushalf)
    # store the current fields for the next time step

    fields = (
        D_n_plusone,
        B_n_plushalf,
        J_n_plushalf,
        rho,
        phi,
        external_fields,
        metric,
        previous_fields,
        overflow,
    )
    # pack the fixed-metric field state

    result = (particles, fields, boundary_diagnostics) if return_diagnostics else (particles, fields)
    if tracking_punctures:
        result += (punctures,)
    if return_escaped_charge:
        result += (escaped_charge,)
    if return_displacement:
        result += (max_cell_displacement,)
    return result + (injection_key, injection_counts) if pair_injector is not None else result
