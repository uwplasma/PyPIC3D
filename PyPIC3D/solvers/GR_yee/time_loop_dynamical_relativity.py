"""Split evolution of PIC, Maxwell fields, and the BSSN geometry."""

import jax
import jax.numpy as jnp
from jax.lax import scan

from JAX_BSSN.evolution.time_evolve import (
    compute_bssn_rhs_with_matter,
    enforce_algebraic_constraints,
)
from PyPIC3D.relativity.dynamical_relativity import (
    build_bssn_metric,
    bssn_tile_layout,
    rephase_pic_state,
    synchronize_particles,
    synchronized_magnetic_field,
)
from PyPIC3D.relativity.energy_momentum_tensor import (
    compute_energy_momentum_tensor,
    electromagnetic_moments,
)

from .time_loop import time_loop_static_metric


__all__ = ["time_loop_dynamical_relativity"]


def time_loop_dynamical_relativity(
    particles, species_config, fields, static_parameters, dynamic_parameters,
    *, prescribed_gauge=None, gravity_boundary=None, source_filter="none", return_diagnostics=False,
):
    """Advance PIC(h), BSSN(dt), PIC(h), with h=dt/2 and retained histories.

    The caller JITs this loop with static parameters and optional pure
    callbacks closed over. ``prescribed_gauge(state,time)`` returns lapse,
    shift, dt_lapse, dt_shift; ``gravity_boundary(state,time)`` changes only
    BSSN boundary data. In tiled runs callbacks receive one padded tile and
    ``params=local_parameters`` with its padded coordinate origin, owned_shape,
    and owned_faces flags. Boundary callbacks must restrict physical closures
    to those owned faces and preserve the tile array shapes. Keep dt fixed
    after initializing the staggered state.

    At each RK stage, gravity sees the same midpoint positions, covariant
    momenta, and densitized EM moments through that stage's spatial metric.
    BSSN is RK4; the coupled split scheme is second order in time.
    ``source_filter`` optionally smooths electrovacuum stress-energy at every
    RK stage, leaving native fields, geometry and staggering unchanged.
    ``return_diagnostics=True`` appends the maximum native continuity residual
    for each PIC half-step and the largest displacement in cell units.
    Spherical Esirkepov checks both Cartesian and folded radial motion.
    Cartesian punctures advect with -beta during each half-step. The Cartoon
    puncture stays at the origin. Both receive charge at trajectory endpoints.
    """
    bssn = dynamic_parameters.bssn_parameters
    dt, time = dynamic_parameters.dt, bssn.time
    tracking_punctures = static_parameters.lapse_deleting
    punctures = bssn.punctures if tracking_punctures else None
    if tracking_punctures:
        from PyPIC3D.relativity.punctures import discover_punctures

        if punctures is None:
            raise ValueError("Initialize dynamical lapse deletion before evolving punctures")
    evolution_parameters = static_parameters.bssn_evolution_parameters
    spherical = static_parameters.solver == "dynamic_metric_spherical_sym"
    shell_method = spherical and static_parameters.current_deposition == "esirkepov"
    tiled = bssn.state.conformal_factor.ndim == 6
    if tiled:
        from JAX_BSSN.parallel import (
            prepare_tiled_state, map_tiled, compute_tiled_bssn_rhs_with_matter,
        )
        layout = bssn_tile_layout(static_parameters)

    def prepare_geometry(state, stage_time):
        if tiled:
            if gravity_boundary is not None or prescribed_gauge is not None:
                def apply_callbacks(local_state, local_parameters):
                    if gravity_boundary is not None:
                        local_state = gravity_boundary(local_state, stage_time, params=local_parameters)
                    if prescribed_gauge is not None:
                        lapse, shift, _, _ = prescribed_gauge(local_state, stage_time, params=local_parameters)
                        local_state = local_state._replace(lapse=lapse, shift=shift)
                    return local_state
                state = map_tiled(apply_callbacks, state, evolution_parameters, layout)
            return prepare_tiled_state(state, evolution_parameters, layout)
        if gravity_boundary is not None:
            state = gravity_boundary(state, stage_time)
        if prescribed_gauge is not None:
            lapse, shift, _, _ = prescribed_gauge(state, stage_time)
            state = state._replace(lapse=lapse, shift=shift)
        if spherical:
            from PyPIC3D.relativity.spherical_symmetry import prepare_state
            return prepare_state(state)
        return enforce_algebraic_constraints(state)

    state = prepare_geometry(bssn.state, time)
    # Usually this is the previously stored metric. Boundary/gauge callbacks
    # can change it, so align retained histories before the first PIC step.
    metric = build_bssn_metric(state, static_parameters, dynamic_parameters)
    if tracking_punctures:
        punctures = discover_punctures(punctures, state, static_parameters, dynamic_parameters, metric=metric)
        bssn = bssn._replace(punctures=punctures)
    dynamic_parameters = dynamic_parameters._replace(bssn_parameters=bssn._replace(state=state))
    particles, fields = rephase_pic_state(
        particles, species_config, fields, metric, static_parameters, dynamic_parameters,
        punctures=punctures,
    )

    if static_parameters.gr_work_energy_theorem:
        from PyPIC3D.diagnostics.gr_work_energy_theorem import (
            sample_energy, start_tracker, advance_tracker,
        )
        # The initial callbacks may change geometry before the first push.
        # Establish E0 and its source sample only after matching that geometry.
        # Later intervals retain their previous endpoint, including any error
        # from a discontinuous user callback rather than resetting the budget.
        def prepared_baseline(_):
            sample = sample_energy(particles, species_config, fields, static_parameters, dynamic_parameters)
            return start_tracker(sample, static_parameters.gr_work_energy_reference)

        tracker = jax.lax.cond(dynamic_parameters.work_energy_tracker.steps == 0,
                               prepared_baseline, lambda _: dynamic_parameters.work_energy_tracker, None)

    def pic_half(particles, fields, dynamic):
        # Keep the original endpoint charges and history for continuity and synchronized B.
        b = dynamic.bssn_parameters
        previous_D, previous_B, _, h, absorber = fields[7]
        pic = dynamic._replace(dt=h)
        pic_fields = fields[:7] + ((previous_D, previous_B), fields[8])
        result = time_loop_static_metric(
            particles, species_config, pic_fields, static_parameters, pic,
            punctures=b.punctures, absorber=absorber, return_escaped_charge=spherical,
            return_displacement=return_diagnostics)
        after, advanced = result[:2]
        if tracking_punctures:
            b = b._replace(punctures=result[2])
        if spherical:
            escaped = result[3] if tracking_punctures else result[2]
            b = b._replace(escaped_charge=b.escaped_charge + escaped)
        dynamic = dynamic._replace(bssn_parameters=b)
        common_B = synchronized_magnetic_field(fields, advanced, static_parameters, pic)
        history = (*advanced[7], common_B, h, absorber)
        advanced = advanced[:7] + (history, advanced[8])
        if return_diagnostics:
            from PyPIC3D.diagnostics.static_metric import continuity_residual
            residual = continuity_residual(particles, after, advanced[2], species_config, static_parameters, pic,
                                           after_dynamic=dynamic)
            g = static_parameters.guard_cells
            native = jnp.max(jnp.abs(residual[..., g:-g, g:-g, g:-g]))
            shell = yee_charge = 0.
            if shell_method:
                from PyPIC3D.diagnostics.static_metric import shell_continuity_error
                shell = shell_continuity_error(particles, after, advanced[2], species_config, static_parameters, pic, dynamic)
                # Convert the native residual to charge before taking its maximum.
                edges = jnp.arange(static_parameters.tile_shape[0]+1)*pic.dx
                volume = 4*jnp.pi/3*jnp.diff(edges**3)
                yee_charge = jnp.max(jnp.abs(residual[0, 0, 0, g:-g, g, g]*volume*h))
            return after, advanced, dynamic, (result[-1], native, shell, yee_charge)
        return after, advanced, dynamic, ()

    particles, fields, dynamic_parameters, first = pic_half(
        particles, fields, dynamic_parameters)
    bssn = dynamic_parameters.bssn_parameters

    midpoint_particles = synchronize_particles(
        particles, species_config, fields, static_parameters, dynamic_parameters,
    )
    moments = electromagnetic_moments(fields[0], fields[7][2], static_parameters, tiled=tiled)

    def gravity_rhs(stage_state, stage_time):
        rho, momentum, stress = compute_energy_momentum_tensor(
            midpoint_particles, species_config, moments, stage_state,
            static_parameters, dynamic_parameters,
            source_filter=source_filter,
        )
        if spherical:
            from PyPIC3D.relativity.spherical_symmetry import gravity_rhs as spherical_rhs
            rhs = spherical_rhs(stage_state, evolution_parameters, rho, momentum, stress)
        elif tiled:
            rhs = compute_tiled_bssn_rhs_with_matter(
                stage_state, evolution_parameters, layout, rho, momentum, stress)
        else:
            rhs = compute_bssn_rhs_with_matter(
                stage_state, evolution_parameters, rho, momentum, stress)
        if prescribed_gauge is not None:
            if tiled:
                def gauge_rhs(local_values, local_parameters):
                    local_state, local_rhs = local_values
                    _, _, lapse_dot, shift_dot = prescribed_gauge(
                        local_state, stage_time, params=local_parameters)
                    return local_rhs._replace(lapse=lapse_dot, shift=shift_dot)
                rhs = map_tiled(gauge_rhs, (stage_state, rhs), evolution_parameters,
                                layout, output_template=rhs)
            else:
                _, _, lapse_dot, shift_dot = prescribed_gauge(stage_state, stage_time)
                rhs = rhs._replace(lapse=lapse_dot, shift=shift_dot)
        return rhs

    # The last two entries are the k4 geometry and the projected RK4 endpoint.
    c = jnp.array([0., 0.5, 0.5, 1., 1.])
    weights = jnp.array([1., 2., 2., 1.])

    def rk4_stage(carry, coefficients):
        stage, k_sum = carry
        stage_c, next_c, weight = coefficients
        k = gravity_rhs(stage, time + stage_c * dt)
        k_sum = jax.tree.map(lambda total, slope: total + weight * slope, k_sum, k)

        # Every stage starts from the same prepared state. Only k4 completes
        # the weighted sum, so the other stages use the current slope alone.
        def advance(q, slope, total):
            return q + jnp.where(stage_c == 1., dt * total / 6, next_c * dt * slope)

        stage = jax.tree.map(advance, state, k, k_sum)
        stage = prepare_geometry(stage, time + next_c * dt)
        return (stage, k_sum), None

    (final_state, _), _ = scan(
        rk4_stage, (state, jax.tree.map(jnp.zeros_like, state)),
        (c[:-1], c[1:], weights), unroll=1,
    )

    metric = build_bssn_metric(final_state, static_parameters, dynamic_parameters)
    if spherical:
        dynamic_parameters = dynamic_parameters._replace(
            bssn_parameters=bssn._replace(state=final_state, time=time + dt))
    particles, fields = rephase_pic_state(
        particles, species_config, fields, metric, static_parameters, dynamic_parameters,
        synchronized_particles=midpoint_particles, punctures=bssn.punctures,
    )

    # Second PIC half-step with the updated metric and corrected histories.
    particles, fields, dynamic_parameters, second = pic_half(
        particles, fields, dynamic_parameters)
    # Compare punctures to the new geometry only once both are at t + dt.
    bssn = dynamic_parameters.bssn_parameters._replace(state=final_state, time=time + dt)
    if tracking_punctures:
        punctures = discover_punctures(bssn.punctures, final_state, static_parameters, dynamic_parameters,
                                       metric=metric)
        bssn = bssn._replace(punctures=punctures)
    dynamic_parameters = dynamic_parameters._replace(bssn_parameters=bssn)
    if static_parameters.gr_work_energy_theorem:
        sample = sample_energy(particles, species_config, fields, static_parameters, dynamic_parameters)
        dynamic_parameters = dynamic_parameters._replace(
            work_energy_tracker=advance_tracker(tracker, sample))
    result = particles, fields, dynamic_parameters
    if return_diagnostics:
        diagnostics = dict(continuity=(first[1], second[1]), max_cell_displacement=jnp.maximum(first[0], second[0]))
        if shell_method:
            diagnostics["shell_charge_error"] = (first[2], second[2])
            diagnostics["yee_charge_error"] = (first[3], second[3])
        return result + (diagnostics,)
    return result
