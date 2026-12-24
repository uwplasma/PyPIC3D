"""Finite-difference constraints and radial particle/charge budgets."""

from typing import NamedTuple
import jax
import jax.numpy as jnp
from PyPIC3D.relativity.core import DYNAMIC_METRIC_SOLVERS
from PyPIC3D.utilities.grids import grid_domain_bounds
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_ABSORBING, BC_CONDUCTING


def divergence(vector, dynamic, *, forward=False):
    """Coordinate divergence of native densities; no metric multiplication."""
    result = jnp.zeros_like(vector[0])
    for axis, (value, spacing) in enumerate(zip(vector, (dynamic.dx, dynamic.dy, dynamic.dz))):
        difference = (jnp.roll(value, -1, axis=axis+3)-value if forward else
                      value-jnp.roll(value, 1, axis=axis+3))
        result = result+difference/spacing
    return result


def total_charge_density(particles, species, template, static, dynamic):
    """Coordinate charge on C nodes, including the tracker at this endpoint."""
    from PyPIC3D.deposition.rho import compute_rho

    charge = compute_rho(particles, species, template, static, dynamic)
    if static.solver in DYNAMIC_METRIC_SOLVERS and static.lapse_deleting:
        from PyPIC3D.relativity.punctures import puncture_charge_density
        charge += puncture_charge_density(dynamic.bssn_parameters.punctures, template, static, dynamic)
    return charge


def spherical_gauss_residual(D_r, rho_q, dr):
    """Gauss residual on physical shells from densitized face D and coordinate charge density."""
    edges = jnp.arange(D_r.size + 1)*dr
    volume = (4*jnp.pi/3)*jnp.diff(edges**3)
    # The stored faces start at dr. The flux through the origin vanishes.
    flux = edges[1:]**2 * D_r
    return 4*jnp.pi*(jnp.diff(flux, prepend=0.)/volume - rho_q)


def electromagnetic_constraints(particles, species, fields, static, dynamic):
    """Densitized Gauss residuals, with charge on C and magnetic divergence on V."""
    charge = total_charge_density(particles, species, fields[3], static, dynamic)
    magnetic = fields[7][2] if static.solver in DYNAMIC_METRIC_SOLVERS else fields[1]
    if static.solver == "dynamic_metric_spherical_sym":
        g = static.guard_cells
        ray = (0, 0, 0, slice(g, -g), g, g)
        residual = spherical_gauss_residual(fields[0][0][ray], charge[ray], dynamic.dx)
        gauss = jnp.zeros_like(charge).at[ray].set(residual)
    else:
        gauss = divergence(fields[0], dynamic) - 4 * jnp.pi * charge
    return gauss, divergence(magnetic, dynamic, forward=True)


def continuity_residual(old, new, current, species, static, dynamic, *, after_dynamic=None):
    """Native continuity residual for one actual PIC interval, before averaging."""
    template = jnp.zeros_like(current[0])
    before = total_charge_density(old, species, template, static, dynamic)
    after = total_charge_density(new, species, template, static, dynamic if after_dynamic is None else after_dynamic)
    return (after - before)/dynamic.dt + divergence(current, dynamic)


def shell_continuity_error(old, new, current, species, static, dynamic, after_dynamic):
    """Maximum shell-integrated charge defect in a PIC half-step, including puncture charge."""
    g, nr = static.guard_cells, static.tile_shape[0]
    ray = (0, 0, 0, slice(g, g+nr), g, g)
    template = jnp.zeros_like(current[0])
    before = total_charge_density(old, species, template, static, dynamic)[ray]
    after = total_charge_density(new, species, template, static, after_dynamic)[ray]
    edges = jnp.arange(nr+1)*dynamic.dx
    volume = (4*jnp.pi/3)*jnp.diff(edges**3)
    flux = 4*jnp.pi*edges[1:]**2*current[0][ray]
    return jnp.max(jnp.abs(volume*(after-before) + dynamic.dt*jnp.diff(flux, prepend=0.)))


def bssn_constraint_norms(particles, species, fields, static, dynamic, *, source_filter="none"):
    """Einstein constraint norms using the common-time PIC and EM sources."""
    from JAX_BSSN.bssn.constraints import compute_all_constraints_with_matter
    from JAX_BSSN.diagnostics.constraints import compute_constraint_norms
    from PyPIC3D.relativity.dynamical_relativity import synchronize_particles
    from PyPIC3D.relativity.energy_momentum_tensor import (
        electromagnetic_moments, compute_energy_momentum_tensor,
    )

    bssn = dynamic.bssn_parameters
    common_particles = synchronize_particles(particles, species, fields, static, dynamic)
    tiled = bssn.state.conformal_factor.ndim == 6
    moments = electromagnetic_moments(fields[0], fields[7][2], static, tiled=tiled)
    rho, momentum, _ = compute_energy_momentum_tensor(
        common_particles, species, moments, bssn.state, static, dynamic,
        source_filter=source_filter)
    if tiled:
        from JAX_BSSN.parallel import tiled_constraint_norms
        from PyPIC3D.relativity.dynamical_relativity import bssn_tile_layout
        return tiled_constraint_norms(bssn.state, static.bssn_evolution_parameters,
                                      bssn_tile_layout(static), rho=rho, momentum=momentum)
    if static.solver == "dynamic_metric_spherical_sym":
        from PyPIC3D.relativity.spherical_symmetry import reconstruct_sources
        params = static.bssn_evolution_parameters
        support, (rho, momentum) = reconstruct_sources(bssn.state, params, rho, momentum)
        violations = compute_all_constraints_with_matter(support, params, rho, momentum)
        violations = jax.tree.map(lambda v: v[..., 4:, 4:5, 4:5], violations)
        return compute_constraint_norms(violations)
    violations = compute_all_constraints_with_matter(
        bssn.state, static.bssn_evolution_parameters, rho, momentum)
    return compute_constraint_norms(violations)


def print_bssn_constraints(label, particles, species, fields, static, dynamic):
    """Evaluate common-time constraints collectively and report on rank zero."""
    norms = bssn_constraint_norms(particles, species, fields, static, dynamic)
    if jax.process_index() == 0:
        print(f"{label} Einstein constraints: Hamiltonian RMS={float(norms['hamiltonian_l2']):.6e}, "
              f"momentum RMS={float(norms['momentum_l2']):.6e}")


def node_weights(static, template):
    """Nodal quadrature on reflecting endpoints; ordinary ownership elsewhere."""
    weight = jnp.zeros_like(template)
    g = static.guard_cells
    weight = weight.at[(slice(None),)*3+(slice(g, -g),)*3].set(1.)
    for axis, bc in enumerate(static.particle_boundary_conditions):
        if bc != BC_CONDUCTING:
            continue
        low = [slice(None)]*6
        high = low.copy()
        low[axis], high[axis] = 0, -1
        low[axis+3], high[axis+3] = g, g+static.tile_shape[axis]
        inner = high.copy(); inner[axis+3] -= 1
        weight = weight.at[tuple(high)].set(.5*weight[tuple(inner)])
        weight = weight.at[tuple(low)].multiply(.5)
    return weight


class BoundaryDiagnostics(NamedTuple):
    """Axis-0 absorption budget and global push validity.

    Counts and charges are indexed by (lower/upper radial side, species).
    The budget deliberately measures radial absorbers only; it is not a
    surface budget for every absorbing axis of a general simulation.
    """
    absorbed_count: object
    absorbed_charge: object
    removed_grid_charge: object
    radial_current_outflow: object
    invalid_push: object


def step_diagnostics(old, new, current, species, static, dynamic):
    """Measure radial particle loss, removed cloud charge, and face flux.

    The radial coordinate is axis 0. ``current`` is the densitized J. Keep
    particle removal separate from current outflow: a lost particle's shape
    may still overlap the grid.
    """
    from PyPIC3D.deposition.rho import compute_rho
    g = static.guard_cells
    lower, upper = grid_domain_bounds(dynamic)[0]
    spherical = static.solver == "dynamic_metric_spherical_sym"
    active = new.active
    if spherical:
        from PyPIC3D.relativity.spherical_symmetry import finite_shells
        lower, upper = 0., static.tile_shape[0]*dynamic.dx
        # A nonfinite orbit is reported by invalid_push, never as an escape.
        active = active & finite_shells(new)
    absorbing = static.particle_boundary_conditions[0] == BC_ABSORBING
    low = active & (new.x[..., 0] < lower) & absorbing
    high = active & (new.x[..., 0] > upper) & absorbing
    counts = jnp.stack([jnp.sum(a, axis=(0, 1, 2, 4)) for a in (low, high)])
    charges = counts*(species.charge*species.weight)[None, :]
    lost = new._replace(active=low | high)
    # Only the escaping cloud contributes here, never the stationary puncture.
    rho = compute_rho(lost, species, jnp.zeros_like(current[0]), static, dynamic)
    weights = node_weights(static, rho)
    removed = rho*weights*dynamic.dx*dynamic.dy*dynamic.dz
    flux = current[0]*dynamic.dy*dynamic.dz
    # Transverse nodal quadrature includes reflecting boundary nodes once.
    last = g+static.tile_shape[0]-1
    out = jnp.array([-jnp.sum(flux[0, :, :, g-1]*weights[0, :, :, g]),
                    jnp.sum(flux[-1, :, :, last]*weights[-1, :, :, last])])
    if spherical:
        edges = jnp.arange(static.tile_shape[0]+1)*dynamic.dx
        volumes = 4*jnp.pi/3*(edges[1:]**3-edges[:-1]**3)
        removed = jnp.zeros_like(rho).at[0, 0, 0, g:-g, g, g].set(
            rho[0, 0, 0, g:-g, g, g]*volumes)
        out = jnp.array((0., 4*jnp.pi*upper**2*current[0][0, 0, 0, last, g, g]))
    out = jnp.where(absorbing, out, 0.)
    displacement = jnp.abs(new.x-old.x)/jnp.array([dynamic.dx, dynamic.dy, dynamic.dz])
    invalid = jnp.any(old.active & (jnp.any(displacement > 1+1e-12, axis=-1) |
                       jnp.any(~jnp.isfinite(new.x), axis=-1) |
                       jnp.any(~jnp.isfinite(new.u), axis=-1)))
    return BoundaryDiagnostics(counts, charges, removed, out, invalid)
