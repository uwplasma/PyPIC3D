"""Cold charged dust on the positive x ray, in Gaussian G = c = 1 units.

Run python initial_data.py, PyPIC3D --config charged_star.toml, then
python plot_analytical_comparison.py from this directory. The four species
sample one dust distribution with a common q/m. Their weights sum to one
over the particles, so mass is the calibrated total rest mass and charge
is the total Gaussian charge. Both differ in meaning from the ADM mass.
"""

from pathlib import Path
from types import SimpleNamespace
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import jax
import jax.numpy as jnp
from jax.experimental.sparse.linalg import spsolve
import toml

from JAX_BSSN.bssn.constraints import compute_hamiltonian_constraint
from JAX_BSSN.cartoon.spherical_symmetry.reconstruction import reconstruct_cartoon_support
from JAX_BSSN.evolution.time_evolve import enforce_algebraic_constraints
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_ABSORBING
from PyPIC3D.diagnostics.static_metric import divergence
from PyPIC3D.relativity.bssn_parameters import build_bssn_parameters
from PyPIC3D.relativity.core import D_FIELD_LOCATIONS
from PyPIC3D.relativity.dynamical_relativity import build_bssn_metric
from PyPIC3D.relativity.energy_momentum_tensor import electromagnetic_moments
from PyPIC3D.relativity.hamiltonian import hamiltonian_residual, solve_hamiltonian_constraint
from PyPIC3D.relativity.spherical_symmetry import compact_field, deposit_profile, refresh_vector
from PyPIC3D.utilities.grids import build_yee_grid, build_tiled_yee_grids
from PyPIC3D.utilities.parameters import build_static_parameters, build_dynamic_parameters


DIRECTORY = Path(__file__).resolve().parent
ADM_MASS = 1.
CHARGE = .2
BAND_EDGES = (0., .1, 1., 4., 10.)   # Initial areal radii
SURFACE = BAND_EDGES[-1]
SHELLS_PER_BAND = 27000


def spherical_star_grid(nr):
    """Single radial tile with four guards and 100 M outer coordinate radius."""
    dx = 100. / nr
    static = build_static_parameters(dict(
        name=DIRECTORY.name, output_dir=str(DIRECTORY), solver="dynamic_metric_spherical_sym",
        metric="numerical", particle_pusher="hybrid_boris_geodesic",
        current_deposition="cartoon_esirkepov",
        puncture_charge_transfer=True,
        shape_factor=2, guard_cells=4, tile_shape=(nr, 1, 1), Nx=nr, Ny=1, Nz=1,
        boundary_conditions=(3, 0, 0), particle_boundary_conditions=(BC_ABSORBING, 0, 0),
        particle_batch_size=8192, lapse_deleting=True))
    setup = SimpleNamespace(Nx=nr, Ny=1, Nz=1, dx=dx, dy=dx, dz=dx,
                            x_min=.5*dx, y_min=0., z_min=0.,
                            x_wind=100., y_wind=dx, z_wind=dx)
    center, vertex = build_yee_grid(setup)
    setup.grids = SimpleNamespace(center=center, vertex=vertex)
    tiled_center, tiled_vertex = build_tiled_yee_grids(static, setup)
    dynamic = build_dynamic_parameters(dict(vars(setup), dt=.05*dx, grids=dict(
        center=center, vertex=vertex, tiled_center_grid=tiled_center, tiled_vertex_grid=tiled_vertex)))
    static, bssn = build_bssn_parameters(static, dynamic, evolution_parameters=dict(
        gauge=1, zero_shift=0, kappa=.1, eta=2., nu=.02))
    return static, dynamic._replace(bssn_parameters=bssn)


def os_seed(r):
    """Neutral OS spatial guess and continuum constrained lapse.

    Use the continuum dust lapse instead of transferring a numerical lapse
    from a second code. Only the lapse is retained as an initial gauge choice.
    """
    surface_r = .5*(SURFACE - ADM_MASS + jnp.sqrt(SURFACE*(SURFACE - 2*ADM_MASS)))
    interior = (1 + ADM_MASS/(2*surface_r))**1.5 / jnp.sqrt(1 + ADM_MASS*r**2/(2*surface_r**3))
    psi = jnp.where(r <= surface_r, interior, 1 + ADM_MASS/(2*r))
    R = r*psi**2
    compactness = 2*ADM_MASS/SURFACE
    lapse_in = (1 - compactness)**.75 / (1 - compactness*jnp.minimum(R/SURFACE, 1.)**2)**.25
    lapse_out = jnp.sqrt(1 - 2*ADM_MASS/jnp.maximum(R, SURFACE))
    return psi, jnp.where(R <= SURFACE, lapse_in, lapse_out)


def load_dust(count=SHELLS_PER_BAND):
    """Invert the homogeneous OS proper-mass integral within each band."""
    edges = jnp.asarray(BAND_EDGES)
    scale = jnp.sqrt(2*ADM_MASS/SURFACE**3)

    def enclosed(R):
        x = scale*R
        return jnp.arcsin(x) - x*jnp.sqrt(1 - x*x)

    mass = enclosed(edges)
    weight = jnp.diff(mass) / (count*mass[-1])
    quantile = (jnp.arange(count) + .5) / count
    target = mass[:-1, None] + jnp.diff(mass)[:, None]*quantile

    def bisect(_, bounds):
        left, right = bounds
        middle = .5*(left + right)
        below = enclosed(middle) < target
        return jnp.where(below, middle, left), jnp.where(below, right, middle)

    left = jnp.broadcast_to(edges[:-1, None], target.shape)
    right = jnp.broadcast_to(edges[1:, None], target.shape)
    left, right = jax.lax.fori_loop(0, 48, bisect, (left, right))
    return .5*(left + right), weight


def radial_stencil(nr, *, mass_column=False):
    """CSR indices and independent probes for a local radial operator.

    A 33-column coloring separates all overlapping interpolation and derivative
    stencils. The mass scale affects the whole star and needs its own probe.
    Build the sparsity pattern once, outside the compiled Newton loop.
    """
    half_width = 16
    width = 2*half_width + 1
    size = nr + int(mass_column)
    column = jnp.arange(size, dtype=jnp.int32)
    band = column[:, None] + jnp.arange(-half_width, half_width+1, dtype=jnp.int32)
    keep = (band >= 0) & (band < nr)
    if mass_column:
        band = jnp.column_stack((band, jnp.full_like(column, nr)))
        keep = jnp.column_stack((keep, jnp.ones(size, dtype=bool)))
    rows, slots = jnp.nonzero(keep)
    cols = band[rows, slots]
    indptr = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(keep.sum(axis=1), dtype=jnp.int32)))
    colors = jnp.where(column == nr, width, column % width)
    probes = (jnp.arange(width + int(mass_column))[:, None] == colors).astype(jnp.float64)
    return rows, cols, indptr, colors, probes


def radial_matrix(product, stencil):
    """Recover the CSR entries from matrix-vector products one color at a time."""
    rows, cols, indptr, colors, probes = stencil
    response = jax.lax.map(product, probes)
    return response[colors[cols], rows], cols, indptr


def electric_from_profile(profile, static):
    """Rotate the densitized radial face field onto all three Yee supports."""
    zero = jnp.zeros((1, 1, 1, profile.size+8, 9, 9), dtype=profile.dtype)
    radial = zero.at[0, 0, 0, 4:-4, 4, 4].set(profile)
    return refresh_vector((radial, zero, zero), static, D_FIELD_LOCATIONS)


def gauss_operator(static, dynamic):
    """Assemble the fixed map from radial D faces to the native C divergence."""
    nr = static.tile_shape[0]

    def native_divergence(profile):
        D = electric_from_profile(profile, static)
        return divergence(D, dynamic)[0, 0, 0, 4:-4, 4, 4]

    stencil = radial_stencil(nr)
    data, cols, indptr = radial_matrix(native_divergence, stencil)
    probe = jnp.sin(jnp.arange(nr)*.37)
    assembled = jnp.zeros_like(probe).at[stencil[0]].add(data*probe[cols])
    error = jnp.max(jnp.abs(assembled - native_divergence(probe)))
    if not float(error) < 1.e-10:
        raise RuntimeError(f"Gauss operator disagrees with the native divergence: {error}")
    return data, cols, indptr


def solve_electric_field(radius, charges, gauss, static, dynamic):
    """Deposit fixed shell charges and solve for the densitized Yee field."""
    nr = static.tile_shape[0]
    rho_q = deposit_profile(radius, charges, nr, dynamic.dx, static.shape_factor)
    return electric_from_profile(spsolve(*gauss, 4*jnp.pi*rho_q), static)


def build_initial_data(nr, count=SHELLS_PER_BAND):
    """Solve for the conformal factor and common dust mass at fixed R and Q."""
    static, dynamic = spherical_star_grid(nr)
    params = static.bssn_evolution_parameters
    dr = dynamic.dx
    r = (jnp.arange(nr) + .5)*dr
    psi_seed, lapse = os_seed(r)
    seed = dynamic.bssn_parameters.state._replace(lapse=compact_field(lapse))
    particle_R, weights = load_dust(count)
    fractions = jnp.repeat(weights, count)
    charges = CHARGE*fractions
    gauss = gauss_operator(static, dynamic)
    stencil = radial_stencil(nr, mass_column=True)
    ray = (slice(4, None), 4, 4)

    def geometry(values):
        # Invert R = r psi^2 anew for each trial, including the regular origin.
        psi = values[:-1]
        state = seed._replace(conformal_factor=compact_field(psi**-2))
        radius = jnp.interp(particle_R.ravel(), jnp.r_[0., r*psi**2], jnp.r_[0., r])
        return state, radius

    def trial(values, include_electric=True):
        psi, mass = values[:-1], values[-1]
        state, radius = geometry(values)
        rho = psi**-6 * deposit_profile(radius, mass*fractions, nr, dr, static.shape_factor)
        if include_electric:
            D = solve_electric_field(radius, charges, gauss, static, dynamic)
            zero = tuple(jnp.zeros_like(v) for v in D)
            dd, _, _ = electromagnetic_moments(D, zero, static)
            rho += psi**-8 * jnp.einsum("ii...->...", dd)[4:, 0, 0] / (8*jnp.pi)
        support = enforce_algebraic_constraints(reconstruct_cartoon_support(state, params))
        return support, rho

    # Two exterior RN values fix both the ADM mass and isotropic normalization.
    rn_psi = jnp.sqrt((1. + ADM_MASS/(2*r[-2:]))**2 - jnp.sum(charges)**2/(4*r[-2:]**2))

    def boundary(values, H):
        return jnp.concatenate((H[:-1], values[-3:-1] - rn_psi))

    def valid(values):
        return jnp.all(values > 0.) & jnp.all(jnp.diff(r*values[:-1]**2) > 0.)

    def dust_residual(values):
        return hamiltonian_residual(values, params, lambda x: trial(x, False), boundary, ray)

    def preconditioner(values):
        # Only the dust Jacobian is local. GMRES still differentiates through
        # the moving shells, the full Gauss solve and the electric energy.
        _, tangent = jax.linearize(dust_residual, values)
        matrix = radial_matrix(tangent, stencil)
        return lambda rhs: spsolve(*matrix, rhs)

    initial = jnp.concatenate((psi_seed, jnp.ones(1)))
    values, history = solve_hamiltonian_constraint(
        initial, params, trial, boundary, cells=ray, valid=valid, preconditioner=preconditioner)
    iterations = int(history["iterations"])
    for i, error in enumerate(history["residual"][:iterations+1]):
        print(f"Newton {i}: residual = {float(error):.6e}", flush=True)
    if not history["converged"]:
        raise RuntimeError(f"Initial constraints failed, linear residuals: {history['linear_residual'][:iterations]}")

    state, radius = geometry(values)
    D = solve_electric_field(radius, charges, gauss, static, dynamic)
    mass = values[-1]
    print(f"Species mass = {float(mass):.17g}, charge = {CHARGE}", flush=True)
    for i, w in enumerate(weights, 1):
        print(f"Band {i} weight = {float(w):.17g}", flush=True)
    return static, dynamic, state, radius.reshape(particle_R.shape), mass, weights, D, history


def save_initial_data(config, static, dynamic, state, radius, mass, weights, D, history):
    """Check the solved profiles and write common-time native input arrays."""
    nr, dr = static.tile_shape[0], dynamic.dx
    r = (jnp.arange(nr) + .5)*dr
    W = state.conformal_factor[4:, 0, 0]
    R = r / W
    surface_r = jnp.interp(SURFACE, R, r)
    counts = jnp.bincount((radius.ravel()/dr).astype(int), length=nr)
    min_count = int(jnp.min(counts[(r + .5*dr) <= surface_r]))
    if min_count == 0:
        raise RuntimeError("Empty radial cell inside the dust ball")

    # Use the actual TOML weights and masses for the independent residuals.
    bands = [config[f"particle{i}"] for i in range(1, len(weights)+1)]
    for band, w in zip(bands, weights):
        if (band["N_particles"] != radius.shape[1] or band["charge"] != CHARGE
                or abs(band["weight"]/float(w) - 1) > 1.e-10
                or abs(band["mass"] - float(mass)) > 1.e-9):
            raise ValueError("Update charged_star.toml with the printed species parameters")
    fractions = jnp.repeat(jnp.array([b["weight"] for b in bands]), radius.shape[1])
    masses = jnp.repeat(jnp.array([b["mass"] for b in bands]), radius.shape[1])*fractions
    charges = CHARGE*fractions
    charge = jnp.sum(charges)
    adm = 2*r[-1]*(jnp.sqrt(1/W[-1] + (charge/(2*r[-1]))**2) - 1)

    rho_q = deposit_profile(radius.ravel(), charges, nr, dr, static.shape_factor)
    gauss = divergence(D, dynamic)[0, 0, 0, 4:-4, 4, 4] - 4*jnp.pi*rho_q
    D_r = D[0][0, 0, 0, 4:-4, 4, 4]
    exterior = (r + .5*dr) > surface_r + 2*dr
    if not (abs(charge/adm - CHARGE/ADM_MASS) < 1.e-12 and jnp.all(D_r[exterior] > 0)):
        raise RuntimeError("Incorrect initial Q/M or exterior displacement")

    # Dust at rest contributes W^3 times the coordinate mass density.
    # Form the EM stress-energy from Yee products before averaging to C.
    rho = W**3 * deposit_profile(radius.ravel(), masses, nr, dr, static.shape_factor)
    zero = tuple(jnp.zeros_like(v) for v in D)
    dd, _, _ = electromagnetic_moments(D, zero, static)
    rho += W**4 * jnp.einsum("ii...->...", dd)[4:, 0, 0] / (8*jnp.pi)
    params = static.bssn_evolution_parameters
    support = enforce_algebraic_constraints(reconstruct_cartoon_support(state, params))
    H = compute_hamiltonian_constraint(support, params)[4:, 4, 4] - 16*jnp.pi*rho
    # The final Hamiltonian row was replaced by exterior RN matching.
    diagnostics = dict(total_mass=adm, total_charge=charge, total_rest_mass=jnp.sum(masses),
                       surface_areal_radius=SURFACE, surface_coordinate_radius=surface_r,
                       min_shells_per_cell=min_count, hamiltonian_linf=jnp.max(abs(H[:-1])),
                       hamiltonian_boundary=H[-1], gauss_linf=jnp.max(abs(gauss)))
    for name, value in diagnostics.items():
        print(f"{name} = {float(value):.14g}")
    if not (diagnostics["hamiltonian_linf"] < 1.e-9 and diagnostics["gauss_linf"] < 1.e-12
            and jnp.isfinite(H[-1])):
        raise RuntimeError("Initial Cartoon constraints failed")

    output = DIRECTORY / "initial_data"
    output.mkdir(exist_ok=True)
    for band, x in zip(bands, radius):
        jnp.save(output / f"{band['name']}_initial_x.npy", x)
    jnp.save(output / "zero.npy", jnp.zeros_like(radius[0]))
    for name in ("conformal_factor", "conformal_metric", "lapse"):
        jnp.save(output / f"{name}.npy", getattr(state, name)[..., 4:, :, :])

    # The loader densitizes once, at each component's own Yee location.
    metric = build_bssn_metric(state, static, dynamic)
    for axis, value, sample in zip("xyz", D, metric.D):
        physical = value / sample.sqrt_gamma
        jnp.save(output / f"physical_D_{axis}.npy", physical[0, 0, 0, 4:-4, 4:5, 4:5])
    jnp.savez(output / "radial_profile.npz", r=r, R=R, D_r=D_r, H=H, gauss=gauss,
              mass=mass, weights=weights, band_edges=jnp.array(BAND_EDGES),
              newton_residual=history["residual"][:int(history["iterations"])+1],
              linear_residual=history["linear_residual"][:int(history["iterations"])], **diagnostics)


def main():
    jax.config.update("jax_enable_x64", True)
    config = toml.load(DIRECTORY / "charged_star.toml")
    grid = config["simulation_parameters"]
    if grid["x_wind"] != 100. or grid["shape_factor"] != 2:
        raise ValueError("The initial solve uses a 100 M grid with quadratic shells")
    save_initial_data(config, *build_initial_data(grid["Nx"]))


if __name__ == "__main__":
    main()
