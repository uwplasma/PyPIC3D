"""Compare the spherical collapse with Reissner–Nordström in areal radius.

Run python plot_analytical_comparison.py after python initial_data.py and
PyPIC3D --config charged_star.toml. The null expansions use the instantaneous
geometry. Only the final diagonal metric comparison assumes stationarity.
Neither mass nor time normalization is fitted to the evolved spacetime.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import openpmd_api as io
import toml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIRECTORY = Path(__file__).resolve().parent
DATA = DIRECTORY / "outputs/data"
OUTPUT = DIRECTORY / "outputs/analytical_comparison"
PROFILE = DIRECTORY / "initial_data/radial_profile.npz"
CHARGE_TOLERANCE = 2.e-12
METRIC_TOLERANCE = .01


def reconstruct(r, W, grr, gt, alpha, beta, At, K):
    """Convert conformal Cartesian components on +x to spherical observables."""
    gamma_rr = grr/W**2
    R = r*np.sqrt(gt)/W
    K_t = At/gt + K/3
    dr = r[1] - r[0]

    # Leave the two unsupported cells at each end out of both diagnostics.
    dR = np.full_like(R, np.nan)
    dR[2:-2] = (R[:-4] - 8*R[1:-3] + 8*R[3:-1] - R[4:])/(12*dr)
    curvature = dR/(R*np.sqrt(gamma_rr))
    outgoing = 2*(curvature - K_t)
    ingoing = 2*(-curvature - K_t)

    # Trace the increasing-R branch inward from the outer boundary. The
    # stationary height transformation removes g_tr and leaves g_tt unchanged.
    turns = np.flatnonzero(np.diff(R) <= 0)
    outward = np.arange(len(R)) >= (turns[-1] + 1 if turns.size else 0)
    beta_r = gamma_rr*beta
    denominator = alpha**2 - beta_r*beta
    floor = 32*np.finfo(R.dtype).eps*(alpha**2 + np.abs(beta_r*beta))
    valid = outward & (dR > 0) & (denominator > floor)
    gRR = np.full_like(R, np.nan)
    gRR[valid] = (gamma_rr[valid] + beta_r[valid]**2/denominator[valid])/dR[valid]**2
    gtt = np.where(valid, -denominator, np.nan)
    return R, outgoing, ingoing, outward, gRR, gtt


def apparent_horizon(R, outgoing, ingoing):
    """Interpolate the outermost future marginally trapped sphere."""
    crossings = np.flatnonzero((outgoing[:-1] <= 0) & (outgoing[1:] > 0))
    for i in crossings[::-1]:
        fraction = -outgoing[i]/(outgoing[i+1] - outgoing[i])
        if ingoing[i] + fraction*(ingoing[i+1] - ingoing[i]) < 0:
            return R[i] + fraction*(R[i+1] - R[i])
    return np.nan


def read_slice(series, step, r):
    """Read only the owned ray. openPMD E stores physical contravariant D."""
    iteration = series.iterations[step]
    iteration.open()
    mesh = iteration.meshes
    scalar = io.Mesh_Record_Component.SCALAR
    dr = mesh["lapse"].grid_spacing[0]
    origin = mesh["lapse"].grid_global_offset[0]
    if not np.allclose(origin + dr*np.arange(len(r)), r, rtol=1.e-12, atol=1.e-13):
        raise ValueError("Initial and saved radial grids differ")

    names = ("conformal_factor", "conformal_metric_xx", "conformal_metric_yy",
             "lapse", "traceless_K_yy", "trace_K")
    pending = [mesh[name][scalar].load_chunk() for name in names]
    pending.extend([mesh["shift"]["x"].load_chunk(), mesh["E"]["x"].load_chunk()])
    series.flush()
    W, grr, gt, alpha, At, K, beta, D = [a[:, 0, 0] for a in pending]
    time = iteration.time
    iteration.close()
    if not np.isfinite(pending).all() or np.any((W <= 0) | (grr <= 0) | (gt <= 0)):
        raise RuntimeError(f"Invalid geometry or field at step {step}")

    R, outgoing, ingoing, outward, gRR, gtt = reconstruct(r, W, grr, gt, alpha, beta, At, K)
    horizon = apparent_horizon(R, outgoing, ingoing)

    # At the 20 M face interpolate W with the same six C nodes as Cartoon.
    # Gauss flux / (4 pi) = r_face^2 sqrt(gamma) D^x in Cartesian components.
    i = round(20./dr) - 1
    W_face = np.dot([3, -25, 150, 150, -25, 3], W[i-2:i+4])/256
    flux = ((i+1)*dr)**2 * D[i] / W_face**3
    return (step, time, horizon, flux), (R, outward, gRR, gtt)


def diagnostics(times, steps, charge):
    """Check the charge budget and distinguish shell conservation from Yee continuity."""
    def samples(name):
        t, values = np.loadtxt(DATA / (name + ".txt"), delimiter=",", ndmin=2).T
        if not (np.isfinite(t).all() and np.isfinite(values).all()):
            raise RuntimeError(f"Nonfinite {name} diagnostic")
        return t, values

    def snapshots(name):
        t, values = samples(name)
        if not np.array_equal(t, times):
            raise ValueError(f"{name} and field output times differ")
        return values

    active = snapshots("active_charge")
    puncture = snapshots("puncture_charge")
    escaped = snapshots("escaped_charge")
    budget = np.abs(active + puncture + escaped - charge)
    gauss = snapshots("gauss_max")
    shell_t, shell = samples("shell_charge_error_max")
    yee_t, yee = samples("yee_charge_error_max")
    native_t, native = samples("continuity_max")
    if not (np.array_equal(shell_t, yee_t) and np.array_equal(shell_t, native_t)
            and len(shell_t) == steps
            and np.allclose(shell_t, np.arange(1, steps+1)*times[-1]/steps,
                            rtol=1.e-10, atol=1.e-13)):
        raise ValueError("Incomplete continuity diagnostics")

    result = dict(active_charge=active[-1], puncture_charge=puncture[-1],
                  escaped_charge=escaped[-1], charge_budget_max=budget.max(),
                  shell_charge_error_max=shell.max(), yee_charge_error_max=yee.max(),
                  native_continuity_max=native.max(),
                  gauss_max=gauss.max(), gauss_final=gauss[-1])
    for name in ("hamiltonian_l2", "momentum_l2", "divB_max", "max_cell_displacement"):
        t, values = samples(name)
        expected = shell_t if name == "max_cell_displacement" else times
        if not np.array_equal(t, expected):
            raise ValueError(f"Incomplete {name} diagnostics")
        result[name + "_peak"] = values.max()
        result[name + "_final"] = values[-1]
    # A change between snapshots only brackets net transfer. Capture at
    # startup or cancellation of opposite charges need not produce a change.
    result["initial_puncture_charge"] = puncture[0]
    capture = np.flatnonzero(np.diff(puncture) != 0)
    if capture.size:
        start, end = capture[0], capture[-1]+1
        interval = (yee_t > times[start]) & (yee_t <= times[end])
        result.update(capture_interval=[times[start], times[end]],
                      capture_native_continuity_max=native[interval].max(),
                      capture_yee_charge_error_max=yee[interval].max(),
                      capture_shell_charge_error_max=shell[interval].max(),
                      gauss_before_capture=gauss[start], gauss_after_capture=gauss[end])
    return result


def check_charge_conservation(summary):
    for name in ("charge_budget_max", "shell_charge_error_max", "yee_charge_error_max"):
        if not summary[name] <= CHARGE_TOLERANCE:
            raise RuntimeError(f"{name} = {summary[name]:.6g} exceeds {CHARGE_TOLERANCE:.6g}")


def plot_component(radius, numerical, exact, name, symbol, horizon, time, ratio):
    """Keep masked cells as gaps so curves never join across a pole."""
    error = 100*(numerical/exact - 1)
    for extent, limit in (("inner", 10.), ("full", radius[-1])):
        fig, (ax, residual) = plt.subplots(2, sharex=True, figsize=(8, 6),
                                          height_ratios=(3, 1), constrained_layout=True)
        ax.plot(radius, numerical, color="#0072B2", lw=2, label="Spherical Cartoon")
        ax.plot(radius, exact, "--", color="#B34C00", lw=1.8, label="Reissner–Nordström")
        ax.set(ylabel=symbol, yscale="log" if name == "grr" else "linear",
               title=rf"Charged dust collapse at $t/M={time:g}$, $Q/M={ratio:g}$")
        ax.legend(frameon=False, loc="upper center")
        residual.axhline(0, color="0.5", lw=.8)
        residual.plot(radius, error, color="#0072B2")
        residual.set(xlim=(horizon, limit), xlabel=r"Areal radius $R/M$", ylabel="Relative error (%)")
        residual.set_yscale("symlog", linthresh=.1)
        for panel in (ax, residual):
            panel.grid(alpha=.2)
        fig.savefig(OUTPUT / f"final_{name}_{extent}.png", dpi=180)
        plt.close(fig)


def main():
    with np.load(PROFILE) as data:
        mass, charge, r = float(data["total_mass"]), float(data["total_charge"]), data["r"]
    config = toml.load(DIRECTORY / "charged_star.toml")
    steps = config["simulation_parameters"]["Nt"]
    stride = config["plotting"]["plotting_interval"]
    series = io.Series(str(DATA / "fields.h5"), io.Access.read_only)
    history = []
    final = None
    try:
        if sorted(series.iterations) != [*range(0, steps, stride), steps]:
            raise RuntimeError("Incomplete field series, expected the configured final step and cadence")
        for step in sorted(series.iterations):
            previous = final
            row, final = read_slice(series, step, r)
            history.append(row)
    finally:
        series.close()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUTPUT / "horizon.csv", history, delimiter=",", header="step,time,R_AH,Q_flux_20M",
               comments="", fmt=["%d", "%.15g", "%.15g", "%.15g"])
    _, times, horizons, flux = np.asarray(history).T
    expected = np.asarray(history)[:, 0] * config["simulation_parameters"]["t_wind"]/steps
    if not np.allclose(times, expected, rtol=1.e-10, atol=1.e-13):
        raise RuntimeError("Saved times differ from the configured evolution")
    # Charge accounting is meaningful even if no horizon forms.
    summary = diagnostics(times, steps, charge)
    (OUTPUT / "diagnostics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    check_charge_conservation(summary)
    if summary["max_cell_displacement_peak"] > 1. + 1.e-12:
        raise RuntimeError("A shell moved more than one cell in a PIC half-step")

    formed = np.flatnonzero(np.isfinite(horizons))
    if not formed.size or not np.isfinite(horizons[-1]):
        raise RuntimeError("No resolved final apparent horizon. Inspect horizon.csv")

    R, outward, gRR, gtt = final
    R_plus = mass + np.sqrt(mass**2 - charge**2)
    exterior = outward & (R > R_plus)
    f = np.full_like(R, np.nan)
    f[exterior] = 1 - 2*mass/R[exterior] + (charge/R[exterior])**2
    summary.update(cells=len(r), final_time=times[-1], first_horizon_time=times[formed[0]],
                   final_horizon=horizons[-1], RN_horizon=R_plus, flux_final=flux[-1],
                   flux_error_max=np.max(abs(flux-charge)), drift_interval=times[-1]-times[-2])

    for name, symbol, values, exact, earlier in (
            ("grr", r"$g_{RR}$", gRR, 1/f, previous[2]),
            ("gtt", r"$g_{tt}$", gtt, -f, previous[3])):
        valid = exterior & (R >= 3*mass) & np.isfinite(values)
        common = valid & np.isfinite(earlier)
        summary[name+"_relative_error"] = np.max(abs(values[valid]/exact[valid] - 1))
        summary[name+"_relative_drift"] = np.max(abs(values[common]/earlier[common] - 1))
        plot_component(R/mass, np.where(exterior, values, np.nan), exact, name, symbol,
                       R_plus/mass, times[-1]/mass, charge/mass)

    report = json.dumps(summary, indent=2, allow_nan=False)
    (OUTPUT / "comparison.json").write_text(report + "\n")
    print(report)
    print("Metric errors use R >= 3 M and assume stationarity. Drift compares fixed grid cells.")
    if max(summary["grr_relative_error"], summary["gtt_relative_error"]) > METRIC_TOLERANCE:
        print("REVIEW: exterior metric error exceeds 1%")


if __name__ == "__main__":
    main()
