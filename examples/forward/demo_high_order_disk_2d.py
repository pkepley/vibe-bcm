"""High-order CG FEM convergence & visualization demo on an inhomogeneous 2D disk.

Demonstrates the full higher-order extension on the unit disk Omega = {r <= 1}
with a smoothly varying, off-center acoustic lens wave speed c(x, y):

1. Spatial h-convergence across CG P1, P2, and P3 (gll_warped) on CFL-adapted
   isoparametric curved Gmsh disk meshes (mesh_order = p) vs. straight-sided
   (mesh_order = 1) meshes, using a non-radial exact solution with physical
   homogeneous Neumann boundary condition f = 0 on the true unit circle r = 1.
   Shows:
   - P1 (mesh_order=1): O(h^2) L2, O(h) H1
   - P2 on straight-sided mesh (mesh_order=1): stalls at O(h^2) due to boundary crime
   - P2 on isoparametric mesh (mesh_order=2, suzuki4): full O(h^3) L2, O(h^2) H1
   - P3 on isoparametric mesh (mesh_order=3, yoshida6): full O(h^4) L2, O(h^3) H1
   - Error vs. DOF work-precision advantage of high-order elements.
2. Why higher-order time stepping is required for P3: compares CN (2nd-order),
   Yoshida4 / Suzuki4 (4th-order), RK4 (4th-order explicit), and Yoshida6 (6th-order),
   plus free-wave discrete energy conservation on the inhomogeneous curved disk.
3. High-order visualization showcase: compares sub-triangulated curved P3 rendering
   against CG1 downsampling, and contrasts straight vs. isoparametric boundary errors.

All plots are saved headless to ``outputs/``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from dolfinx import fem
import matplotlib.pyplot as plt
import numpy as np
import ufl

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import compute_cell_sizes, create_adapted_disk_2d
from wave_solver.mms import (
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem
from wave_solver.visualization import plot_snapshot_2d


# ---------------------------------------------------------------------------
# Inhomogeneous disk wave speed & true-circle Neumann exact solution
# ---------------------------------------------------------------------------


def c_numpy(x: np.ndarray) -> np.ndarray:
    """Off-center slow acoustic inclusion inside the unit disk (c in [0.85, 1.40])."""
    r2_lens = (x[0] - 0.25) ** 2 + (x[1] + 0.15) ** 2
    return 1.4 - 0.55 * np.exp(-r2_lens / (2.0 * 0.35**2))


def c_ufl(x: Any) -> Any:
    """UFL counterpart of ``c_numpy``."""
    r2_lens = (x[0] - 0.25) ** 2 + (x[1] + 0.15) ** 2
    return 1.4 - 0.55 * ufl.exp(-r2_lens / (2.0 * 0.35**2))


def u_exact_ufl(t: Any, x: Any) -> Any:
    """Smooth asymmetric solution with exact du/dn = 0 identically on r = 1.

    u(t, x, y) = cos(2.2*t + 0.3) * [cos(pi * r^2) + 0.45 * (1 - r^2)^2 * (x - 0.6*y)]
    """
    r2 = x[0] ** 2 + x[1] ** 2
    return ufl.cos(2.2 * t + 0.3) * (
        ufl.cos(math.pi * r2) + 0.45 * (1.0 - r2) ** 2 * (x[0] - 0.6 * x[1])
    )


def build_disk_problem(
    mms: ManufacturedSolution,
    h_scale: float,
    mesh_order: int,
) -> tuple[Any, WaveProblem, float, float]:
    """Generate an adapted disk mesh and physical f=0 Neumann WaveProblem."""
    bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_numpy,
        h_scale=h_scale,
        h_min=0.015,
        h_max=0.65,
        mesh_order=mesh_order,
    )
    mesh = bundle.mesh
    prob_mms = mms.build_problem(mesh)
    # Impose the true physical homogeneous Neumann BC f = 0 (exact on r = 1,
    # NOT on the polygonal chord boundary of a straight-sided mesh!)
    problem = WaveProblem(
        mesh=mesh,
        c=prob_mms.c,
        u0=prob_mms.u0,
        v0=prob_mms.v0,
        F=prob_mms.F,
        f=0.0,
    )
    h_mean = float(np.mean(compute_cell_sizes(mesh)))
    area = float(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ufl.dx)))
    area_err = abs(area - math.pi)
    return bundle, problem, h_mean, area_err


# ---------------------------------------------------------------------------
# Experiment 1: Spatial Convergence on the Inhomogeneous 2D Disk
# ---------------------------------------------------------------------------


def run_spatial_convergence(
    mms: ManufacturedSolution,
    t_end: float = 0.25,
) -> dict[str, list[dict[str, float]]]:
    """Sweep mesh refinement for P1, P2 (straight vs curved), and P3 (curved)."""
    configs = [
        {
            "key": "P1_iso",
            "label": "P1 (order-1 mesh, CN)",
            "degree": 1,
            "mesh_order": 1,
            "h_scales": [0.32, 0.16, 0.08, 0.04],
            "method": "cn",
        },
        {
            "key": "P2_straight",
            "label": "P2 (straight order-1 mesh, Suzuki4)",
            "degree": 2,
            "mesh_order": 1,
            "h_scales": [0.36, 0.18, 0.09, 0.045],
            "method": "suzuki4",
        },
        {
            "key": "P2_iso",
            "label": "P2 (curved order-2 mesh, Suzuki4)",
            "degree": 2,
            "mesh_order": 2,
            "h_scales": [0.36, 0.18, 0.09, 0.045],
            "method": "suzuki4",
        },
        {
            "key": "P3_iso",
            "label": "P3 gll_warped (curved order-3 mesh, Yoshida6)",
            "degree": 3,
            "mesh_order": 3,
            "h_scales": [0.44, 0.22, 0.11],
            "method": "yoshida6",
        },
    ]

    results: dict[str, list[dict[str, float]]] = {}
    print("\n=== Experiment 1: Spatial Convergence on Inhomogeneous 2D Disk (f=0 on r=1) ===")

    for spec in configs:
        key = str(spec["key"])
        deg = int(spec["degree"])
        m_ord = int(spec["mesh_order"])
        method = str(spec["method"])
        rows: list[dict[str, float]] = []

        print(f"\n--- {spec['label']} ---")
        print(
            f"{'h_scale':>8} {'h_mean':>9} {'DOFs':>7} {'AreaErr':>10} "
            f"{'L2_err':>11} {'H1_err':>11} {'Time(s)':>8}"
        )

        for idx, h_scale in enumerate(spec["h_scales"]):
            bundle, problem, h_mean, area_err = build_disk_problem(mms, h_scale, mesh_order=m_ord)

            if method == "cn":
                n_steps = 8 * (2**idx)
                time_cfg = TimeStepperConfig.average_acceleration(
                    dt=t_end / n_steps, t_end=t_end, n_steps=n_steps
                )
            elif method == "suzuki4":
                n_steps = max(6, 4 * (2**idx))
                time_cfg = TimeStepperConfig.suzuki4(
                    dt=t_end / n_steps, t_end=t_end, n_steps=n_steps
                )
            else:
                n_steps = max(5, 4 * (2**idx))
                time_cfg = TimeStepperConfig.yoshida6(
                    dt=t_end / n_steps, t_end=t_end, n_steps=n_steps
                )

            solver_cfg = SolverConfig(
                degree=deg,
                mass_lumping=False,
                linear_solver="direct",
                quadrature_degree=2 * deg + 4,
                record_every=0,
            )

            with WaveSolver(problem, time_cfg, solver_cfg) as solver:
                hist = solver.solve()
                err = compute_errors(
                    solver.u, mms.exact_ufl(bundle.mesh, hist.final_time), degree_raise=4
                )
                n_dofs = int(hist.metadata["n_dofs_global"])

            row = {
                "h_scale": float(h_scale),
                "h_mean": h_mean,
                "n_dofs": float(n_dofs),
                "area_err": area_err,
                "l2_error": err.l2_error,
                "l2_rel_error": err.l2_rel_error,
                "h1_semi_error": err.h1_semi_error,
                "total_time": hist.setup_time + hist.solve_time,
                "solve_time": hist.solve_time,
            }
            rows.append(row)
            print(
                f"{h_scale:8.3f} {h_mean:9.4f} {n_dofs:7d} {area_err:10.2e} "
                f"{err.l2_error:11.3e} {err.h1_semi_error:11.3e} {row['total_time']:8.3f}"
            )

        hs = [r["h_mean"] for r in rows]
        l2_rates = compute_convergence_rates(hs, [r["l2_error"] for r in rows])
        h1_rates = compute_convergence_rates(hs, [r["h1_semi_error"] for r in rows])
        print(
            f"  L2 EOC: {[round(float(r), 2) for r in l2_rates]} | "
            f"H1 EOC: {[round(float(r), 2) for r in h1_rates]}"
        )
        results[key] = rows

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Temporal Convergence & Energy Conservation on Curved Disk
# ---------------------------------------------------------------------------


def run_temporal_and_energy_study(
    mms: ManufacturedSolution,
    t_end: float = 0.4,
) -> tuple[dict[str, tuple[list[float], list[float]]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compare pure temporal convergence (vs. semi-discrete reference) & energy drift on curved disk."""
    print("\n=== Experiment 2: Temporal Convergence & Energy Conservation on Curved Disk ===")

    # Measure pure temporal error of the full inhomogeneous disk wave problem on a fixed
    # curved order-2 P2 mesh against a high-resolution semi-discrete reference solution
    # (Yoshida6 at dt = t_end / 160), cleanly avoiding spatial-floor pollution on curved cells.
    bundle, problem_t, _, _ = build_disk_problem(mms, h_scale=0.35, mesh_order=2)
    ref_steps = 160
    with WaveSolver(
        problem_t,
        TimeStepperConfig.yoshida6(dt=t_end / ref_steps, t_end=t_end, n_steps=ref_steps),
        SolverConfig(degree=2, mass_lumping=False, quadrature_degree=8, record_every=0),
    ) as ref_solver:
        ref_solver.solve()
        u_ref = fem.Function(ref_solver.V)
        u_ref.x.array[:] = ref_solver.u.x.array[:]
        u_ref.x.scatter_forward()

    scheme_specs = [
        ("CN (Newmark β=1/4, O(dt²))", TimeStepperConfig.average_acceleration, [0.1, 0.05, 0.025, 0.0125]),
        ("Yoshida4 (3-stage, O(dt⁴))", TimeStepperConfig.yoshida4, [0.1, 0.05, 0.025, 0.0125]),
        ("Suzuki4 (5-stage, O(dt⁴))", TimeStepperConfig.suzuki4, [0.1, 0.05, 0.025, 0.0125]),
        ("RK4 (explicit, O(dt⁴))", TimeStepperConfig.rk4, [0.01, 0.005, 0.0025]),
        ("Yoshida6 (7-stage, O(dt⁶))", TimeStepperConfig.yoshida6, [0.1, 0.05, 0.025, 0.0125]),
    ]

    temporal_results: dict[str, tuple[list[float], list[float]]] = {}
    for label, factory, dts in scheme_specs:
        errs: list[float] = []
        for dt in dts:
            n_steps = round(t_end / dt)
            time_cfg = factory(dt=dt, t_end=t_end, n_steps=n_steps)
            solver_cfg = SolverConfig(
                degree=2,
                mass_lumping=False,
                quadrature_degree=8,
                record_every=0,
            )
            with WaveSolver(problem_t, time_cfg, solver_cfg) as solver:
                solver.solve()
                err = compute_errors(solver.u, u_ref, degree_raise=2)
            errs.append(err.l2_error)
        rates = compute_convergence_rates(dts, errs)
        print(f"  {label:<32} errs={[f'{e:.2e}' for e in errs]} rates={[round(float(r), 2) for r in rates]}")
        temporal_results[label] = (dts, errs)

    # Free-wave energy conservation on curved P2 inhomogeneous disk (F = 0, f = 0)
    def u0_pulse(x):
        return np.exp(-8.0 * ((x[0] + 0.2) ** 2 + (x[1] - 0.1) ** 2))
    free_problem = WaveProblem(mesh=bundle.mesh, c=c_numpy, u0=u0_pulse, v0=0.0, F=None, f=None)

    energy_results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    t_energy = 1.0
    for label, factory, dt in [
        ("Newmark β=1/2", TimeStepperConfig.newmark_half, 0.02),
        ("CN (β=1/4)", TimeStepperConfig.average_acceleration, 0.02),
        ("Yoshida4", TimeStepperConfig.yoshida4, 0.025),
        ("Suzuki4", TimeStepperConfig.suzuki4, 0.025),
        ("Yoshida6", TimeStepperConfig.yoshida6, 0.025),
    ]:
        n_steps = round(t_energy / dt)
        with WaveSolver(
            free_problem,
            factory(dt=dt, t_end=t_energy, n_steps=n_steps),
            SolverConfig(degree=2, mass_lumping=False, compute_energy=True, record_every=1),
        ) as solver:
            hist = solver.solve()
        assert hist.energies is not None
        e = hist.energies
        rel_drift = np.abs(e - e[0]) / e[0]
        print(f"  Energy drift [{label:<14}]: max |E(t)-E(0)|/E(0) = {float(np.max(rel_drift)):.3e}")
        energy_results[label] = (hist.times, rel_drift)

    return temporal_results, energy_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_convergence_figure(
    results: dict[str, list[dict[str, float]]],
    out_path: Path,
) -> None:
    """Create 3-panel spatial convergence & work-precision figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)

    styles = {
        "P1_iso": dict(color="tab:gray", marker="o", linestyle="-", linewidth=2.0, label="P1 (order-1 mesh)"),
        "P2_straight": dict(color="tab:red", marker="s", linestyle="--", linewidth=2.0, label="P2 (straight order-1 mesh)"),
        "P2_iso": dict(color="tab:blue", marker="s", linestyle="-", linewidth=2.2, label="P2 (curved order-2 mesh)"),
        "P3_iso": dict(color="tab:green", marker="^", linestyle="-", linewidth=2.2, label="P3 gll_warped (curved order-3)"),
    }

    # Panel 1: L2 error vs h
    ax = axes[0]
    for key, rows in results.items():
        hs = [r["h_mean"] for r in rows]
        l2 = [r["l2_error"] for r in rows]
        ax.loglog(hs, l2, **styles[key])

    # Reference slopes anchored near right side
    h_ref = np.array([0.04, 0.25])
    ax.loglog(h_ref, 0.55 * h_ref**2, ":", color="0.45", linewidth=1.2, label=r"$O(h^2)$")
    ax.loglog(h_ref, 0.55 * h_ref**3, "-.", color="tab:blue", alpha=0.6, linewidth=1.2, label=r"$O(h^3)$")
    ax.loglog(h_ref, 0.65 * h_ref**4, ":", color="tab:green", alpha=0.8, linewidth=1.3, label=r"$O(h^4)$")
    ax.set_xlabel("Mean cell size $h$")
    ax.set_ylabel(r"$L^2$ error $\|u_h - u_{\mathrm{exact}}\|_{L^2(\Omega_h)}$")
    ax.set_title(r"$L^2$ Convergence on Inhomogeneous Disk")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel 2: H1 semi-error vs h
    ax = axes[1]
    for key, rows in results.items():
        hs = [r["h_mean"] for r in rows]
        h1 = [r["h1_semi_error"] for r in rows]
        ax.loglog(hs, h1, **styles[key])
    ax.loglog(h_ref, 3.0 * h_ref**1, ":", color="0.45", linewidth=1.2, label=r"$O(h)$")
    ax.loglog(h_ref, 4.5 * h_ref**2, "-.", color="tab:blue", alpha=0.6, linewidth=1.2, label=r"$O(h^2)$")
    ax.loglog(h_ref, 5.5 * h_ref**3, ":", color="tab:green", alpha=0.8, linewidth=1.3, label=r"$O(h^3)$")
    ax.set_xlabel("Mean cell size $h$")
    ax.set_ylabel(r"$H^1$ semi-error $\|\nabla(u_h - u_{\mathrm{exact}})\|_{L^2}$")
    ax.set_title(r"$H^1$ Semi-Error Convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel 3: L2 error vs DOFs (work-precision)
    ax = axes[2]
    for key, rows in results.items():
        dofs = [r["n_dofs"] for r in rows]
        l2 = [r["l2_error"] for r in rows]
        ax.loglog(dofs, l2, **styles[key])
    ax.set_xlabel("Global Degrees of Freedom (DOFs)")
    ax.set_ylabel(r"$L^2$ error")
    ax.set_title("Accuracy per DOF (Curved Isoparametric vs. Straight)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left")

    fig.suptitle(
        "Higher-Order CG FEM on an Inhomogeneous 2D Disk (Exact Physical Neumann BC f = 0 on r = 1)",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_temporal_and_energy_figure(
    temporal_results: dict[str, tuple[list[float], list[float]]],
    energy_results: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Create 2-panel temporal convergence & energy drift figure."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # Panel 1: Temporal convergence
    ax = axes[0]
    markers = ["o", "s", "D", "^", "v"]
    colors = ["tab:gray", "tab:orange", "tab:blue", "tab:purple", "tab:green"]
    for (label, (dts, errs)), mk, col in zip(temporal_results.items(), markers, colors, strict=False):
        ax.loglog(dts, errs, marker=mk, color=col, linewidth=2.0, label=label)

    dt_ref = np.array([0.0125, 0.1])
    ax.loglog(dt_ref, 3.0 * dt_ref**2, ":", color="0.45", linewidth=1.1, label=r"$O(\Delta t^2)$")
    ax.loglog(dt_ref, 8.0 * dt_ref**4, "-.", color="tab:blue", alpha=0.6, linewidth=1.1, label=r"$O(\Delta t^4)$")
    ax.loglog(dt_ref, 12.0 * dt_ref**6, ":", color="tab:green", alpha=0.8, linewidth=1.2, label=r"$O(\Delta t^6)$")
    ax.set_xlabel(r"Time step $\Delta t$")
    ax.set_ylabel(r"$L^2$ temporal error")
    ax.set_title("Pure Temporal Order on Curved P2 Inhomogeneous Disk")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 2: Relative discrete energy drift
    ax = axes[1]
    e_colors = ["tab:red", "tab:gray", "tab:orange", "tab:blue", "tab:green"]
    for (label, (times, drift)), col in zip(energy_results.items(), e_colors, strict=False):
        ax.semilogy(times, np.maximum(drift, 1e-16), color=col, linewidth=1.8, label=label)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Relative Energy Drift $|E(t) - E(0)| / E(0)$")
    ax.set_title("Free-Wave Discrete Energy Conservation (Curved P2 Disk)")
    ax.set_ylim(1e-16, 1e-1)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="center right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_field_and_subtriangulation_showcase(
    mms: ManufacturedSolution,
    out_path: Path,
    t_end: float = 0.25,
) -> None:
    """Create 4-panel visual showcase of curved P3 sub-triangulation & boundary error."""
    # Coarse curved order-3 disk for P3 visual contrast
    bundle_iso, prob_iso, _, _ = build_disk_problem(mms, h_scale=0.38, mesh_order=3)
    bundle_str, prob_str, _, _ = build_disk_problem(mms, h_scale=0.22, mesh_order=1)
    bundle_iso2, prob_iso2, _, _ = build_disk_problem(mms, h_scale=0.22, mesh_order=2)

    with WaveSolver(
        prob_iso,
        TimeStepperConfig.yoshida6(dt=t_end / 6, t_end=t_end, n_steps=6),
        SolverConfig(degree=3, mass_lumping=False, quadrature_degree=10, record_every=0),
    ) as s_p3:
        hist_p3 = s_p3.solve()
        u_p3 = fem.Function(s_p3.V)
        u_p3.x.array[:] = s_p3.u.x.array[:]
        u_p3.x.scatter_forward()
        c_p3 = fem.Function(s_p3.V)
        c_p3.interpolate(c_numpy)
        c_p3.x.scatter_forward()
        err_p3 = compute_errors(u_p3, mms.exact_ufl(bundle_iso.mesh, hist_p3.final_time), degree_raise=4)

    # Compare pointwise |u_h - u_exact| on straight order-1 vs curved order-2 P2 meshes
    with WaveSolver(
        prob_str,
        TimeStepperConfig.suzuki4(dt=t_end / 6, t_end=t_end, n_steps=6),
        SolverConfig(degree=2, mass_lumping=False, quadrature_degree=8, record_every=0),
    ) as s_str:
        hist_str = s_str.solve()
        err_fn_str = fem.Function(s_str.V)
        u_ex_str = fem.Function(s_str.V)
        u_ex_str.interpolate(
            fem.Expression(
                mms.exact_ufl(bundle_str.mesh, hist_str.final_time),
                s_str.V.element.interpolation_points,
            )
        )
        err_fn_str.x.array[:] = np.abs(s_str.u.x.array - u_ex_str.x.array)
        err_fn_str.x.scatter_forward()
        metrics_str = compute_errors(s_str.u, mms.exact_ufl(bundle_str.mesh, hist_str.final_time))

    with WaveSolver(
        prob_iso2,
        TimeStepperConfig.suzuki4(dt=t_end / 6, t_end=t_end, n_steps=6),
        SolverConfig(degree=2, mass_lumping=False, quadrature_degree=8, record_every=0),
    ) as s_iso2:
        hist_iso2 = s_iso2.solve()
        err_fn_iso2 = fem.Function(s_iso2.V)
        u_ex_iso2 = fem.Function(s_iso2.V)
        u_ex_iso2.interpolate(
            fem.Expression(
                mms.exact_ufl(bundle_iso2.mesh, hist_iso2.final_time),
                s_iso2.V.element.interpolation_points,
            )
        )
        err_fn_iso2.x.array[:] = np.abs(s_iso2.u.x.array - u_ex_iso2.x.array)
        err_fn_iso2.x.scatter_forward()
        metrics_iso2 = compute_errors(s_iso2.u, mms.exact_ufl(bundle_iso2.mesh, hist_iso2.final_time))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 10.2), constrained_layout=True)

    # Panel 1: Inhomogeneous wave speed c(x, y) on coarse curved order-3 mesh
    plot_snapshot_2d(
        bundle_iso.mesh,
        c_p3,
        ax=axes[0, 0],
        show_mesh=True,
        cmap="viridis",
        title="Wave Speed c(x, y) & Adapted Curved Order-3 Mesh",
        subdivide=4,
    )

    # Panel 2: P3 field with high-order sub-triangulation vs CG1 downsampling
    vmax_u = float(np.max(np.abs(u_p3.x.array)))
    plot_snapshot_2d(
        bundle_iso.mesh,
        u_p3,
        ax=axes[0, 1],
        show_mesh=True,
        cmap="RdBu_r",
        vmin=-vmax_u,
        vmax=vmax_u,
        title=f"Coarse Curved P3 Field (subdivide=4, L2 err={err_p3.l2_error:.2e})",
        subdivide=4,
    )

    # Panel 3: Straight order-1 P2 error (boundary crime concentrated on polygon boundary)
    emax = max(
        float(np.max(err_fn_str.x.array)),
        float(np.max(err_fn_iso2.x.array)),
    )
    plot_snapshot_2d(
        bundle_str.mesh,
        err_fn_str,
        ax=axes[1, 0],
        show_mesh=True,
        cmap="inferno",
        vmin=0.0,
        vmax=emax,
        title=f"P2 |Error| on Straight Order-1 Mesh (L2={metrics_str.l2_error:.2e})",
        subdivide=3,
    )

    # Panel 4: Isoparametric order-2 P2 error on the SAME shared color scale
    plot_snapshot_2d(
        bundle_iso2.mesh,
        err_fn_iso2,
        ax=axes[1, 1],
        show_mesh=True,
        cmap="inferno",
        vmin=0.0,
        vmax=emax,
        title=f"P2 |Error| on Curved Order-2 Mesh (L2={metrics_iso2.l2_error:.2e})",
        subdivide=3,
    )

    fig.suptitle(
        "Inhomogeneous Curved Disk: High-Order Rendering & Geometric Boundary Error Elimination",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="High-order 2D inhomogeneous disk convergence demo.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory for PNGs.")
    args = parser.parse_args()

    mms = ManufacturedSolution(u_fn=u_exact_ufl, c_fn=c_ufl)
    spatial_results = run_spatial_convergence(mms, t_end=0.25)
    temporal_results, energy_results = run_temporal_and_energy_study(mms, t_end=0.4)

    plot_convergence_figure(spatial_results, args.out_dir / "high_order_disk_convergence.png")
    plot_temporal_and_energy_figure(
        temporal_results,
        energy_results,
        args.out_dir / "high_order_disk_temporal_and_energy.png",
    )
    plot_field_and_subtriangulation_showcase(mms, args.out_dir / "high_order_disk_fields.png")


if __name__ == "__main__":
    main()
