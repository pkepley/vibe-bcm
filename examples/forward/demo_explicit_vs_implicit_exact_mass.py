"""Benchmark comparing explicit vs. implicit time steppers with the exact mass matrix.

All runs use the consistent (exact) mass matrix (``mass_lumping=False``) and compare
the three built-in second-order Newmark-(beta, gamma=0.5) time integrators:

- Explicit Central Difference / Leapfrog (``beta = 0.0``, CFL-limited)
- Implicit Average Acceleration / Crank-Nicolson (``beta = 0.25``, unconditionally stable)
- Implicit Newmark-half (``beta = 0.5``, unconditionally stable)

Four complementary experiments isolate accuracy, stability, and runtime behavior:

1. **2D Variable-Speed MMS Work-Precision Sweep (Fixed Mesh)**:
   Sweeps ``dt / dt_crit`` across all three schemes on a 2D variable-speed manufactured
   solution to expose the ``1 : 2 : 5`` temporal truncation error constants (``|beta - 1/12|``),
   the spatial error floor, the explicit CFL stability barrier, and the work-precision
   Pareto frontier (L2 error vs. wall-clock time).
2. **2D Exact Standing-Wave DOF Scaling (``direct`` vs. ``cg``)**:
   Uses a closed-form Neumann standing wave (``F = 0, f = 0``) to remove RHS assembly
   overhead and purely measure linear algebra setup, per-step solve cost, L2/H1 accuracy,
   and discrete energy drift across ``N in {16, 32, 64, 128}``.
3. **2D Variable-Speed Acoustic-Lens Boundary-Source Propagation (Adapted vs. Stiff Mesh)**:
   Compares explicit vs. implicit exact-mass accuracy and runtime on a realistic
   Ricker boundary-pulse simulation in both a CFL-adapted mesh and a locally refined
   (stiff) mesh where a small geometric region constrains ``dt_crit``.
4. **3D Tetrahedral Scaling (``direct`` vs. ``cg``)**:
   Evaluates 3D CG1 tetrahedral scaling across ``N in {8, 12, 16, 20, 24}`` showing how
   Cholesky fill-in vs. HYPRE BoomerAMG CG affects explicit and implicit exact-mass cost.

Outputs headless PNG plots to ``outputs/`` and detailed tables to stdout.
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
from mpi4py import MPI
import ufl

from wave_solver.config import SolutionHistory, SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    create_adapted_rectangle_2d,
    create_uniform_mesh,
)
from wave_solver.mms import (
    ManufacturedSolution,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import UFLTimeExpression, WaveProblem
from wave_solver.visualization import evaluate_on_points


# ---------------------------------------------------------------------------
# Shared helper utilities
# ---------------------------------------------------------------------------


def probe_dt_crit_exact(problem: WaveProblem, degree: int = 1) -> tuple[float, int]:
    """Return ``(dt_crit, n_dofs_global)`` for exact mass ``M`` via power iteration."""
    with WaveSolver(
        problem=problem,
        time_config=TimeStepperConfig.central_difference(dt=1e-9, t_end=1e-9, n_steps=1),
        solver_config=SolverConfig(
            degree=degree,
            mass_lumping=False,
            check_cfl=True,
            cfl_power_iters=80,
            record_every=0,
        ),
    ) as solver:
        solver.assemble()
        assert solver.dt_crit is not None
        ndofs = solver.V.dofmap.index_map.size_global * solver.V.dofmap.index_map_bs
        return float(solver.dt_crit), int(ndofs)


def run_timed(
    problem: WaveProblem,
    time_cfg: TimeStepperConfig,
    solver_cfg: SolverConfig,
    warmup_assemble: bool = True,
) -> tuple[SolutionHistory, fem.Function, fem.FunctionSpace, int]:
    """Run ``WaveSolver`` with optional assembly warmup to exclude one-time FFCx JIT cost.

    Returns ``(history, u_final, V, last_ksp_iters)``.
    """
    if warmup_assemble:
        with WaveSolver(problem=problem, time_config=time_cfg, solver_config=solver_cfg) as warm:
            warm.assemble()

    with WaveSolver(problem=problem, time_config=time_cfg, solver_config=solver_cfg) as solver:
        history = solver.solve()
        V = solver.V
        u_final = fem.Function(V, name="u_final")
        u_final.x.array[:] = solver.u.x.array[:]
        u_final.x.scatter_forward()
        ksp = solver._M_ksp if time_cfg.beta == 0.0 else solver._A_ksp
        last_iters = int(ksp.getIterationNumber()) if ksp is not None else 0
    return history, u_final, V, last_iters


def compute_l2_diff(
    V: fem.FunctionSpace,
    u_a: np.ndarray,
    u_b: np.ndarray,
) -> tuple[float, float]:
    """Return ``(abs_l2_diff, rel_l2_diff)`` between two CG DOF arrays on space ``V``."""
    n_owned = V.dofmap.index_map.size_local
    comm = V.mesh.comm

    fn_diff = fem.Function(V)
    fn_diff.x.array[:n_owned] = u_a[:n_owned] - u_b[:n_owned]
    fn_diff.x.scatter_forward()

    fn_ref = fem.Function(V)
    fn_ref.x.array[:n_owned] = u_b[:n_owned]
    fn_ref.x.scatter_forward()

    diff_sq = float(
        comm.allreduce(
            float(fem.assemble_scalar(fem.form(ufl.inner(fn_diff, fn_diff) * ufl.dx))),
            op=MPI.SUM,
        )
    )
    ref_sq = float(
        comm.allreduce(
            float(fem.assemble_scalar(fem.form(ufl.inner(fn_ref, fn_ref) * ufl.dx))),
            op=MPI.SUM,
        )
    )
    abs_err = math.sqrt(max(diff_sq, 0.0))
    ref_norm = math.sqrt(max(ref_sq, 0.0))
    rel_err = abs_err / ref_norm if ref_norm > 1e-15 else 0.0
    return abs_err, rel_err


# ---------------------------------------------------------------------------
# Part 1: 2D Variable-Speed MMS Work-Precision Sweep (Fixed Mesh)
# ---------------------------------------------------------------------------


def run_part1_mms_work_precision(output_dir: Path, comm: MPI.Comm) -> Path:
    """Sweep dt/dt_crit on 2D variable-speed MMS for beta in {0.0, 0.25, 0.5}."""
    n = 64
    t_end = 0.8
    mesh = create_uniform_mesh(dim=2, n=n, comm=comm)

    # Higher temporal frequency (omega = 6.0) makes temporal truncation error clearly visible
    # above the CG1 spatial floor as dt increases past dt_crit.
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(6.0 * t + 0.3)
            * ufl.sin(2.0 * x[0] + 0.5)
            * ufl.cos(1.5 * x[1] - 0.2)
        ),
        c_fn=lambda x: 1.0 + 0.4 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
    )
    problem = mms.build_problem(mesh)
    dt_crit, ndofs = probe_dt_crit_exact(problem, degree=1)

    exp_mults = [0.25, 0.5, 0.75, 0.90, 0.95]
    imp_mults = [0.5, 0.90, 1.5, 2.5, 4.0, 6.0, 10.0, 16.0]

    schemes = [
        ("Explicit (beta=0.0)", 0.0, exp_mults),
        ("Implicit CN (beta=0.25)", 0.25, imp_mults),
        ("Implicit Newmark (beta=0.5)", 0.5, imp_mults),
    ]

    results: dict[str, list[dict[str, float]]] = {label: [] for label, _, _ in schemes}

    if comm.rank == 0:
        print("=" * 98)
        print("PART 1: 2D Variable-Speed MMS Temporal Convergence & Work-Precision (Exact Mass M)")
        print("=" * 98)
        print(
            f"Mesh: {n}x{n} triangles ({ndofs} DOFs), t_end = {t_end}, "
            f"exact-mass dt_crit = {dt_crit:.6f}, linear_solver = 'direct'"
        )
        print(
            f"{'Scheme':<28} | {'dt/dt_c':>7} | {'Steps':>5} | {'L2 error':>10} | "
            f"{'H1 semi':>10} | {'Setup(s)':>8} | {'Solve(s)':>8} | {'Total(s)':>8}"
        )
        print("-" * 98)

    for label, beta, mults in schemes:
        for mult in mults:
            dt_target = mult * dt_crit
            n_steps = max(4, int(round(t_end / dt_target)))
            dt = t_end / n_steps
            actual_mult = dt / dt_crit
            time_cfg = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
            solver_cfg = SolverConfig(
                degree=1,
                mass_lumping=False,
                linear_solver="direct",
                record_every=0,
                check_cfl=False,
            )
            hist, u_fin, _, _ = run_timed(problem, time_cfg, solver_cfg, warmup_assemble=True)
            errs = compute_errors(u_fin, mms.exact_ufl(mesh, hist.final_time))
            total_s = hist.setup_time + hist.solve_time

            results[label].append(
                {
                    "mult": actual_mult,
                    "dt": dt,
                    "n_steps": float(n_steps),
                    "l2": errs.l2_error,
                    "h1": errs.h1_semi_error,
                    "setup_s": hist.setup_time,
                    "solve_s": hist.solve_time,
                    "total_s": total_s,
                }
            )
            if comm.rank == 0:
                print(
                    f"{label:<28} | {actual_mult:7.2f} | {n_steps:5d} | {errs.l2_error:10.3e} | "
                    f"{errs.h1_semi_error:10.3e} | {hist.setup_time:8.4f} | "
                    f"{hist.solve_time:8.4f} | {total_s:8.4f}"
                )
        if comm.rank == 0:
            print("-" * 98)

    # Also measure pure temporal error (spatial error = 0) at matched dt = 0.01 to verify 1:2:5 ratio
    mesh_t = create_uniform_mesh(dim=2, n=4, comm=comm)
    mms_t = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(6.0 * t) * (1.0 + 0.5 * x[0] + 0.3 * x[1]),
        c_fn=1.0,
    )
    prob_t = mms_t.build_problem(mesh_t)
    pure_temporal: dict[float, float] = {}
    for beta in (0.0, 0.25, 0.5):
        tc = TimeStepperConfig(dt=0.01, t_end=0.8, beta=beta, gamma=0.5, n_steps=80)
        sc = SolverConfig(degree=1, mass_lumping=False, record_every=0, check_cfl=False)
        hist, u_fin, _, _ = run_timed(prob_t, tc, sc, warmup_assemble=False)
        pure_temporal[beta] = compute_errors(u_fin, mms_t.exact_ufl(mesh_t, hist.final_time)).l2_error

    if comm.rank == 0:
        e0, e25, e50 = pure_temporal[0.0], pure_temporal[0.25], pure_temporal[0.5]
        print(
            "Pure temporal L2 error check (spatially linear u, dt=0.01, t_end=0.8, Exact M):\n"
            f"  beta=0.0  : {e0:.4e} (1.00x)\n"
            f"  beta=0.25 : {e25:.4e} ({e25/e0:.2f}x; theory |beta-1/12| ratio = 2.00x)\n"
            f"  beta=0.5  : {e50:.4e} ({e50/e0:.2f}x; theory |beta-1/12| ratio = 5.00x)"
        )

    out_path = output_dir / "exact_mass_work_precision_2d_mms.png"
    if comm.rank == 0:
        styles = {
            "Explicit (beta=0.0)": ("tab:blue", "o", "-"),
            "Implicit CN (beta=0.25)": ("tab:green", "s", "-"),
            "Implicit Newmark (beta=0.5)": ("tab:red", "^", "--"),
        }

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

        # Panel 1: L2 error vs dt / dt_crit
        for label, _, _ in schemes:
            c, m, ls = styles[label]
            rows = results[label]
            ax0.loglog(
                [r["mult"] for r in rows],
                [r["l2"] for r in rows],
                color=c,
                marker=m,
                linestyle=ls,
                linewidth=2.0,
                markersize=6,
                label=label,
            )
        ax0.axvline(1.0, color="k", linestyle=":", linewidth=1.4, label="Explicit CFL limit (dt = dt_crit)")
        # O(dt^2) reference slope
        ref_x = np.array([2.5, 16.0])
        imp50 = results["Implicit Newmark (beta=0.5)"]
        anchor_y = imp50[-1]["l2"] * 1.45
        ax0.loglog(
            ref_x,
            anchor_y * (ref_x / ref_x[-1]) ** 2,
            color="0.35",
            linestyle="-.",
            linewidth=1.2,
            label="O(dt^2) reference",
        )
        ax0.set_xlabel("Time step ratio dt / dt_crit")
        ax0.set_ylabel("L2 error at t = 0.8")
        ax0.set_title("Accuracy vs. Time Step Size (2D Variable-Speed MMS, N=64)")
        ax0.grid(True, which="both", alpha=0.3)
        ax0.legend(fontsize=8.5, loc="upper left")

        # Panel 2: Work-precision (L2 error vs total runtime)
        for label, _, _ in schemes:
            c, m, ls = styles[label]
            rows = results[label]
            ax1.loglog(
                [r["total_s"] for r in rows],
                [r["l2"] for r in rows],
                color=c,
                marker=m,
                linestyle=ls,
                linewidth=2.0,
                markersize=6,
                label=label,
            )
            # Annotate fastest near-floor point
            if label == "Explicit (beta=0.0)":
                r_best = rows[-1]
                ax1.annotate(
                    f"0.95x dt_c\n({int(r_best['n_steps'])} steps)",
                    (r_best["total_s"], r_best["l2"]),
                    textcoords="offset points",
                    xytext=(-52, 14),
                    fontsize=8.0,
                    color=c,
                    arrowprops={"arrowstyle": "->", "color": c, "lw": 0.9},
                )
            elif label == "Implicit CN (beta=0.25)":
                r_sweet = rows[4]  # 4x dt_crit
                ax1.annotate(
                    f"4.0x dt_c\n({int(r_sweet['n_steps'])} steps)",
                    (r_sweet["total_s"], r_sweet["l2"]),
                    textcoords="offset points",
                    xytext=(8, -26),
                    fontsize=8.0,
                    color=c,
                    arrowprops={"arrowstyle": "->", "color": c, "lw": 0.9},
                )

        ax1.set_xlabel("Total wall-clock time: setup + solve (s)")
        ax1.set_ylabel("L2 error at t = 0.8")
        ax1.set_title("Work-Precision Pareto Frontier (Lower-Left is Better)")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=8.5, loc="upper right")

        fig.suptitle(
            "Exact Mass Matrix: Explicit vs. Implicit Accuracy & Work-Precision (2D MMS)",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Part 2: 2D Exact Standing-Wave DOF Scaling (direct vs. cg, zero RHS cost)
# ---------------------------------------------------------------------------


def run_part2_2d_scaling(output_dir: Path, comm: MPI.Comm) -> Path:
    """Isolate pure linear-algebra & stepping runtime on a 2D closed-form standing wave."""
    ns = [16, 32, 64, 128]
    t_end = 1.0
    omega = 2.0 * math.sqrt(2.0) * math.pi  # u = cos(omega*t)*cos(2*pi*x)*cos(2*pi*y)

    configs: list[tuple[str, float, float]] = [
        ("Exp beta=0.0 (0.85x dt_c)", 0.0, 0.85),
        ("Imp beta=0.25 (0.85x dt_c)", 0.25, 0.85),
        ("Imp beta=0.25 (2.5x dt_c)", 0.25, 2.5),
        ("Imp beta=0.25 (5.0x dt_c)", 0.25, 5.0),
        ("Imp beta=0.5 (2.5x dt_c)", 0.5, 2.5),
        ("Imp beta=0.5 (5.0x dt_c)", 0.5, 5.0),
    ]

    records: dict[tuple[str, str], list[dict[str, float]]] = {
        (ls, label): [] for ls in ("direct", "cg") for label, _, _ in configs
    }
    ndofs_list: list[int] = []

    if comm.rank == 0:
        print()
        print("=" * 112)
        print("PART 2: 2D Free Standing Wave DOF Scaling (F = 0, f = 0 -> Pure Linear Solver & Stepping Cost)")
        print("=" * 112)

    for n in ns:
        mesh = create_uniform_mesh(dim=2, n=n, comm=comm)
        x = ufl.SpatialCoordinate(mesh)
        problem = WaveProblem(
            mesh=mesh,
            c=1.0,
            u0=lambda pts: np.cos(2.0 * np.pi * pts[0]) * np.cos(2.0 * np.pi * pts[1]),
            v0=0.0,
            F=None,
            f=None,
        )
        dt_crit, ndofs = probe_dt_crit_exact(problem, degree=1)
        ndofs_list.append(ndofs)

        if comm.rank == 0:
            print(f"\n--- Mesh N = {n} ({ndofs} DOFs), dt_crit(Exact M) = {dt_crit:.6f} ---")
            print(
                f"{'LinSolv':<7} | {'Scheme':<27} | {'Steps':>5} | {'It':>3} | "
                f"{'Setup':>7} | {'Solve':>7} | {'Total':>7} | {'ms/st':>6} | "
                f"{'L2 err':>9} | {'E drift':>9}"
            )
            print("-" * 112)

        for ls in ("direct", "cg"):
            for label, beta, mult in configs:
                n_steps = max(8, int(round(t_end / (mult * dt_crit))))
                dt = t_end / n_steps
                time_cfg = TimeStepperConfig(
                    dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps
                )
                # Keep compute_energy=False during timing run so energy dot-products do not skew timings
                solver_cfg = SolverConfig(
                    degree=1,
                    mass_lumping=False,
                    linear_solver=ls,
                    record_every=0,
                    compute_energy=False,
                    check_cfl=False,
                )
                hist, u_fin, _, last_it = run_timed(problem, time_cfg, solver_cfg, warmup_assemble=True)
                u_ex = (
                    math.cos(omega * hist.final_time)
                    * ufl.cos(2.0 * math.pi * x[0])
                    * ufl.cos(2.0 * math.pi * x[1])
                )
                errs = compute_errors(u_fin, u_ex)

                # Measure discrete energy drift once (direct only; identical for CG to 1e-12)
                e_drift = float("nan")
                if ls == "direct":
                    sc_e = SolverConfig(
                        degree=1,
                        mass_lumping=False,
                        linear_solver="direct",
                        record_every=max(1, n_steps // 40),
                        compute_energy=True,
                        check_cfl=False,
                    )
                    with WaveSolver(problem, time_cfg, sc_e) as se:
                        he = se.solve()
                    assert he.energies is not None
                    e_drift = float(np.max(np.abs(he.energies - he.energies[0])) / he.energies[0])
                else:
                    e_drift = records[("direct", label)][-1]["e_drift"]

                total_s = hist.setup_time + hist.solve_time
                ms_step = 1000.0 * hist.solve_time / n_steps
                records[(ls, label)].append(
                    {
                        "n": float(n),
                        "ndofs": float(ndofs),
                        "n_steps": float(n_steps),
                        "iters": float(last_it),
                        "setup_s": hist.setup_time,
                        "solve_s": hist.solve_time,
                        "total_s": total_s,
                        "ms_step": ms_step,
                        "l2": errs.l2_error,
                        "h1": errs.h1_semi_error,
                        "e_drift": e_drift,
                    }
                )
                if comm.rank == 0:
                    print(
                        f"{ls:<7} | {label:<27} | {n_steps:5d} | {last_it:3d} | "
                        f"{hist.setup_time:6.3f}s | {hist.solve_time:6.3f}s | "
                        f"{total_s:6.3f}s | {ms_step:6.2f} | {errs.l2_error:9.3e} | {e_drift:9.2e}"
                    )

    out_path = output_dir / "exact_mass_2d_scaling_direct_vs_cg.png"
    if comm.rank == 0:
        dofs_arr = np.asarray(ndofs_list, dtype=np.float64)
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)

        plot_items = [
            ("Exp beta=0.0 (0.85x dt_c)", "tab:blue", "o"),
            ("Imp beta=0.25 (0.85x dt_c)", "tab:cyan", "v"),
            ("Imp beta=0.25 (2.5x dt_c)", "tab:green", "s"),
            ("Imp beta=0.25 (5.0x dt_c)", "tab:olive", "D"),
            ("Imp beta=0.5 (2.5x dt_c)", "tab:orange", "^"),
            ("Imp beta=0.5 (5.0x dt_c)", "tab:red", "P"),
        ]

        # Panel 1: Total runtime (direct vs cg) for key schemes
        ax0 = axes[0]
        for label, color, marker in [
            ("Exp beta=0.0 (0.85x dt_c)", "tab:blue", "o"),
            ("Imp beta=0.25 (2.5x dt_c)", "tab:green", "s"),
            ("Imp beta=0.5 (2.5x dt_c)", "tab:red", "^"),
        ]:
            ax0.loglog(
                dofs_arr,
                [r["total_s"] for r in records[("direct", label)]],
                color=color,
                marker=marker,
                linestyle="-",
                linewidth=1.9,
                label=f"direct: {label}",
            )
            ax0.loglog(
                dofs_arr,
                [r["total_s"] for r in records[("cg", label)]],
                color=color,
                marker=marker,
                linestyle="--",
                linewidth=1.6,
                alpha=0.85,
                label=f"cg: {label}",
            )
        ax0.set_xlabel("Global DOFs")
        ax0.set_ylabel("Total wall-clock time (s)")
        ax0.set_title("2D Runtime Scaling: Direct vs. CG")
        ax0.grid(True, which="both", alpha=0.3)
        ax0.legend(fontsize=7.3, loc="upper left")

        # Panel 2: L2 error across mesh refinement
        ax1 = axes[1]
        for label, color, marker in plot_items:
            ax1.loglog(
                dofs_arr,
                [r["l2"] for r in records[("direct", label)]],
                color=color,
                marker=marker,
                linewidth=1.8,
                label=label,
            )
        ref_l2 = records[("direct", "Exp beta=0.0 (0.85x dt_c)")][0]["l2"] * (dofs_arr / dofs_arr[0]) ** (-1.0) * 0.55
        ax1.loglog(dofs_arr, ref_l2, color="k", linestyle=":", linewidth=1.3, label="O(DOFs^-1) = O(h^2)")
        ax1.set_xlabel("Global DOFs")
        ax1.set_ylabel("L2 error at t = 1.0")
        ax1.set_title("2D Standing-Wave L2 Accuracy")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=7.3, loc="lower left")

        # Panel 3: Finest mesh (N=128) setup vs solve breakdown bar chart
        ax2 = axes[2]
        bar_specs = [
            ("direct\nExp\n0.85x", "direct", "Exp beta=0.0 (0.85x dt_c)"),
            ("direct\nCN\n0.85x", "direct", "Imp beta=0.25 (0.85x dt_c)"),
            ("direct\nCN\n2.5x", "direct", "Imp beta=0.25 (2.5x dt_c)"),
            ("direct\nNewm0.5\n2.5x", "direct", "Imp beta=0.5 (2.5x dt_c)"),
            ("cg\nExp\n0.85x", "cg", "Exp beta=0.0 (0.85x dt_c)"),
            ("cg\nCN\n2.5x", "cg", "Imp beta=0.25 (2.5x dt_c)"),
            ("cg\nNewm0.5\n2.5x", "cg", "Imp beta=0.5 (2.5x dt_c)"),
        ]
        x_pos = np.arange(len(bar_specs))
        setup_vals = [records[(ls, lbl)][-1]["setup_s"] for _, ls, lbl in bar_specs]
        solve_vals = [records[(ls, lbl)][-1]["solve_s"] for _, ls, lbl in bar_specs]
        ax2.bar(x_pos, setup_vals, color="tab:gray", alpha=0.85, label="Setup (assemble + factor/AMG)")
        ax2.bar(x_pos, solve_vals, bottom=setup_vals, color="tab:blue", alpha=0.85, label="Time-stepping solve")
        for i, (su, so) in enumerate(zip(setup_vals, solve_vals, strict=True)):
            ax2.text(i, su + so + 0.03, f"{su + so:.2f}s", ha="center", va="bottom", fontsize=7.8)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([b[0] for b in bar_specs], fontsize=7.6)
        ax2.set_ylabel("Wall-clock time (s)")
        ax2.set_title(f"N = {ns[-1]} ({ndofs_list[-1]} DOFs): Setup vs. Solve")
        ax2.set_ylim(0.0, max(su + so for su, so in zip(setup_vals, solve_vals, strict=True)) * 1.18)
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8.0, loc="upper right")

        fig.suptitle(
            "2D Exact-Mass Scaling (Free Standing Wave): Direct Cholesky vs. CG+BoomerAMG",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Part 3: 2D Acoustic-Lens Boundary-Source (Adapted Mesh vs. Locally Stiff Mesh)
# ---------------------------------------------------------------------------


def c_lens(x: np.ndarray) -> np.ndarray:
    """Background c=2.0 with localized slow circular lens (min c=0.7)."""
    r2 = (x[0] - 1.0) ** 2 + (x[1] - 0.5) ** 2
    return 2.0 - 1.3 * np.exp(-r2 / (2.0 * 0.18**2))


def c_stiff_size_proxy(x: np.ndarray) -> np.ndarray:
    """Size field creating a locally refined patch near the lens while c stays fast outside."""
    r2 = (x[0] - 0.55) ** 2 + (x[1] - 0.5) ** 2
    return 2.0 - 1.80 * np.exp(-r2 / (2.0 * 0.08**2))


def make_ricker_boundary_pulse(
    f0: float = 3.0,
    t0: float = 0.30,
    y_center: float = 0.5,
    sigma_y: float = 0.12,
    amplitude: float = 5.0,
) -> UFLTimeExpression:
    def _expr(t: fem.Constant, x: Any) -> Any:
        tau = t - t0
        a = math.pi * f0 * tau
        ricker = (1.0 - 2.0 * a * a) * ufl.exp(-a * a)
        spatial = ufl.exp(-((x[1] - y_center) ** 2) / (2.0 * sigma_y**2))
        return amplitude * ricker * spatial

    return UFLTimeExpression(_expr)


def run_part3_2d_lens_adapted_vs_stiff(output_dir: Path, comm: MPI.Comm) -> Path:
    """Compare explicit vs. implicit exact-mass on adapted vs. locally stiff 2D lens meshes."""
    t_end = 1.25
    pulse = make_ricker_boundary_pulse(f0=3.0, t0=0.30, y_center=0.5, sigma_y=0.12, amplitude=5.0)

    # Case A: CFL-adapted mesh (uniform local CFL)
    bundle_adapt = create_adapted_rectangle_2d(
        x0=0.0, y0=0.0, lx=2.0, ly=1.0,
        c_func=c_lens, h_scale=0.025, h_min=0.012, h_max=0.08, comm=comm,
    )
    # Case B: Locally refined mesh (tiny h near a fast region -> severe explicit dt_crit bottleneck)
    bundle_stiff = create_adapted_rectangle_2d(
        x0=0.0, y0=0.0, lx=2.0, ly=1.0,
        c_func=c_stiff_size_proxy, h_scale=0.028, h_min=0.005, h_max=0.065, comm=comm,
    )

    scenarios = [
        ("Adapted Mesh (uniform CFL)", bundle_adapt, [0.85], [0.85, 2.0, 4.0, 6.0, 8.0]),
        ("Locally Refined / Stiff Mesh", bundle_stiff, [0.85], [0.85, 3.0, 6.0, 10.0, 16.0]),
    ]

    all_data: dict[str, dict[str, Any]] = {}
    x_line = np.linspace(0.0, 2.0, 400)
    pts_line = np.column_stack([x_line, np.full_like(x_line, 0.5), np.zeros_like(x_line)])

    if comm.rank == 0:
        print()
        print("=" * 104)
        print("PART 3: 2D Acoustic-Lens Boundary-Source Propagation (Adapted vs. Locally Stiff Mesh, Exact M)")
        print("=" * 104)

    for scen_name, bundle, exp_mults, imp_mults in scenarios:
        mesh = bundle.mesh
        problem = WaveProblem(
            mesh=mesh, c=c_lens, u0=0.0, v0=0.0, F=None, f={4: pulse}, facet_tags=bundle.facet_tags
        )
        dt_crit, ndofs = probe_dt_crit_exact(problem, degree=1)
        n_cells = mesh.topology.index_map(2).size_local

        # Converged time reference on the same spatial mesh: CN beta=0.25 with dt = 0.0005 (2500 steps)
        # Wait: use dt_ref = min(0.0005, 0.25 * dt_crit) with CN beta=0.25 for high temporal accuracy
        n_steps_ref = max(1000, int(math.ceil(t_end / min(0.001, 0.5 * dt_crit))))
        dt_ref = t_end / n_steps_ref
        hist_ref, u_ref_fn, V_ref, _ = run_timed(
            problem,
            TimeStepperConfig.average_acceleration(dt=dt_ref, t_end=t_end, n_steps=n_steps_ref),
            SolverConfig(degree=1, mass_lumping=False, linear_solver="direct", record_every=0, check_cfl=False),
            warmup_assemble=False,
        )
        ref_slice = evaluate_on_points(mesh, u_ref_fn, pts_line)

        if comm.rank == 0:
            print(
                f"\n--- {scen_name}: {n_cells} triangles, {ndofs} DOFs, "
                f"dt_crit(Exact M) = {dt_crit:.6f} (ref dt = {dt_ref:.6f}, {n_steps_ref} steps) ---"
            )
            print(
                f"{'Scheme':<26} | {'dt/dt_c':>7} | {'dt':>8} | {'Steps':>5} | "
                f"{'Setup':>7} | {'Solve':>7} | {'Total':>7} | {'Rel L2 vs ref':>13}"
            )
            print("-" * 104)

        scen_records: dict[str, list[dict[str, Any]]] = {
            "Explicit (beta=0.0)": [],
            "Implicit CN (beta=0.25)": [],
            "Implicit Newmark (beta=0.5)": [],
        }
        slices_saved: dict[str, np.ndarray] = {"Reference": ref_slice}

        for label, beta, mults in [
            ("Explicit (beta=0.0)", 0.0, exp_mults),
            ("Implicit CN (beta=0.25)", 0.25, imp_mults),
            ("Implicit Newmark (beta=0.5)", 0.5, imp_mults),
        ]:
            for mult in mults:
                n_steps = max(20, int(round(t_end / (mult * dt_crit))))
                dt = t_end / n_steps
                actual_mult = dt / dt_crit
                tc = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
                sc = SolverConfig(
                    degree=1, mass_lumping=False, linear_solver="direct", record_every=0, check_cfl=False
                )
                hist, u_fin, _, _ = run_timed(problem, tc, sc, warmup_assemble=True)
                _, rel_l2 = compute_l2_diff(V_ref, hist.final_u, hist_ref.final_u)
                total_s = hist.setup_time + hist.solve_time
                scen_records[label].append(
                    {
                        "mult": actual_mult,
                        "dt": dt,
                        "n_steps": n_steps,
                        "setup_s": hist.setup_time,
                        "solve_s": hist.solve_time,
                        "total_s": total_s,
                        "rel_l2": rel_l2,
                    }
                )
                if beta == 0.0 or mult in (4.0, 6.0, 10.0):
                    slices_saved[f"{label} ({actual_mult:.1f}x)"] = evaluate_on_points(mesh, u_fin, pts_line)

                if comm.rank == 0:
                    print(
                        f"{label:<26} | {actual_mult:7.2f} | {dt:8.5f} | {n_steps:5d} | "
                        f"{hist.setup_time:6.3f}s | {hist.solve_time:6.3f}s | "
                        f"{total_s:6.3f}s | {rel_l2:13.3e}"
                    )

        all_data[scen_name] = {
            "dt_crit": dt_crit,
            "ndofs": ndofs,
            "records": scen_records,
            "slices": slices_saved,
        }

    out_path = output_dir / "exact_mass_lens_adapted_vs_stiff.png"
    if comm.rank == 0:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)

        styles = {
            "Explicit (beta=0.0)": ("tab:blue", "o", "-"),
            "Implicit CN (beta=0.25)": ("tab:green", "s", "-"),
            "Implicit Newmark (beta=0.5)": ("tab:red", "^", "--"),
        }

        for panel_idx, scen_name in enumerate(
            ["Adapted Mesh (uniform CFL)", "Locally Refined / Stiff Mesh"]
        ):
            ax = axes[panel_idx]
            recs = all_data[scen_name]["records"]
            for label, (c, m, ls) in styles.items():
                rows = recs[label]
                ax.loglog(
                    [r["total_s"] for r in rows],
                    [r["rel_l2"] for r in rows],
                    color=c,
                    marker=m,
                    linestyle=ls,
                    linewidth=2.0,
                    markersize=6.5,
                    label=label,
                )
                for r in rows:
                    if label == "Explicit (beta=0.0)" or r["mult"] >= 1.8:
                        ax.annotate(
                            f"{r['mult']:.1f}x",
                            (r["total_s"], r["rel_l2"]),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=7.2,
                            color=c,
                        )
            ax.axhline(0.01, color="0.45", linestyle=":", linewidth=1.1, label="1% temporal error")
            ax.set_xlabel("Total wall-clock time (s)")
            ax.set_ylabel("Relative L2 temporal error vs. ref")
            ax.set_title(f"{scen_name}\n(dt_crit = {all_data[scen_name]['dt_crit']:.5f})")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7.8, loc="lower left")

        # Panel 3: Centerline waveform slice on Stiff Mesh comparing Reference, Explicit, CN 6x, Newmark 6x
        ax2 = axes[2]
        stiff_slices = all_data["Locally Refined / Stiff Mesh"]["slices"]
        ax2.axvspan(1.0 - 0.25, 1.0 + 0.25, color="0.90", alpha=0.7, label="Slow lens")
        ax2.plot(x_line, stiff_slices["Reference"], color="k", linewidth=2.0, label="Fine-dt reference")
        for key, col, ls in [
            (next(k for k in stiff_slices if k.startswith("Explicit")), "tab:blue", ":"),
            (next(k for k in stiff_slices if "CN" in k and ("6.0x" in k or "6.1x" in k or "5.9x" in k)), "tab:green", "--"),
            (next(k for k in stiff_slices if "Newmark" in k and ("6.0x" in k or "6.1x" in k or "5.9x" in k)), "tab:red", "-."),
        ]:
            ax2.plot(x_line, stiff_slices[key], color=col, linestyle=ls, linewidth=1.7, label=key)
        ax2.set_xlabel("x along centerline y = 0.5")
        ax2.set_ylabel("u(t = 1.25, x, 0.5)")
        ax2.set_title("Stiff Mesh Centerline Waveform (6x dt_crit)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.3, loc="upper left")

        fig.suptitle(
            "2D Acoustic-Lens Boundary Source (Exact Mass M): Work-Precision & Waveform Accuracy",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Part 4: 3D Tetrahedral Scaling (direct vs. cg, Exact Mass M)
# ---------------------------------------------------------------------------


def run_part4_3d_scaling(output_dir: Path, comm: MPI.Comm) -> Path:
    """Benchmark 3D tetrahedral meshes (N = 8..24) comparing direct vs. CG for exact mass."""
    ns = [8, 12, 16, 20, 24]
    t_end = 0.5
    omega = math.sqrt(3.0) * math.pi

    configs: list[tuple[str, float, float]] = [
        ("Exp beta=0.0 (0.85x dt_c)", 0.0, 0.85),
        ("Imp beta=0.25 (3.0x dt_c)", 0.25, 3.0),
        ("Imp beta=0.5 (3.0x dt_c)", 0.5, 3.0),
    ]

    records: dict[tuple[str, str], list[dict[str, float]]] = {
        (ls, label): [] for ls in ("direct", "cg") for label, _, _ in configs
    }
    ndofs_list: list[int] = []

    if comm.rank == 0:
        print()
        print("=" * 108)
        print("PART 4: 3D Tetrahedral Standing-Wave Scaling (Exact Mass M, Direct Cholesky vs. CG+BoomerAMG)")
        print("=" * 108)

    for n in ns:
        mesh = create_uniform_mesh(dim=3, n=n, comm=comm)
        x = ufl.SpatialCoordinate(mesh)
        problem = WaveProblem(
            mesh=mesh,
            c=1.0,
            u0=lambda pts: np.cos(np.pi * pts[0]) * np.cos(np.pi * pts[1]) * np.cos(np.pi * pts[2]),
            v0=0.0,
            F=None,
            f=None,
        )
        dt_crit, ndofs = probe_dt_crit_exact(problem, degree=1)
        ndofs_list.append(ndofs)

        if comm.rank == 0:
            print(f"\n--- 3D Mesh N = {n} ({ndofs} DOFs), dt_crit(Exact M) = {dt_crit:.6f} ---")
            print(
                f"{'LinSolv':<7} | {'Scheme':<26} | {'Steps':>5} | {'It':>3} | "
                f"{'Setup':>7} | {'Solve':>7} | {'Total':>7} | {'ms/st':>6} | {'L2 err':>9}"
            )
            print("-" * 108)

        for ls in ("direct", "cg"):
            for label, beta, mult in configs:
                n_steps = max(4, int(round(t_end / (mult * dt_crit))))
                dt = t_end / n_steps
                tc = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
                sc = SolverConfig(
                    degree=1, mass_lumping=False, linear_solver=ls, record_every=0, check_cfl=False
                )
                hist, u_fin, _, last_it = run_timed(problem, tc, sc, warmup_assemble=True)
                u_ex = (
                    math.cos(omega * hist.final_time)
                    * ufl.cos(math.pi * x[0])
                    * ufl.cos(math.pi * x[1])
                    * ufl.cos(math.pi * x[2])
                )
                errs = compute_errors(u_fin, u_ex)
                total_s = hist.setup_time + hist.solve_time
                ms_step = 1000.0 * hist.solve_time / n_steps
                records[(ls, label)].append(
                    {
                        "n": float(n),
                        "ndofs": float(ndofs),
                        "n_steps": float(n_steps),
                        "iters": float(last_it),
                        "setup_s": hist.setup_time,
                        "solve_s": hist.solve_time,
                        "total_s": total_s,
                        "ms_step": ms_step,
                        "l2": errs.l2_error,
                        "h1": errs.h1_semi_error,
                    }
                )
                if comm.rank == 0:
                    print(
                        f"{ls:<7} | {label:<26} | {n_steps:5d} | {last_it:3d} | "
                        f"{hist.setup_time:6.3f}s | {hist.solve_time:6.3f}s | "
                        f"{total_s:6.3f}s | {ms_step:6.2f} | {errs.l2_error:9.3e}"
                    )

    out_path = output_dir / "exact_mass_3d_scaling_direct_vs_cg.png"
    if comm.rank == 0:
        dofs_arr = np.asarray(ndofs_list, dtype=np.float64)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)

        colors = {
            "Exp beta=0.0 (0.85x dt_c)": ("tab:blue", "o"),
            "Imp beta=0.25 (3.0x dt_c)": ("tab:green", "s"),
            "Imp beta=0.5 (3.0x dt_c)": ("tab:red", "^"),
        }

        for label, (col, m) in colors.items():
            ax0.loglog(
                dofs_arr,
                [r["total_s"] for r in records[("direct", label)]],
                color=col, marker=m, linestyle="-", linewidth=1.9, label=f"direct: {label}",
            )
            ax0.loglog(
                dofs_arr,
                [r["total_s"] for r in records[("cg", label)]],
                color=col, marker=m, linestyle="--", linewidth=1.7, label=f"cg: {label}",
            )
        ax0.set_xlabel("3D Global DOFs")
        ax0.set_ylabel("Total wall-clock time (s)")
        ax0.set_title("3D Runtime Scaling: Direct Cholesky vs. CG+BoomerAMG")
        ax0.grid(True, which="both", alpha=0.3)
        ax0.legend(fontsize=8.0, loc="upper left")

        for label, (col, m) in colors.items():
            ax1.loglog(
                dofs_arr,
                [r["l2"] for r in records[("direct", label)]],
                color=col, marker=m, linestyle="-", linewidth=2.0, label=label,
            )
        ref_l2 = records[("direct", "Exp beta=0.0 (0.85x dt_c)")][0]["l2"] * (dofs_arr / dofs_arr[0]) ** (-2.0 / 3.0) * 0.7
        ax1.loglog(dofs_arr, ref_l2, color="k", linestyle=":", linewidth=1.3, label="O(DOFs^-2/3) = O(h^2)")
        ax1.set_xlabel("3D Global DOFs")
        ax1.set_ylabel("L2 error at t = 0.5")
        ax1.set_title("3D Standing-Wave L2 Accuracy")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=8.3, loc="lower left")

        fig.suptitle(
            "3D Tetrahedral Exact-Mass Comparison: Explicit vs. Implicit (Direct & Iterative CG)",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare explicit vs. implicit time steppers with the exact mass matrix."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated comparison figures (default: outputs/).",
    )
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    paths = [
        run_part1_mms_work_precision(args.output_dir, comm),
        run_part2_2d_scaling(args.output_dir, comm),
        run_part3_2d_lens_adapted_vs_stiff(args.output_dir, comm),
        run_part4_3d_scaling(args.output_dir, comm),
    ]

    if comm.rank == 0:
        print("\nSaved comparison figures:")
        for p in paths:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
