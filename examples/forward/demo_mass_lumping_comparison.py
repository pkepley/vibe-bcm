"""Demo comparing exact (consistent) mass vs. row-sum lumped mass solutions.

This script runs three complementary comparisons between consistent (exact) mass
``M`` and CG1 row-sum lumped mass ``M_L`` across implicit Newmark (beta = 1/2)
and explicit central difference (beta = 0) time integration:

1. 1D traveling wave packet dispersion benchmark against the closed-form
   d'Alembert analytical solution, illustrating consistent-mass phase lead vs.
   lumped-mass phase lag and O(h^2) convergence under mesh refinement.
2. 2D variable-speed Method of Manufactured Solutions (MMS) convergence and
   explicit stability study (L2/H1 errors, convergence rates, critical timestep
   dt_crit, and solve times).
3. 2D variable-speed acoustic-lens boundary-source propagation with side-by-side
   field snapshots, pointwise difference maps (u_lumped - u_exact), centerline
   waveform slices, error-over-time diagnostics, and a 3-panel comparison GIF.

All visual artifacts are written headless (no ParaView required) to ``outputs/``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from dolfinx import fem
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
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
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import UFLTimeExpression, WaveProblem
from wave_solver.visualization import evaluate_on_points


# ---------------------------------------------------------------------------
# Shared helper utilities
# ---------------------------------------------------------------------------


def run_solver(
    problem: WaveProblem,
    time_cfg: TimeStepperConfig,
    solver_cfg: SolverConfig,
) -> tuple[SolutionHistory, fem.Function, fem.FunctionSpace]:
    """Assemble and solve a WaveProblem, returning history, final u copy, and V."""
    with WaveSolver(problem=problem, time_config=time_cfg, solver_config=solver_cfg) as solver:
        history = solver.solve()
        V = solver.V
        u_final = fem.Function(V, name="u_final")
        u_final.x.array[:] = solver.u.x.array[:]
        u_final.x.scatter_forward()
    return history, u_final, V


def probe_explicit_dt_crit(problem: WaveProblem, mass_lumping: bool) -> float:
    """Measure the exact generalized-eigenvalue explicit dt_crit via power iteration."""
    with WaveSolver(
        problem=problem,
        time_config=TimeStepperConfig.central_difference(dt=1e-9, t_end=1e-9, n_steps=1),
        solver_config=SolverConfig(
            degree=1,
            mass_lumping=mass_lumping,
            check_cfl=True,
            cfl_power_iters=80,
            record_every=0,
        ),
    ) as solver:
        solver.assemble()
        assert solver.dt_crit is not None
        return float(solver.dt_crit)


def compute_l2_diff(
    V: fem.FunctionSpace,
    u_a: np.ndarray,
    u_b: np.ndarray,
) -> tuple[float, float]:
    """Return (abs_l2_diff, rel_l2_diff) between two CG DOF arrays on space V."""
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


def cg1_triangulation(mesh: Any, V: fem.FunctionSpace) -> mtri.Triangulation:
    """Build a Matplotlib triangulation aligned with CG1 DOF ordering."""
    n_cells = mesh.topology.index_map(2).size_local
    dof_coords = V.tabulate_dof_coordinates()
    triangles = np.asarray(V.dofmap.list[:n_cells], dtype=np.int32).reshape(n_cells, 3)
    return mtri.Triangulation(dof_coords[:, 0], dof_coords[:, 1], triangles)


# ---------------------------------------------------------------------------
# Experiment 1: 1D traveling wave packet dispersion (vs. exact d'Alembert)
# ---------------------------------------------------------------------------


def run_1d_dispersion_study(output_dir: Path, comm: MPI.Comm) -> Path:
    """Compare exact vs. lumped mass phase dispersion on a 1D right-going pulse."""
    length = 4.0
    c_val = 1.0
    x0 = 0.65
    sigma = 0.075
    k0 = 18.0  # modulated Gaussian wave packet -> clear dispersion signature
    t_end = 2.4

    def u_exact_np(x_arr: np.ndarray, t: float) -> np.ndarray:
        xi = x_arr - x0 - c_val * t
        return np.exp(-0.5 * (xi / sigma) ** 2) * np.cos(k0 * xi)

    def u0_fn(x: np.ndarray) -> np.ndarray:
        return u_exact_np(x[0], 0.0)

    def v0_fn(x: np.ndarray) -> np.ndarray:
        # Right-going wave u(t, x) = g(x - x0 - c*t) => u_t(0, x) = -c * g'(x - x0)
        xi = x[0] - x0
        env = np.exp(-0.5 * (xi / sigma) ** 2)
        g_prime = env * (-(xi / (sigma**2)) * np.cos(k0 * xi) - k0 * np.sin(k0 * xi))
        return -c_val * g_prime

    def u_exact_ufl(mesh: Any, t: float) -> Any:
        x = ufl.SpatialCoordinate(mesh)
        xi = x[0] - x0 - c_val * t
        return ufl.exp(-0.5 * (xi / sigma) ** 2) * ufl.cos(k0 * xi)

    # Coarse mesh (visible dispersion) and refined mesh (rapid convergence)
    meshes_n = [120, 240]
    dt = 0.002  # Small dt so temporal error is negligible vs. spatial mass dispersion
    n_steps = round(t_end / dt)

    data: dict[int, dict[str, Any]] = {}

    if comm.rank == 0:
        print("=" * 84)
        print("PART 1: 1D Traveling Wave-Packet Dispersion (Exact Mass vs. Lumped Mass)")
        print("=" * 84)
        print(
            f"Domain [0, {length}], c = {c_val}, modulated Gaussian packet "
            f"(sigma={sigma}, k0={k0}), t_end = {t_end}, dt = {dt}"
        )
        print(
            f"{'Mesh N':>7} | {'h':>8} | {'Mass':<10} | {'L2 error':>10} | "
            f"{'Rel L2':>9} | {'Peak x':>8} | {'Phase shift':>11}"
        )
        print("-" * 84)

    x_peak_exact = x0 + c_val * t_end
    for n_cells in meshes_n:
        mesh = create_uniform_mesh(dim=1, n=n_cells, bounds=((0.0,), (length,)), comm=comm)
        h = length / n_cells
        problem = WaveProblem(mesh=mesh, c=c_val, u0=u0_fn, v0=v0_fn)
        time_cfg = TimeStepperConfig.newmark_half(dt=dt, t_end=t_end, n_steps=n_steps)

        entry: dict[str, Any] = {"h": h}
        for lumped, key, label in [(False, "exact", "Exact M"), (True, "lumped", "Lumped M_L")]:
            solver_cfg = SolverConfig(degree=1, mass_lumping=lumped, record_every=0)
            _, u_fin, V = run_solver(problem, time_cfg, solver_cfg)
            errs = compute_errors(u_fin, u_exact_ufl(mesh, t_end))

            n_dofs = V.dofmap.index_map.size_local
            x_dofs = np.asarray(V.tabulate_dof_coordinates()[:n_dofs, 0], dtype=np.float64)
            order = np.argsort(x_dofs)
            xs = x_dofs[order]
            us = np.asarray(np.real(u_fin.x.array[:n_dofs]), dtype=np.float64)[order]

            # Parabolic interpolation around discrete maximum to estimate packet peak position
            i_max = int(np.argmax(us))
            if 0 < i_max < len(xs) - 1:
                x_l, x_m, x_r = xs[i_max - 1], xs[i_max], xs[i_max + 1]
                y_l, y_m, y_r = us[i_max - 1], us[i_max], us[i_max + 1]
                denom = y_l - 2.0 * y_m + y_r
                delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-15 else 0.0
                x_peak = x_m + delta * (x_r - x_l) * 0.5
            else:
                x_peak = float(xs[i_max])

            phase_shift = x_peak - x_peak_exact
            entry[key] = {
                "x": xs,
                "u": us,
                "l2": errs.l2_error,
                "rel_l2": errs.l2_rel_error,
                "x_peak": x_peak,
                "phase_shift": phase_shift,
            }

            if comm.rank == 0:
                print(
                    f"{n_cells:7d} | {h:8.5f} | {label:<10} | {errs.l2_error:10.3e} | "
                    f"{errs.l2_rel_error:9.3e} | {x_peak:8.4f} | {phase_shift:+11.4f}"
                )
        data[n_cells] = entry

    out_path = output_dir / "mass_lumping_dispersion_1d.png"
    if comm.rank == 0:
        x_fine = np.linspace(0.0, length, 2000)
        u_ana = u_exact_np(x_fine, t_end)

        fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

        for col, n_cells in enumerate(meshes_n):
            entry = data[n_cells]
            h = entry["h"]
            ex = entry["exact"]
            lu = entry["lumped"]

            # Top row: zoomed wave packet showing phase lead (exact M) vs phase lag (lumped M)
            ax_top = axes[0, col]
            ax_top.plot(x_fine, u_ana, color="k", linewidth=2.0, label="Analytical (d'Alembert)")
            ax_top.plot(
                ex["x"],
                ex["u"],
                color="tab:blue",
                linestyle="--",
                linewidth=1.8,
                label=f"Exact M (shift {ex['phase_shift']:+.4f})",
            )
            ax_top.plot(
                lu["x"],
                lu["u"],
                color="tab:red",
                linestyle="-.",
                linewidth=1.8,
                label=f"Lumped M_L (shift {lu['phase_shift']:+.4f})",
            )
            ax_top.axvline(x_peak_exact, color="0.5", linestyle=":", linewidth=1.0)
            ax_top.set_xlim(x_peak_exact - 0.55, x_peak_exact + 0.45)
            ax_top.set_ylim(-1.15, 1.25)
            ax_top.set_title(f"N = {n_cells} (h = {h:.4f}) — Packet at t = {t_end}")
            ax_top.set_xlabel("x")
            ax_top.set_ylabel("u(t, x)")
            ax_top.grid(True, alpha=0.3)
            ax_top.legend(loc="upper left", fontsize=8.5)

            # Bottom row: pointwise error u_num - u_analytical
            ax_bot = axes[1, col]
            err_ex = ex["u"] - u_exact_np(ex["x"], t_end)
            err_lu = lu["u"] - u_exact_np(lu["x"], t_end)
            ax_bot.plot(
                ex["x"],
                err_ex,
                color="tab:blue",
                linewidth=1.5,
                label=f"Exact M error (L2 = {ex['l2']:.3e})",
            )
            ax_bot.plot(
                lu["x"],
                err_lu,
                color="tab:red",
                linewidth=1.5,
                label=f"Lumped M_L error (L2 = {lu['l2']:.3e})",
            )
            ax_bot.axhline(0.0, color="0.4", linewidth=0.9)
            ax_bot.set_xlim(x_peak_exact - 0.85, x_peak_exact + 0.55)
            ax_bot.set_title(f"Pointwise error u_num - u_analytical (N = {n_cells})")
            ax_bot.set_xlabel("x")
            ax_bot.set_ylabel("Error")
            ax_bot.grid(True, alpha=0.3)
            ax_bot.legend(loc="upper left", fontsize=8.5)

        fig.suptitle(
            "1D FEM Wave Dispersion: Consistent Mass (Phase Lead) vs. Lumped Mass (Phase Lag)",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Experiment 2: 2D variable-speed MMS convergence & explicit stability study
# ---------------------------------------------------------------------------


def run_2d_mms_convergence_study(output_dir: Path, comm: MPI.Comm) -> Path:
    """Compare exact vs. lumped mass accuracy, EOC, dt_crit, and speed on 2D MMS."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(2.0 * t + 0.3)
            * ufl.sin(2.0 * x[0] + 0.5)
            * ufl.cos(1.5 * x[1] - 0.2)
        ),
        c_fn=lambda x: 1.0 + 0.4 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
    )

    ns = [8, 16, 32, 64]
    hs = [1.0 / n for n in ns]
    t_end = 0.4

    schemes: list[tuple[str, float, bool]] = [
        ("Implicit (beta=0.5, Exact M)", 0.5, False),
        ("Implicit (beta=0.5, Lumped M_L)", 0.5, True),
        ("Explicit (beta=0.0, Exact M)", 0.0, False),
        ("Explicit (beta=0.0, Lumped M_L)", 0.0, True),
    ]

    records: dict[str, dict[str, list[float]]] = {
        label: {"l2": [], "h1": [], "solve_s": [], "setup_s": [], "dt": [], "dt_crit": []}
        for label, _, _ in schemes
    }

    if comm.rank == 0:
        print()
        print("=" * 84)
        print("PART 2: 2D Variable-Speed MMS Convergence & Explicit Stability Study")
        print("=" * 84)

    for n in ns:
        mesh = create_uniform_mesh(dim=2, n=n, comm=comm)
        problem = mms.build_problem(mesh)

        # Measure exact generalized-eigenvalue critical timesteps for both mass matrices
        dt_crit_exact = probe_explicit_dt_crit(problem, mass_lumping=False)
        dt_crit_lumped = probe_explicit_dt_crit(problem, mass_lumping=True)

        for label, beta, mass_lumping in schemes:
            if beta > 0.0:
                n_steps = 2 * n
                dt = t_end / n_steps
                dt_crit_val = float("nan")
            else:
                dt_crit_val = dt_crit_lumped if mass_lumping else dt_crit_exact
                dt_target = 0.80 * dt_crit_val
                n_steps = max(4, int(math.ceil(t_end / dt_target)))
                dt = t_end / n_steps

            time_cfg = TimeStepperConfig(
                dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps
            )
            solver_cfg = SolverConfig(
                degree=1,
                mass_lumping=mass_lumping,
                record_every=0,
                check_cfl=False,  # dt_crit already measured above
            )
            hist, u_fin, _ = run_solver(problem, time_cfg, solver_cfg)
            errs = compute_errors(u_fin, mms.exact_ufl(mesh, hist.final_time))

            rec = records[label]
            rec["l2"].append(errs.l2_error)
            rec["h1"].append(errs.h1_semi_error)
            rec["solve_s"].append(hist.solve_time)
            rec["setup_s"].append(hist.setup_time)
            rec["dt"].append(dt)
            rec["dt_crit"].append(dt_crit_val)

    if comm.rank == 0:
        print(
            f"{'Scheme':<32} | {'N':>3} | {'L2 err':>9} | {'L2 EOC':>6} | "
            f"{'H1 err':>9} | {'H1 EOC':>6} | {'Solve(s)':>8}"
        )
        print("-" * 84)
        for label, _, _ in schemes:
            rec = records[label]
            l2_rates = compute_convergence_rates(hs, rec["l2"])
            h1_rates = compute_convergence_rates(hs, rec["h1"])
            for i, n in enumerate(ns):
                r_l2 = f"{l2_rates[i - 1]:6.2f}" if i > 0 else "   ---"
                r_h1 = f"{h1_rates[i - 1]:6.2f}" if i > 0 else "   ---"
                print(
                    f"{label if i == 0 else '':<32} | {n:3d} | {rec['l2'][i]:9.3e} | {r_l2} | "
                    f"{rec['h1'][i]:9.3e} | {r_h1} | {rec['solve_s'][i]:8.4f}"
                )
            print("-" * 84)

        ex_crit = records["Explicit (beta=0.0, Exact M)"]["dt_crit"]
        lu_crit = records["Explicit (beta=0.0, Lumped M_L)"]["dt_crit"]
        print("Explicit CFL stability limit comparison (dt_crit = 2 / sqrt(lambda_max(M^{-1} K))):")
        for n, ce, cl in zip(ns, ex_crit, lu_crit, strict=True):
            print(
                f"  N = {n:2d}: dt_crit(Exact M) = {ce:.6f}, "
                f"dt_crit(Lumped M_L) = {cl:.6f}  ->  {cl / ce:.2f}x larger timestep with lumping"
            )

    out_path = output_dir / "mass_lumping_convergence_2d.png"
    if comm.rank == 0:
        h_arr = np.asarray(hs, dtype=np.float64)
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

        styles = {
            "Implicit (beta=0.5, Exact M)": ("tab:blue", "o", "-"),
            "Implicit (beta=0.5, Lumped M_L)": ("tab:red", "s", "--"),
            "Explicit (beta=0.0, Exact M)": ("tab:cyan", "^", ":"),
            "Explicit (beta=0.0, Lumped M_L)": ("tab:orange", "D", "-."),
        }

        # Panel 1: L2 convergence
        ax0 = axes[0]
        for label, _, _ in schemes:
            c, m, ls = styles[label]
            ax0.loglog(h_arr, records[label]["l2"], color=c, marker=m, linestyle=ls, linewidth=1.8, label=label)
        ref_l2 = records["Implicit (beta=0.5, Exact M)"]["l2"][0] * (h_arr / h_arr[0]) ** 2 * 0.6
        ax0.loglog(h_arr, ref_l2, color="k", linestyle=":", linewidth=1.3, label="O(h^2) reference")
        ax0.set_xticks(h_arr)
        ax0.set_xticklabels([f"1/{n}" for n in ns])
        ax0.minorticks_off()
        ax0.invert_xaxis()
        ax0.set_xlabel("Mesh size h = 1/N")
        ax0.set_ylabel("L2 error at t = 0.4")
        ax0.set_title("L2 Error Convergence")
        ax0.grid(True, which="both", alpha=0.3)
        ax0.legend(fontsize=7.8, loc="lower left")

        # Panel 2: H1 semi-norm convergence
        ax1 = axes[1]
        for label, _, _ in schemes:
            c, m, ls = styles[label]
            ax1.loglog(h_arr, records[label]["h1"], color=c, marker=m, linestyle=ls, linewidth=1.8, label=label)
        ref_h1 = records["Implicit (beta=0.5, Exact M)"]["h1"][0] * (h_arr / h_arr[0]) * 0.7
        ax1.loglog(h_arr, ref_h1, color="k", linestyle=":", linewidth=1.3, label="O(h) reference")
        ax1.set_xticks(h_arr)
        ax1.set_xticklabels([f"1/{n}" for n in ns])
        ax1.minorticks_off()
        ax1.invert_xaxis()
        ax1.set_xlabel("Mesh size h = 1/N")
        ax1.set_ylabel("H1 semi-error at t = 0.4")
        ax1.set_title("H1 Semi-Error Convergence")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=7.8, loc="lower left")

        # Panel 3: Explicit dt_crit & finest-mesh solve time comparison
        ax2 = axes[2]
        x_pos = np.arange(len(ns))
        width = 0.36
        ex_crit_arr = np.asarray(records["Explicit (beta=0.0, Exact M)"]["dt_crit"])
        lu_crit_arr = np.asarray(records["Explicit (beta=0.0, Lumped M_L)"]["dt_crit"])
        bars1 = ax2.bar(x_pos - width / 2, ex_crit_arr * 1e3, width, color="tab:blue", alpha=0.85, label="Exact M")
        bars2 = ax2.bar(x_pos + width / 2, lu_crit_arr * 1e3, width, color="tab:red", alpha=0.85, label="Lumped M_L")
        for _b1, b2, ce, cl in zip(bars1, bars2, ex_crit_arr, lu_crit_arr, strict=True):
            ax2.text(
                b2.get_x() + b2.get_width() / 2.0,
                b2.get_height() * 1.03,
                f"{cl / ce:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="tab:red",
            )
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([f"N={n}" for n in ns])
        ax2.set_ylabel("Explicit critical dt_crit (ms)")
        ax2.set_title("Explicit Stability Limit dt_crit")
        ax2.set_ylim(0.0, float(np.max(lu_crit_arr * 1e3)) * 1.22)
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8.5)

        fig.suptitle(
            "2D Variable-Speed MMS: Both Exact & Lumped Mass Achieve O(h^2) L2 / O(h) H1",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Experiment 3: 2D variable-speed acoustic-lens boundary-source comparison
# ---------------------------------------------------------------------------


def c_lens(x: np.ndarray) -> np.ndarray:
    """Variable wave speed: background 2.0 with a localized slow circular lens (min 0.7)."""
    r2 = (x[0] - 1.0) ** 2 + (x[1] - 0.5) ** 2
    return 2.0 - 1.3 * np.exp(-r2 / (2.0 * 0.18**2))


def make_ricker_boundary_pulse(
    f0: float = 3.0,
    t0: float = 0.30,
    y_center: float = 0.5,
    sigma_y: float = 0.12,
    amplitude: float = 5.0,
) -> UFLTimeExpression:
    """Ricker wavelet in time multiplied by a Gaussian window in y on the left edge."""

    def _expr(t: fem.Constant, x: Any) -> Any:
        tau = t - t0
        a = math.pi * f0 * tau
        ricker = (1.0 - 2.0 * a * a) * ufl.exp(-a * a)
        spatial = ufl.exp(-((x[1] - y_center) ** 2) / (2.0 * sigma_y**2))
        return amplitude * ricker * spatial

    return UFLTimeExpression(_expr)


def run_2d_lens_comparison(
    output_dir: Path,
    comm: MPI.Comm,
    make_gif: bool = True,
) -> list[Path]:
    """Side-by-side 2D slow-lens wave propagation comparing Exact M vs. Lumped M_L."""
    bundle = create_adapted_rectangle_2d(
        x0=0.0,
        y0=0.0,
        lx=2.0,
        ly=1.0,
        c_func=c_lens,
        h_scale=0.025,
        h_min=0.012,
        h_max=0.08,
        comm=comm,
    )
    mesh = bundle.mesh
    n_cells = mesh.topology.index_map(2).size_local

    pulse = make_ricker_boundary_pulse(f0=3.0, t0=0.30, y_center=0.5, sigma_y=0.12, amplitude=5.0)
    problem = WaveProblem(
        mesh=mesh,
        c=c_lens,
        u0=0.0,
        v0=0.0,
        F=None,
        f={4: pulse},
        facet_tags=bundle.facet_tags,
    )

    t_end = 1.25
    dt_imp = 0.005  # 250 steps

    # Measure exact critical explicit timesteps for Exact M and Lumped M_L
    dt_crit_exact = probe_explicit_dt_crit(problem, mass_lumping=False)
    dt_crit_lumped = probe_explicit_dt_crit(problem, mass_lumping=True)

    n_steps_exp_exact = max(1, int(math.ceil(t_end / (0.75 * dt_crit_exact))))
    dt_exp_exact = t_end / n_steps_exp_exact

    n_steps_exp_lumped = max(1, int(math.ceil(t_end / (0.75 * dt_crit_lumped))))
    dt_exp_lumped = t_end / n_steps_exp_lumped

    configs: list[tuple[str, TimeStepperConfig, SolverConfig]] = [
        (
            "Implicit Newmark (beta=0.5, Exact M)",
            TimeStepperConfig.newmark_half(dt=dt_imp, t_end=t_end),
            SolverConfig(degree=1, mass_lumping=False, record_every=2, compute_energy=True),
        ),
        (
            "Implicit Newmark (beta=0.5, Lumped M_L)",
            TimeStepperConfig.newmark_half(dt=dt_imp, t_end=t_end),
            SolverConfig(degree=1, mass_lumping=True, record_every=2, compute_energy=True),
        ),
        (
            "Explicit Central Diff (beta=0.0, Exact M)",
            TimeStepperConfig.central_difference(
                dt=dt_exp_exact, t_end=t_end, n_steps=n_steps_exp_exact
            ),
            SolverConfig(
                degree=1,
                mass_lumping=False,
                record_every=max(1, n_steps_exp_exact // 125),
                compute_energy=True,
                check_cfl=False,
            ),
        ),
        (
            "Explicit Central Diff (beta=0.0, Lumped M_L)",
            TimeStepperConfig.central_difference(
                dt=dt_exp_lumped, t_end=t_end, n_steps=n_steps_exp_lumped
            ),
            SolverConfig(
                degree=1,
                mass_lumping=True,
                record_every=max(1, n_steps_exp_lumped // 125),
                compute_energy=True,
                check_cfl=False,
            ),
        ),
    ]

    histories: dict[str, SolutionHistory] = {}
    u_finals: dict[str, fem.Function] = {}
    V_ref: fem.FunctionSpace | None = None

    for label, time_cfg, solver_cfg in configs:
        hist, u_fin, V = run_solver(problem, time_cfg, solver_cfg)
        histories[label] = hist
        u_finals[label] = u_fin
        V_ref = V

    assert V_ref is not None

    imp_exact_key = "Implicit Newmark (beta=0.5, Exact M)"
    imp_lumped_key = "Implicit Newmark (beta=0.5, Lumped M_L)"
    exp_exact_key = "Explicit Central Diff (beta=0.0, Exact M)"
    exp_lumped_key = "Explicit Central Diff (beta=0.0, Lumped M_L)"

    ref_final = histories[imp_exact_key].final_u

    if comm.rank == 0:
        print()
        print("=" * 84)
        print("PART 3: 2D Variable-Speed Acoustic-Lens Propagation (Exact M vs. Lumped M_L)")
        print("=" * 84)
        print(
            f"Adapted mesh: {n_cells} triangles | "
            f"Explicit dt_crit: Exact M = {dt_crit_exact:.6f}, "
            f"Lumped M_L = {dt_crit_lumped:.6f} ({dt_crit_lumped / dt_crit_exact:.2f}x larger)"
        )
        print("-" * 84)
        header = (
            f"{'Configuration':<44} | {'Steps':>5} | {'dt':>7} | "
            f"{'Setup':>6} | {'Solve':>6} | {'Rel L2':>8}"
        )
        print(header)
        print("-" * len(header))
        for label, _, _ in configs:
            h = histories[label]
            _, rel_err = compute_l2_diff(V_ref, h.final_u, ref_final)
            print(
                f"{label:<44} | {h.n_steps:5d} | {h.dt:7.5f} | "
                f"{h.setup_time:5.3f}s | {h.solve_time:5.3f}s | {rel_err:8.3e}"
            )
        exp_speedup = histories[exp_exact_key].solve_time / max(
            histories[exp_lumped_key].solve_time, 1e-9
        )
        print(
            f"(Rel L2 measured at t = {t_end:.2f} vs. '{imp_exact_key}'; "
            f"explicit lumped solve speedup vs. explicit exact M: {exp_speedup:.1f}x)"
        )
        print("=" * 84)

    # ------------------------------------------------------------------
    # Compute L2 difference time series between Implicit Exact M & Lumped M_L
    # ------------------------------------------------------------------
    hist_ex = histories[imp_exact_key]
    hist_lu = histories[imp_lumped_key]
    times = hist_ex.times
    abs_diffs = np.zeros(len(times), dtype=np.float64)
    rel_diffs = np.zeros(len(times), dtype=np.float64)
    for k in range(len(times)):
        a_err, r_err = compute_l2_diff(V_ref, hist_lu.u_snapshots[k], hist_ex.u_snapshots[k])
        abs_diffs[k] = a_err
        rel_diffs[k] = r_err

    # ------------------------------------------------------------------
    # Evaluate 1D centerline slice along y = 0.5 at t = t_end for all 4 runs
    # ------------------------------------------------------------------
    x_line = np.linspace(0.0, 2.0, 400)
    pts_line = np.column_stack([x_line, np.full_like(x_line, 0.5), np.zeros_like(x_line)])
    slices = {label: evaluate_on_points(mesh, u_finals[label], pts_line) for label, _, _ in configs}

    saved_paths: list[Path] = []

    if comm.rank == 0:
        tri = cg1_triangulation(mesh, V_ref)
        n_verts = tri.x.shape[0]

        # ---- Figure A: 3-row x 4-col side-by-side 2D snapshots + difference ----
        target_times = [0.45, 0.70, 0.95, 1.25]
        snap_indices = [int(np.argmin(np.abs(times - tt))) for tt in target_times]

        ex_frames = [hist_ex.u_snapshots[i, :n_verts] for i in snap_indices]
        lu_frames = [hist_lu.u_snapshots[i, :n_verts] for i in snap_indices]
        diff_frames = [lu - ex for ex, lu in zip(ex_frames, lu_frames, strict=True)]

        vmax_u = float(max(np.max(np.abs(f)) for f in ex_frames + lu_frames))
        vmax_d = float(max(np.max(np.abs(f)) for f in diff_frames))
        vmax_u = max(vmax_u, 1e-12)
        vmax_d = max(vmax_d, 1e-12)

        fig_fields, axes = plt.subplots(
            3, 4, figsize=(14.5, 6.8), constrained_layout=True, sharex=True, sharey=True
        )
        row_labels = [
            "Exact Mass (M)",
            "Lumped Mass (M_L)",
            "Difference (u_lumped - u_exact)",
        ]
        # Draw dashed circle indicating the slow acoustic lens (1.0, 0.5), r = 0.25
        theta = np.linspace(0.0, 2.0 * math.pi, 100)
        lens_x = 1.0 + 0.25 * np.cos(theta)
        lens_y = 0.5 + 0.25 * np.sin(theta)

        tpc_u = None
        tpc_d = None
        for col, (idx, u_ex, u_lu, u_df) in enumerate(
            zip(snap_indices, ex_frames, lu_frames, diff_frames, strict=True)
        ):
            t_val = float(times[idx])
            for row, (vals, clim, cmap) in enumerate(
                [
                    (u_ex, vmax_u, "RdBu_r"),
                    (u_lu, vmax_u, "RdBu_r"),
                    (u_df, vmax_d, "PiYG"),
                ]
            ):
                ax = axes[row, col]
                tpc = ax.tripcolor(tri, vals, shading="gouraud", cmap=cmap, vmin=-clim, vmax=clim)
                ax.plot(lens_x, lens_y, color="k", linestyle="--", linewidth=0.8, alpha=0.55)
                ax.set_aspect("equal")
                if row == 0:
                    ax.set_title(f"t = {t_val:.2f}", fontsize=10.5)
                    tpc_u = tpc
                elif row == 2:
                    ax.set_xlabel("x")
                    tpc_d = tpc
                if col == 0:
                    ax.set_ylabel(f"{row_labels[row]}\ny", fontsize=9.0)

        assert tpc_u is not None and tpc_d is not None
        fig_fields.colorbar(tpc_u, ax=axes[:2, :].ravel().tolist(), shrink=0.9, pad=0.015, label="u")
        fig_fields.colorbar(
            tpc_d,
            ax=axes[2, :].ravel().tolist(),
            shrink=0.9,
            pad=0.015,
            label="u_lumped - u_exact",
        )
        fig_fields.suptitle(
            "2D Variable-Speed Wave Field (Implicit Newmark beta = 1/2): Exact vs. Lumped Mass",
            fontsize=13,
            fontweight="bold",
        )
        fields_path = output_dir / "mass_lumping_fields_2d.png"
        fig_fields.savefig(fields_path, dpi=150, bbox_inches="tight")
        plt.close(fig_fields)
        saved_paths.append(fields_path)

        # ---- Figure B: Centerline slice + L2 difference & energy diagnostics ----
        fig_diag, (ax_slice, ax_err) = plt.subplots(
            1, 2, figsize=(13.2, 4.6), constrained_layout=True
        )

        # Left panel: centerline slice y = 0.5 at t = t_end
        ax_slice.axvspan(1.0 - 0.25, 1.0 + 0.25, color="0.90", alpha=0.7, label="Slow lens region")
        ax_slice.plot(
            x_line,
            slices[imp_exact_key],
            color="tab:blue",
            linewidth=2.2,
            label="Implicit Exact M",
        )
        ax_slice.plot(
            x_line,
            slices[imp_lumped_key],
            color="tab:red",
            linestyle="--",
            linewidth=2.0,
            label="Implicit Lumped M_L",
        )
        ax_slice.plot(
            x_line,
            slices[exp_exact_key],
            color="tab:cyan",
            linestyle=":",
            linewidth=1.8,
            label="Explicit Exact M",
        )
        ax_slice.plot(
            x_line,
            slices[exp_lumped_key],
            color="tab:orange",
            linestyle="-.",
            linewidth=1.8,
            label="Explicit Lumped M_L",
        )
        ax_slice.set_xlabel("x (along centerline y = 0.5)")
        ax_slice.set_ylabel("u(t_end, x, 0.5)")
        ax_slice.set_title(f"Centerline Waveform Slice at t = {t_end:.2f}")
        ax_slice.grid(True, alpha=0.3)
        ax_slice.legend(fontsize=8.2, loc="best")

        # Right panel: L2 difference over time (twin axis: abs L2 & energy)
        ax_err.plot(
            times,
            abs_diffs,
            color="tab:purple",
            linewidth=2.0,
            label="||u_lumped - u_exact||_L2",
        )
        ax_err.set_xlabel("Time t")
        ax_err.set_ylabel("L2 difference ||u_lumped - u_exact||_L2", color="tab:purple")
        ax_err.tick_params(axis="y", labelcolor="tab:purple")
        ax_err.grid(True, alpha=0.3)

        ax_en = ax_err.twinx()
        assert hist_ex.energies is not None and hist_lu.energies is not None
        l_e1 = ax_en.plot(
            times,
            hist_ex.energies,
            color="tab:blue",
            linestyle="--",
            linewidth=1.5,
            label="Discrete energy (Exact M)",
        )
        l_e2 = ax_en.plot(
            times,
            hist_lu.energies,
            color="tab:red",
            linestyle=":",
            linewidth=1.6,
            label="Discrete energy (Lumped M_L)",
        )
        ax_en.set_ylabel("Discrete mechanical energy E(t)", color="0.25")
        ax_en.set_ylim(0.0, float(max(np.max(hist_ex.energies), np.max(hist_lu.energies))) * 1.18)

        lines = ax_err.get_lines() + l_e1 + l_e2
        ax_err.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=8.2)
        ax_err.set_title("Discrepancy Growth & Discrete Energy (Implicit beta = 1/2)")

        fig_diag.suptitle(
            "2D Quantitative Comparison: Centerline Dispersion, L2 Discrepancy & Energy",
            fontsize=13,
            fontweight="bold",
        )
        diag_path = output_dir / "mass_lumping_diagnostics_2d.png"
        fig_diag.savefig(diag_path, dpi=150, bbox_inches="tight")
        plt.close(fig_diag)
        saved_paths.append(diag_path)

        # ---- Optional Figure C: Side-by-side 3-panel animated GIF ----
        if make_gif:
            gif_path = output_dir / "mass_lumping_comparison_2d.gif"
            n_snaps = len(times)
            frame_ids = np.unique(np.linspace(0, n_snaps - 1, min(80, n_snaps), dtype=int)).tolist()

            ex_anim = [hist_ex.u_snapshots[i, :n_verts] for i in frame_ids]
            lu_anim = [hist_lu.u_snapshots[i, :n_verts] for i in frame_ids]
            df_anim = [lu - ex for ex, lu in zip(ex_anim, lu_anim, strict=True)]
            t_anim = [float(times[i]) for i in frame_ids]

            clim_u = max(float(max(np.max(np.abs(f)) for f in ex_anim + lu_anim)), 1e-12)
            clim_d = max(float(max(np.max(np.abs(f)) for f in df_anim)), 1e-12)

            fig_anim, ax_anim = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)
            tpc0 = ax_anim[0].tripcolor(
                tri, ex_anim[0], shading="gouraud", cmap="RdBu_r", vmin=-clim_u, vmax=clim_u
            )
            tpc1 = ax_anim[1].tripcolor(
                tri, lu_anim[0], shading="gouraud", cmap="RdBu_r", vmin=-clim_u, vmax=clim_u
            )
            tpc2 = ax_anim[2].tripcolor(
                tri, df_anim[0], shading="gouraud", cmap="PiYG", vmin=-clim_d, vmax=clim_d
            )
            titles = ["Exact Mass (M)", "Lumped Mass (M_L)", "Difference (u_lumped - u_exact)"]
            for ax, ttl in zip(ax_anim, titles, strict=True):
                ax.plot(lens_x, lens_y, color="k", linestyle="--", linewidth=0.8, alpha=0.55)
                ax.set_aspect("equal")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_title(ttl)

            fig_anim.colorbar(tpc0, ax=ax_anim[:2].tolist(), shrink=0.8, pad=0.02, label="u")
            fig_anim.colorbar(tpc2, ax=ax_anim[2], shrink=0.8, pad=0.02, label="diff")
            suptitle = fig_anim.suptitle(f"Exact vs. Lumped Mass (t = {t_anim[0]:.3f})", fontsize=12)

            def _update(k: int) -> tuple[Any, ...]:
                tpc0.set_array(ex_anim[k])
                tpc1.set_array(lu_anim[k])
                tpc2.set_array(df_anim[k])
                suptitle.set_text(f"Exact vs. Lumped Mass — Implicit Newmark beta = 1/2 (t = {t_anim[k]:.3f})")
                return (tpc0, tpc1, tpc2, suptitle)

            try:
                anim = FuncAnimation(fig_anim, _update, frames=len(frame_ids), interval=60, blit=False)
                anim.save(str(gif_path), writer=PillowWriter(fps=16), dpi=110)
            finally:
                plt.close(fig_anim)
            saved_paths.append(gif_path)

    return saved_paths


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare exact (consistent) mass vs. lumped mass FEM wave solutions."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for output plots and animation (default: outputs/).",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip generating the side-by-side 2D animated GIF.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comm = MPI.COMM_WORLD
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    saved.append(run_1d_dispersion_study(output_dir, comm))
    saved.append(run_2d_mms_convergence_study(output_dir, comm))
    saved.extend(run_2d_lens_comparison(output_dir, comm, make_gif=not args.no_gif))

    if comm.rank == 0:
        print()
        print("Saved visual artifacts:")
        for p in saved:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
