"""2D variable-speed wave propagation demo with a localized Neumann boundary source.

Demonstrates:
1. Variable-speed adapted triangular meshing (h(x) proportional to c(x)) via Gmsh
   and CFL uniformity improvement compared to a uniform mesh.
2. Pure boundary-source excitation (u0 = 0, v0 = 0, F = 0) with a Ricker-in-time,
   Gaussian-in-y Neumann pulse on the left wall (tag = 4) refracting through a
   localized slow circular acoustic lens.
3. Side-by-side comparison of four Newmark time-stepping / mass configurations:
   - Implicit Newmark (beta=0.5) + exact mass
   - Implicit Newmark (beta=0.5) + lumped mass
   - Implicit Newmark (beta=0.25) + exact mass
   - Explicit Central Difference (beta=0.0) + lumped mass (CFL-safe dt)
4. ParaView-free Matplotlib/Pillow visual artifacts saved to ``outputs/``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from dolfinx import fem
from mpi4py import MPI
import matplotlib.pyplot as plt
import numpy as np
import ufl

from wave_solver.config import SolutionHistory, SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    compute_cfl_diagnostics,
    create_adapted_rectangle_2d,
    create_uniform_mesh,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import UFLTimeExpression, WaveProblem
from wave_solver.visualization import (
    animate_2d,
    plot_adaptive_mesh_diagnostics,
    plot_snapshots_grid_2d,
)


def c_func(x: np.ndarray) -> np.ndarray:
    """Smoothly varying wave speed: background 2.0 with a slow circular lens (min 0.7)."""
    r2 = (x[0] - 1.0) ** 2 + (x[1] - 0.5) ** 2
    return 2.0 - 1.3 * np.exp(-r2 / (2.0 * 0.18**2))


def make_boundary_pulse(
    f0: float = 3.0,
    t0: float = 0.30,
    y_center: float = 0.5,
    sigma_y: float = 0.12,
    amplitude: float = 5.0,
) -> UFLTimeExpression:
    """Ricker wavelet in time multiplied by a Gaussian window in y on the left boundary."""

    def _expr(t: fem.Constant, x: Any) -> Any:
        tau = t - t0
        a = math.pi * f0 * tau
        ricker = (1.0 - 2.0 * a * a) * ufl.exp(-a * a)
        spatial = ufl.exp(-((x[1] - y_center) ** 2) / (2.0 * sigma_y**2))
        return amplitude * ricker * spatial

    return UFLTimeExpression(_expr)


def compute_l2_difference(
    V: fem.FunctionSpace,
    u_arr: np.ndarray,
    u_ref_arr: np.ndarray,
) -> tuple[float, float]:
    """Compute absolute and relative L2(Omega) differences between two DOF vectors."""
    n_owned = V.dofmap.index_map.size_local
    comm = V.mesh.comm

    diff = fem.Function(V)
    diff.x.array[:n_owned] = u_arr[:n_owned] - u_ref_arr[:n_owned]
    diff.x.scatter_forward()

    ref = fem.Function(V)
    ref.x.array[:n_owned] = u_ref_arr[:n_owned]
    ref.x.scatter_forward()

    err_sq_local = float(fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * ufl.dx)))
    ref_sq_local = float(fem.assemble_scalar(fem.form(ufl.inner(ref, ref) * ufl.dx)))
    err_sq = float(comm.allreduce(err_sq_local, op=MPI.SUM))
    ref_sq = float(comm.allreduce(ref_sq_local, op=MPI.SUM))

    abs_err = math.sqrt(max(err_sq, 0.0))
    rel_err = abs_err / max(math.sqrt(max(ref_sq, 0.0)), 1e-15)
    return abs_err, rel_err


def run_configuration(
    problem: WaveProblem,
    time_cfg: TimeStepperConfig,
    solver_cfg: SolverConfig,
) -> tuple[SolutionHistory, fem.FunctionSpace]:
    """Assemble, solve, and cleanly release PETSc resources for one solver configuration."""
    solver = WaveSolver(problem=problem, time_config=time_cfg, solver_config=solver_cfg)
    try:
        solver.assemble()
        history = solver.solve()
        V = solver.V
    finally:
        solver.destroy()
    return history, V


def main() -> None:
    comm = MPI.COMM_WORLD
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Adapted mesh generation & CFL uniformity comparison
    # ------------------------------------------------------------------
    bundle = create_adapted_rectangle_2d(
        x0=0.0,
        y0=0.0,
        lx=2.0,
        ly=1.0,
        c_func=c_func,
        h_scale=0.025,
        h_min=0.012,
        h_max=0.08,
        comm=comm,
    )
    mesh = bundle.mesh
    n_cells_adapted = mesh.topology.index_map(2).size_local
    n_verts_adapted = mesh.geometry.x.shape[0]

    t_end = 1.25
    dt_imp = 0.005

    diag_adapted = compute_cfl_diagnostics(mesh, c_func, dt_imp)

    # Compare against a uniform triangular mesh of comparable cell count (50 x 25 -> 2500 cells)
    uniform_mesh = create_uniform_mesh(
        dim=2,
        n=(50, 25),
        bounds=((0.0, 0.0), (2.0, 1.0)),
        comm=comm,
    )
    n_cells_uniform = uniform_mesh.topology.index_map(2).size_local
    diag_uniform = compute_cfl_diagnostics(uniform_mesh, c_func, dt_imp)

    if comm.rank == 0:
        print("=" * 78)
        print("2D Variable-Speed Wave Equation — Localized Boundary Source Demo")
        print("=" * 78)
        print(
            f"Adapted mesh : {n_cells_adapted:5d} cells, {n_verts_adapted:5d} vertices | "
            f"CFL min={diag_adapted.cfl_min:.4f}, max={diag_adapted.cfl_max:.4f}, "
            f"ratio={diag_adapted.uniformity_ratio:.2f}"
        )
        print(
            f"Uniform mesh : {n_cells_uniform:5d} cells | "
            f"CFL min={diag_uniform.cfl_min:.4f}, max={diag_uniform.cfl_max:.4f}, "
            f"ratio={diag_uniform.uniformity_ratio:.2f}"
        )
        print("-" * 78)

    # Save adaptive mesh + CFL diagnostics plot
    fig_mesh = plot_adaptive_mesh_diagnostics(
        mesh,
        c_func,
        dt=dt_imp,
        save_path=output_dir / "adaptive_mesh_cfl.png",
    )
    plt.close(fig_mesh)

    # ------------------------------------------------------------------
    # 2. Pure boundary-source problem definition (u0 = 0, v0 = 0, F = 0)
    # ------------------------------------------------------------------
    pulse = make_boundary_pulse(f0=3.0, t0=0.30, y_center=0.5, sigma_y=0.12, amplitude=5.0)
    problem = WaveProblem(
        mesh=mesh,
        c=c_func,
        u0=0.0,
        v0=0.0,
        F=None,
        f={4: pulse},  # Left boundary (x = 0)
        facet_tags=bundle.facet_tags,
    )

    # ------------------------------------------------------------------
    # 3. Probe critical explicit dt via power iteration on M_lumped^{-1} K
    # ------------------------------------------------------------------
    probe_solver = WaveSolver(
        problem=problem,
        time_config=TimeStepperConfig.central_difference(dt=1e-6, t_end=t_end, n_steps=1),
        solver_config=SolverConfig(degree=1, mass_lumping=True, check_cfl=True),
    )
    try:
        probe_solver.assemble()
        dt_crit = probe_solver.dt_crit
    finally:
        probe_solver.destroy()

    if dt_crit is not None and math.isfinite(dt_crit) and dt_crit > 0.0:
        dt_target_exp = 0.75 * dt_crit
    else:
        dt_target_exp = 0.5 * diag_adapted.min_transit_time

    n_steps_exp = max(1, int(math.ceil(t_end / dt_target_exp)))
    dt_exp = t_end / n_steps_exp

    if comm.rank == 0:
        dt_crit_str = f"{dt_crit:.6f}" if dt_crit is not None else "n/a"
        print(
            f"Explicit lumped stability: dt_crit = {dt_crit_str} -> "
            f"using dt_exp = {dt_exp:.6f} ({n_steps_exp} steps)"
        )
        print("-" * 78)

    # ------------------------------------------------------------------
    # 4. Run all four Newmark / mass configurations
    # ------------------------------------------------------------------
    configs: list[tuple[str, TimeStepperConfig, SolverConfig]] = [
        (
            "Implicit Newmark (beta=0.5, exact M)",
            TimeStepperConfig.newmark_half(dt=dt_imp, t_end=t_end),
            SolverConfig(degree=1, mass_lumping=False, record_every=2),
        ),
        (
            "Implicit Newmark (beta=0.5, lumped M)",
            TimeStepperConfig.newmark_half(dt=dt_imp, t_end=t_end),
            SolverConfig(degree=1, mass_lumping=True, record_every=2),
        ),
        (
            "Implicit Newmark (beta=0.25, exact M)",
            TimeStepperConfig.average_acceleration(dt=dt_imp, t_end=t_end),
            SolverConfig(degree=1, mass_lumping=False, record_every=2),
        ),
        (
            "Explicit Central Diff (beta=0.0, lumped M)",
            TimeStepperConfig.central_difference(dt=dt_exp, t_end=t_end, n_steps=n_steps_exp),
            SolverConfig(
                degree=1,
                mass_lumping=True,
                record_every=max(1, n_steps_exp // 100),
            ),
        ),
    ]

    results: dict[str, SolutionHistory] = {}
    V_ref: fem.FunctionSpace | None = None
    for label, time_cfg, solver_cfg in configs:
        hist, V = run_configuration(problem, time_cfg, solver_cfg)
        results[label] = hist
        V_ref = V

    assert V_ref is not None
    ref_label = "Implicit Newmark (beta=0.25, exact M)"
    ref_final = results[ref_label].final_u

    if comm.rank == 0:
        header = (
            f"{'Method':<43} | {'Steps':>5} | {'dt':>8} | "
            f"{'Setup(s)':>8} | {'Solve(s)':>8} | {'L2 diff':>10} | {'Rel L2':>8}"
        )
        print(header)
        print("-" * len(header))
        for label, _, _ in configs:
            hist = results[label]
            abs_err, rel_err = compute_l2_difference(V_ref, hist.final_u, ref_final)
            print(
                f"{label:<43} | {hist.n_steps:5d} | {hist.dt:8.5f} | "
                f"{hist.setup_time:8.3f} | {hist.solve_time:8.3f} | "
                f"{abs_err:10.3e} | {rel_err:8.3e}"
            )
        print(f"(L2 differences measured at t = {t_end:.3f} against '{ref_label}')")
        print("=" * 78)

    # ------------------------------------------------------------------
    # 5. Save snapshot grid & GIF animation (from primary beta=0.5 exact M run)
    # ------------------------------------------------------------------
    primary_hist = results["Implicit Newmark (beta=0.5, exact M)"]

    fig_grid = plot_snapshots_grid_2d(
        mesh,
        primary_hist,
        ncols=4,
        show_mesh=False,
        cmap="RdBu_r",
        symmetric_clim=True,
        save_path=output_dir / "wave_snapshots_2d.png",
        V=V_ref,
    )
    plt.close(fig_grid)

    gif_path = animate_2d(
        mesh,
        primary_hist,
        save_path=output_dir / "wave_propagation_2d.gif",
        fps=20,
        show_mesh=False,
        cmap="RdBu_r",
        symmetric_clim=True,
        title_prefix="2D Variable-Speed Wave Field u",
        max_frames=120,
        V=V_ref,
    )

    if comm.rank == 0:
        print("Saved visual artifacts:")
        print(f"  - {output_dir / 'adaptive_mesh_cfl.png'}")
        print(f"  - {output_dir / 'wave_snapshots_2d.png'}")
        print(f"  - {gif_path}")


if __name__ == "__main__":
    main()
