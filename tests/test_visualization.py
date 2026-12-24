"""Headless visualization and point-evaluation smoke tests (1D, 2D, and 3D)."""

from __future__ import annotations

from pathlib import Path

from dolfinx import fem
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_uniform_mesh
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem
from wave_solver.visualization import (
    animate_2d,
    evaluate_on_points,
    plot_adaptive_mesh_diagnostics,
    plot_slice_3d,
    plot_snapshot_1d,
    plot_snapshot_2d,
    plot_snapshots_grid_2d,
    plot_spacetime_1d,
)


def _assert_nonempty_file(path: Path, min_bytes: int = 1000) -> None:
    assert path.exists(), f"Expected output file {path} to exist"
    size = path.stat().st_size
    assert size > min_bytes, f"Expected {path} to have size > {min_bytes} bytes, got {size}"


def test_visualization_2d(tmp_path: Path) -> None:
    """Smoke-test 2D snapshot, grid, GIF animation, and adaptive mesh diagnostics."""
    mesh = create_uniform_mesh(2, 6)
    def c_fn(x):
        return 1.0 + 0.5 * x[0]
    def u0_fn(x):
        return np.exp(-20.0 * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2))
    problem = WaveProblem(mesh=mesh, c=c_fn, u0=u0_fn, v0=0.0)

    with WaveSolver(
        problem,
        TimeStepperConfig.newmark_half(dt=0.02, t_end=0.12, n_steps=6),
        SolverConfig(degree=1, mass_lumping=True, record_every=1),
    ) as solver:
        history = solver.solve()

        snap_path = tmp_path / "snapshot_2d.png"
        plot_snapshot_2d(
            mesh,
            solver.u,
            show_mesh=True,
            title="2D Snapshot",
            save_path=snap_path,
            V=solver.V,
        )
        _assert_nonempty_file(snap_path)

        grid_path = tmp_path / "grid_2d.png"
        plot_snapshots_grid_2d(
            mesh,
            history,
            ncols=3,
            show_mesh=False,
            save_path=grid_path,
            V=solver.V,
        )
        _assert_nonempty_file(grid_path)

        gif_path = tmp_path / "anim_2d.gif"
        animate_2d(
            mesh,
            history,
            save_path=gif_path,
            fps=5,
            show_mesh=False,
            V=solver.V,
        )
        _assert_nonempty_file(gif_path)

        diag_path = tmp_path / "diagnostics_2d.png"
        plot_adaptive_mesh_diagnostics(mesh, c=c_fn, dt=0.02, save_path=diag_path)
        _assert_nonempty_file(diag_path)

    plt.close("all")


def test_visualization_1d(tmp_path: Path) -> None:
    """Smoke-test 1D snapshot and space-time diagram."""
    mesh = create_uniform_mesh(1, 16)
    def u0_fn(x):
        return np.exp(-40.0 * (x[0] - 0.5) ** 2)
    problem = WaveProblem(mesh=mesh, c=1.0, u0=u0_fn, v0=0.0)

    with WaveSolver(
        problem,
        TimeStepperConfig.newmark_half(dt=0.02, t_end=0.16, n_steps=8),
        SolverConfig(degree=1, mass_lumping=False, record_every=1),
    ) as solver:
        history = solver.solve()

        snap_path = tmp_path / "snapshot_1d.png"
        plot_snapshot_1d(mesh, solver.u, title="1D Snapshot", save_path=snap_path, V=solver.V)
        _assert_nonempty_file(snap_path)

        spacetime_path = tmp_path / "spacetime_1d.png"
        plot_spacetime_1d(
            mesh,
            history,
            title="1D Space-Time",
            save_path=spacetime_path,
            V=solver.V,
        )
        _assert_nonempty_file(spacetime_path)

    plt.close("all")


def test_visualization_3d_and_evaluate_on_points(tmp_path: Path) -> None:
    """Verify 3D point evaluation accuracy (plus NaN outside) and 3D slice plotting."""
    mesh = create_uniform_mesh(3, 4)
    V = fem.functionspace(mesh, ("Lagrange", 1))
    u_func = fem.Function(V, name="u")
    u_func.interpolate(lambda x: 1.0 + 2.0 * x[0] - 3.0 * x[1] + 4.0 * x[2])

    points = np.array(
        [
            [0.25, 0.5, 0.75],
            [0.8, 0.1, 0.3],
            [0.5, 0.5, 0.5],
            [1.5, 0.5, 0.5],  # outside unit cube
        ],
        dtype=np.float64,
    )
    vals = evaluate_on_points(mesh, u_func, points)
    assert vals.shape == (4,)

    expected_inside = 1.0 + 2.0 * points[:3, 0] - 3.0 * points[:3, 1] + 4.0 * points[:3, 2]
    np.testing.assert_allclose(vals[:3], expected_inside, atol=1e-12)
    assert np.isnan(vals[3]), f"Expected NaN outside mesh domain, got {vals[3]}"

    slice_path = tmp_path / "slice_3d.png"
    plot_slice_3d(
        mesh,
        u_func,
        axis="z",
        position=0.5,
        resolution=24,
        title="3D Slice z=0.5",
        save_path=slice_path,
    )
    _assert_nonempty_file(slice_path)
    plt.close("all")
