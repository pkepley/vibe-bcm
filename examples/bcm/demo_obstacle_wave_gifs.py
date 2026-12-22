"""Generate animated GIFs of forward wave scattering and BCM controlled waves in obstacle models.

Produces four flicker-free global-palette GIFs in ``outputs/`` (reusing cached HDF5 trace
datasets from ``demo_obstacle_oksanen.py`` when available):
  1. ``obstacle_b1_slab_control_wave.gif``: Side-by-side obstacle-free vs. perforated [0,1]^2
     BC slab-control wave steering to ``1_{M(tau)}`` vs. ``1_{M_Sigma(tau)}`` (tau = 0.45).
  2. ``obstacle_b1_cone_probe_wave.gif``: BC cone-probing wave ``u^{f_alpha}(t, x)`` from
     ``y = (0.5, 0)`` at ``r = 0.42`` striking the sound-hard disk obstacle.
  3. ``obstacle_b3_two_lenses_wave.gif``: Heterogeneous two-lens unit disk — left: boundary
     pulse scattering around the slow/fast lenses & obstacle; right: BC geodesic cone-control
     wave steering to ``1_{B_g(y, 0.75) \\ Sigma}``.
  4. ``obstacle_b4_two_disks_scattering.gif``: Multi-obstacle corridor diffraction & multiple
     scattering between two disjoint sound-hard disks on ``[0, 1]^2``.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as mcm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image

from bcm import (
    BSplineBasis,
    CalibratedVolumeEstimator,
    CircularArcCurve,
    DiskObstacle,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_geometric_source_matrix,
    create_perforated_disk_2d,
    create_perforated_rectangle_2d,
    make_disk_eval_grid,
    make_tau_cone,
    make_tau_slab,
    make_two_lens_speed,
    record_response_tensor,
)
from wave_solver import (
    BoundaryRefinementSpec,
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    create_adapted_disk_2d,
)
from wave_solver.visualization import _build_subtriangulation_and_eval_matrix


def save_fixed_palette_gif(
    frames_rgb: list[Image.Image],
    out_path: Path,
    fps: int = 18,
    hold_last_frames: int = 24,
    n_palette_samples: int = 16,
) -> Path:
    """Save RGB frames to a GIF with one shared 256-color global palette (zero flicker)."""
    if not frames_rgb:
        raise ValueError("frames_rgb must be non-empty.")
    all_frames = list(frames_rgb) + [frames_rgb[-1]] * max(0, int(hold_last_frames))
    sample_idx = np.unique(
        np.linspace(0, len(frames_rgb) - 1, min(n_palette_samples, len(frames_rgb)))
        .round()
        .astype(int)
    )
    w, h = frames_rgb[0].size
    composite = Image.new("RGB", (w, h * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        composite.paste(frames_rgb[int(idx)], (0, row * h))
    global_pal = composite.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=global_pal, dither=Image.Dither.NONE) for fr in all_frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(10, round(1000.0 / float(fps)))
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out_path


def _fig_to_rgb(fig: Any) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3].copy(), mode="RGB")


def _replay_neumann_control(
    bundle: Any,
    c_func: Any,
    geom_basis: GeometricBoundaryBasis,
    basis: BSplineBasis,
    F_mat: np.ndarray,
    dt_fem: float,
    T: float,
    gamma_tags: int = 1,
    n_frames: int = 60,
    subdivide: int = 2,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """Replay a solved Neumann BC control ``F_mat`` on ``[0, T]`` and evaluate on sub-triangulation."""
    n_steps_T = round(T / dt_fem)
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=T, n_steps=n_steps_T)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    problem = WaveProblem(mesh=bundle.mesh, c=c_func, pde_form="divergence", bc_type="neumann")
    with WaveSolver(problem, tc, sc) as solver:
        solver.assemble()
        C_src = assemble_geometric_source_matrix(
            bundle.mesh, solver.V, geom_basis, facet_tags=bundle.facet_tags, gamma_tags=gamma_tags
        )
        CT = C_src.T.tocsr()
        n_owned = int(solver.V.dofmap.index_map.size_local)
        rec_every = max(1, round(n_steps_T / max(1, n_frames)))

        times_rec: list[float] = []
        snaps_rec: list[np.ndarray] = []

        def _rhs_fn(t_val: float, out_vec: Any) -> bool:
            idx, vals = basis.eval_active(t_val)
            if idx.size == 0:
                return False
            rhs_arr = CT @ (vals @ F_mat[idx, :])
            with out_vec.localForm() as loc:
                loc.array[:n_owned] = rhs_arr
            return True

        def _on_rec(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
            times_rec.append(float(t_val))
            snaps_rec.append(u_owned.astype(np.float64, copy=True))

        u_final = solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps_T,
            record_every=rec_every,
            on_record=_on_rec,
            return_final_u=True,
            zero_initial_conditions=True,
        )
        assert u_final is not None
        if abs(times_rec[-1] - T) > 1e-12:
            times_rec.append(T)
            snaps_rec.append(u_final)

        tri, phi_fe, dofmap_cells, _ = _build_subtriangulation_and_eval_matrix(
            bundle.mesh, solver.V, subdivide=subdivide
        )
        sub_frames = np.empty((len(snaps_rec), tri.x.shape[0]), dtype=np.float64)
        for k, snap in enumerate(snaps_rec):
            sub_frames[k] = (snap[dofmap_cells] @ phi_fe.T).ravel()
        return np.asarray(times_rec, dtype=np.float64), tri, sub_frames


def _replay_boundary_pulse(
    bundle: Any,
    c_func: Any,
    source_center: tuple[float, float],
    source_sigma: float,
    pulse_f0: float,
    t_end: float,
    dt_fem: float,
    gamma_tags: int = 1,
    n_frames: int = 72,
    subdivide: int = 2,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """Simulate a localized Ricker-wavelet boundary Neumann pulse scattering off sound-hard obstacles."""
    from dolfinx import fem
    import ufl

    n_steps = round(t_end / dt_fem)
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=t_end, n_steps=n_steps)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    problem = WaveProblem(mesh=bundle.mesh, c=c_func, pde_form="divergence", bc_type="neumann")
    with WaveSolver(problem, tc, sc) as solver:
        solver.assemble()
        V = solver.V
        n_owned = int(V.dofmap.index_map.size_local)
        x = ufl.SpatialCoordinate(bundle.mesh)
        v = ufl.TestFunction(V)
        ds = ufl.Measure("ds", domain=bundle.mesh, subdomain_data=bundle.facet_tags)(int(gamma_tags))
        sx, sy = float(source_center[0]), float(source_center[1])
        inv_2s2 = 1.0 / (2.0 * float(source_sigma) ** 2)
        g_expr = ufl.exp(-((x[0] - sx) ** 2 + (x[1] - sy) ** 2) * inv_2s2)
        g_vec = np.asarray(fem.assemble_vector(fem.form(g_expr * v * ds)).array[:n_owned], dtype=np.float64)
        nz = np.flatnonzero(np.abs(g_vec) > 1e-14)
        nz_vals = g_vec[nz]

        t0_pulse = 1.2 / float(pulse_f0)
        pi2_f2 = (math.pi * float(pulse_f0)) ** 2

        def _ricker(t_val: float) -> float:
            tau = t_val - t0_pulse
            a = pi2_f2 * tau * tau
            if a > 35.0:
                return 0.0
            return (1.0 - 2.0 * a) * math.exp(-a)

        def _rhs_fn(t_val: float, out_vec: Any) -> bool:
            amp = _ricker(t_val)
            if amp == 0.0:
                return False
            with out_vec.localForm() as loc:
                loc.set(0.0)
                loc.array[nz] = amp * nz_vals
            return True

        rec_every = max(1, round(n_steps / max(1, n_frames)))
        times_rec: list[float] = []
        snaps_rec: list[np.ndarray] = []

        def _on_rec(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
            times_rec.append(float(t_val))
            snaps_rec.append(u_owned.astype(np.float64, copy=True))

        u_final = solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps,
            record_every=rec_every,
            on_record=_on_rec,
            return_final_u=True,
            zero_initial_conditions=True,
        )
        assert u_final is not None
        if abs(times_rec[-1] - t_end) > 1e-12:
            times_rec.append(t_end)
            snaps_rec.append(u_final)

        tri, phi_fe, dofmap_cells, _ = _build_subtriangulation_and_eval_matrix(
            bundle.mesh, solver.V, subdivide=subdivide
        )
        sub_frames = np.empty((len(snaps_rec), tri.x.shape[0]), dtype=np.float64)
        for k, snap in enumerate(snaps_rec):
            sub_frames[k] = (snap[dofmap_cells] @ phi_fe.T).ravel()
        return np.asarray(times_rec, dtype=np.float64), tri, sub_frames


def _ensure_b1_datasets(out_dir: Path) -> tuple[TraceDataset, TraceDataset, GeometricBoundaryBasis, BSplineBasis, Any]:
    T = 1.0
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)
    gamma_curve = LineSegmentCurve(start=(0.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, -1.0))
    gb = GeometricBoundaryBasis(gamma_curve, n_panels=18, degree=1)
    obs_disk = DiskObstacle(center=(0.5, 0.5), radius=0.3)

    p_bg = out_dir / "obs_b1_bg_n2d.h5"
    p_obs = out_dir / "obs_b1_disk_n2d.h5"
    if p_bg.exists() and p_obs.exists():
        return TraceDataset.load(p_bg), TraceDataset.load(p_obs), gb, basis, grid

    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    m_bg = partial(create_perforated_rectangle_2d, obstacles=(), h_scale=0.060, h_min=0.03, h_max=0.08, mesh_order=1)
    m_obs = partial(create_perforated_rectangle_2d, obstacles=(obs_disk,), h_scale=0.048, h_min=0.02, h_max=0.065, mesh_order=2)
    kw = dict(
        time_config=tc, solver_config=sc, c=1.0, gamma_tags=1, acquisition_mode="discrete_receivers",
        geom_basis=gb, receiver_oversampling=4.0, receiver_quadrature="simpson", pde_form="divergence", bc_type="neumann"
    )
    ds_bg = record_response_tensor(basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=m_bg, **kw), n_workers=4, archive_path=p_bg)
    ds_obs = record_response_tensor(basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=m_obs, **kw), n_workers=4, archive_path=p_obs)
    return ds_bg, ds_obs, gb, basis, grid


def make_gif_b1_slab_and_cone(out_dir: Path, fps: int = 18) -> None:
    print("Generating Benchmark 1 GIFs (slab control wave & cone probing wave)...")
    ds_bg, ds_obs, gb, basis, grid = _ensure_b1_datasets(out_dir)
    obs_disk = DiskObstacle(center=(0.5, 0.5), radius=0.3)
    T = float(ds_bg.T)

    est = CalibratedVolumeEstimator(ds_obs, ds_bg, support_mode="nodal")
    alpha = max(1e-4, 2.0 * est.spd_alpha_floor())

    bundle_bg = create_perforated_rectangle_2d(obstacles=(), h_scale=0.045, h_min=0.02, h_max=0.06, mesh_order=1, comm=MPI.COMM_SELF)
    bundle_obs = create_perforated_rectangle_2d(obstacles=(obs_disk,), h_scale=0.042, h_min=0.02, h_max=0.055, mesh_order=2, comm=MPI.COMM_SELF)

    # --- GIF 1: Side-by-side slab control wave (tau = 0.45) ---
    tau_r = 0.45
    tau_slab = make_tau_slab(tau_r, T)
    res_bg = est.background_estimator.solve_for_tau(tau_slab, alpha)
    res_obs = est.obstacle_estimator.solve_for_tau(tau_slab, alpha)

    t_bg, tri_bg, sub_bg = _replay_neumann_control(bundle_bg, 1.0, gb, basis, res_bg.f_full, grid.dt_r, T, n_frames=64)
    t_obs, tri_obs, sub_obs = _replay_neumann_control(bundle_obs, 1.0, gb, basis, res_obs.f_full, grid.dt_r, T, n_frames=64)

    vmax = 1.35
    bpts = obs_disk.sample_boundary(256)
    bpts_c = np.vstack([bpts, bpts[0:1]])

    # Trim leading silent frames before causal activation t_start = T - tau_r
    k_start = max(0, int(np.searchsorted(t_bg, max(0.0, T - tau_r - 0.04))))
    frames_1: list[Image.Image] = []
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9))
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.11, top=0.80, wspace=0.18)
    cax1 = fig.add_axes([0.91, 0.13, 0.018, 0.65])
    sm1 = mcm.ScalarMappable(norm=mcolors.Normalize(vmin=-vmax, vmax=vmax), cmap="RdBu_r")
    fig.colorbar(sm1, cax=cax1, label="u^f(t, x)")

    for k in range(k_start, len(t_bg)):
        for ax in axes:
            ax.clear()
        axes[0].tripcolor(tri_bg, sub_bg[k], shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0].axhline(tau_r, color="black", ls="--", lw=1.3, label=f"τ = {tau_r:.2f}")
        axes[0].plot([0, 1], [0, 0], color="gold", lw=3.0)
        axes[0].set_title(f"Obstacle-Free Background\nV̂_α(τ) = {res_bg.volume_estimate:.4f}", fontsize=10)
        axes[0].set_aspect("equal")
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")

        axes[1].tripcolor(tri_obs, sub_obs[k], shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1].axhline(tau_r, color="black", ls="--", lw=1.3)
        axes[1].fill(bpts_c[:, 0], bpts_c[:, 1], facecolor="0.22", edgecolor="lime", lw=1.6, zorder=4)
        axes[1].plot([0, 1], [0, 0], color="gold", lw=3.0)
        axes[1].set_title(
            f"Sound-Hard Obstacle Σ (∂u/∂n=0)\nV̂_α^Σ(τ) = {res_obs.volume_estimate:.4f} (ΔV = {res_obs.volume_estimate - res_bg.volume_estimate:+.4f})",
            fontsize=10,
        )
        axes[1].set_aspect("equal")
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(0, 1)
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y")

        fig.suptitle(f"Benchmark 1: BC Slab Control Wave (τ ≡ {tau_r:.2f}) — t = {t_bg[k]:.3f} / {T:.1f}", fontsize=11.5, y=0.96)
        frames_1.append(_fig_to_rgb(fig))
    plt.close(fig)
    out1 = save_fixed_palette_gif(frames_1, out_dir / "obstacle_b1_slab_control_wave.gif", fps=fps, hold_last_frames=28)
    print(f"  Saved {out1} ({len(frames_1)} frames)")

    # --- GIF 2: Cone probing wave from y = (0.5, 0) at r = 0.42 ---
    y_probe = np.array([0.5, 0.0], dtype=np.float64)
    r_cone = 0.42
    tau_cone = make_tau_cone(y_probe, r_cone, lambda x: np.linalg.norm(x[:2].T - y_probe[None, :], axis=1), T)
    res_c_bg = est.background_estimator.solve_for_tau(tau_cone, alpha)
    res_c_obs = est.obstacle_estimator.solve_for_tau(tau_cone, alpha)

    t_c, tri_c, sub_c = _replay_neumann_control(bundle_obs, 1.0, gb, basis, res_c_obs.f_full, grid.dt_r, T, n_frames=64)
    th_semi = np.linspace(0.0, math.pi, 180)
    bx = y_probe[0] + r_cone * np.cos(th_semi)
    by = y_probe[1] + r_cone * np.sin(th_semi)

    k_start_c = max(0, int(np.searchsorted(t_c, max(0.0, T - r_cone - 0.04))))
    frames_2: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    fig.subplots_adjust(left=0.11, right=0.82, bottom=0.10, top=0.86)
    cax2 = fig.add_axes([0.85, 0.12, 0.03, 0.72])
    sm2 = mcm.ScalarMappable(norm=mcolors.Normalize(vmin=-vmax, vmax=vmax), cmap="RdBu_r")
    fig.colorbar(sm2, cax=cax2, label="u^f(t, x)")

    for k in range(k_start_c, len(t_c)):
        ax.clear()
        ax.tripcolor(tri_c, sub_c[k], shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.plot(bx, by, "k--", lw=1.6, label=f"Probing ball ∂B(y, r={r_cone:.2f})")
        ax.fill(bpts_c[:, 0], bpts_c[:, 1], facecolor="0.22", edgecolor="lime", lw=1.6, zorder=4)
        ax.plot([0, 1], [0, 0], color="gold", lw=3.0)
        ax.scatter([y_probe[0]], [y_probe[1]], s=55, c="navy", zorder=6, label="Probe point y=(0.5, 0)")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.set_title(
            f"BC Cone Probing Wave (r={r_cone:.2f}, ΔV={res_c_obs.volume_estimate - res_c_bg.volume_estimate:+.4f})\n"
            f"t = {t_c[k]:.3f} / {T:.1f}",
            fontsize=10.5,
        )
        frames_2.append(_fig_to_rgb(fig))
    plt.close(fig)
    out2 = save_fixed_palette_gif(frames_2, out_dir / "obstacle_b1_cone_probe_wave.gif", fps=fps, hold_last_frames=28)
    print(f"  Saved {out2} ({len(frames_2)} frames)")


def make_gif_b3_two_lenses(out_dir: Path, fps: int = 18) -> None:
    print("Generating Benchmark 3 GIF (two-lens heterogeneous disk: pulse scattering & geodesic cone control)...")
    c_fn = make_two_lens_speed()
    T = 0.9
    obs = DiskObstacle(center=(-0.25, 0.1), radius=0.2)
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=28, degree=1)
    bref = BoundaryRefinementSpec.from_panel_width(gb.dof_coords, h_panel=curve.length / 28.0, elements_per_panel=2.5)

    p_bg = out_dir / "obs_b3_bg_divergence_neumann.h5"
    p_obs = out_dir / "obs_b3_obs_divergence_neumann.h5"
    if p_bg.exists() and p_obs.exists():
        ds_bg = TraceDataset.load(p_bg)
        ds_obs = TraceDataset.load(p_obs)
    else:
        tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
        sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
        m_bg = partial(create_perforated_disk_2d, obstacles=(), c_func=c_fn, h_scale=0.14, h_min=0.04, h_max=0.20, mesh_order=2, boundary_refinement=bref)
        m_o = partial(create_perforated_disk_2d, obstacles=(obs,), c_func=c_fn, h_scale=0.11, h_min=0.03, h_max=0.16, mesh_order=2, boundary_refinement=bref)
        kw = dict(time_config=tc, solver_config=sc, c=c_fn, gamma_tags=1, acquisition_mode="discrete_receivers", geom_basis=gb, receiver_oversampling=4.0, receiver_quadrature="simpson", pde_form="divergence", bc_type="neumann")
        ds_bg = record_response_tensor(basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=m_bg, **kw), n_workers=4, archive_path=p_bg)
        ds_obs = record_response_tensor(basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=m_o, **kw), n_workers=4, archive_path=p_obs)

    bundle_obs = create_perforated_disk_2d(
        obstacles=(obs,), c_func=c_fn, h_scale=0.085, h_min=0.03, h_max=0.12, mesh_order=2, boundary_refinement=bref, comm=MPI.COMM_SELF
    )

    # Left panel: localized Ricker pulse from (0.0, 1.0) (top of disk -> sweeps across fast lens, obstacle, and slow lens!)
    t_p, tri_p, sub_p = _replay_boundary_pulse(
        bundle_obs, c_fn, source_center=(0.0, 1.0), source_sigma=0.12, pulse_f0=3.5, t_end=1.4, dt_fem=0.004, gamma_tags=1, n_frames=70
    )
    vmax_p = float(np.percentile(np.abs(sub_p), 99.2))

    # Right panel: BC geodesic cone control wave from y = (0.0, 1.0) with r = 0.72
    y_probe = np.array([0.0, 1.0], dtype=np.float64)
    r_geo = 0.72
    eik_bundle = create_adapted_disk_2d(center=(0.0, 0.0), radius=1.0, c_func=c_fn, h_scale=0.09, h_min=0.04, h_max=0.14, mesh_order=2, comm=MPI.COMM_SELF)
    ev = make_disk_eval_grid(nx=140, ny=140)
    with FEniCSxEikonalOracle(eik_bundle.mesh, c=c_fn, facet_tags=eik_bundle.facet_tags, gamma_tags=1, eikonal_degree=2, betas_point=(2.0, 0.5, 0.12, 0.04)) as oracle:
        d_grid = np.full(ev.points.shape[0], np.nan)
        d_grid[ev.domain_mask] = oracle.distance_from_point(y_probe, ev.points[ev.domain_mask])
        d_2d = d_grid.reshape(ev.shape)
        tau_geo = make_tau_cone(y_probe, r_geo, lambda x: oracle.distance_from_point(y_probe, x[:2].T), T)
        est = CalibratedVolumeEstimator(ds_obs, ds_bg, support_mode="nodal")
        alpha = max(2e-4, 2.0 * est.spd_alpha_floor())
        res_geo_obs = est.obstacle_estimator.solve_for_tau(tau_geo, alpha)
        res_geo_bg = est.background_estimator.solve_for_tau(tau_geo, alpha)

    t_c, tri_c, sub_c = _replay_neumann_control(bundle_obs, c_fn, gb, basis, res_geo_obs.f_full, grid.dt_r, T, n_frames=70)

    k_c_start = max(0, int(np.searchsorted(t_c, max(0.0, T - r_geo - 0.04))))
    t_c_act = t_c[k_c_start:]
    sub_c_act = sub_c[k_c_start:]
    n_f = max(len(t_p), len(t_c_act))
    idx_p = np.round(np.linspace(0, len(t_p) - 1, n_f)).astype(int)
    idx_c = np.round(np.linspace(0, len(t_c_act) - 1, n_f)).astype(int)
    bpts = obs.sample_boundary(256)
    bpts_c = np.vstack([bpts, bpts[0:1]])
    th_circ = np.linspace(0.0, 2.0 * math.pi, 256)
    pts_3xN = np.vstack([ev.points.T, np.zeros((1, ev.points.shape[0]))])
    c_2d = np.where(ev.reshape_mask(ev.domain_mask), c_fn(pts_3xN).reshape(ev.shape), np.nan)

    frames: list[Image.Image] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    fig.subplots_adjust(left=0.07, right=0.89, bottom=0.10, top=0.80, wspace=0.20)
    cax3 = fig.add_axes([0.91, 0.12, 0.018, 0.66])
    sm3 = mcm.ScalarMappable(norm=mcolors.Normalize(vmin=-1.35, vmax=1.35), cmap="RdBu_r")
    fig.colorbar(sm3, cax=cax3, label="u^f(t, x)")

    for k in range(n_f):
        kp, kc = int(idx_p[k]), int(idx_c[k])
        for ax in axes:
            ax.clear()

        axes[0].tripcolor(tri_p, sub_p[kp], shading="gouraud", cmap="RdBu_r", vmin=-vmax_p, vmax=vmax_p)
        axes[0].contour(ev.X, ev.Y, c_2d, levels=[0.7, 1.3], colors=["purple", "darkorange"], linewidths=0.9, linestyles=":")
        axes[0].fill(bpts_c[:, 0], bpts_c[:, 1], facecolor="0.22", edgecolor="lime", lw=1.6, zorder=4)
        axes[0].plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0)
        axes[0].scatter([0.0], [1.0], s=50, c="navy", zorder=6)
        axes[0].set_title(f"Boundary Pulse Scattering (Two-Lens c)\nt = {t_p[kp]:.3f} / {t_p[-1]:.2f}", fontsize=10)
        axes[0].set_aspect("equal")
        axes[0].set_xlim(-1.05, 1.05)
        axes[0].set_ylim(-1.05, 1.05)
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")

        axes[1].tripcolor(tri_c, sub_c_act[kc], shading="gouraud", cmap="RdBu_r", vmin=-1.35, vmax=1.35)
        axes[1].contour(ev.X, ev.Y, d_2d, levels=[r_geo], colors="black", linewidths=1.5, linestyles="--")
        axes[1].fill(bpts_c[:, 0], bpts_c[:, 1], facecolor="0.22", edgecolor="lime", lw=1.6, zorder=4)
        axes[1].plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0)
        axes[1].scatter([0.0], [1.0], s=50, c="navy", zorder=6)
        axes[1].set_title(
            f"BC Geodesic Cone Wave (r={r_geo:.2f}, ΔV={res_geo_obs.volume_estimate - res_geo_bg.volume_estimate:+.4f})\n"
            f"t = {t_c_act[kc]:.3f} / {T:.1f}",
            fontsize=10,
        )
        axes[1].set_aspect("equal")
        axes[1].set_xlim(-1.05, 1.05)
        axes[1].set_ylim(-1.05, 1.05)
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y")

        fig.suptitle("Benchmark 3: Heterogeneous Two-Lens Disk with Sound-Hard Obstacle", fontsize=11.5, y=0.96)
        frames.append(_fig_to_rgb(fig))
    plt.close(fig)
    out3 = save_fixed_palette_gif(frames, out_dir / "obstacle_b3_two_lenses_wave.gif", fps=fps, hold_last_frames=28)
    print(f"  Saved {out3} ({len(frames)} frames)")


def make_gif_b4_two_disks_scattering(out_dir: Path, fps: int = 18) -> None:
    print("Generating Benchmark 4 GIF (two disjoint disks corridor scattering)...")
    obs_pair = (DiskObstacle((0.3, 0.55), 0.15), DiskObstacle((0.7, 0.55), 0.15))
    bundle = create_perforated_rectangle_2d(
        obstacles=obs_pair, h_scale=0.038, h_min=0.018, h_max=0.05, mesh_order=2, comm=MPI.COMM_SELF
    )
    t_arr, tri, sub = _replay_boundary_pulse(
        bundle, 1.0, source_center=(0.5, 0.0), source_sigma=0.08, pulse_f0=5.0, t_end=1.35, dt_fem=0.003, gamma_tags=1, n_frames=80
    )
    vmax = float(np.percentile(np.abs(sub), 99.0))
    bpts_list = [np.vstack([o.sample_boundary(256), o.sample_boundary(256)[0:1]]) for o in obs_pair]

    frames: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    fig.subplots_adjust(left=0.11, right=0.80, bottom=0.10, top=0.86)
    cax4 = fig.add_axes([0.83, 0.12, 0.03, 0.72])
    sm4 = mcm.ScalarMappable(norm=mcolors.Normalize(vmin=-vmax, vmax=vmax), cmap="RdBu_r")
    fig.colorbar(sm4, cax=cax4, label="u(t, x)")

    for k in range(len(t_arr)):
        ax.clear()
        ax.tripcolor(tri, sub[k], shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for bc in bpts_list:
            ax.fill(bc[:, 0], bc[:, 1], facecolor="0.22", edgecolor="lime", lw=1.6, zorder=4)
        ax.plot([0, 1], [0, 0], color="gold", lw=3.0)
        ax.scatter([0.5], [0.0], s=55, c="navy", zorder=6, label="Boundary pulse source")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.set_title(f"Benchmark 4: Corridor Scattering Between Two Sound-Hard Disks\nt = {t_arr[k]:.3f} / {t_arr[-1]:.2f}", fontsize=10.5)
        frames.append(_fig_to_rgb(fig))
    plt.close(fig)
    out4 = save_fixed_palette_gif(frames, out_dir / "obstacle_b4_two_disks_scattering.gif", fps=fps, hold_last_frames=18)
    print(f"  Saved {out4} ({len(frames)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate wave-propagation GIFs for inverse obstacle BCM models")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--fps", type=int, default=18)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_gif_b1_slab_and_cone(args.out_dir, fps=args.fps)
    make_gif_b3_two_lenses(args.out_dir, fps=args.fps)
    make_gif_b4_two_disks_scattering(args.out_dir, fps=args.fps)


if __name__ == "__main__":
    main()
