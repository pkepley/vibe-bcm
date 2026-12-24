"""3D N-to-D Wave Speed & Boundary Distance Function (BDF) Reconstruction Demo.

Implements the 3D analog of the half-space Eq. (26) benchmark from de Hoop, Kepley, & Oksanen:
    ``c(x_1, x_2, x_3) = 1 + 0.5 * (-x_3) - 0.5 * exp(-4 * (x_1^2 + x_2^2 + (-x_3 - 0.375)^2))``
on a 3D half-space box ``x_3 <= 0`` (depth ``d = -x_3 >= 0``), using:
  - Hexahedral Q2 Gauss-Lobatto-Legendre (GLL) Spectral Elements (exact diagonal mass, ~80x faster
    than 3D tet P2 consistent mass)
  - Mesh-independent 2D tensor-product ``GeometricSurfaceBasis`` on ``Gamma`` +
    ``DiscreteReceiverGrid2D`` on ``Gamma`` and extended receiver aperture ``R``
  - Oracle-free 3D first-arrival boundary distance picking (zero ground truth passed to BC)
  - Exact depth-slab Schur complement acceleration for both 3D BDF curves and 3D Proposition 6
    semi-geodesic coordinate reconstruction ``Phi_{c,h}(y, s) in R^3``
  - 3D wave speed recovery ``c_hat(Phi) = ||d_s Phi||_2`` and 3D Cartesian interpolation

Saves up to four diagnostic figures to ``outputs/``:
  1. ``outputs/bdf_3d_<tier><suffix>.png`` (orthogonal 1D transects + 2D surface BDF contour on Gamma)
  2. ``outputs/wavespeed_3d_coord_grid_<tier><suffix>.png`` (xz/yz semi-geodesic rays + pre-cut error)
  3. ``outputs/wavespeed_3d_slices_<tier><suffix>.png`` (3x3 orthogonal xz, yz, and xy slices)
  4. ``outputs/wavespeed_3d_rays_<tier><suffix>.png`` (2x2 1D ray profiles through lens & background)
"""

from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread contention on small-to-medium dense Cholesky solves (m <= 6,000)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
import resource
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from scipy.spatial import cKDTree

from bcm import (
    AffineGaussianSpeed3D,
    BCVolumeEstimator,
    BoundaryDistanceLookup,
    BSplineBasis,
    DiscreteReceiverGrid2D,
    FEniCSxEikonalOracle,
    GeometricSurfaceBasis,
    PlanarRectPatch,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_volume_rhs,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    check_harmonic_functional_identity,
    compute_boundary_distance_curve,
    create_adapted_rectangle_with_active_top_2d,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    interpolate_to_cartesian,
    make_first_arrival_provider,
    make_halfspace_paper_speed,
    make_halfspace_paper_speed_3d,
    pick_boundary_distances_from_traces,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
)
from wave_solver import SolverConfig, TimeStepperConfig, create_box_with_active_top_3d


@dataclass(frozen=True)
class TierConfig:
    name: str
    T: float
    dt_s: float
    substeps_per_spline: int
    fem_substeps_per_rec: int
    box_xy: float
    box_z_min: float
    gamma_half: float
    rec_half: float
    mesh_n: tuple[int, int, int]
    basis_nu: int
    rec_g_nu: int
    rec_r_nu: int
    ray_half: float
    s_min: float
    s_max: float
    n_s_grid: int
    bdf_s: float
    bdf_h_mult: float
    bdf_transect_half: float
    bdf_surf_half: float
    bdf_n_transect: int
    bdf_surf_n: int
    alpha_default: float


TIERS: dict[str, TierConfig] = {
    "smoke": TierConfig(
        name="smoke",
        T=0.70,
        dt_s=0.035,
        substeps_per_spline=4,
        fem_substeps_per_rec=2,
        box_xy=2.2,
        box_z_min=-1.2,
        gamma_half=1.1,
        rec_half=1.8,
        mesh_n=(18, 18, 6),
        basis_nu=9,
        rec_g_nu=32,
        rec_r_nu=52,
        ray_half=0.56,
        s_min=0.16,
        s_max=0.44,
        n_s_grid=9,
        bdf_s=0.24,
        bdf_h_mult=2.5,
        bdf_transect_half=0.38,
        bdf_surf_half=0.32,
        bdf_n_transect=9,
        bdf_surf_n=5,
        alpha_default=2.5e-4,
    ),
    "baseline": TierConfig(
        name="baseline",
        T=0.85,
        dt_s=0.025,
        substeps_per_spline=4,
        fem_substeps_per_rec=2,
        box_xy=3.2,
        box_z_min=-1.6,
        gamma_half=1.6,
        rec_half=2.6,
        mesh_n=(32, 32, 10),
        basis_nu=15,
        rec_g_nu=48,
        rec_r_nu=76,
        ray_half=0.95,
        s_min=0.12,
        s_max=0.52,
        n_s_grid=13,
        bdf_s=0.28,
        bdf_h_mult=3.0,
        bdf_transect_half=0.48,
        bdf_surf_half=0.38,
        bdf_n_transect=11,
        bdf_surf_n=7,
        alpha_default=2.5e-4,
    ),
    "production": TierConfig(
        name="production",
        T=0.90,
        dt_s=0.0225,
        substeps_per_spline=4,
        fem_substeps_per_rec=2,
        box_xy=3.6,
        box_z_min=-1.8,
        gamma_half=1.8,
        rec_half=2.9,
        mesh_n=(36, 36, 12),
        basis_nu=17,
        rec_g_nu=56,
        rec_r_nu=88,
        ray_half=1.05,
        s_min=0.11,
        s_max=0.56,
        n_s_grid=15,
        bdf_s=0.28,
        bdf_h_mult=3.0,
        bdf_transect_half=0.54,
        bdf_surf_half=0.42,
        bdf_n_transect=13,
        bdf_surf_n=7,
        alpha_default=1.5e-4,
    ),
}


def _peak_rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _trace_axisymmetric_3d_geodesics(
    oracle_2d: FEniCSxEikonalOracle,
    y_coords: np.ndarray,
    s_eff: np.ndarray,
    c_2d,
    cut_locus_tol: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace exact 3D normal geodesics for axisymmetric ``c(rho, x_3)`` via a 2D meridional oracle.

    By rotational symmetry around the ``x_3``-axis, every normal geodesic from ``(y_1, y_2, 0)``
    stays in the vertical meridional plane ``span{(y_1, y_2, 0), (0, 0, -1)}`` and obeys the exact
    2D eikonal / geodesic equations in ``(rho, x_3)``.
    """
    n_y = y_coords.shape[0]
    n_s = s_eff.size
    phi_exact = np.full((n_y, n_s, 3), np.nan, dtype=np.float64)
    before_cut = np.zeros((n_y, n_s), dtype=bool)
    inward_n = np.array([0.0, -1.0], dtype=np.float64)

    # Cache unique radii rho = hypot(y_1, y_2) to avoid redundant ray integrations
    ray_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n_y):
        y1, y2 = float(y_coords[i, 0]), float(y_coords[i, 1])
        rho = math.hypot(y1, y2)
        key = round(rho, 10)
        if key not in ray_cache:
            pts_2d = np.full((n_s, 2), np.nan, dtype=np.float64)
            ok_2d = np.zeros(n_s, dtype=bool)
            y_2d = np.array([rho, 0.0], dtype=np.float64)
            for j in range(n_s):
                s_val = float(s_eff[j])
                try:
                    pt = oracle_2d.normal_geodesic_point(y_2d, inward_n, s_val, c_2d.c_and_grad)
                except RuntimeError:
                    break
                d_gam = float(oracle_2d.distance_to_gamma(pt.reshape(1, -1))[0])
                if abs(d_gam - s_val) <= cut_locus_tol:
                    pts_2d[j, :] = pt[:2]
                    ok_2d[j] = True
                else:
                    break
            ray_cache[key] = (pts_2d, ok_2d)

        pts_2d, ok_2d = ray_cache[key]
        before_cut[i, :] = ok_2d
        if rho > 1e-12:
            ux, uy = y1 / rho, y2 / rho
        else:
            ux, uy = 0.0, 0.0
        phi_exact[i, ok_2d, 0] = pts_2d[ok_2d, 0] * ux
        phi_exact[i, ok_2d, 1] = pts_2d[ok_2d, 0] * uy
        phi_exact[i, ok_2d, 2] = pts_2d[ok_2d, 1]

    return phi_exact, before_cut


def _exact_axisymmetric_bdf(
    oracle_2d: FEniCSxEikonalOracle,
    s_point: float,
    z_pts_3d: np.ndarray,
    c_2d,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D BDF ``r_{x(0, s_point)}(z)`` for axisymmetric ``c(rho, x_3)`` (eval only)."""
    inward_n = np.array([0.0, -1.0], dtype=np.float64)
    x_int_2d = oracle_2d.normal_geodesic_point(
        np.array([0.0, 0.0], dtype=np.float64), inward_n, float(s_point), c_2d.c_and_grad
    )
    x_int_3d = np.array([0.0, 0.0, float(x_int_2d[1])], dtype=np.float64)
    rhos = np.hypot(z_pts_3d[:, 0], z_pts_3d[:, 1])
    z_2d = np.column_stack([rhos, np.zeros_like(rhos)])
    d_exact = oracle_2d.distance_from_point(x_int_2d[:2], z_2d)
    return np.asarray(d_exact, dtype=np.float64), x_int_3d


def _plot_bdf_3d(
    out_path: Path,
    xs_t: np.ndarray,
    d_x_hat: np.ndarray,
    d_y_hat: np.ndarray,
    xs_dense: np.ndarray,
    d_t_exact_s: np.ndarray,
    d_t_exact_mid: np.ndarray,
    d_nodes_exact_mid: np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
    D_surf_hat: np.ndarray,
    D_surf_exact: np.ndarray,
    s_bdf: float,
    h_bdf: float,
    x_int_3d: np.ndarray,
    title_tag: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Orthogonal 1D transects on Gamma
    ax0 = axes[0]
    ax0.plot(xs_dense, d_t_exact_mid, "k-", lw=2.2, label=r"Exact 3D $r_{x(0, s+h/2)}(z)$")
    ax0.plot(xs_dense, d_t_exact_s, "k:", lw=1.4, alpha=0.65, label=r"Exact 3D $r_{x(0, s)}(z)$")
    ax0.plot(xs_t, d_x_hat, "o--", color="#d62728", ms=6.0, lw=1.6, label=r"3D BC $d_h$ ($x_1$-transect)")
    ax0.plot(xs_t, d_y_hat, "s-.", color="#1f77b4", ms=5.0, lw=1.5, label=r"3D BC $d_h$ ($x_2$-transect)")
    mx = np.isfinite(d_x_hat)
    my = np.isfinite(d_y_hat)
    rmse_x = float(np.sqrt(np.mean((d_x_hat[mx] - d_nodes_exact_mid[mx]) ** 2))) if np.any(mx) else float("nan")
    rmse_y = float(np.sqrt(np.mean((d_y_hat[my] - d_nodes_exact_mid[my]) ** 2))) if np.any(my) else float("nan")
    ax0.set_xlabel("Boundary coordinate on $\\Gamma$")
    ax0.set_ylabel("Boundary distance $r_x(z)$")
    ax0.set_title(f"Orthogonal Transects (RMSE: x={rmse_x:.4f}, y={rmse_y:.4f})")
    ax0.legend(fontsize=8.2, loc="upper center")
    ax0.grid(True, alpha=0.3)

    # Panel 2: 2D surface contour of reconstructed 3D BDF on Gamma
    ax1 = axes[1]
    vmin = float(np.nanmin([np.nanmin(D_surf_hat), np.nanmin(D_surf_exact)]))
    vmax = float(np.nanmax([np.nanmax(D_surf_hat), np.nanmax(D_surf_exact)]))
    im1 = ax1.pcolormesh(Z1, Z2, D_surf_hat, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    cs = ax1.contour(Z1, Z2, D_surf_exact, levels=6, colors="white", linewidths=0.9, alpha=0.8)
    ax1.clabel(cs, inline=True, fontsize=7.5, fmt="%.2f")
    ax1.set_aspect("equal")
    ax1.set_xlabel("$z_1$")
    ax1.set_ylabel("$z_2$")
    ax1.set_title(r"2D Surface BDF $d_h(y_0, s; z)$ (white = exact)")
    plt.colorbar(im1, ax=ax1, shrink=0.85, label="Travel-time distance")

    # Panel 3: 2D surface absolute error
    ax2 = axes[2]
    err_surf = np.abs(D_surf_hat - D_surf_exact)
    rmse_surf = float(np.sqrt(np.nanmean(err_surf**2)))
    im2 = ax2.pcolormesh(
        Z1,
        Z2,
        err_surf,
        shading="auto",
        cmap="inferno",
        vmin=0.0,
        vmax=max(0.08, float(np.nanmax(err_surf))),
    )
    ax2.set_aspect("equal")
    ax2.set_xlabel("$z_1$")
    ax2.set_ylabel("$z_2$")
    ax2.set_title(f"$|d_h - r_{{x(0,s+h/2)}}|$ (2D RMSE = {rmse_surf:.4f})")
    plt.colorbar(im2, ax=ax2, shrink=0.85, label="Abs. error")

    fig.suptitle(
        f"3D Oracle-Free BDF Reconstruction at $y_0=(0,0,0)$, $s={s_bdf:.2f}$, $h={h_bdf:.3f}$ "
        f"(depth $-x_3 \\approx {-x_int_3d[2]:.3f}$; {title_tag})",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _plot_wavespeed_3d(
    out_dir: Path,
    tier: TierConfig,
    suffix: str,
    ct,
    ws,
    phi_exact: np.ndarray,
    before_cut: np.ndarray,
    c_fn,
    y_grid_shape: tuple[int, int],
    title_tag: str,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_coords = ct.y_coords
    n_y, n_s, _ = ct.coords.shape
    nu, nv = y_grid_shape

    # 1. Semi-geodesic coordinate grid on xz (y=0) and yz (x=0) planes + pre-cut 3D error
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))
    mid_v = nv // 2
    mid_u = nu // 2
    xz_idx = [u * nv + mid_v for u in range(nu)]
    yz_idx = [mid_u * nv + v for v in range(nv)]

    for ax_p, idx_list, coord_col, xlabel, label_plane in (
        (axes[0], xz_idx, 0, "$x_1$", "$xz$-plane ($x_2 = 0$)"),
        (axes[1], yz_idx, 1, "$x_2$", "$yz$-plane ($x_1 = 0$)"),
    ):
        for i in idx_list:
            m_ex = before_cut[i]
            if np.any(m_ex):
                pts_e = np.vstack([y_coords[i : i + 1], phi_exact[i, m_ex]])
                ax_p.plot(pts_e[:, coord_col], -pts_e[:, 2], color="#1f77b4", lw=1.1, alpha=0.8)
            m_rec = ct.valid_mask[i]
            if np.any(m_rec):
                pts_r = np.vstack([y_coords[i : i + 1], ct.coords[i, m_rec]])
                ax_p.plot(pts_r[:, coord_col], -pts_r[:, 2], color="#d62728", lw=1.1, ls="--", alpha=0.85)
        for j in range(0, n_s, max(1, n_s // 5)):
            m_ex_j = [i for i in idx_list if before_cut[i, j]]
            if len(m_ex_j) >= 2:
                ax_p.plot(phi_exact[m_ex_j, j, coord_col], -phi_exact[m_ex_j, j, 2], color="#1f77b4", lw=0.75, alpha=0.6)
            m_rec_j = [i for i in idx_list if ct.valid_mask[i, j]]
            if len(m_rec_j) >= 2:
                ax_p.plot(ct.coords[m_rec_j, j, coord_col], -ct.coords[m_rec_j, j, 2], color="#d62728", lw=0.75, ls="--", alpha=0.65)
        ax_p.plot([], [], color="#1f77b4", lw=1.5, label=r"Exact 3D $\Phi_c$")
        ax_p.plot([], [], color="#d62728", lw=1.5, ls="--", label=r"Reconstructed $\Phi_{c,h}$")
        ax_p.invert_yaxis()
        ax_p.set_xlim(-tier.ray_half - 0.15, tier.ray_half + 0.15)
        ax_p.set_ylim(0.80, -0.02)
        ax_p.set_xlabel(xlabel)
        ax_p.set_ylabel("Depth $-x_3$")
        ax_p.set_title(f"Rays in {label_plane}")
        ax_p.legend(loc="lower right", fontsize=8.0)
        ax_p.grid(True, alpha=0.25)

    ax2 = axes[2]
    both = ct.valid_mask & before_cut
    err_phi = np.full((n_y, n_s), np.nan, dtype=np.float64)
    err_phi[both] = np.linalg.norm(ct.coords[both] - phi_exact[both], axis=1)
    rmse_phi = float(np.sqrt(np.mean(err_phi[both] ** 2))) if np.any(both) else float("nan")
    rho_ex = np.hypot(phi_exact[both, 0], phi_exact[both, 1]) if np.any(both) else np.array([])
    if np.any(both):
        sc = ax2.scatter(
            rho_ex,
            -phi_exact[both, 2],
            c=err_phi[both],
            s=18,
            cmap="magma",
            vmin=0.0,
            vmax=max(0.06, float(np.nanpercentile(err_phi[both], 98))),
        )
        plt.colorbar(sc, ax=ax2, label=r"$\|\Phi_{c,h} - \Phi_c\|_2$")
    ax2.invert_yaxis()
    ax2.set_ylim(0.80, -0.02)
    ax2.set_xlabel(r"Radius $\rho = \sqrt{x_1^2 + x_2^2}$")
    ax2.set_ylabel("Depth $-x_3$")
    ax2.set_title(f"3D Coordinate Error (pre-cut RMSE = {rmse_phi:.4f})")
    ax2.grid(True, alpha=0.25)
    fig.suptitle(f"3D Half-Space Semi-Geodesic Grid ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(
        out_dir / f"wavespeed_3d_coord_grid_{tier.name}{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 2. Orthogonal 3x3 slice comparison: xz (y=0), yz (x=0), xy (z=-0.375)
    valid_pts = ws.coords[ws.valid_mask & np.isfinite(ws.c_hat)]
    tree_v = cKDTree(valid_pts) if valid_pts.shape[0] >= 4 else None
    dx_ray = (2.0 * tier.ray_half) / max(1, nu - 1)
    reach_tol = max(0.11, 0.65 * dx_ray)

    def _eval_slice(X1: np.ndarray, X2: np.ndarray, X3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts_3 = np.vstack([X1.ravel(), X2.ravel(), X3.ravel()])
        c_true_s = np.asarray(c_fn(pts_3), dtype=np.float64).reshape(X1.shape)
        c_rec_s = interpolate_to_cartesian(ws, X1, X2, X3)
        if tree_v is not None:
            q_dist, _ = tree_v.query(np.column_stack([X1.ravel(), X2.ravel(), X3.ravel()]), k=1)
            reached = q_dist.reshape(X1.shape) <= reach_tol
            c_rec_s = np.where(reached, c_rec_s, np.nan)
        return c_true_s, c_rec_s, np.abs(c_rec_s - c_true_s)

    n_xy_plot = 91
    n_z_plot = 65
    ax_xy = np.linspace(-tier.ray_half, tier.ray_half, n_xy_plot)
    ax_z = np.linspace(-0.62, -0.04, n_z_plot)
    z_lens = -0.375

    # Row 0: xz at y = 0
    X1_xz, X3_xz = np.meshgrid(ax_xy, ax_z, indexing="xy")
    X2_xz = np.zeros_like(X1_xz)
    ct_xz, cr_xz, ce_xz = _eval_slice(X1_xz, X2_xz, X3_xz)

    # Row 1: yz at x = 0
    X2_yz, X3_yz = np.meshgrid(ax_xy, ax_z, indexing="xy")
    X1_yz = np.zeros_like(X2_yz)
    ct_yz, cr_yz, ce_yz = _eval_slice(X1_yz, X2_yz, X3_yz)

    # Row 2: xy at z = -0.375
    X1_xy, X2_xy = np.meshgrid(ax_xy, ax_xy, indexing="xy")
    X3_xy = np.full_like(X1_xy, z_lens)
    ct_xy, cr_xy, ce_xy = _eval_slice(X1_xy, X2_xy, X3_xy)

    c_norm = mcolors.TwoSlopeNorm(vmin=0.65, vcenter=1.0, vmax=1.45)
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 12.2))

    rows = [
        (X1_xz, -X3_xz, ct_xz, cr_xz, ce_xz, "$x_1$", "Depth $-x_3$", "$xz$-slice ($x_2 = 0$)", True),
        (X2_yz, -X3_yz, ct_yz, cr_yz, ce_yz, "$x_2$", "Depth $-x_3$", "$yz$-slice ($x_1 = 0$)", True),
        (X1_xy, X2_xy, ct_xy, cr_xy, ce_xy, "$x_1$", "$x_2$", f"$xy$-slice (lens depth $-x_3 = {-z_lens:.3f}$)", False),
    ]
    slice_rmses: dict[str, float] = {}
    for r_i, (U, V, c_t, c_r, c_e, xl, yl, rlabel, inv_y) in enumerate(rows):
        ok = np.isfinite(c_e)
        rmse_s = float(np.sqrt(np.mean(c_e[ok] ** 2))) if np.any(ok) else float("nan")
        slice_rmses[rlabel] = rmse_s

        im0 = axes[r_i, 0].pcolormesh(U, V, c_t, shading="auto", cmap="coolwarm", norm=c_norm)
        axes[r_i, 0].set_title(f"True $c$ — {rlabel}")
        plt.colorbar(im0, ax=axes[r_i, 0], shrink=0.85)

        im1 = axes[r_i, 1].pcolormesh(U, V, c_r, shading="auto", cmap="coolwarm", norm=c_norm)
        axes[r_i, 1].set_title(f"Reconstructed $\\hat{{c}}$ — {rlabel}")
        plt.colorbar(im1, ax=axes[r_i, 1], shrink=0.85)

        im2 = axes[r_i, 2].pcolormesh(U, V, c_e, shading="auto", cmap="inferno", vmin=0.0, vmax=0.22)
        axes[r_i, 2].set_title(f"$|\\hat{{c}} - c|$ (RMSE = {rmse_s:.4f})")
        plt.colorbar(im2, ax=axes[r_i, 2], shrink=0.85)

        for c_i in range(3):
            axes[r_i, c_i].set_xlabel(xl)
            if c_i == 0:
                axes[r_i, c_i].set_ylabel(yl)
            if inv_y:
                axes[r_i, c_i].invert_yaxis()
            else:
                axes[r_i, c_i].set_aspect("equal")

    fig.suptitle(f"3D Eq. (26) Orthogonal Wave Speed Slices ({title_tag})", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(
        out_dir / f"wavespeed_3d_slices_{tier.name}{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 3. 2x2 1D ray profiles through lens core, x-flank, y-flank, and background
    targets = [
        ((0.0, 0.0), "Lens Core ($x_1 \\approx 0, x_2 \\approx 0$)"),
        ((0.45, 0.0), "$x_1$-Flank ($x_1 \\approx 0.45, x_2 \\approx 0$)"),
        ((0.0, 0.45), "$x_2$-Flank ($x_1 \\approx 0, x_2 \\approx 0.45$)"),
        ((-0.80, -0.80), "Background Corner"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    for ax_r, ((tx, ty), label) in zip(axes.ravel(), targets, strict=True):
        dists = np.hypot(y_coords[:, 0] - tx, y_coords[:, 1] - ty)
        idx = int(np.argmin(dists))
        m = ws.valid_mask[idx]
        if np.any(m):
            s_v = ct.s_eff[m]
            pts_r = ws.coords[idx, m, :]
            c_true_at_rec = np.asarray(c_fn(pts_r.T), dtype=np.float64)
            ax_r.plot(s_v, c_true_at_rec, "k-", lw=2.0, label=r"$c_{\mathrm{true}}(\Phi_{c,h})$")
            ax_r.plot(s_v, ws.c_hat[idx, m], "r--o", ms=3.5, lw=1.6, label=r"Recovered $\hat{c}$")
            if np.any(before_cut[idx]):
                m_ex = before_cut[idx]
                c_true_ex = np.asarray(c_fn(phi_exact[idx, m_ex, :].T), dtype=np.float64)
                ax_r.plot(ct.s_eff[m_ex], c_true_ex, ":", color="#1f77b4", lw=1.5, label=r"$c_{\mathrm{true}}(\Phi_c)$")
        ax_r.set_title(f"{label} ($y=({y_coords[idx, 0]:.2f}, {y_coords[idx, 1]:.2f})$)")
        ax_r.set_xlabel("Effective travel-time depth $s + h/2$")
        ax_r.set_ylabel("Wave speed $c$")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=8.2)
    fig.suptitle(f"3D Eq. (26) Ray Profiles ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(
        out_dir / f"wavespeed_3d_rays_{tier.name}{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    return slice_rmses


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D N-to-D Wave Speed & Boundary Distance Function (BDF) Reconstruction Demo."
    )
    parser.add_argument("--tier", choices=tuple(TIERS.keys()), default="baseline")
    parser.add_argument("--speed", choices=("halfspace_lens", "constant"), default="halfspace_lens")
    parser.add_argument("--integrator", choices=("cd", "rk4"), default="cd")
    parser.add_argument("--workers", type=int, default=14, help="Number of single-core worker processes.")
    parser.add_argument("--alpha", type=float, default=None, help="Tikhonov alpha (default: tier preset).")
    parser.add_argument("--h-mult", type=int, default=4, help="Wave-cap height h in multiples of dt_s.")
    parser.add_argument("--lam", type=float, default=None, help="Spline smoothing lam (None = GCV).")
    parser.add_argument("--right-unclamped", type=int, default=0, help="Right-unclamped temporal splines.")
    parser.add_argument("--noise-rel", type=float, default=0.0, help="Relative Gaussian noise on D and S_normal.")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--skip-bdf", action="store_true", help="Skip 3D BDF reconstruction plots.")
    parser.add_argument("--skip-stage0-check", action="store_true", help="Skip Stage 0 harmonic check.")
    parser.add_argument("--h5-cache", type=Path, default=None, help="HDF5 trace archive cache path.")
    parser.add_argument("--force-record", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    t_total = time.perf_counter()
    tier = TIERS[args.tier]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.speed == "halfspace_lens":
        c_fn_3d = make_halfspace_paper_speed_3d()
        c_fn_2d = make_halfspace_paper_speed()
    else:
        c_fn_3d = AffineGaussianSpeed3D(c0=1.0, grad=(0.0, 0.0, 0.0), lenses=())
        c_fn_2d = AffineGaussianSpeed3D(c0=1.0, grad=(0.0, 0.0, 0.0), lenses=())

    basis = BSplineBasis.from_dt_s(T=tier.T, dt_s=tier.dt_s)
    grid = basis.recording_grid(substeps_per_spline=tier.substeps_per_spline)
    dt_fem = grid.dt_r / float(tier.fem_substeps_per_rec)
    n_steps = (grid.n_tr - 1) * tier.fem_substeps_per_rec

    patch_g = PlanarRectPatch(
        x_bounds=(-tier.gamma_half, tier.gamma_half),
        y_bounds=(-tier.gamma_half, tier.gamma_half),
        z=0.0,
    )
    patch_r = PlanarRectPatch(
        x_bounds=(-tier.rec_half, tier.rec_half),
        y_bounds=(-tier.rec_half, tier.rec_half),
        z=0.0,
    )
    gb = GeometricSurfaceBasis.uniform(patch_g, n_u=tier.basis_nu, n_v=tier.basis_nu, degree=1)
    rec_g = DiscreteReceiverGrid2D.uniform(patch_g, n_u=tier.rec_g_nu, n_v=tier.rec_g_nu, quadrature="gauss_panel")
    rec_r = DiscreteReceiverGrid2D.uniform(patch_r, n_u=tier.rec_r_nu, n_v=tier.rec_r_nu, quadrature="gauss_panel")

    mesh_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-tier.box_xy, tier.box_xy),
        y_bounds=(-tier.box_xy, tier.box_xy),
        z_bounds=(tier.box_z_min, 0.0),
        gamma_x=(-tier.gamma_half, tier.gamma_half),
        gamma_y=(-tier.gamma_half, tier.gamma_half),
        receiver_x=(-tier.rec_half, tier.rec_half),
        receiver_y=(-tier.rec_half, tier.rec_half),
        cell_type="hex",
        n=tier.mesh_n,
    )

    if args.integrator == "rk4":
        tc = TimeStepperConfig.rk4(dt=dt_fem, t_end=2.0 * tier.T, n_steps=n_steps)
    else:
        tc = TimeStepperConfig.central_difference(dt=dt_fem, t_end=2.0 * tier.T, n_steps=n_steps)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)

    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=tc,
        solver_config=sc,
        c=c_fn_3d,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form="non_divergence",
        bc_type="neumann",
        record_normal_flux=True,
        receiver_aperture_tags=(1, 3),
        extended_receivers=rec_r,
    )

    archive_path = (
        args.h5_cache
        if args.h5_cache is not None
        else args.output_dir / f"wavespeed_3d_{tier.name}_{args.speed}_{args.integrator}.h5"
    )

    n_dofs_est = (2 * tier.mesh_n[0] + 1) * (2 * tier.mesh_n[1] + 1) * (2 * tier.mesh_n[2] + 1)
    print(
        f"[3D Demo] tier={tier.name}, speed={args.speed}, integrator={args.integrator}, "
        f"Hex Q2 GLL n={tier.mesh_n} (~{n_dofs_est:,} DOFs), N_xs={gb.n_xs} ({tier.basis_nu}x{tier.basis_nu}), "
        f"N_ts={basis.n_ts}, N={gb.n_xs * basis.n_ts:,}, n_steps={n_steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    if archive_path.exists() and not args.force_record:
        print(f"[Forward] Loading cached 3D traces from {archive_path} ...", flush=True)
        ds = TraceDataset.load(archive_path)
        space = ds.control_basis if ds.control_basis is not None else gb
    else:
        print(
            f"[Forward] Recording {gb.n_xs} 3D forward wave solves on {args.workers} workers -> {archive_path} ...",
            flush=True,
        )
        ds = record_response_tensor(
            basis,
            grid,
            worker_factory=factory,
            n_workers=args.workers,
            store_receiver_traces=True,
            archive_path=archive_path,
            metadata={"tier": tier.name, "speed": args.speed, "integrator": args.integrator},
        )
        space = ds.control_basis if ds.control_basis is not None else gb
    print(f"[Forward] Done in {time.perf_counter() - t0:.1f}s (peak RSS={_peak_rss_gb():.2f} GB)", flush=True)

    if not args.skip_stage0_check:
        t0 = time.perf_counter()
        ad_chk, sp_chk = factory()
        try:
            funcs_chk = build_harmonic_functionals(sp_chk, ds, quadrature="simpson")
            rep0 = check_harmonic_functional_identity(ad_chk, sp_chk, ds, funcs_chk, rng=0, n_trials=2)
            print(
                f"[Stage 0] 3D harmonic identity max_rel_error={rep0.max_rel_error:.3e} "
                f"(one={rep0.rel_errors_one.max():.2e}, x1={rep0.rel_errors_x1.max():.2e}, "
                f"x2={rep0.rel_errors_x2.max():.2e}, x3={rep0.rel_errors_x3.max():.2e}) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        finally:
            ad_chk.close()

    if args.right_unclamped != 0:
        ds = ds.with_right_unclamped(int(args.right_unclamped))
        print(f"[Temporal] right_unclamped={ds.right_unclamped} (N_ts={ds.n_ts})", flush=True)

    if args.noise_rel > 0.0:
        ds, noise_res = inject_dataset_noise(ds, noise_level_rel=args.noise_rel, seed=args.noise_seed)
        print(f"[Noise] Injected rel={args.noise_rel:.2e} (sigma_D={noise_res.sigma_abs:.3e})", flush=True)

    t0 = time.perf_counter()
    rec_rep = check_discrete_reciprocity(ds.D)
    # Enforce physical reciprocity D_sym = 0.5 * (D + D^T) before Blagoveshchenskii assembly
    # so discrete source/receiver quadrature mismatch cannot inject negative eigenvalues into K_tilde.
    D_sym = 0.5 * (ds.D + np.transpose(ds.D, (1, 0, 2)))
    conn = assemble_connecting_matrix(D_sym, ds.basis, ds.grid, quadrature="simpson")
    G = build_spacetime_gram(ds.basis.gram_matrix(), space.G_x)
    gs = check_generalized_spectrum(conn.K_tilde, G)
    op_noise = estimate_operator_noise_norm(ds.basis, ds.grid, G, D=ds.D, method="from_antisymmetric")
    alpha_cfg = float(args.alpha) if args.alpha is not None else tier.alpha_default
    alpha_eff = max(alpha_cfg, 2.5 * gs.spd_alpha_floor, 1.2 * op_noise.delta_op if args.noise_rel > 0.0 else 0.0)
    print(
        f"[Connecting] N={conn.size:,} ({conn.K_tilde.nbytes / 1e6:.1f} MB), rec={rec_rep.max_rel_error:.3e}, "
        f"asym={conn.asymmetry_rel:.3e}, lmax={gs.lambda_max:.3f}, spd_floor={gs.spd_alpha_floor:.3e}, "
        f"alpha_used={alpha_eff:.3e} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Oracle-free 3D first-arrival boundary distance picking (zero ground truth!)
    t0 = time.perf_counter()
    fa = pick_boundary_distances_from_traces(
        ds.D,
        ds.grid.times,
        ds.dof_coords,
        ds.dt_s,
        G_x=ds.G_x if ds.G_x is not None else space.G_x,
        U_rec=ds.U_rec,
        receiver_coords=ds.receiver_coords,
        bc_type="neumann",
        spline_degree=ds.spline_degree,
        spatial_dim=3,
    )
    dist_provider = make_first_arrival_provider(fa)
    lookup = BoundaryDistanceLookup.from_provider(fa.pts_gamma, dist_provider, is_exact_metric=False)
    print(
        f"[First-Arrival] 3D oracle-free D_gamma picked in {time.perf_counter() - t0:.2f}s "
        f"(t_cal={fa.t_calibration:.4f}, sigma_est={fa.sigma_est:.3e}, interp_pairs={fa.n_interpolated_pairs})",
        flush=True,
    )

    # Evaluation-only axisymmetric 2D meridional FEniCSx eikonal oracle (never passed to BC!)
    ref_bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-tier.gamma_half - 0.5, tier.gamma_half + 0.5),
        y_bounds=(-1.2, 0.0),
        gamma_x=(-tier.gamma_half, tier.gamma_half),
        c_func=c_fn_2d,
        h_scale=0.075,
        h_min=0.035,
        h_max=0.11,
        comm=MPI.COMM_SELF,
        mesh_order=1,
    )
    oracle_2d = FEniCSxEikonalOracle(
        ref_bundle.mesh,
        c=c_fn_2d,
        facet_tags=ref_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    )

    spd_sfx = "" if args.speed == "halfspace_lens" else f"_{args.speed}"
    unc_sfx = f"_u{ds.right_unclamped}" if ds.right_unclamped > 0 else ""
    noise_sfx = "" if args.noise_rel == 0.0 else f"_noise{args.noise_rel:.0e}".replace("-", "m")
    suffix = f"{spd_sfx}{unc_sfx}{noise_sfx}"
    title_tag = (
        f"3D N-to-D, {tier.name}, {args.speed}, noise={args.noise_rel:.0e}"
        if args.noise_rel > 0.0
        else f"3D N-to-D, {tier.name}, {args.speed}, oracle-free"
    )

    try:
        # ---- Part A: 3D Oracle-Free Boundary Distance Function (BDF) Reconstruction ----
        if not args.skip_bdf:
            t0 = time.perf_counter()
            b_vol = build_volume_rhs(ds.basis, space.b_x)
            est = BCVolumeEstimator(
                conn.K_tilde, G, b_vol, ds.basis, space, solver="direct", support_mode="centered"
            )
            y0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            s_bdf = tier.bdf_s
            h_bdf = tier.bdf_h_mult * ds.dt_s

            # Place 3D BDF query points on control nodes inside the horizon to avoid off-node
            # discrete panel-midpoint ripple while comparing against the smooth exact 3D BDF curve.
            all_u_bdf = np.unique(np.round(space.dof_coords[:, 0], 10))
            xs_t = all_u_bdf[np.abs(all_u_bdf) <= tier.bdf_transect_half + 1e-9]
            if xs_t.size < 3:
                xs_t = np.linspace(-tier.bdf_transect_half, tier.bdf_transect_half, tier.bdf_n_transect)
            z_x = np.column_stack([xs_t, np.zeros_like(xs_t), np.zeros_like(xs_t)])
            z_y = np.column_stack([np.zeros_like(xs_t), xs_t, np.zeros_like(xs_t)])
            zs_s = all_u_bdf[np.abs(all_u_bdf) <= tier.bdf_transect_half + 1e-9]
            if zs_s.size < 3:
                zs_s = np.linspace(-tier.bdf_surf_half, tier.bdf_surf_half, tier.bdf_surf_n)
            Z1, Z2 = np.meshgrid(zs_s, zs_s, indexing="xy")
            z_surf = np.column_stack([Z1.ravel(), Z2.ravel(), np.zeros(Z1.size)])

            res_x = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y=y0,
                s=s_bdf,
                h=h_bdf,
                z_pts=z_x,
                T=ds.T,
                dt_s=ds.dt_s,
                alpha=alpha_eff,
                dist_lookup=lookup,
                xtol=3e-3,
            )
            res_y = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y=y0,
                s=s_bdf,
                h=h_bdf,
                z_pts=z_y,
                T=ds.T,
                dt_s=ds.dt_s,
                alpha=alpha_eff,
                dist_lookup=lookup,
                xtol=3e-3,
            )
            res_surf = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y=y0,
                s=s_bdf,
                h=h_bdf,
                z_pts=z_surf,
                T=ds.T,
                dt_s=ds.dt_s,
                alpha=alpha_eff,
                dist_lookup=lookup,
                xtol=4e-3,
            )

            xs_dense = np.linspace(float(xs_t[0]), float(xs_t[-1]), 61)
            z_dense = np.column_stack([xs_dense, np.zeros_like(xs_dense), np.zeros_like(xs_dense)])
            d_t_exact_s, _ = _exact_axisymmetric_bdf(oracle_2d, s_bdf, z_dense, c_fn_2d)
            d_t_exact_mid, x_int_3d = _exact_axisymmetric_bdf(oracle_2d, s_bdf + 0.5 * h_bdf, z_dense, c_fn_2d)
            d_nodes_exact_mid, _ = _exact_axisymmetric_bdf(oracle_2d, s_bdf + 0.5 * h_bdf, z_x, c_fn_2d)
            d_surf_exact, _ = _exact_axisymmetric_bdf(oracle_2d, s_bdf + 0.5 * h_bdf, z_surf, c_fn_2d)
            D_surf_hat = res_surf.d_hat.reshape(Z1.shape)
            D_surf_exact = d_surf_exact.reshape(Z1.shape)

            mx_b = np.isfinite(res_x.d_hat)
            my_b = np.isfinite(res_y.d_hat)
            ms_b = np.isfinite(D_surf_hat)
            bdf_x_rmse = float(np.sqrt(np.mean((res_x.d_hat[mx_b] - d_nodes_exact_mid[mx_b]) ** 2))) if np.any(mx_b) else float("nan")
            bdf_y_rmse = float(np.sqrt(np.mean((res_y.d_hat[my_b] - d_nodes_exact_mid[my_b]) ** 2))) if np.any(my_b) else float("nan")
            bdf_surf_rmse = float(np.sqrt(np.mean((D_surf_hat[ms_b] - D_surf_exact[ms_b]) ** 2))) if np.any(ms_b) else float("nan")
            print(
                f"[3D BDF] s={s_bdf:.2f}, h={h_bdf:.3f} (depth={-x_int_3d[2]:.3f}): "
                f"x-RMSE={bdf_x_rmse:.4f} ({int(mx_b.sum())}/{mx_b.size}), "
                f"y-RMSE={bdf_y_rmse:.4f} ({int(my_b.sum())}/{my_b.size}), "
                f"2D-surface-RMSE={bdf_surf_rmse:.4f} ({int(ms_b.sum())}/{ms_b.size}) "
                f"(slab_schur_solves={est.n_slab_schur_solves}, cache_hits={est.n_cache_hits}) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            bdf_out = args.output_dir / f"bdf_3d_{tier.name}{suffix}.png"
            _plot_bdf_3d(
                bdf_out,
                xs_t,
                res_x.d_hat,
                res_y.d_hat,
                xs_dense,
                d_t_exact_s,
                d_t_exact_mid,
                d_nodes_exact_mid,
                Z1,
                Z2,
                D_surf_hat,
                D_surf_exact,
                s_bdf,
                h_bdf,
                x_int_3d,
                title_tag,
            )
            print(f"[Saved] {bdf_out}", flush=True)

        # ---- Part B: 3D Proposition 6 Wave Speed Reconstruction ----
        t0 = time.perf_counter()
        funcs = build_harmonic_functionals(space, ds, quadrature="simpson")

        # Select control nodes in [-ray_half, ray_half]^2 sorted lexicographically (u, v)
        all_xyz = np.asarray(space.dof_coords[:, :3], dtype=np.float64)
        u_vals = np.unique(np.round(all_xyz[:, 0], 10))
        v_vals = np.unique(np.round(all_xyz[:, 1], 10))
        u_sel = u_vals[np.abs(u_vals) <= tier.ray_half + 1e-9]
        v_sel = v_vals[np.abs(v_vals) <= tier.ray_half + 1e-9]
        U_ray, V_ray = np.meshgrid(u_sel, v_sel, indexing="ij")
        y_rays = np.column_stack([U_ray.ravel(), V_ray.ravel(), np.zeros(U_ray.size)])
        y_grid_shape = (int(u_sel.size), int(v_sel.size))

        s_min = max(tier.s_min, ds.basis.min_active_tau)
        s_grid = np.linspace(s_min, tier.s_max, tier.n_s_grid)
        h_cap = float(args.h_mult) * ds.dt_s

        print(
            f"[3D Inversion] Reconstructing Phi_{{c,h}} on {y_grid_shape[0]}x{y_grid_shape[1]}={y_rays.shape[0]} rays "
            f"x {s_grid.size} depths (h={h_cap:.4f}, alpha={alpha_eff:.3e}, workers={args.workers}) ...",
            flush=True,
        )
        ct = reconstruct_coordinate_transform(
            space=space,
            dataset=ds,
            K_tilde=conn.K_tilde,
            G=G,
            functionals=funcs,
            distance_provider=lookup,
            y_coords=y_rays,
            s_grid=s_grid,
            h=h_cap,
            alpha=alpha_eff,
            solver="direct",
            support_mode="nodal",
            n_workers=args.workers,
            use_slab_schur=True,
        )
        ws = recover_wave_speed(
            ct,
            lam=args.lam,
            anchor_boundary=True,
            mask_jacobian_folds=True,
            y_grid_shape=y_grid_shape,
        )
        t_inv = time.perf_counter() - t0

        phi_exact, before_cut = _trace_axisymmetric_3d_geodesics(oracle_2d, y_rays, ct.s_eff, c_fn_2d)
        both = ct.valid_mask & before_cut
        phi_rmse = float(np.sqrt(np.mean(np.sum((ct.coords[both] - phi_exact[both]) ** 2, axis=1))))
        ws_both = ws.valid_mask & before_cut
        pts_rec = ws.coords[ws_both]
        c_true_vals = np.asarray(c_fn_3d(pts_rec.T), dtype=np.float64)
        c_rmse = float(np.sqrt(np.mean((ws.c_hat[ws_both] - c_true_vals) ** 2)))
        c_rel = c_rmse / float(np.sqrt(np.mean(c_true_vals**2)))

        slice_rmses = _plot_wavespeed_3d(
            args.output_dir,
            tier,
            suffix,
            ct,
            ws,
            phi_exact,
            before_cut,
            c_fn_3d,
            y_grid_shape,
            title_tag,
        )
        print(
            f"[3D Wave Speed] valid={int(np.sum(ws.valid_mask))}/{ws.valid_mask.size} "
            f"(folds_masked={ws.spline_params['n_folds_masked']}), "
            f"pre-cut Phi RMSE={phi_rmse:.4f}, c RMSE={c_rmse:.4f} (rel={100 * c_rel:.2f}%), "
            f"inversion_time={t_inv:.1f}s",
            flush=True,
        )
        for k, v in slice_rmses.items():
            print(f"  Slice RMSE [{k}]: {v:.4f}", flush=True)
        print(
            f"[Done] Total wall time={time.perf_counter() - t_total:.1f}s, "
            f"peak RSS={_peak_rss_gb():.2f} GB. Plots saved to {args.output_dir}/",
            flush=True,
        )
    finally:
        oracle_2d.close()


if __name__ == "__main__":
    main()
