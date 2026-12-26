"""Two-lens inhomogeneous curved-disk BDF demo: auto alpha-selection & Baseline vs. Tier 3 comparison.

Reuses the exact two-lens curved P2 unit disk (active Q1 quarter-circle arc Gamma = [0, pi/2],
wide fast lens c_max ~ 1.75 + narrow slow lens c_min ~ 0.50) and both resolution tiers from
``examples/bcm/demo_bcm_two_lenses_gif.py``:
  - Baseline: h_scale=0.055, N_xs=59, N_ts=102 (dt_s=0.0100), N=6,018
  - Tier 3:   h_scale=0.040, N_xs=81, N_ts=137 (dt_s=0.0075), N=11,097

For each tier and target depth s:
  1. Loads (or records) the tier's archived trace dataset and assembles K_tilde, G, b.
  2. Automatically selects the Tikhonov regularization parameter alpha* on the slab support
     mask I_{tau_slab} via ``select_regularization_parameter`` (``l_curve``, ``morozov``,
     or ``quasi_optimality``) without using any ground truth, and holds that tier's alpha*
     fixed across tau_slab, tau_A, tau_B, tau_{A u B} so endpoint instabilities cancel.
  3. Reconstructs the BDF curve theta -> d_hat_h(y, s; z(theta)) and overlap diagnostics rho(r)
     and compares Baseline vs. Tier 3 against both the FEniCSx eikonal exact-volume ceiling
     d_h^exact and the true geodesic travel-time curve r_{x(y,s)}(theta).

Saves headless figures and cached results to ``outputs/``:
  - ``outputs/bdf_two_lenses_geometry.png``: wave speed ``c(x)``, normal geodesic ``x(y, t)``,
    wave caps ``cap_Gamma(y, s, h)``, and warped FEniCSx eikonal travel-time contours.
  - ``outputs/bdf_two_lenses_alpha_selection.png``: side-by-side Baseline vs. Tier 3 automatic
    ``alpha``-selection diagnostics (L-curve, Morozov discrepancy / curvature, slab volume stability).
  - ``outputs/bdf_two_lenses_tier_comparison.png``: Cartesian BDF curves ``d(theta_z)``, pure BC
    and total errors, and Check 4 normalized overlap curves ``rho(r)`` for Baseline vs. Tier 3.
  - ``outputs/bdf_two_lenses_polar.png``: Polar-coordinate BDF plot over the Q1 active sector
    ``theta_z in [0, 90 deg]`` where polar angle is the receiver angle ``theta_z`` on ``Gamma``
    (``0 deg``: slow-lens end, ``45 deg``: anchor ``y``, ``90 deg``: fast-lens end) and polar radius
    is the boundary distance ``r = d(theta_z)`` from ``x(y, s)`` to ``z(theta_z)`` (shorter travel
    times bend inward toward the origin; longer travel times bulge outward).
  - ``outputs/bdf_two_lenses_results.npz``: cached curves enabling instant re-plotting via ``--plot-only``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np

from bcm import (
    AlphaSelectionResult,
    BCVolumeEstimator,
    BoundaryControlSpace,
    BoundaryDistanceLookup,
    CircularArcCurve,
    BSplineBasis,
    FEniCSxEikonalOracle,
    GaussianLensSpeed,
    GeometricBoundaryBasis,
    TraceDataset,
    VolumeCache,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    build_volume_rhs_from_dataset,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    compute_boundary_distance_curve,
    compute_overlap_curve,
    compute_support_mask,
    create_adapted_disk_with_arc_2d,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    make_first_arrival_provider,
    make_tau_cap,
    make_tau_slab,
    pick_boundary_distances_from_traces,
    record_response_tensor,
    select_regularization_parameter,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.sources import create_lagrange_space


TWO_LENS_SPEED = GaussianLensSpeed(
    c0=1.0,
    lenses=(
        (-0.25, 0.35, 0.24, +0.75),  # wide high-velocity lens (c_max ~ 1.75)
        (0.30, -0.25, 0.16, -0.50),  # narrow low-velocity lens (c_min ~ 0.50)
    ),
)

TIER_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline",
        "n_xs": 59,
        "n_ts": 102,
        "substeps": 6,
        "h_scale": 0.055,
        "h_min": 0.025,
        "h_max": 0.095,
        "control_degree": 2,
        "h5": Path("outputs/bcm_disk_two_lenses_traces.h5"),
        "h5_discrete": Path("outputs/bcm_disk_two_lenses_discrete_traces.h5"),
    },
    "tier3": {
        "label": "Tier 3",
        "n_xs": 81,
        "n_ts": 137,
        "substeps": 6,
        "h_scale": 0.040,
        "h_min": 0.018,
        "h_max": 0.075,
        "control_degree": 2,
        "h5": Path("outputs/bcm_disk_two_lenses_tier3_traces.h5"),
        "h5_discrete": Path("outputs/bcm_disk_two_lenses_tier3_discrete_traces.h5"),
    },
}


@dataclass
class _TierData:
    key: str
    label: str
    T: float
    basis: BSplineBasis
    control_space: Any
    K_tilde: np.ndarray
    G: Any
    b: np.ndarray
    data_lookup: BoundaryDistanceLookup
    reciprocity_err: float
    asymmetry_rel: float
    gen_lambda_min: float
    delta_op: float
    alpha_floor: float


def _load_or_record_tier(
    tier_key: str,
    T_default: float,
    n_workers: int,
    *,
    acquisition_mode: str = "discrete_receivers",
    noise_level_rel: float = 0.0,
    noise_seed: int = 0,
    morozov_tau: float = 1.05,
    bc_type: str = "neumann",
    spline_degree: int | None = None,
    right_unclamped: int | None = None,
    reg_norm: str = "l2",
) -> _TierData:
    preset = TIER_PRESETS[tier_key]
    p_deg: int = (
        int(spline_degree)
        if spline_degree is not None
        else (5 if bc_type == "dirichlet" else 3)
    )
    r_unc: int = (
        int(right_unclamped)
        if right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    is_dton_refined = bc_type == "dirichlet"
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if is_dton_refined else ""
    is_disc = acquisition_mode == "discrete_receivers"
    base_h5: Path = preset["h5_discrete"] if is_disc else preset["h5"]
    tag_h5 = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    h5_path = (
        base_h5.with_name(base_h5.stem.replace("_traces", f"{tag_h5}_traces") + base_h5.suffix)
        if tag_h5
        else base_h5
    )

    if h5_path.exists():
        print(f"[{preset['label']}] Loading archived traces ({bc_type}) from {h5_path} ...", flush=True)
        ds = TraceDataset.load(h5_path)
        h_scale = float(ds.metadata.get("h_scale", preset["h_scale"]))
        h_min = float(ds.metadata.get("h_min", preset["h_min"]))
        h_max = float(ds.metadata.get("h_max", preset["h_max"]))
        control_degree = int(ds.metadata.get("control_degree", preset["control_degree"]))
    else:
        print(
            f"[{preset['label']}] Recording traces (bc={bc_type}, mode={acquisition_mode}) -> {h5_path} (workers={n_workers}) ...",
            flush=True,
        )
        if is_dton_refined:
            h_scale = 0.028 if tier_key == "tier3" else 0.038
            h_min = 0.013 if tier_key == "tier3" else 0.017
            h_max = 0.052 if tier_key == "tier3" else 0.068
            n_ts_rec = 198 if tier_key == "tier3" else 148
        else:
            h_scale = float(preset["h_scale"])
            h_min = float(preset["h_min"])
            h_max = float(preset["h_max"])
            n_ts_rec = int(preset["n_ts"])
        control_degree = int(preset["control_degree"])
        basis_rec = BSplineBasis(T=T_default, n_ts=n_ts_rec, degree=p_deg)
        sub_rec = 10 if bc_type == "dirichlet" else int(preset["substeps"])
        grid_rec = basis_rec.recording_grid(substeps_per_spline=sub_rec)
        r_tags = (1, 2) if bc_type == "dirichlet" else None
        if is_disc:
            q1_arc = CircularArcCurve((0.0, 0.0), 1.0, 0.0, 0.5 * math.pi, closed=False)
            geom_basis = GeometricBoundaryBasis.uniform(q1_arc, n_xs=int(preset["n_xs"]), degree=control_degree)
            dt_fem_rec = grid_rec.dt_r * 0.83  # non-commensurate
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(
                    create_adapted_disk_with_arc_2d,
                    c_func=TWO_LENS_SPEED,
                    h_scale=h_scale,
                    h_min=h_min,
                    h_max=h_max,
                    mesh_order=2,
                ),
                time_config=TimeStepperConfig.suzuki4(dt=dt_fem_rec, t_end=2.0 * T_default + 2.0 * dt_fem_rec),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=TWO_LENS_SPEED,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=geom_basis,
                receiver_oversampling=2.0,
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
        else:
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(
                    create_adapted_disk_with_arc_2d,
                    c_func=TWO_LENS_SPEED,
                    h_scale=h_scale,
                    h_min=h_min,
                    h_max=h_max,
                    mesh_order=2,
                ),
                time_config=TimeStepperConfig.suzuki4(
                    dt=grid_rec.dt_r, t_end=2.0 * T_default, n_steps=grid_rec.n_tr - 1
                ),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=TWO_LENS_SPEED,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=control_degree,
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
        ds = record_response_tensor(
            basis_rec,
            grid_rec,
            worker_factory=factory,
            n_workers=n_workers,
            store_receiver_traces=(is_disc and bc_type == "neumann"),
            archive_path=h5_path,
            metadata={
                "geometry": "unit_disk_p2_quarter_arc_two_lenses",
                "tier": tier_key,
                "method": "suzuki4",
                "h_scale": h_scale,
                "h_min": h_min,
                "h_max": h_max,
                "control_degree": control_degree,
            },
        )

    if r_unc != 0:
        ds = ds.with_right_unclamped(r_unc)
    ds_use, _ = inject_dataset_noise(ds, noise_level_rel, seed=noise_seed)
    D_use = ds_use.D
    U_use = ds_use.U_rec
    recip = check_discrete_reciprocity(D_use)
    basis = ds.basis
    grid = ds.grid

    cs: Any
    if ds.control_basis is not None:
        # Pure geometric basis from archive: zero true-c mesh rebuild (IC-6 fix!)
        cs = ds.control_basis
    else:
        bundle = create_adapted_disk_with_arc_2d(
            c_func=TWO_LENS_SPEED,
            h_scale=h_scale,
            h_min=h_min,
            h_max=h_max,
            mesh_order=2,
            comm=MPI.COMM_SELF,
        )
        V = create_lagrange_space(bundle.mesh, 2)
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh,
            V,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=control_degree,
            zero_endpoints=(bc_type == "dirichlet"),
        )
        if cs.n_xs != ds.n_xs or float(np.max(np.abs(cs.dof_coords - ds.dof_coords))) > 1e-10:
            raise RuntimeError(
                f"[{preset['label']}] Rebuilt boundary control space (n_xs={cs.n_xs}) does not match "
                f"archived dataset {h5_path} (n_xs={ds.n_xs})."
            )

    conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="auto")
    if reg_norm == "h1":
        h_x_c = float(cs.h_panel) if hasattr(cs, "h_panel") else float(
            np.median(np.sort(np.linalg.norm(cs.dof_coords[:, None, :2] - cs.dof_coords[None, :, :2], axis=2), axis=1)[:, 1])
        )
        G = build_spacetime_sobolev_gram(
            basis.gram_matrix(), cs.G_x, basis.stiffness_matrix(), cs.K_x,
            beta_t=0.0, beta_x=(2.0 * h_x_c) ** 2,
        )
    else:
        G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b = build_volume_rhs_from_dataset(ds_use, quadrature="auto")
    spec_full = check_generalized_spectrum(conn.K_tilde, G)
    est_op = estimate_operator_noise_norm(
        basis, grid, G, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
    )
    # Full-mask floor guarantees SPD across every nested cap/union mask via Cauchy interlacing
    alpha_floor = max(float(morozov_tau) * est_op.delta_op, 1.2 * spec_full.spd_alpha_floor)

    # Data-driven boundary-to-boundary travel times picked purely from traces (IC-3 fix!)
    fa = pick_boundary_distances_from_traces(
        D_use,
        grid.times,
        cs.dof_coords,
        basis.dt_s,
        G_x=cs.G_x,
        U_rec=U_use,
        receiver_coords=ds.receiver_coords,
        bc_type=bc_type,  # type: ignore[arg-type]
    )
    data_lookup = BoundaryDistanceLookup.from_provider(
        fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
    )

    print(
        f"  [{preset['label']}] mode={ds.metadata.get('acquisition_mode', acquisition_mode)}, "
        f"N_xs={cs.n_xs}, N_ts={basis.n_ts} (dt_s={basis.dt_s:.5f}), N={conn.size:,}, "
        f"recip={recip.max_rel_error:.2e}, asym={conn.asymmetry_rel:.2e}, "
        f"gen_lmin={spec_full.lambda_min:.2e}, delta_op={est_op.delta_op:.2e}, "
        f"floor={alpha_floor:.2e}, assemble={conn.assembly_time:.2f}s",
        flush=True,
    )
    return _TierData(
        key=tier_key,
        label=str(preset["label"]),
        T=basis.T,
        basis=basis,
        control_space=cs,
        K_tilde=conn.K_tilde,
        G=G,
        b=b,
        data_lookup=data_lookup,
        reciprocity_err=recip.max_rel_error,
        asymmetry_rel=conn.asymmetry_rel,
        gen_lambda_min=spec_full.lambda_min,
        delta_op=est_op.delta_op,
        alpha_floor=alpha_floor,
    )


def _select_alpha_for_slab(
    tier: _TierData,
    s: float,
    alpha_method: str,
    alpha_range: tuple[float, float],
    n_grid: int,
    refine_steps: int,
    noise_level_rel: float,
    morozov_tau: float,
    support_mode: str,
) -> AlphaSelectionResult:
    active_slab = compute_support_mask(
        tier.basis,
        tier.control_space,
        tau=float(s),
        support_mode=support_mode,
    )
    extra: dict[str, Any] = {}
    if tier.alpha_floor > 0.0:
        extra["alpha_floor"] = tier.alpha_floor
    if alpha_method == "morozov":
        extra["noise_level_rel"] = float(noise_level_rel)
        extra["morozov_tau"] = float(morozov_tau)
    elif alpha_method in ("operator_floor", "generalized_discrepancy"):
        extra["operator_noise_norm"] = tier.delta_op
        extra["morozov_tau"] = float(morozov_tau)

    return select_regularization_parameter(
        tier.K_tilde,
        tier.G,
        tier.b,
        active_indices=active_slab,
        method=alpha_method,
        alpha_range=alpha_range,
        n_grid=n_grid,
        refine_steps=refine_steps,
        n_ts=tier.basis.n_ts,
        n_xs=tier.control_space.n_xs,
        solver="direct",
        **extra,
    )


def _plot_geometry_and_geodesics(
    oracle: FEniCSxEikonalOracle,
    y: np.ndarray,
    nu: np.ndarray,
    depths: list[float],
    h_cap: float,
    out_path: Path,
) -> None:
    """Plot the two-lens wave speed, curved normal geodesic, wave caps, and warped travel-time contours."""
    n_g = 220
    xs = np.linspace(-1.0, 1.0, n_g)
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    inside = R <= 1.0 - 1e-4
    pts_in = np.column_stack([X[inside], Y[inside]])
    pts_3 = np.vstack([pts_in.T, np.zeros(pts_in.shape[0])])

    C_grid = np.full_like(X, np.nan)
    C_grid[inside] = TWO_LENS_SPEED(pts_3)

    d_gam_grid = np.full_like(X, np.nan)
    d_gam_grid[inside] = oracle.distance_to_gamma(pts_in)

    d_y_grid = np.full_like(X, np.nan)
    d_y_grid[inside] = oracle.distance_from_point(y, pts_in)

    s_deep = max(depths)
    x_deep = oracle.normal_geodesic_point(y, nu, s_deep, TWO_LENS_SPEED.c_and_grad)
    d_deep_grid = np.full_like(X, np.nan)
    d_deep_grid[inside] = oracle.distance_from_point(x_deep, pts_in)

    # Trace dense normal geodesic trajectory from t=0 to s_deep
    t_ray = np.linspace(0.0, s_deep, 41)
    ray_pts = np.vstack([oracle.normal_geodesic_point(y, nu, float(t), TWO_LENS_SPEED.c_and_grad) for t in t_ray])
    depth_pts = [oracle.normal_geodesic_point(y, nu, float(s), TWO_LENS_SPEED.c_and_grad) for s in depths]

    theta_c = np.linspace(0.0, 2.0 * math.pi, 240)
    theta_arc = np.linspace(0.0, 0.5 * math.pi, 100)
    fwhm_scale = math.sqrt(2.0 * math.log(2.0))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=150)

    # Panel 1: c(x), active arc, normal geodesic, slab wavefronts, and wave caps
    ax = axes[0]
    im0 = ax.pcolormesh(X, Y, C_grid, shading="auto", cmap="coolwarm", vmin=0.45, vmax=1.80)
    ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", lw=1.2)
    ax.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", lw=3.2, label=r"Active $\Gamma$ (Q1 arc)")
    for cx, cy, sig, amp in TWO_LENS_SPEED.lenses:
        rf = sig * fwhm_scale
        col = "#d95f02" if amp > 0 else "#1f78b4"
        lbl = "Fast lens ($c_{\\max}\\approx 1.75$)" if amp > 0 else "Slow lens ($c_{\\min}\\approx 0.50$)"
        ax.plot(cx + rf * np.cos(theta_c), cy + rf * np.sin(theta_c), ls=":", color=col, lw=1.6, label=lbl)

    colors_s = ["#111111", "#6a3d9a", "#b15928"]
    for idx_s, (s, x_s) in enumerate(zip(depths, depth_pts, strict=True)):
        col_s = colors_s[idx_s % len(colors_s)]
        ax.contour(X, Y, d_gam_grid, levels=[s], colors=[col_s], linewidths=1.2, linestyles="--")
        # Highlight wave cap cap_Gamma(y, s, h) = {d_y <= s+h} \ {d_gam < s}
        cap_mask = np.where(inside & (d_y_grid <= s + h_cap) & (d_gam_grid >= s), 1.0, np.nan)
        ax.pcolormesh(X, Y, cap_mask, shading="auto", cmap="autumn", alpha=0.75)
        ax.scatter([x_s[0]], [x_s[1]], color=col_s, edgecolor="white", s=55, zorder=6, label=rf"$x(y, s={s:.2f})$")

    ax.plot(ray_pts[:, 0], ray_pts[:, 1], "k-", lw=1.8, zorder=5, label=r"Normal geodesic $x(y, t)$")
    ax.scatter([y[0]], [y[1]], color="#1a9850", edgecolor="black", s=65, zorder=7, label=r"Anchor $y$ ($\theta=\pi/4$)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(rf"Two-Lens Speed $c(x)$, Normal Geodesic & Wave Caps ($h={h_cap}$)")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04, label="$c(x)$")

    # Panel 2: Warped travel-time contours from x(y, s_deep)
    ax = axes[1]
    levels_d = np.linspace(0.05, 1.15, 23)
    cf = ax.contourf(X, Y, d_deep_grid, levels=levels_d, cmap="viridis")
    ax.contour(X, Y, d_deep_grid, levels=levels_d[::2], colors="white", linewidths=0.7, alpha=0.8)
    ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", lw=1.2)
    ax.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", lw=3.2)
    for cx, cy, sig, _amp in TWO_LENS_SPEED.lenses:
        rf = sig * fwhm_scale
        ax.plot(cx + rf * np.cos(theta_c), cy + rf * np.sin(theta_c), ls=":", color="white", lw=1.3, alpha=0.9)
    ax.scatter([x_deep[0]], [x_deep[1]], color="tab:red", edgecolor="white", s=70, zorder=7)
    ax.set_aspect("equal")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(rf"Warped Travel Time $d_g(x(y, {s_deep:.2f}), \cdot)$ via FEniCSx Eikonal")
    fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, label=r"$d_g(x(y, s), \cdot)$")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved geometry plot: {out_path}", flush=True)


def _plot_alpha_selection_comparison(
    sel_by_tier: dict[str, AlphaSelectionResult],
    s_ref: float,
    alpha_method: str,
    out_path: Path,
    *,
    acquisition_mode: str = "discrete_receivers",
    trace_noise_rel: float = 0.0,
) -> None:
    """Plot side-by-side auto alpha-selection diagnostics for Baseline vs. Tier 3."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=150)
    colors = {"baseline": "#1f77b4", "tier3": "#d62728"}
    markers = {"baseline": "o", "tier3": "s"}

    for key, sel in sel_by_tier.items():
        valid = np.isfinite(sel.solution_norms) & np.isfinite(sel.residual_norms)
        alphas = sel.alphas[valid]
        etas = sel.solution_norms[valid]
        rhos = sel.residual_norms[valid]
        kappas = sel.curvatures[valid]
        q_scores = sel.quasi_opt_scores[valid]
        vols = sel.volume_estimates[valid]
        idx_star = int(np.argmin(np.abs(alphas - sel.alpha)))
        lbl = f"{TIER_PRESETS[key]['label']} ($\\alpha^*={sel.alpha:.2e}$)"
        col = colors[key]
        mk = markers[key]

        # Panel 1: L-curve
        axes[0].loglog(rhos, etas, f"{mk}-", color=col, lw=1.5, ms=4, label=lbl)
        axes[0].loglog([rhos[idx_star]], [etas[idx_star]], "*", color=col, ms=13, markeredgecolor="k", zorder=6)

        # Panel 2: Curvature or Quasi-optimality depending on method
        if alpha_method == "quasi_optimality":
            axes[1].semilogx(alphas, q_scores, f"{mk}-", color=col, lw=1.5, ms=4, label=lbl)
            axes[1].axvline(sel.alpha, color=col, ls="--", lw=1.1, alpha=0.8)
            axes[1].set_ylabel(r"Quasi-Opt. $Q_{\mathrm{rel}}(\alpha)$")
            axes[1].set_title(r"Quasi-Optimality $Q_{\mathrm{rel}}(\alpha)$")
        elif alpha_method == "l_curve":
            axes[1].semilogx(alphas, kappas, f"{mk}-", color=col, lw=1.5, ms=4, label=lbl)
            axes[1].axvline(sel.alpha, color=col, ls="--", lw=1.1, alpha=0.8)
            axes[1].set_ylabel(r"Analytical Curvature $\kappa(\alpha)$")
            axes[1].set_title(r"Analytical L-Curve Curvature $\kappa(\alpha)$")
        else:
            rel_rho = rhos / max(sel.b_gram_inv_norm, 1e-30)
            axes[1].loglog(alphas, rel_rho, f"{mk}-", color=col, lw=1.5, ms=4, label=lbl)
            axes[1].axvline(sel.alpha, color=col, ls="--", lw=1.1, alpha=0.8)
            if sel.morozov_target is not None and sel.b_gram_inv_norm > 0.0:
                axes[1].axhline(sel.morozov_target / sel.b_gram_inv_norm, color="k", ls=":", lw=1.1)
            axes[1].set_ylabel(r"Relative Discrepancy $\rho(\alpha)/\|b\|_{G^{-1}}$")
            axes[1].set_title("Morozov Discrepancy Curve")

        # Panel 3: Slab volume stability vs alpha
        axes[2].semilogx(alphas, vols, f"{mk}-", color=col, lw=1.5, ms=4, label=lbl)
        axes[2].axvline(sel.alpha, color=col, ls="--", lw=1.1, alpha=0.8)

    axes[0].set_xlabel(r"Residual $\rho(\alpha) = \|\tilde{K}f_\alpha - b\|_{G^{-1}}$")
    axes[0].set_ylabel(r"Control Norm $\eta(\alpha) = \|f_\alpha\|_G$")
    axes[0].set_title("Log-Log L-Curve (Baseline vs. Tier 3)")
    axes[0].grid(True, which="both", alpha=0.28)
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel(r"Regularization $\alpha$")
    axes[1].grid(True, which="both", alpha=0.28)
    axes[1].legend(fontsize=8.5)

    axes[2].set_xlabel(r"Regularization $\alpha$")
    axes[2].set_ylabel(r"Slab Area Estimate $\hat{m}(s; \alpha)$")
    axes[2].set_title(rf"Slab Volume $\hat{{m}}(\tau_{{\mathrm{{slab}}}})$ vs. $\alpha$ ($s={s_ref:.2f}$)")
    axes[2].grid(True, which="both", alpha=0.28)
    axes[2].legend(fontsize=8.5)

    mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
    noise_desc = "noise-free" if trace_noise_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={trace_noise_rel:.1e}$"
    fig.suptitle(
        rf"Two-Lens Disk Automatic $\alpha$-Selection ({mode_desc}, {noise_desc}, method={alpha_method!r}, slab $s={s_ref:.2f}$)",
        fontsize=11.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved alpha-selection plot: {out_path}", flush=True)


def _plot_tier_bdf_comparison(
    depth_records: list[dict[str, Any]],
    theta_y: float,
    h_cap: float,
    alpha_method: str,
    out_path: Path,
    *,
    acquisition_mode: str = "discrete_receivers",
    trace_noise_rel: float = 0.0,
) -> None:
    """Plot Baseline vs. Tier 3 BDF curves, errors, and overlap curves across target depths."""
    n_rows = len(depth_records)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16.5, 4.5 * n_rows), squeeze=False, dpi=150)

    for row, rec in enumerate(depth_records):
        s = rec["s"]
        thetas = rec["thetas"]
        r_true = rec["r_true"]
        r_homog = rec["r_homog"]
        d_ex = rec["d_exact"]
        b_res = rec["tiers"]["baseline"]
        t_res = rec["tiers"]["tier3"]

        # Col 1: BDF Curves
        ax = axes[row, 0]
        ax.plot(thetas, r_homog, ":", color="0.55", lw=1.4, label=r"Homogeneous $c\equiv 1$ ref")
        ax.plot(thetas, r_true, "k-", lw=2.2, label=r"True $r_{x(y,s)}(\theta)$")
        ax.plot(thetas, d_ex, "k--", lw=1.5, label=r"$d_h^{\mathrm{exact}}(\theta)$")
        ax.plot(
            thetas,
            b_res["d_hat"],
            "o-",
            color="#1f77b4",
            ms=4.5,
            lw=1.4,
            label=rf"Baseline ($\alpha^*={b_res['alpha']:.1e}$)",
        )
        ax.plot(
            thetas,
            t_res["d_hat"],
            "s-",
            color="#d62728",
            ms=4.2,
            lw=1.5,
            label=rf"Tier 3 ($\alpha^*={t_res['alpha']:.1e}$)",
        )
        ax.axvline(theta_y, color="#1a9850", ls=":", lw=1.0, alpha=0.7)
        ax.set_xlabel(r"Receiver angle $\theta_z$ (rad)  [0: slow lens side, $\pi/2$: fast lens side]")
        ax.set_ylabel("Boundary distance")
        ax.set_title(rf"Depth $s={s:.2f}$ ($h={h_cap}$): Baseline vs. Tier 3 BDF")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper center")

        # Col 2: Pure BC error & Total error comparison
        ax = axes[row, 1]
        ax.plot(
            thetas,
            b_res["d_hat"] - d_ex,
            "o-",
            color="#1f77b4",
            ms=4.2,
            lw=1.4,
            label=f"Baseline pure BC (RMSE={b_res['rmse_bc']:.4f})",
        )
        ax.plot(
            thetas,
            t_res["d_hat"] - d_ex,
            "s-",
            color="#d62728",
            ms=4.2,
            lw=1.5,
            label=f"Tier 3 pure BC (RMSE={t_res['rmse_bc']:.4f})",
        )
        ax.plot(
            thetas,
            b_res["d_hat"] - r_true,
            "o--",
            color="#1f77b4",
            ms=3.5,
            lw=1.1,
            alpha=0.65,
            label=f"Baseline total (RMSE={b_res['rmse_true']:.4f})",
        )
        ax.plot(
            thetas,
            t_res["d_hat"] - r_true,
            "s--",
            color="#d62728",
            ms=3.5,
            lw=1.1,
            alpha=0.65,
            label=f"Tier 3 total (RMSE={t_res['rmse_true']:.4f})",
        )
        ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
        ax.set_xlabel(r"Receiver angle $\theta_z$ (rad)")
        ax.set_ylabel("Distance error")
        ax.set_title(rf"Depth $s={s:.2f}$: Reconstruction Errors")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8)

        # Col 3: Check 4 Overlap curve rho(r) at diagnostic receiver
        ax = axes[row, 2]
        ov_ex = rec["overlap_exact"]
        ov_b = b_res["overlap"]
        ov_t = t_res["overlap"]
        ax.plot(ov_ex.r_grid, ov_ex.rho_grid, "k-", lw=2.0, label="Exact $\\rho(r)$")
        ax.plot(ov_b.r_grid, ov_b.rho_grid, "o-", color="#1f77b4", ms=4.0, lw=1.3, label="Baseline $\\hat{\\rho}(r)$")
        ax.plot(ov_t.r_grid, ov_t.rho_grid, "s-", color="#d62728", ms=4.0, lw=1.4, label="Tier 3 $\\hat{\\rho}(r)$")
        ax.axhline(0.5, color="gray", ls=":", lw=1.1)
        ax.set_ylim(-0.15, 1.15)
        ax.set_xlabel("Trial excess radius $r$")
        ax.set_ylabel(r"Normalized overlap $\rho(r) = V_\cap(r) / V_y$")
        ax.set_title(rf"Overlap Curve at $\theta_z={rec['overlap_theta']:.2f}$ rad")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0)

    mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
    noise_desc = "noise-free" if trace_noise_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={trace_noise_rel:.1e}$"
    fig.suptitle(
        rf"Two-Lens Curved Disk Oracle-Free BDF: Baseline vs. Tier 3 ({mode_desc}, {noise_desc}, auto $\alpha$: {alpha_method})",
        fontsize=12.0,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tier-comparison plot: {out_path}", flush=True)


def _plot_polar_bdf_comparison(
    depth_records: list[dict[str, Any]],
    theta_y: float,
    h_cap: float,
    alpha_method: str,
    out_path: Path,
    *,
    acquisition_mode: str = "discrete_receivers",
    trace_noise_rel: float = 0.0,
) -> None:
    """Plot Baseline vs. Tier 3 BDF curves in polar coordinates (angle theta_z, radius d(theta_z))."""
    n_cols = len(depth_records)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(6.4 * n_cols, 5.8),
        subplot_kw={"projection": "polar"},
        squeeze=False,
        dpi=150,
    )

    for col, rec in enumerate(depth_records):
        ax = axes[0, col]
        s = rec["s"]
        thetas = rec["thetas"]
        r_true = rec["r_true"]
        r_homog = rec["r_homog"]
        d_ex = rec["d_exact"]
        b_res = rec["tiers"]["baseline"]
        t_res = rec["tiers"]["tier3"]

        ax.plot(thetas, r_homog, ":", color="0.55", lw=1.5, label=r"Homogeneous $c\equiv 1$")
        ax.plot(thetas, r_true, "k-", lw=2.3, label=r"True $r_{x(y,s)}(\theta)$")
        ax.plot(thetas, d_ex, "k--", lw=1.5, label=r"$d_h^{\mathrm{exact}}(\theta)$")
        ax.plot(
            thetas,
            b_res["d_hat"],
            "o-",
            color="#1f77b4",
            ms=5.0,
            lw=1.5,
            label=rf"Baseline (RMSE={b_res['rmse_bc']:.4f}, $\alpha^*={b_res['alpha']:.1e}$)",
        )
        ax.plot(
            thetas,
            t_res["d_hat"],
            "s-",
            color="#d62728",
            ms=4.6,
            lw=1.6,
            label=rf"Tier 3 (RMSE={t_res['rmse_bc']:.4f}, $\alpha^*={t_res['alpha']:.1e}$)",
        )

        r_max_plot = float(max(np.max(r_true), np.max(r_homog), np.max(b_res["d_hat"]), np.max(t_res["d_hat"]))) + 0.08
        ax.plot([theta_y, theta_y], [0.0, r_max_plot], color="#1a9850", ls=":", lw=1.2, alpha=0.8)
        ax.set_thetamin(0.0)
        ax.set_thetamax(90.0)
        ax.set_rmax(r_max_plot)
        ax.set_rlabel_position(12.0)
        ax.grid(True, alpha=0.35)
        ax.set_title(
            rf"Depth $s={s:.2f}$ ($h={h_cap}$) — Polar BDF $r = d(\theta_z)$"
            "\n"
            r"$0^\circ$: slow lens side   |   $45^\circ$: anchor $y$   |   $90^\circ$: fast lens side",
            fontsize=10,
            pad=14,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.0, framealpha=0.92)

    mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
    noise_desc = "noise-free" if trace_noise_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={trace_noise_rel:.1e}$"
    fig.suptitle(
        rf"Two-Lens Curved Disk Oracle-Free BDF in Polar Coordinates ({mode_desc}, {noise_desc}, auto $\alpha$: {alpha_method})",
        fontsize=12.0,
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved polar BDF plot: {out_path}", flush=True)


def _save_depth_records_npz(
    depth_records: list[dict[str, Any]],
    theta_y: float,
    h_cap: float,
    alpha_method: str,
    path: Path,
    *,
    acquisition_mode: str = "discrete_receivers",
    trace_noise_rel: float = 0.0,
) -> None:
    payload: dict[str, Any] = {
        "n_depths": np.int64(len(depth_records)),
        "theta_y": np.float64(theta_y),
        "h_cap": np.float64(h_cap),
        "alpha_method": np.array(alpha_method),
        "acquisition_mode": np.array(acquisition_mode),
        "trace_noise_rel": np.float64(trace_noise_rel),
    }
    for i, rec in enumerate(depth_records):
        p = f"d{i}_"
        payload[p + "s"] = np.float64(rec["s"])
        payload[p + "thetas"] = rec["thetas"]
        payload[p + "r_true"] = rec["r_true"]
        payload[p + "r_homog"] = rec["r_homog"]
        payload[p + "d_exact"] = rec["d_exact"]
        payload[p + "overlap_theta"] = np.float64(rec["overlap_theta"])
        payload[p + "ov_ex_r"] = rec["overlap_exact"].r_grid
        payload[p + "ov_ex_rho"] = rec["overlap_exact"].rho_grid
        for key in ("baseline", "tier3"):
            tr = rec["tiers"][key]
            kp = f"{p}{key}_"
            payload[kp + "alpha"] = np.float64(tr["alpha"])
            payload[kp + "d_hat"] = tr["d_hat"]
            payload[kp + "rmse_bc"] = np.float64(tr["rmse_bc"])
            payload[kp + "max_bc"] = np.float64(tr["max_bc"])
            payload[kp + "rmse_true"] = np.float64(tr["rmse_true"])
            payload[kp + "ov_r"] = tr["overlap"].r_grid
            payload[kp + "ov_rho"] = tr["overlap"].rho_grid
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    print(f"Saved cached BDF results: {path}", flush=True)


def _load_depth_records_npz(path: Path) -> tuple[list[dict[str, Any]], float, float, str, str, float]:
    from types import SimpleNamespace

    with np.load(path, allow_pickle=False) as d:
        n_depths = int(d["n_depths"])
        theta_y = float(d["theta_y"])
        h_cap = float(d["h_cap"])
        alpha_method = str(d["alpha_method"])
        acquisition_mode = str(d["acquisition_mode"]) if "acquisition_mode" in d else "exact_galerkin"
        trace_noise_rel = float(d["trace_noise_rel"]) if "trace_noise_rel" in d else 0.0
        records: list[dict[str, Any]] = []
        for i in range(n_depths):
            p = f"d{i}_"
            tiers_dict: dict[str, Any] = {}
            for key in ("baseline", "tier3"):
                kp = f"{p}{key}_"
                tiers_dict[key] = {
                    "alpha": float(d[kp + "alpha"]),
                    "d_hat": np.asarray(d[kp + "d_hat"], dtype=np.float64),
                    "rmse_bc": float(d[kp + "rmse_bc"]),
                    "max_bc": float(d[kp + "max_bc"]),
                    "rmse_true": float(d[kp + "rmse_true"]),
                    "overlap": SimpleNamespace(
                        r_grid=np.asarray(d[kp + "ov_r"], dtype=np.float64),
                        rho_grid=np.asarray(d[kp + "ov_rho"], dtype=np.float64),
                    ),
                }
            records.append(
                {
                    "s": float(d[p + "s"]),
                    "thetas": np.asarray(d[p + "thetas"], dtype=np.float64),
                    "r_true": np.asarray(d[p + "r_true"], dtype=np.float64),
                    "r_homog": np.asarray(d[p + "r_homog"], dtype=np.float64),
                    "d_exact": np.asarray(d[p + "d_exact"], dtype=np.float64),
                    "overlap_theta": float(d[p + "overlap_theta"]),
                    "overlap_exact": SimpleNamespace(
                        r_grid=np.asarray(d[p + "ov_ex_r"], dtype=np.float64),
                        rho_grid=np.asarray(d[p + "ov_ex_rho"], dtype=np.float64),
                    ),
                    "tiers": tiers_dict,
                }
            )
    return records, theta_y, h_cap, alpha_method, acquisition_mode, trace_noise_rel


def main() -> None:
    t_wall0 = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Two-lens inhomogeneous curved disk BDF demo with auto alpha selection and Baseline vs. Tier 3 comparison"
    )
    parser.add_argument(
        "--alpha-method",
        choices=("operator_floor", "generalized_discrepancy", "l_curve", "quasi_optimality", "morozov"),
        default="l_curve",
        help="Principled ground-truth-free alpha selection rule (default: l_curve floored by operator noise)",
    )
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N)",
    )
    parser.add_argument(
        "--spline-degree",
        type=int,
        choices=(3, 4, 5),
        default=None,
        help="Temporal cardinal B-spline degree p (default: 5 for D-to-N, 3 for N-to-D).",
    )
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
        help="Boundary acquisition mode (default: discrete_receivers; exact_galerkin for verification)",
    )
    parser.add_argument(
        "--trace-noise-rel",
        type=float,
        default=0.0,
        help="Relative Gaussian noise injected into D before inversion (0.0 = noise-free)",
    )
    parser.add_argument("--noise-seed", type=int, default=0, help="PRNG seed for trace noise")
    parser.add_argument("--alpha-min", type=float, default=1e-8)
    parser.add_argument("--alpha-max", type=float, default=1e-2)
    parser.add_argument("--alpha-grid", type=int, default=13)
    parser.add_argument("--alpha-refine", type=int, default=3)
    parser.add_argument("--noise-level-rel", type=float, default=1e-4, help="Relative discrepancy for --alpha-method morozov")
    parser.add_argument("--morozov-tau", type=float, default=1.05)
    parser.add_argument("--depths", type=float, nargs="+", default=[0.30, 0.50], help="Target depths s")
    parser.add_argument("--h", type=float, default=0.04, help="Wave-cap height h")
    parser.add_argument("--n-receivers", type=int, default=13, help="Number of receiver points along Q1 arc Gamma")
    parser.add_argument("--support-mode", choices=("centered", "nodal", "strict"), default="centered")
    parser.add_argument("--xtol", type=float, default=2e-3, help="1D bisection tolerance")
    parser.add_argument(
        "--right-unclamped",
        type=int,
        default=None,
        help="Number of right-endpoint temporal splines crossing t=T (default: (p+1)//2 for D-to-N, 0 for N-to-D).",
    )
    parser.add_argument(
        "--reg-norm",
        choices=("l2", "h1"),
        default=None,
        help="Tikhonov penalty norm: 'l2' or space-time Sobolev 'h1' (default: 'h1' for D-to-N, 'l2' for N-to-D).",
    )
    parser.add_argument("--workers", type=int, default=min(14, max(1, os.cpu_count() or 1)))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--results-npz",
        type=Path,
        default=None,
        help="Path to save/load computed BDF curves (.npz); defaults to <output-dir>/bdf_two_lenses_results.npz",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Reload cached curves from --results-npz and regenerate Cartesian & polar plots immediately",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bc_type: str = args.bc_type
    if args.reg_norm is None:
        args.reg_norm = "h1" if bc_type == "dirichlet" else "l2"
    p_deg: int = (
        int(args.spline_degree)
        if args.spline_degree is not None
        else (5 if bc_type == "dirichlet" else 3)
    )
    r_unc_eff: int = (
        int(args.right_unclamped)
        if args.right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if bc_type == "dirichlet" else ""
    bc_suffix = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    extra_sfx = (f"_u{r_unc_eff}" if r_unc_eff > 0 else "") + (
        "_h1" if args.reg_norm == "h1" else ""
    )
    out_sfx = f"{bc_suffix}{extra_sfx}"
    results_npz: Path = (
        args.results_npz if args.results_npz is not None else out_dir / f"bdf_two_lenses{out_sfx}_results.npz"
    )

    if args.plot_only:
        depth_records, theta_y, h_cap, alpha_method, acq_mode_saved, noise_saved = _load_depth_records_npz(results_npz)
        _plot_tier_bdf_comparison(
            depth_records,
            theta_y=theta_y,
            h_cap=h_cap,
            alpha_method=alpha_method,
            out_path=out_dir / f"bdf_two_lenses{out_sfx}_tier_comparison.png",
            acquisition_mode=acq_mode_saved,
            trace_noise_rel=noise_saved,
        )
        _plot_polar_bdf_comparison(
            depth_records,
            theta_y=theta_y,
            h_cap=h_cap,
            alpha_method=alpha_method,
            out_path=out_dir / f"bdf_two_lenses{out_sfx}_polar.png",
            acquisition_mode=acq_mode_saved,
            trace_noise_rel=noise_saved,
        )
        return

    print("=" * 78)
    print(f"Two-Lens Curved Disk BDF Demo ({bc_type}): Auto alpha-Selection & Baseline vs. Tier 3")
    print("=" * 78)

    # 1. Load both BC tiers (reusing archived HDF5 trace datasets)
    tiers: dict[str, _TierData] = {
        key: _load_or_record_tier(
            key,
            T_default=1.05,
            n_workers=args.workers,
            acquisition_mode=args.acquisition_mode,
            noise_level_rel=args.trace_noise_rel,
            noise_seed=args.noise_seed,
            morozov_tau=args.morozov_tau,
            bc_type=bc_type,
            spline_degree=p_deg,
            right_unclamped=r_unc_eff,
            reg_norm=args.reg_norm,
        )
        for key in ("baseline", "tier3")
    }

    # 2. Build evaluation-only FEniCSx Eikonal Oracle on an INDEPENDENT finer curved mesh (IC-5 fix!)
    eik_bundle = create_adapted_disk_with_arc_2d(
        c_func=TWO_LENS_SPEED,
        h_scale=0.028,
        h_min=0.014,
        h_max=0.055,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    theta_y = 0.25 * math.pi
    y = np.array([math.cos(theta_y), math.sin(theta_y)], dtype=np.float64)
    nu = -y
    thetas = np.linspace(0.06, 0.5 * math.pi - 0.06, int(args.n_receivers), dtype=np.float64)
    z_pts = np.column_stack([np.cos(thetas), np.sin(thetas)])
    overlap_theta = 0.5 * math.pi - 0.22  # offset toward the fast lens
    z_overlap = np.array([math.cos(overlap_theta), math.sin(overlap_theta)], dtype=np.float64)

    with FEniCSxEikonalOracle(
        eik_bundle.mesh,
        c=TWO_LENS_SPEED,
        facet_tags=eik_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        betas_point=(2.0, 0.5, 0.15, 0.04),
        quad_subdivisions=5,
        quad_degree=3,
    ) as oracle:
        _plot_geometry_and_geodesics(
            oracle,
            y,
            nu,
            list(args.depths),
            float(args.h),
            out_dir / "bdf_two_lenses_geometry.png",
        )

        depth_records: list[dict[str, Any]] = []
        first_depth_sel: dict[str, AlphaSelectionResult] | None = None

        for s in args.depths:
            s_val = float(s)
            print(f"\n--- Depth s = {s_val:.2f}, cap height h = {args.h:.3f} ---", flush=True)
            r_true = oracle.true_bdf(y, nu, s_val, z_pts, TWO_LENS_SPEED.c_and_grad, cut_locus_tol=5e-3)
            r_homog = np.sqrt(1.0 + (1.0 - s_val) ** 2 - 2.0 * (1.0 - s_val) * np.cos(thetas - theta_y))

            # Exact-volume geometric distortion ceiling (Check 2)
            T_ref = tiers["tier3"].T
            res_ex = compute_boundary_distance_curve(
                volume_fn=lambda tau, _a: oracle.exact_domain_volume(tau),
                y=y,
                s=s_val,
                h=float(args.h),
                z_pts=z_pts,
                T=T_ref,
                dt_s=tiers["tier3"].basis.dt_s,
                alpha=0.0,
                oracle=oracle,
                xtol=1e-3,
            )
            ov_ex = compute_overlap_curve(
                volume_fn=lambda tau, _a: oracle.exact_domain_volume(tau),
                y=y,
                s=s_val,
                h=float(args.h),
                z=z_overlap,
                T=T_ref,
                dt_s=tiers["tier3"].basis.dt_s,
                alpha=0.0,
                oracle=oracle,
                n_samples=21,
            )
            exact_slab = oracle.exact_domain_volume(make_tau_slab(s_val, T_ref))
            exact_cap = oracle.exact_domain_volume(
                make_tau_cap(y, s_val, float(args.h), lambda x: oracle.distance_from_point(y, x[:2].T), T_ref)
            ) - exact_slab

            sel_this_depth: dict[str, AlphaSelectionResult] = {}
            tier_out: dict[str, dict[str, Any]] = {}

            for key in ("baseline", "tier3"):
                tier = tiers[key]
                t0 = time.perf_counter()
                sel = _select_alpha_for_slab(
                    tier=tier,
                    s=s_val,
                    alpha_method=args.alpha_method,
                    alpha_range=(args.alpha_min, args.alpha_max),
                    n_grid=args.alpha_grid,
                    refine_steps=args.alpha_refine,
                    noise_level_rel=args.noise_level_rel,
                    morozov_tau=args.morozov_tau,
                    support_mode=args.support_mode,
                )
                sel_this_depth[key] = sel
                alpha_star = sel.alpha

                est = BCVolumeEstimator(
                    tier.K_tilde,
                    tier.G,
                    tier.b,
                    tier.basis,
                    tier.control_space,
                    solver="direct",
                    support_mode=args.support_mode,
                    alpha_floor=max(0.0, -tier.gen_lambda_min),
                )
                vol_cache = VolumeCache()
                res_bc = compute_boundary_distance_curve(
                    volume_fn=est.compute_domain_volume,
                    y=y,
                    s=s_val,
                    h=float(args.h),
                    z_pts=z_pts,
                    T=tier.T,
                    dt_s=tier.basis.dt_s,
                    alpha=alpha_star,
                    dist_lookup=tier.data_lookup,
                    cache=vol_cache,
                    xtol=float(args.xtol),
                )
                ov_bc = compute_overlap_curve(
                    volume_fn=est.compute_domain_volume,
                    y=y,
                    s=s_val,
                    h=float(args.h),
                    z=z_overlap,
                    T=tier.T,
                    dt_s=tier.basis.dt_s,
                    alpha=alpha_star,
                    dist_lookup=tier.data_lookup,
                    n_samples=15,
                    cache=vol_cache,
                )
                elapsed = time.perf_counter() - t0

                rmse_bc = float(np.sqrt(np.mean((res_bc.d_hat - res_ex.d_hat) ** 2)))
                max_bc = float(np.max(np.abs(res_bc.d_hat - res_ex.d_hat)))
                rmse_true = float(np.sqrt(np.mean((res_bc.d_hat - r_true) ** 2)))
                slab_rel = (res_bc.m_slab - exact_slab) / exact_slab
                vy_rel = (res_bc.V_y - exact_cap) / exact_cap

                print(
                    f"  [{tier.label:8s}] alpha*({args.alpha_method})={alpha_star:.2e} | "
                    f"slab_err={100*slab_rel:+.2f}%, Vy_err={100*vy_rel:+.1f}% | "
                    f"RMSE(bc,ex)={rmse_bc:.4f}, max={max_bc:.4f}, RMSE(bc,true)={rmse_true:.4f} | "
                    f"solves={est.n_solves} (hits={est.n_cache_hits}), time={elapsed:.1f}s",
                    flush=True,
                )
                tier_out[key] = {
                    "alpha": alpha_star,
                    "d_hat": res_bc.d_hat,
                    "V_y": res_bc.V_y,
                    "m_slab": res_bc.m_slab,
                    "rmse_bc": rmse_bc,
                    "max_bc": max_bc,
                    "rmse_true": rmse_true,
                    "overlap": ov_bc,
                    "elapsed": elapsed,
                }

            if first_depth_sel is None:
                first_depth_sel = sel_this_depth
                _plot_alpha_selection_comparison(
                    first_depth_sel,
                    s_ref=s_val,
                    alpha_method=args.alpha_method,
                    out_path=out_dir / f"bdf_two_lenses{out_sfx}_alpha_selection.png",
                    acquisition_mode=args.acquisition_mode,
                    trace_noise_rel=args.trace_noise_rel,
                )

            depth_records.append(
                {
                    "s": s_val,
                    "thetas": thetas,
                    "r_true": r_true,
                    "r_homog": r_homog,
                    "d_exact": res_ex.d_hat,
                    "overlap_exact": ov_ex,
                    "overlap_theta": overlap_theta,
                    "tiers": tier_out,
                }
            )

    _save_depth_records_npz(
        depth_records,
        theta_y=theta_y,
        h_cap=float(args.h),
        alpha_method=args.alpha_method,
        path=results_npz,
        acquisition_mode=args.acquisition_mode,
        trace_noise_rel=args.trace_noise_rel,
    )
    _plot_tier_bdf_comparison(
        depth_records,
        theta_y=theta_y,
        h_cap=float(args.h),
        alpha_method=args.alpha_method,
        out_path=out_dir / f"bdf_two_lenses{out_sfx}_tier_comparison.png",
        acquisition_mode=args.acquisition_mode,
        trace_noise_rel=args.trace_noise_rel,
    )
    _plot_polar_bdf_comparison(
        depth_records,
        theta_y=theta_y,
        h_cap=float(args.h),
        alpha_method=args.alpha_method,
        out_path=out_dir / f"bdf_two_lenses{out_sfx}_polar.png",
        acquisition_mode=args.acquisition_mode,
        trace_noise_rel=args.trace_noise_rel,
    )

    print("\n" + "=" * 78)
    print(f"Summary Table (auto alpha-selection: {args.alpha_method}, mode={args.support_mode}, h={args.h})")
    print("=" * 78)
    print(f"{'Depth':>6s} | {'Tier':8s} | {'alpha*':>9s} | {'RMSE(bc,ex)':>11s} | {'Max(bc,ex)':>10s} | {'RMSE(true)':>10s}")
    print("-" * 78)
    for rec in depth_records:
        for key in ("baseline", "tier3"):
            tr = rec["tiers"][key]
            print(
                f"{rec['s']:6.2f} | {TIER_PRESETS[key]['label']:8s} | {tr['alpha']:9.2e} | "
                f"{tr['rmse_bc']:11.4f} | {tr['max_bc']:10.4f} | {tr['rmse_true']:10.4f}"
            )
    print(f"Total wall time: {time.perf_counter() - t_wall0:.1f}s")


if __name__ == "__main__":
    main()
