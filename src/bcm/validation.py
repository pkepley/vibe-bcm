"""Mandatory Boundary Control validation diagnostics (Section 7 of specification)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.forward import TraceDataset, WaveSolverForwardAdapter
from bcm.noise import _g_lanczos_extremal_eigs
from bcm.spatial import BoundaryControlSpace, GeometricAcquisitionSpace
from bcm.temporal import BSplineBasis, RecordingGrid


@dataclass(frozen=True)
class ReciprocityReport:
    """Result of the discrete reciprocity check on ``D[:, :, n]``."""

    max_rel_error: float
    per_step_rel_error: np.ndarray
    max_step_index: int
    n_nonzero_steps: int


@dataclass(frozen=True)
class BlagoveshchenskiiReport:
    """Result of the direct Blagoveshchenskii identity check."""

    max_rel_error: float
    trial_rel_errors: np.ndarray
    direct_inner_products: np.ndarray
    bc_inner_products: np.ndarray


@dataclass(frozen=True)
class SpectrumReport:
    """Result of the connecting matrix symmetry and PSD spectrum check."""

    asymmetry_rel: float
    lambda_min: float
    lambda_max: float
    smallest_eigenvalues: np.ndarray
    largest_eigenvalues: np.ndarray


@dataclass(frozen=True)
class GeneralizedSpectrumReport:
    """Result of the generalized pencil ``(K_tilde_tau, G_tau)`` spectrum check.

    Eigenvalues satisfy ``K_tilde_tau v = lambda G_tau v`` and share the exact physical units
    of the Tikhonov regularization parameter ``alpha`` in ``(K_tilde_tau + alpha G_tau) f = b_tau``.
    """

    lambda_min: float
    lambda_max: float
    spd_alpha_floor: float
    smallest_eigenvalues: np.ndarray
    largest_eigenvalues: np.ndarray
    n_active: int
    exact_dense: bool


@dataclass(frozen=True)
class HarmonicFunctionalReport:
    """Result of the Stage 0 Proposition 6 harmonic functional identity check (2D or 3D)."""

    max_rel_error: float
    rel_errors_one: np.ndarray
    rel_errors_x1: np.ndarray
    rel_errors_x2: np.ndarray
    exact_values: np.ndarray  # shape (n_trials, 1 + gdim) for (1, x1, ..., x_gdim)
    boundary_values: np.ndarray  # shape (n_trials, 1 + gdim)
    rel_errors_x3: np.ndarray | None = None


@dataclass(frozen=True)
class VolumeFunctionalReport:
    """Result of the Stage 0 divergence-form volume functional identity check ``q_1 @ f == int u^f(T) dx``."""

    max_rel_error: float
    trial_rel_errors: np.ndarray
    exact_values: np.ndarray
    boundary_values: np.ndarray


def check_discrete_reciprocity(D: np.ndarray, norm_floor: float = 1e-15) -> ReciprocityReport:
    """Verify discrete reciprocity ``||D[:, :, n] - D[:, :, n]^T||_F / ||D[:, :, n]||_F`` across time."""
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1]:
        raise ValueError(f"Expected D of shape (N_xs, N_xs, N_tr), got {D_arr.shape}.")

    n_tr = D_arr.shape[2]
    norms = np.linalg.norm(D_arr, axis=(0, 1))
    diff_norms = np.linalg.norm(D_arr - np.swapaxes(D_arr, 0, 1), axis=(0, 1))

    rel = np.zeros(n_tr, dtype=np.float64)
    active = norms > float(norm_floor) * max(1.0, float(np.max(norms)))
    rel[active] = diff_norms[active] / norms[active]

    if np.any(active):
        max_idx = int(np.argmax(rel))
        max_err = float(rel[max_idx])
    else:
        max_idx = 0
        max_err = 0.0

    return ReciprocityReport(
        max_rel_error=max_err,
        per_step_rel_error=rel,
        max_step_index=max_idx,
        n_nonzero_steps=int(np.sum(active)),
    )


def check_blagoveshchenskii_identity(
    adapter: WaveSolverForwardAdapter,
    control_space: BoundaryControlSpace | GeometricAcquisitionSpace,
    basis: BSplineBasis,
    K_tilde: np.ndarray | ConnectingLinearOperator,
    *,
    grid: RecordingGrid | None = None,
    n_trials: int = 3,
    seed: int = 0,
) -> BlagoveshchenskiiReport:
    """Check ``|u^f(T)^T M_Omega u^h(T) - f^T K_tilde h| / |u^f(T)^T M_Omega u^h(T)|`` on random controls.

    Supports both ``bc_type='neumann'`` (using ``control_space.C``) and ``bc_type='dirichlet'``
    (using ``adapter.P_dirichlet``).
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    rng = np.random.default_rng(seed)
    n_total = basis.n_ts * control_space.n_xs
    if adapter.bc_type == "dirichlet":
        if adapter.P_dirichlet is None:
            raise ValueError(
                "check_blagoveshchenskii_identity with bc_type='dirichlet' requires adapter.P_dirichlet."
            )
        op_src = adapter.P_dirichlet.tocsr()
    else:
        op_src = control_space.C.tocsr()

    direct_vals = np.empty(n_trials, dtype=np.float64)
    bc_vals = np.empty(n_trials, dtype=np.float64)
    rel_errs = np.empty(n_trials, dtype=np.float64)

    for trial in range(n_trials):
        f_vec = rng.standard_normal(n_total).astype(np.float64)
        h_vec = rng.standard_normal(n_total).astype(np.float64)

        u_f = adapter.run_control_to_T(f_vec, basis, op_src, grid=grid)
        u_h = adapter.run_control_to_T(h_vec, basis, op_src, grid=grid)

        direct_ip = adapter.mass_inner_product(u_f, u_h)
        Kh = K_tilde @ h_vec if isinstance(K_tilde, np.ndarray) else K_tilde.matvec(h_vec)
        bc_ip = float(np.dot(f_vec, Kh))

        direct_vals[trial] = direct_ip
        bc_vals[trial] = bc_ip
        denom = abs(direct_ip)
        rel_errs[trial] = abs(direct_ip - bc_ip) / denom if denom > 0.0 else abs(direct_ip - bc_ip)

    return BlagoveshchenskiiReport(
        max_rel_error=float(np.max(rel_errs)),
        trial_rel_errors=rel_errs,
        direct_inner_products=direct_vals,
        bc_inner_products=bc_vals,
    )


def check_connecting_matrix_spectrum(
    M_mat: np.ndarray,
    K_tilde: np.ndarray,
    k_eigs: int = 6,
    dense_eig_threshold: int = 3000,
) -> SpectrumReport:
    """Compute asymmetry ``||M - M^T||_F / ||M||_F`` and extreme eigenvalues of ``K_tilde``."""
    M_arr = np.asarray(M_mat, dtype=np.float64)
    K_arr = np.asarray(K_tilde, dtype=np.float64)
    n = K_arr.shape[0]

    norm_M = float(np.linalg.norm(M_arr, ord="fro"))
    asymmetry_rel = (
        float(np.linalg.norm(M_arr - M_arr.T, ord="fro")) / norm_M if norm_M > 0.0 else 0.0
    )

    k = min(int(k_eigs), max(1, n - 1))
    if n <= dense_eig_threshold:
        eigs = scipy.linalg.eigvalsh(K_arr)
        smallest = eigs[:k].copy()
        largest = eigs[-k:][::-1].copy()
    else:
        smallest = np.sort(spla.eigsh(K_arr, k=k, which="SA", return_eigenvectors=False))
        largest = np.sort(spla.eigsh(K_arr, k=k, which="LA", return_eigenvectors=False))[::-1]

    return SpectrumReport(
        asymmetry_rel=asymmetry_rel,
        lambda_min=float(smallest[0]),
        lambda_max=float(largest[0]),
        smallest_eigenvalues=smallest,
        largest_eigenvalues=largest,
    )


def check_generalized_spectrum(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    active_indices: np.ndarray | None = None,
    *,
    k_eigs: int = 6,
    dense_eig_threshold: int = 1200,
    n_lanczos: int = 50,
    seed: int = 0,
) -> GeneralizedSpectrumReport:
    """Compute extremal generalized eigenvalues of ``K_tilde_tau v = lambda G_tau v``.

    Uses exact dense ``scipy.linalg.eigh(K_tau, G_tau)`` when ``K_tilde`` is dense and
    ``n_act <= dense_eig_threshold``, and ``G_tau``-orthogonalized symmetric Lanczos otherwise.
    ``spd_alpha_floor = max(0.0, -lambda_min)`` is the exact minimum ``alpha`` needed for
    ``K_tilde_tau + alpha G_tau`` to be positive semi-definite.
    """
    G_csc = G.tocsc()
    n_full = int(G_csc.shape[0])
    if active_indices is None:
        idx = np.arange(n_full, dtype=np.int64)
    else:
        idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)
    if n_act == 0:
        empty = np.empty(0, dtype=np.float64)
        return GeneralizedSpectrumReport(
            lambda_min=0.0,
            lambda_max=0.0,
            spd_alpha_floor=0.0,
            smallest_eigenvalues=empty,
            largest_eigenvalues=empty,
            n_active=0,
            exact_dense=True,
        )

    G_tau = G_csc[idx, :][:, idx].tocsc()
    k = min(int(k_eigs), n_act)
    is_dense = isinstance(K_tilde, np.ndarray)

    if is_dense and n_act <= dense_eig_threshold:
        K_tau = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)
        K_tau = 0.5 * (K_tau + K_tau.T)
        eigs = scipy.linalg.eigh(K_tau, G_tau.toarray(), eigvals_only=True)
        smallest = eigs[:k].copy()
        largest = eigs[-k:][::-1].copy()
        exact_dense = True
    else:
        if is_dense:
            K_tau = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)
            def mv(v):
                return K_tau @ v
        else:
            is_full = n_act == n_full and np.array_equal(idx, np.arange(n_full, dtype=np.int64))
            op = K_tilde if is_full else K_tilde.restricted(idx)
            mv = op.matvec
        ritz, _, _ = _g_lanczos_extremal_eigs(
            mv, G_tau, n_act, n_iter=max(int(n_lanczos), 2 * k + 10), tol=1e-6, seed=seed
        )
        k_eff = min(k, ritz.size)
        smallest = ritz[:k_eff].copy()
        largest = ritz[-k_eff:][::-1].copy()
        exact_dense = False
        # Unshifted Lanczos on high-condition-number matrices (e.g. quintic right-unclamped
        # D-to-N with lambda_max / |lambda_min| ~ 1e7) can miss tiny negative modes localized
        # near t = T. By Cauchy interlacing, lambda_min(K_tail, G_tail) >= lambda_min(K, G),
        # so an exact dense check on the trailing temporal block is a rigorous, cheap safeguard.
        if is_dense:
            m_tail = min(600, n_act)
            tail = slice(n_act - m_tail, n_act)
            K_tail = 0.5 * (K_tau[tail, tail] + K_tau[tail, tail].T)
            G_tail = G_tau[tail, tail].toarray()
            eigs_tail = scipy.linalg.eigh(K_tail, G_tail, eigvals_only=True)
            if float(eigs_tail[0]) < float(smallest[0]):
                smallest = np.sort(np.concatenate([smallest, eigs_tail[:k_eff]]))[:k_eff]

            # Rigorous Cholesky SPD verification: if the unshifted Lanczos + trailing-block
            # lower bound still underestimates |lambda_min| (e.g. a Schur-complement negative mode
            # coupling the right-unclamped boundary block to interior modes), bracket the exact
            # minimum SPD shift via Cholesky factorization.
            lmin_est = float(smallest[0])
            lmax_est = max(float(largest[0]), 1e-15)
            shift = max(0.0, -lmin_est) + 1e-11 * lmax_est
            G_coo = G_tau.tocoo()

            def _is_spd(alpha_test: float) -> bool:
                A_chk = np.array(K_tau, dtype=np.float64, copy=True)
                A_chk[G_coo.row, G_coo.col] += alpha_test * G_coo.data
                try:
                    scipy.linalg.cho_factor(A_chk, lower=True, overwrite_a=True, check_finite=False)
                    return True
                except scipy.linalg.LinAlgError:
                    return False

            if not _is_spd(shift):
                lo = shift
                hi = max(shift * 2.0, 1e-9 * lmax_est)
                while hi < lmax_est and not _is_spd(hi):
                    lo = hi
                    hi *= 2.5
                # Refine bracket with 3 bisection steps (~15% precision)
                for _ in range(3):
                    mid = 0.5 * (lo + hi)
                    if _is_spd(mid):
                        hi = mid
                    else:
                        lo = mid
                smallest = np.sort(np.concatenate([smallest, np.array([-hi], dtype=np.float64)]))[:k_eff]

    lmin = float(smallest[0])
    lmax = float(largest[0])
    return GeneralizedSpectrumReport(
        lambda_min=lmin,
        lambda_max=lmax,
        spd_alpha_floor=max(0.0, -lmin),
        smallest_eigenvalues=smallest,
        largest_eigenvalues=largest,
        n_active=n_act,
        exact_dense=exact_dense,
    )


def check_harmonic_functional_identity(
    forward_solver: WaveSolverForwardAdapter,
    space: BoundaryControlSpace | GeometricAcquisitionSpace,
    dataset: TraceDataset,
    functionals: Any,
    rng: np.random.Generator | int | None = None,
    *,
    n_trials: int = 3,
) -> HarmonicFunctionalReport:
    """Verify Proposition 6 identity ``B(f, phi) == int_Omega u^f(T, x) phi(x) c^{-2}(x) dx`` for ``phi in {1, x1, x2}``.

    Draws ``n_trials`` smooth random controls supported in ``[0, T] x Gamma``, solves the
    ``non_divergence`` forward problem directly to ``t = T``, and compares exact weighted
    interior integrals against ``functionals.q_{one,x1,x2} @ f``.
    """
    from dolfinx import fem
    import ufl

    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")
    if dataset.pde_form != "non_divergence":
        raise ValueError(
            f"check_harmonic_functional_identity requires dataset.pde_form == 'non_divergence', "
            f"got {dataset.pde_form!r}."
        )
    solver = forward_solver.solver
    if solver.problem.pde_form != "non_divergence":
        raise ValueError(
            f"check_harmonic_functional_identity requires forward_solver with pde_form == 'non_divergence', "
            f"got {solver.problem.pde_form!r}."
        )

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(0 if rng is None else int(rng))
    basis = dataset.basis
    grid = dataset.grid
    n_ts = basis.n_ts
    n_xs = space.n_xs
    if forward_solver.bc_type != dataset.bc_type:
        raise ValueError(
            f"bc_type mismatch: forward_solver has {forward_solver.bc_type!r} "
            f"but dataset has {dataset.bc_type!r}."
        )
    if forward_solver.bc_type == "dirichlet":
        if forward_solver.P_dirichlet is None:
            raise ValueError(
                "check_harmonic_functional_identity with bc_type='dirichlet' requires forward_solver.P_dirichlet."
            )
        op_src = forward_solver.P_dirichlet.tocsr()
    else:
        op_src = space.C.tocsr()

    # Build smooth spatial modes on Gamma (constant, linear, low-order Fourier) so random
    # combinations remain smooth and strongly excite all three functionals {1, x1, x2}
    coords = np.asarray(space.dof_coords[:n_xs, :2], dtype=np.float64)
    c_mean = np.mean(coords, axis=0)
    dx_c = coords[:, 0] - c_mean[0]
    dy_c = coords[:, 1] - c_mean[1]
    scale = max(float(np.max(np.hypot(dx_c, dy_c))), 1.0)
    ang = np.arctan2(dy_c, dx_c)
    spatial_modes = np.column_stack(
        [
            np.ones(n_xs, dtype=np.float64),
            dx_c / scale,
            dy_c / scale,
            np.cos(ang),
            np.sin(ang),
            np.cos(2.0 * ang),
            np.sin(2.0 * ang),
        ]
    )  # (n_xs, 7)

    # Precompile exact weighted interior scalar forms int_Omega (1/c^2) u * phi dx
    mesh = solver.problem.mesh
    V = solver.V
    gdim = int(mesh.geometry.dim)
    n_comp = 1 + gdim
    n_owned = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)
    quad_deg = solver.solver_config.quadrature_degree
    quad_meta = {"quadrature_degree": quad_deg} if quad_deg is not None else None
    dx_m = ufl.Measure("dx", domain=mesh, metadata=quad_meta)
    c_expr = solver._c_expr
    assert c_expr is not None
    x_ufl = ufl.SpatialCoordinate(mesh)
    u_fn = fem.Function(V, name="harmonic_check_u")
    inv_c2 = 1.0 / (c_expr * c_expr)
    forms = [fem.form(inv_c2 * u_fn * dx_m)] + [
        fem.form(inv_c2 * u_fn * x_ufl[m] * dx_m) for m in range(gdim)
    ]
    q_vecs = [np.asarray(functionals.q_one, dtype=np.float64).reshape(-1)] + [
        np.asarray(functionals.q_coords[m], dtype=np.float64).reshape(-1) for m in range(gdim)
    ]

    exact_vals = np.empty((n_trials, n_comp), dtype=np.float64)
    bc_vals = np.empty((n_trials, n_comp), dtype=np.float64)
    rel_errs = np.empty((n_trials, n_comp), dtype=np.float64)

    use_lumped_ip = bool(solver.solver_config.mass_lumping)
    fem_coords = np.asarray(V.tabulate_dof_coordinates()[:n_owned], dtype=np.float64)
    phi_nodal = [np.ones(n_owned, dtype=np.float64)] + [
        fem_coords[:, m].copy() for m in range(gdim)
    ]

    for trial in range(n_trials):
        # Smooth temporal weights (low-order cosine basis + smooth spline modulation)
        tau_norm = np.linspace(0.0, 1.0, n_ts, dtype=np.float64)
        t_modes = np.column_stack(
            [
                np.ones(n_ts, dtype=np.float64),
                np.cos(np.pi * tau_norm),
                np.sin(np.pi * tau_norm),
                np.cos(2.0 * np.pi * tau_norm),
                np.sin(2.0 * np.pi * tau_norm),
            ]
        )
        # Ensure strong nonzero excitation on constant + linear modes
        W_rand = gen.standard_normal((t_modes.shape[1], spatial_modes.shape[1]))
        W_rand[0, :3] += np.array([1.2, 1.0, -1.0]) * (1.0 if trial % 2 == 0 else -1.0)
        F_mat = t_modes @ W_rand @ spatial_modes.T  # (n_ts, n_xs)
        f_vec = F_mat.reshape(-1)

        u_T = forward_solver.run_control_to_T(f_vec, basis, op_src, grid=grid)
        if not use_lumped_ip:
            u_fn.x.array[:n_owned] = u_T
            u_fn.x.scatter_forward()

        for m in range(n_comp):
            ex_m = (
                forward_solver.mass_inner_product(u_T, phi_nodal[m])
                if use_lumped_ip
                else float(fem.assemble_scalar(forms[m]))
            )
            bc_m = float(np.dot(q_vecs[m], f_vec))
            exact_vals[trial, m] = ex_m
            bc_vals[trial, m] = bc_m
            denom = abs(ex_m)
            rel_errs[trial, m] = abs(bc_m - ex_m) / denom if denom > 1e-15 else abs(bc_m - ex_m)

    return HarmonicFunctionalReport(
        max_rel_error=float(np.max(rel_errs)),
        rel_errors_one=rel_errs[:, 0].copy(),
        rel_errors_x1=rel_errs[:, 1].copy(),
        rel_errors_x2=rel_errs[:, 2].copy(),
        exact_values=exact_vals,
        boundary_values=bc_vals,
        rel_errors_x3=rel_errs[:, 3].copy() if gdim == 3 else None,
    )


def check_volume_functional_identity(
    forward_solver: WaveSolverForwardAdapter,
    space: BoundaryControlSpace | GeometricAcquisitionSpace,
    dataset: TraceDataset,
    q_one: np.ndarray,
    rng: np.random.Generator | int | None = None,
    *,
    n_trials: int = 3,
) -> VolumeFunctionalReport:
    """Verify volume identity ``q_1 @ f == int_Omega u^f(T, x) dV`` for both N-to-D and D-to-N.

    Uses Euclidean ``dV = dx`` for ``pde_form == 'divergence'`` and Riemannian ``dV = c^{-2} dx``
    for ``pde_form == 'non_divergence'``.
    """
    from dolfinx import fem
    import ufl

    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")
    if forward_solver.bc_type != dataset.bc_type:
        raise ValueError(
            f"bc_type mismatch: forward_solver has {forward_solver.bc_type!r} "
            f"but dataset has {dataset.bc_type!r}."
        )

    solver = forward_solver.solver
    if forward_solver.bc_type == "dirichlet":
        if forward_solver.P_dirichlet is None:
            raise ValueError(
                "check_volume_functional_identity with bc_type='dirichlet' requires forward_solver.P_dirichlet."
            )
        op_src = forward_solver.P_dirichlet.tocsr()
    else:
        op_src = space.C.tocsr()

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(0 if rng is None else int(rng))
    basis = dataset.basis
    grid = dataset.grid
    n_ts = basis.n_ts
    n_xs = space.n_xs
    q_vec = np.asarray(q_one, dtype=np.float64).reshape(-1)

    coords = np.asarray(space.dof_coords[:n_xs, :2], dtype=np.float64)
    c_mean = np.mean(coords, axis=0)
    dx_c = coords[:, 0] - c_mean[0]
    dy_c = coords[:, 1] - c_mean[1]
    scale = max(float(np.max(np.hypot(dx_c, dy_c))), 1.0)
    ang = np.arctan2(dy_c, dx_c)
    spatial_modes = np.column_stack(
        [
            np.ones(n_xs, dtype=np.float64),
            dx_c / scale,
            dy_c / scale,
            np.cos(ang),
            np.sin(ang),
        ]
    )

    mesh = solver.problem.mesh
    V = solver.V
    n_owned = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)
    quad_deg = solver.solver_config.quadrature_degree
    quad_meta = {"quadrature_degree": quad_deg} if quad_deg is not None else None
    dx_m = ufl.Measure("dx", domain=mesh, metadata=quad_meta)
    u_fn = fem.Function(V, name="volume_check_u")
    if solver.problem.pde_form == "divergence":
        vol_form = fem.form(u_fn * dx_m)
    else:
        c_expr = solver._c_expr
        assert c_expr is not None
        vol_form = fem.form((1.0 / (c_expr * c_expr)) * u_fn * dx_m)

    exact_vals = np.empty(n_trials, dtype=np.float64)
    bc_vals = np.empty(n_trials, dtype=np.float64)
    rel_errs = np.empty(n_trials, dtype=np.float64)

    tau_norm = np.linspace(0.0, 1.0, n_ts, dtype=np.float64)
    t_modes = np.column_stack(
        [
            np.ones(n_ts, dtype=np.float64),
            np.cos(np.pi * tau_norm),
            np.sin(np.pi * tau_norm),
        ]
    )

    use_lumped_ip = bool(solver.solver_config.mass_lumping)
    ones_fem = np.ones(n_owned, dtype=np.float64)

    for trial in range(n_trials):
        W_rand = gen.standard_normal((t_modes.shape[1], spatial_modes.shape[1]))
        W_rand[0, 0] += 1.5 * (1.0 if trial % 2 == 0 else -1.0)
        f_vec = (t_modes @ W_rand @ spatial_modes.T).reshape(-1)

        u_T = forward_solver.run_control_to_T(f_vec, basis, op_src, grid=grid)
        if use_lumped_ip:
            ex_v = forward_solver.mass_inner_product(u_T, ones_fem)
        else:
            u_fn.x.array[:n_owned] = u_T
            u_fn.x.scatter_forward()
            ex_v = float(fem.assemble_scalar(vol_form))
        bc_v = float(np.dot(q_vec, f_vec))
        exact_vals[trial] = ex_v
        bc_vals[trial] = bc_v
        denom = abs(ex_v)
        rel_errs[trial] = abs(bc_v - ex_v) / denom if denom > 1e-15 else abs(bc_v - ex_v)

    return VolumeFunctionalReport(
        max_rel_error=float(np.max(rel_errs)),
        trial_rel_errors=rel_errs,
        exact_values=exact_vals,
        boundary_values=bc_vals,
    )
