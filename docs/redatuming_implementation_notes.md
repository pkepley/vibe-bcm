# Implementation Note: Exact Redatuming (arXiv:1612.02383) & Deviations from Spec

This note documents the two-stage exact redatuming implementation (`src/bcm/redatuming/`) based on [plans/bcm/Exact_Redatuming_Implementation_Spec.md](../plans/bcm/Exact_Redatuming_Implementation_Spec.md) and records every place where the implementation intentionally deviated from—or extended—the original spec to match the live `vibe-bcm` codebase, DOLFINx 0.11 APIs, temporal basis edge behavior, and anti-inverse-crime standards.

---

## 1. API & Codebase Alignment Deviations

Because the original spec was drafted without live repository inspection, several assumed locations and APIs differed from `vibe-bcm`:

1. **FEM assembly & time-stepping live in `wave_solver`, not `src/bcm/forward.py`:**
   - *Spec:* Assumed `src/bcm/forward.py` directly assembles `(M, K, C)` and owns the Newmark loop.
   - *Implementation:* `(M, K)` and all time integrators (`newmark`, `yoshida4`, `suzuki4`, `yoshida6`, `rk4`, exact & lumped mass) live in [src/wave_solver/solver.py](../src/wave_solver/solver.py) (`WaveSolver`), while boundary coupling `C` lives in [src/bcm/spatial.py](../src/bcm/spatial.py).
   - Added `WaveSolver.apply_mass_vector(u_owned)` using dedicated scratch vectors (`_mass_in`, `_mass_out`) so it is safe to invoke inside `rhs_fn` callbacks without clobbering live predictor buffers (`_u_tilde`) during `_run_time_loop`.
   - Added `WaveSolverForwardAdapter.solve_interior_source(...)` (plus module-level wrapper `solve_interior_source(...)` and `InteriorSourceResult`) in [src/bcm/forward.py](../src/bcm/forward.py), reusing `WaveSolver.solve_with_rhs_callable(...)` with both a separable `(g_t, s_x)` fast path and non-separable `F_fn` / `rhs_nodal_fn` paths.

2. **`TraceDataset` attributes:**
   - *Spec:* Referenced direct `t_r` and `t_s` fields on `TraceDataset`.
   - *Implementation:* `vibe-bcm`'s `TraceDataset` exposes `dataset.basis` (`.knots` $= t_s$) and `dataset.grid` (`.times` $= t_r$) as computed properties. All redatuming routines consume `BSplineBasis` / `RecordingGrid` directly.

3. **DOLFINx 0.11 point-evaluation API:**
   - *Spec:* Referenced `mesh.geometry.cmap.pull_back(...)` and `V.element.tabulate(0, X_ref)`.
   - *Implementation:* [collar.py](../src/bcm/redatuming/collar.py) (`build_point_eval_matrix`) follows `vibe-bcm`'s DOLFINx 0.11 conventions—`wave_solver.meshing._geometry_cmap(domain)`, `_geometry_dofmap(domain)`, and `V_fem.element.basix_element.tabulate(0, xi)[0, :, :, 0]`—plus a nearest-cell KD-tree + `_project_to_ref_simplex` fallback for points lying on domain boundaries up to floating-point rounding.

4. **Decoupled spatial control space (`GeometricAcquisitionSpace` + `DiscreteReceiverArray`):**
   - *Spec:* Only referenced `BoundaryControlSpace`.
   - *Implementation:* All redatuming modules support both `GeometricAcquisitionSpace` (mesh-independent `GeometricBoundaryBasis` + discrete point-sampled boundary receivers) and `BoundaryControlSpace`. Stage 1, Stage 2, and both demos default to panel-aligned `DiscreteReceiverArray(..., quadrature="gauss_panel")` to eliminate FEM-boundary inverse crimes.

---

## 2. Mathematical, Temporal-Edge & Conditioning Deviations

1. **`L_tensor` temporal axis length (`N_T + 1` instead of `N_t_s`):**
   - *Spec:* Specified `L_tensor` shape `(N_x_s, N_t_s, N_p)`.
   - *Deviation:* In `BSplineBasis`, `n_ts = N_T - degree + right_unclamped`, so `0..n_ts-1` never reaches $t = T$. `build_moving_receivers_operator` returns shape `(N_xs, N_T + 1, N_p)` covering $t_l = l\Delta t_s$ for $l = 0, \dots, N_T$ inclusive.

2. **Clamped (`right_unclamped=0`) vs. right-unclamped (`right_unclamped=p`) behavior at $t = 0$ and $t = T$:**
   - **Discrete-receiver SPD floor (Step 1 & Step 2c):** Diagnostic sweeps with `check_generalized_spectrum` revealed that under decoupled `discrete_receivers` acquisition, `right_unclamped=3` splines near $t = T$ have tiny $O(1/252)$ Gram norms that amplify boundary-quadrature mismatch into negative generalized eigenvalues ($\lambda_{\min} \approx -2 \times 10^{-3}$ to $-8 \times 10^{-3}$), causing Cholesky failure at $\alpha = 5 \times 10^{-5}$. In contrast, the clamped basis (`right_unclamped=0`) keeps $\tilde{K}^\tau$ strictly positive definite (`spd_alpha_floor == 0`). `factor_collar_system` surfaces an explicit diagnostic if Cholesky fails.
   - **Early-time causal shortcut for `L_tensor`:** Under `right_unclamped=0`, shifts $N_T - l$ for $l \in \{1, \dots, p\}$ fall outside `0..n_ts-1`. Because $t_l \le p\Delta t_s \le r$, `build_moving_receivers_operator` fills these early times directly from `local_prop.U_loc[:, l, :]` (exact by causality, also optionally enabled for all $t_l \le r$ via `use_exact_local_for_early_times=True`).
   - **Eq. (40) boundary trace projection (`synthesize_boundary_trace`):** Because $(R w^F)(T) = w^F(0) = 0$ physically, solving the unregularized Gram system $(G_t \otimes G_x) \mathbf{c}_{Rw} = \mathbf{rhs}$ with `right_unclamped=3` ($\kappa(G_t) = 1.44 \times 10^3$) amplifies $1\%$ error in `L_tensor` by $24\times$ near $t = 0$. `synthesize_boundary_trace` therefore defaults to `clamped_projection=True` ($\kappa(G_t) = 18.2$), evaluates $w^F(t_l, \cdot)$ via `basis_proj.eval_matrix(T - t_grid).T @ c_Rw` (valid for any `right_unclamped`, rather than blindly reversing coefficient rows), and Step 2b only evaluates $w^{F_t}(\tau)$ on $\tau \in [0, T/2]$ (completely outside the $s \in [0, (p+1)\Delta t_s]$ left-clamping boundary layer near $t = T$).

3. **Temporal quadrature at knot spacing $\Delta t_s$ (trapezoidal vs. Simpson):**
   - Composite Simpson's rule evaluated directly on integer B-spline knots $t_l = l\Delta t_s$ aliases cubic B-splines between even and odd knots ($8/9$ vs. $10/9 \implies 11.1\%$ error), whereas the trapezoidal rule integrates shifted cardinal B-splines exactly. Both `synthesize_boundary_trace` and `assemble_mixed_blagoveshchenskii_rhs` default to `quadrature="trapezoidal"`.

4. **Mixed Blagoveshchenskii boundary term & smooth $\Theta$ continuation (Section 4.4):**
   - For the boundary term $-\frac{1}{2} \int_0^{T/2} \int_\tau^{T-\tau} \langle w^{F_t}(\tau)|_\Gamma, (\Theta \phi_{i, j})(\sigma) \rangle_\Gamma\,d\sigma\,d\tau$, `assemble_mixed_blagoveshchenskii_rhs` uses smooth B-spline continuation $\Theta \phi_{i, j} = \phi_{i, j} \in S^T$ (exact at $\sigma = T/2$ by causality for both clamped and right-unclamped bases, matching `bcm.temporal.build_blagoveshchenskii_kernels`) and evaluates the inner $\sigma$-integral analytically via `eval_cardinal_bspline_antiderivative`.
   - In `move_source_snapshot`, $F_t = Z_{T/2 - t} F$ is shifted smoothly across the full $[0, T]$ grid (avoiding a jump discontinuity at $T/2$), and an optional precomputed `W_spatial_F` can be shifted by time-translation invariance to avoid re-solving Eq. (40) for every $t_l$.

---

## 3. Anti-Inverse-Crime & Scalability Extensions Beyond the Spec

1. **Stage 0.1 local-propagator tolerance split:**
   - *Spec:* Requested `< 1e-10` agreement between `local_prop.evaluate(h)` and a full-domain forward solve on $M$.
   - *Deviation:* Two independently triangulated Gmsh meshes ($\Omega_{\text{loc}}$ vs. $M$) naturally differ by $O(h^{p+1})$ FEM discretization error, and implicit time steppers require a buffer $\delta \ge \max(0.15, 4 h_{\text{mesh}})$ to damp evanescent tails. Stage 0.1 (`test_local_collar_propagator_exactness_and_causality`) splits this into three explicit checks:
     1. `< 1e-12` linear superposition exactness on $\Omega_{\text{loc}}$ (white-noise $h$),
     2. `< 1e-2` cross-mesh causal equivalence against independent $M$ (different `h_scale` and `dt_fem`),
     3. `< 1e-3` wave amplitude ratio at the artificial bottom boundary `y_loc`.

2. **Memory-lean collar connecting blocks (`assemble_collar_connecting_blocks` in [connecting.py](../src/bcm/connecting.py)):**
   - Added to enable Tier-3 resolution at very long horizons (`T = 10.0`, `dt_s = 0.025`, `n_xs = 96`, `N_total = 38,112`). Assembles only the active collar rows `K_act_full = K_tilde[I_act, :]` (`234 MB` vs. `11.6 GB` for full dense $\tilde{K}^T$) and `K_act = K_tilde[I_act, I_act]` (`4.7 MB`), matching full dense `assemble_connecting_matrix` slices to `< 1e-14`.
   - `factor_collar_system` and `move_receiver_snapshot` accept both full `(N_total, N_total)` and pre-sliced `(N_act, N_act)` / `(N_act, N_total)` matrices.

3. **Annular-collar disk geometry & demos:**
   - Added `build_annular_collar_grid` ([collar.py](../src/bcm/redatuming/collar.py)) and `create_local_annulus_collar_mesh` ([local_solver.py](../src/bcm/redatuming/local_solver.py)), physically excising the unseen inner disk from $\Omega_{\text{loc}}$.
   - Added two anti-inverse-crime demos: [examples/bcm/demo_redatuming_2d.py](../examples/bcm/demo_redatuming_2d.py) (Paper Sec. 4.1/4.3/4.5 rectangle benchmark) and [examples/bcm/demo_redatuming_disk_2d.py](../examples/bcm/demo_redatuming_disk_2d.py) (baseline and Tier-3 `T = 10.0` multi-bounce disk annular-collar demos for constant speed and hidden fast + slow core lenses).
