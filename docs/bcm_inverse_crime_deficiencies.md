# Deficiency Finding: Idealizations, Inverse Crime, and Data Leaks in the BC / BDF Pipeline

**Status:** Resolved (2026-12-19) · **Raised:** 2026-12-19 · **Remediation plan:** [plans/bcm/inverse_crime_todo.md](../plans/bcm/inverse_crime_todo.md)

> [!NOTE]
> **Resolution summary:** All six deficiencies (IC-1 through IC-6) have been remediated across four
> incremental commits (`de461b2`, `aceaed9`, `54e26a5`, and the Phase 4 re-validation commit), verified
> by **45/45 passing BC/BDF tests** (`test_bcm_*.py`, `test_bdf_oracle_free.py`, `test_bdf_validation.py`)
> and full re-validation of Examples 1–8. Side-by-side idealized vs. realistic metrics are recorded in
> [bcm_examples_summary.md](bcm_examples_summary.md) and [bdf_curves_implementation_note.md](bdf_curves_implementation_note.md).

## Summary

The Boundary Control (BC) inversion in `src/bcm/` does **not** commit the textbook interior-PDE
inverse crime: the inversion has **no interior mesh and no forward PDE solver**. Instead, the
medium performs the forward propagation via the Neumann-to-Dirichlet (N-to-D) map $\Lambda_\Gamma^{2T}$,
and the connecting operator
$$K^T = J^T \Lambda_\Gamma^{2T} \Theta^T - R^T \Lambda_\Gamma^T R^T J^T \Theta^T$$
lives entirely on the boundary $\Gamma \times [0, 2T]$. Discrete reciprocity and positive
semi-definiteness $\tilde K \succeq 0$ are therefore genuine physical properties of a self-adjoint
wave operator before measurement noise enters, **not** artifacts of matching two interior PDE
meshes.

Even so, the current synthetic-data pipeline, demos, and BDF benchmarks still produce **optimistic
metrics** due to idealized boundary acquisition, noiseless data, a direct replay crime in the
wave-steering visualizations, and ground-truth leaks into the inversion. Consequently, the numbers
reported in [bcm_examples_summary.md](bcm_examples_summary.md) and
[bdf_curves_implementation_note.md](bdf_curves_implementation_note.md) should be read as
idealized upper bounds until remediated.

| ID | Deficiency | Severity | Affected results |
| :--- | :--- | :--- | :--- |
| IC-1 | Idealized boundary acquisition (matched $C / C^T$, integer substeps) & same-solver wave replay | Medium (acquisition) / High (wave replay) | All BC examples (1–8); direct replay in Examples 2–6 |
| IC-2 | Noiseless data & operator-noise mismatch in Morozov $\alpha$-selection | High | All BC examples (1–8), $\alpha$-selection study, BDF |
| IC-3 | Ground-truth eikonal oracle used in the BC-data BDF path | **Critical** | All BDF curves (`demo_bdf_two_lenses.py`, `demo_bdf_curves.py`, `test_bdf_validation.py`) |
| IC-4 | Data-generation mesh adapted to true $c$ and coupled to the control boundary space | Low (standalone) / Medium (coupled) | Examples 5–6, two-lens BDF, Test 3 |
| IC-5 | Ground-truth BDF ceiling computed on the data-generating mesh | Low | Two-lens BDF "exact" ceiling |
| IC-6 | Control space (`G_x`, `b_x`, `dof_coords`) tied to a $c$-adapted boundary submesh; inversion reloads true $c$ | High | Examples 5–6, two-lens BDF; any variable-$c$ run with `h_gamma > h_scale·min_Γ c` |

---

## IC-1 — Idealized boundary acquisition & same-solver wave replay

**Evidence**

- **Matched source/receiver operator:** Source loads are rows of the coupling matrix,
  `g_j = C_csr.getrow(j)` ([forward.py:483](../src/bcm/forward.py#L483),
  [forward.py:551](../src/bcm/forward.py#L551)), and receivers project with the *same* matrix,
  `trace[:, rec_idx] = C_csr @ u_owned` ([forward.py:131](../src/bcm/forward.py#L131)).
- **Exact integer substeps:** The recording interval `dt_r` must be an exact integer multiple of
  `dt_fem` ([forward.py:69-79](../src/bcm/forward.py#L69-L79)), so discrete time-shift invariance
  holds identically.
- **Shared boundary trace space:** `C`, `G_x`, and `b_x` all come from the FEM mesh's boundary
  submesh ([forward.py:557-559](../src/bcm/forward.py#L557-L559)). The coarse-control path
  (`from_coarse_boundary_mesh`) uses $C = P^T C_{\text{fine}}$ and $G_x = P^T G_{x,\text{fine}} P$,
  which remains algebraically tied to the same forward mesh.
- **Asymmetry reporting gaps:** `assemble_connecting_matrix` computes `asymmetry_rel` before
  symmetrizing `K_tilde = 0.5 * (M_mat + M_mat.T)` ([connecting.py:81-85](../src/bcm/connecting.py#L81-L85)),
  and `demo_bcm_two_lenses_gif.py` prints it, but the BDF demos ignore it and the matrix-free
  `ConnectingLinearOperator` ([connecting.py:183](../src/bcm/connecting.py#L183)) never computes or
  exposes it.
- **Direct wave-steering replay crime (Examples 2–6):** Both
  [demo_bcm_control_wave_gif.py:196-300](../examples/bcm/demo_bcm_control_wave_gif.py#L196-L300) and
  [demo_bcm_two_lenses_gif.py:578-735](../examples/bcm/demo_bcm_two_lenses_gif.py#L578-L735) feed
  the recovered control $f_\alpha$ *back into the exact same FEM mesh, solver, `C`, and `dt_r`* that
  generated $D$ to compute $u^{f_\alpha}(T)$ and report accuracies such as the `0.013%` relative
  $L^2$ error in Example 2.

**Consequence**

- For **volume and BDF estimation**, using exact Galerkin $C$ for both injection and recording gives
  a zero-quadrature-error, zero-calibration-mismatch transducer array (contrast realistic discrete
  receiver arrays integrated via boundary quadrature as in de Hoop–Kepley–Oksanen 2016/2018).
  Machine-precision reciprocity (`~2e-14`), $M$-asymmetry (`~2e-15`), and
  $\lambda_{\min}(\tilde K) \ge -1.5\times 10^{-16}$ (with Blagoveshchenskii errors at
  `6e-8`–`4e-6` from 4th-order time stepping and Simpson quadrature) confirm internal consistency of
  the discrete system, not robustness to acquisition error. In addition, using $h_{\text{data}} = h_{\text{ctrl}}$
  truncates $\operatorname{rank}(\tilde K) \le N_{\text{fem}}$ rather than exposing the full
  decaying continuum spectrum. This allows $\alpha$ to be pushed to $10^{-7}$–$10^{-8}$.
- For **wave-steering verification** ($u^{f_\alpha}(T)$ in Examples 2–6), replaying $f_\alpha$ on
  the identical forward solver cancels discrete dispersion errors identically.

## IC-2 — Noiseless data & operator-noise mismatch in Morozov

**Evidence**

- Nothing in `src/bcm/` or `examples/bcm/` adds measurement noise to $D$. All Examples 1–8 run on
  noiseless traces.
- `select_regularization_parameter(..., method="morozov")` ([control.py:510-535](../src/bcm/control.py#L510-L535))
  takes `noise_level_rel` as an *assumed* discrepancy. Both
  [demo_bcm_two_lenses_gif.py:648-651](../examples/bcm/demo_bcm_two_lenses_gif.py#L648-L651) and
  [demo_bdf_two_lenses.py:743](../examples/bcm/demo_bdf_two_lenses.py#L743) default it to `1e-4`,
  while actual trace error is $\sim 10^{-14}$.

**Consequence**

1. **Untested parameter selection:** The Morozov / L-curve / quasi-optimality comparisons in the
   examples summary do not test the rules on noisy data; Morozov $\alpha^*$ is driven by an arbitrary
   assumed $\delta$.
2. **Operator-noise vs. RHS-noise mismatch:** In the BC normal equation
   $$(\tilde K_\tau^\delta + \alpha G_\tau) f_\alpha = b_\tau,$$
   the right-hand side $b_\tau$ (integrating $T - t$ on $\Gamma$) is **exact**, while measurement
   noise $\Delta D$ perturbs the **operator** $\tilde K_\tau \mapsto \tilde K_\tau + \delta\tilde K_\tau$.
   Standard Morozov (`rho(alpha) = ||K_tau f_alpha - b_tau||_{G_tau^{-1}} = tau * delta`) assumes
   an exact operator and a noisy RHS. Moreover, because $\tilde K_\tau^\delta f_\alpha - b_\tau = -\alpha G_\tau f_\alpha$,
   we have the exact identity
   $$\|\tilde K_\tau^\delta f_\alpha - b_\tau\|_{G_\tau^{-1}} \equiv \alpha \|f_\alpha\|_{G_\tau}.$$
   Consequently, substituting pure operator noise $\tau \delta_{\text{op}} \|f_\alpha\|_{G_\tau}$
   into the normal-equation discrepancy cancels $\|f_\alpha\|_{G_\tau}$ identically and reduces to
   the closed-form spectral-shift floor $\alpha = \tau \delta_{\text{op}}$ (where
   $\delta_{\text{op}} = \|G_\tau^{-1/2} \delta\tilde K_\tau G_\tau^{-1/2}\|_2$).
3. **SPD failure risk across nested BDF masks:** In [demo_bdf_two_lenses.py](../examples/bcm/demo_bdf_two_lenses.py#L223-L241),
   $\alpha^*$ is selected on the slab mask $I_{\tau_{\text{slab}}}$ and reused on larger cap/union
   masks $I_{\tau_{A\cup B}}$. Because $I_{\tau_{\text{slab}}} \subseteq I_{\tau_{A\cup B}}$, Cauchy
   interlacing gives
   $\lambda_{\min}(\tilde K_{\tau_{A\cup B}}, G_{\tau_{A\cup B}}) \le \lambda_{\min}(\tilde K_{\tau_{\text{slab}}}, G_{\tau_{\text{slab}}})$.
   Under noisy (indefinite) $\tilde K^\delta$, an $\alpha^*$ that is SPD on the slab can trigger
   Cholesky `LinAlgError` mid-bisection on $\tau_{A\cup B}$.

## IC-3 — Ground-truth eikonal oracle in the BC-data BDF path (critical)

**Evidence**

- In [demo_bdf_two_lenses.py:808-920](../examples/bcm/demo_bdf_two_lenses.py#L808-L920), a
  `FEniCSxEikonalOracle` built from `TWO_LENS_SPEED` (the true $c$) is passed directly to the
  *BC-data* calls `compute_boundary_distance_curve(volume_fn=est.compute_domain_volume, ..., oracle=oracle)`
  and `compute_overlap_curve(...)`.
- The same pattern occurs in [demo_bdf_curves.py:283-331](../examples/bcm/demo_bdf_curves.py#L283-L331)
  (Tests 1–3) and Checks 3–5 of [tests/test_bdf_validation.py:300-420](../tests/test_bdf_validation.py#L300-L420).
- In addition, [demo_bdf_curves.py:266-269](../examples/bcm/demo_bdf_curves.py#L266-L269) calls
  `r_all = oracle.true_bdf(...)` to pre-filter receivers `keep = r_all < (T - 2.0 * dt_s)` before
  invoking the BC estimator, bypassing `estimate_single_distance`'s own horizon check.
- Through `BoundaryDistanceLookup.from_oracle`, the true oracle supplies:
  - `dist_from_y` and `dist_from_z` for the cap and union-cap profiles $\tau$
    ([tau_profiles.py:227-293](../src/bcm/bdf/tau_profiles.py#L227-L293)), with `is_exact_metric=True`;
  - true `d_yz` for the root-finding brackets `r_min = max(0, d_yz - 2s - h)`,
    `r_max = min(T - s - dt_s, d_yz + h)` in both `estimate_single_distance`
    ([distance_estimator.py:253-254](../src/bcm/bdf/distance_estimator.py#L253-L254)) and
    `compute_overlap_curve`
    ([distance_estimator.py:133-134](../src/bcm/bdf/distance_estimator.py#L133-L134)).

**Consequence**

The 2016 theory treats boundary-to-boundary travel times $d|_{\Gamma \times \Gamma}$ as recoverable
from $\Lambda_\Gamma^{2T}$ and uses Lemma 9 to recover *interior* point-source travel times
$d(z, x(y, s))$. Here $d|_{\Gamma \times \Gamma}$ and the search brackets come from the ground truth,
so the BDF curves cannot be reported as data-driven reconstructions.

*Design note for remediation:* Replacing $\tau_y^{s+h}$ with a metric-free profile
($s\,\mathbf 1_\Gamma + h\,\mathbf 1_{B_\varepsilon(y)}$) works only for the small target cap
$\operatorname{cap}_\Gamma(y, s, h)$; it does **not** replace the sweeping cap profile
$\tau_z^{s+r_h}(w) = \max(s + r_h - d(z, w), 0)$ when $r_h$ is large (a tiny patch $B_\varepsilon(z)$
becomes severely ill-conditioned, while a wide patch inflates $M(\tau)$ by $\sim \varepsilon/c(z)$).
Data-driven estimation of $\hat d|_{\Gamma \times \Gamma}$ from the recorded traces is therefore
essential, noting two subtleties: (a) underestimating $\hat d < d_g$ violates the triangle inequality
and corrupts $M(\tau)$ in the continuum, whereas slight overestimation preserves $M(\hat\tau) = M(\tau)$
at a modest conditioning cost; and (b) extended-basis traces $D_{k,j}$ have earliest arrival at
$d_g(\operatorname{supp}\phi_j, \operatorname{supp}\phi_k) \approx d_g(x_j, x_k) - 2h_\Gamma / c$,
so first arrivals should be picked on point-sampled receiver traces or corrected for support width.

## IC-4 — Data-generation mesh adapted to true $c$ and coupled to control space

**Evidence**

The geometry generators size the mesh as $h(x) \sim h_{\text{scale}}\, c(x)$ using the true speed
([geometries.py:16-39](../src/bcm/geometries.py#L16-L39)).

**Consequence**

Adapting the *data-generation* mesh to $c$ is legitimate on its own: the synthetic medium simulator
is allowed to know the true speed. It becomes a deficiency only because, under IC-1 and IC-6, the
inversion's control basis is tied to that same mesh's boundary submesh.

## IC-5 — Ground-truth BDF reference computed on the data mesh

**Evidence**

In [demo_bdf_two_lenses.py:792-800](../examples/bcm/demo_bdf_two_lenses.py#L792-L800), the "exact"
BDF ceiling (`oracle.exact_domain_volume`, `res_ex`) is solved on the same Tier 3 adapted mesh that
generated the Tier 3 traces. (By contrast, [demo_bdf_curves.py:213-221](../examples/bcm/demo_bdf_curves.py#L213-L221)
Test 3 already uses a separate finer mesh `h_scale=0.06` vs `0.10`, and the Fast Sweeping grid
eikonal and analytic disk reference $\pi\tau(2-\tau)$ are independent.)

**Consequence**

Discretization errors in the reference ceiling and in the synthetic traces are correlated on the
two-lens Tier 3 BDF run, which may slightly understate RMSE against the "exact" curve.

## IC-6 — Control space depends on true $c$ & inversion reloads true $c$

**Evidence**

- `_graded_size_speed` ([geometries.py:16-39](../src/bcm/geometries.py#L16-L39)):
  - If `h_gamma is None`, it returns `c_func` unchanged, so mesh size on $\Gamma$ is
    $h_{\text{scale}}\,c(x)$.
  - If `h_gamma` is set, the size on $\Gamma$ is `min(h_gamma, h_scale * c(x))`
    ([geometries.py:36-37](../src/bcm/geometries.py#L36-L37)), which leaks $c|_\Gamma$ whenever
    `h_gamma > h_scale * min_Γ c`.
  - `create_adapted_quarter_annulus_2d` ([geometries.py:42-109](../src/bcm/geometries.py#L42-L109))
    has no `h_gamma` parameter at all.
- The two-lens demos never set `h_gamma`
  ([demo_bcm_two_lenses_gif.py:479,525,578](../examples/bcm/demo_bcm_two_lenses_gif.py#L479),
  [demo_bdf_two_lenses.py:148,186](../examples/bcm/demo_bdf_two_lenses.py#L186)). (In
  `demo_bdf_curves.py` Test 3, `h_gamma=0.025 < h_scale * min_Γ c = 0.0875`, so boundary sizing is
  uniform, though DOF ordering still comes from the $c$-adapted 2D mesh.)
- **Archive-reload leak:** Even when loading an archived `TraceDataset`, both
  [demo_bcm_two_lenses_gif.py:578-591](../examples/bcm/demo_bcm_two_lenses_gif.py#L578-L591) and
  [demo_bdf_two_lenses.py:186-205](../examples/bcm/demo_bdf_two_lenses.py#L186-L205) rebuild the
  2D mesh using `c_func=TWO_LENS_SPEED` solely to reconstruct `BoundaryControlSpace` for support
  masking.

**Consequence**

The boundary control basis (`G_x`, `b_x`, `dof_coords`, support cells, and $N_{x,s}$) implicitly
depends on $c$. For `TWO_LENS_SPEED` on the Q1 arc, $c|_\Gamma \in [1.0000, 1.0111]$ (~1.1%
variation), so the *quantitative* impact on the current two-lens demos is small. However, in any
general inverse problem where $c|_\Gamma$ varies or an anomaly approaches $\Gamma$, this is a direct
data leak, and architecturally the inversion code should never import the true $c$. Defining a fixed,
$c$-independent geometric boundary basis on $\Gamma$ eliminates IC-6, IC-4, and the boundary-projection
idealization in IC-1 together.

---

## Not affected

- `check_discrete_reciprocity` and `check_blagoveshchenskii_identity`
  ([validation.py](../src/bcm/validation.py)) remain valid as **code verification** of the forward
  recording and $\tilde K$ assembly. They should be presented as verification, not as validation of
  inversion accuracy on realistic data.
- Constant-$\tau$ volume estimates $\hat m(\tau)$ on homogeneous-$c$ domains (Examples 1–4) do not
  leak $c$ (though they remain subject to IC-1 and IC-2).
- Analytic references ($\pi\tau(2-\tau)$, flat/disk BDF formulas) and the independent Fast Sweeping
  grid eikonal area reference used for evaluation only.

## Resolution Verification (2026-12-19)

| ID | Remediation Implemented | Verified By |
| :--- | :--- | :--- |
| **IC-1** | Default `acquisition_mode="discrete_receivers"` (`C_rec = Q @ E != C_src`), causal cubic resampling for non-commensurate `dt_fem`, independent finer meshes for Examples 2–6 wave replays; `exact_galerkin` kept as explicit code-verification option | `tests/test_bcm_geometric_acquisition.py`, Examples 1–6 re-runs |
| **IC-2** | Non-symmetrized `inject_trace_noise` (including `0.0` noise-free mode), generalized pencil $(\tilde K_\tau, G_\tau)$ diagnostics, ground-truth-free antisymmetric $\delta_{\text{op}}$, `operator_floor` / `generalized_discrepancy` / floored L-curve & quasi-optimality, Cauchy-interlacing-safe full-mask SPD floors | `tests/test_bcm_noise_and_alpha.py`, noise sweeps in Examples 1, 2, 3, 5, 6, 7, 8 |
| **IC-3** | Self-calibrated first-arrival picker (`src/bcm/bdf/first_arrival.py`), hard `ValueError` guard blocking `TravelTimeOracle` in `BCVolumeEstimator` BDF paths, conservative data-driven bracketing, removal of `oracle=` and `oracle.true_bdf` pre-filtering from all BC-data BDF paths | `tests/test_bdf_oracle_free.py` (3/3), `tests/test_bdf_validation.py` (8/8), Examples 7–8 |
| **IC-4 / IC-6** | Pure NumPy/SciPy `GeometricBoundaryBasis` on analytical `BoundaryCurve`s serialized in `TraceDataset` (split `data_provenance` / `inversion_discretization` metadata); inversion scripts no longer rebuild a $c$-dependent DOLFINx mesh | `test_c_invariance_of_control_basis_ic6` in `tests/test_bcm_geometric_acquisition.py` |
| **IC-5** | Independent finer `h_scale=0.028` curved P2 mesh for the two-lens `FEniCSxEikonalOracle` reference ceiling (and `h_scale=0.06` for Test 3) | `demo_bdf_two_lenses.py`, `tests/test_bdf_oracle_free.py` |
