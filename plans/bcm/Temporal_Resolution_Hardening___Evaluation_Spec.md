# Implementation & Verification Spec: Temporal Resolution Hardening & Evaluation Suite

**Target repository:** `vibe-bcm`  
**Suggested path:** `plans/bcm/temporal_resolution_hardening_spec.md`  
**Scope:**
1. Harden temporal quadrature, resampling, and resolution guardrails in `src/bcm/temporal.py`, `src/bcm/connecting.py`, and `src/bcm/forward.py`.
2. Add a sizing helper `recommend_forward_dt(...)` grounded in B-spline spectral bandwidths and integrator phase-error constants.
3. Build a two-tier evaluation and regression test suite covering:
   - **Forward solver & operator fidelity** (reciprocity, Blagoveshchenskii identity, $\tilde{K}$ positivity floor, harmonic functionals, clamped vs. unclamped quadrature, and non-commensurate IC-1 stepping).
   - **End-to-end Proposition 6 wave speed reconstruction** (`pde_form="non_divergence"`, both N-to-D and D-to-N, including an IC-1 decoupled test and a heterogeneous `TWO_LENS_SPEED` comparison).

---

## 0. Pre-Implementation Discovery Step (Required)

Before editing any code, inspect the repository to confirm exact paths, signatures, and conventions:
1. **`src/bcm/temporal.py` & `src/bcm/connecting.py`:** Confirm every call site of `build_blagoveshchenskii_kernels`, `quadrature_weights`, and any KKLO $\tilde{E}$ assembly that uses `RecordingGrid.shifts`.
2. **`src/bcm/forward.py` & `src/bcm/control.py`:** Inspect how recorded traces ($D$ and extended-aperture $S_1, S_{x^1}, S_{x^2}$) are resampled onto `grid.times` when `stepper.dt` does not divide `grid.dt_r`, and how `bc_type`, `mass_lumping`, and `TimeStepperConfig` are passed into the forward runner.
3. **Wave speed inversion & validation modules:** Locate the exact imports for `check_discrete_reciprocity`, `check_blagoveshchenskii_identity`, `check_harmonic_functional_identity`, `TWO_LENS_SPEED` (or equivalent heterogeneous speed fixture), and the Proposition 6 reconstruction entrypoint (`coord_transform` / `wavespeed`).
4. **Existing test markers & presets:** Check `pyproject.toml` / `pytest.ini` for existing markers (e.g., `@pytest.mark.slow`) and scan `scripts/` and `experiments/` for consistent-mass D-to-N or long-$2T$ configs still using `newmark_half` ($\beta = 0.5$) or coarse `average_acceleration`.

Extend discovered interfaces directly; do not duplicate existing helpers.

---

## 1. Quadrature Parity Guard & Clamp-Aware `"auto"` Mode

### 1.1 Reject Odd `substeps_per_spline` Under Simpson (`src/bcm/temporal.py`)
`quadrature_weights()` currently checks only `n_sub % 2 != 0` on the total grid, which silently succeeds when `n_intervals` is even and `substeps_per_spline` ($r$) is odd. Shifting $D(s - i\Delta t_s)$ by an odd index $i \cdot r$ flips Simpson's alternating `4, 2, 4, 2` weights across adjacent splines, injecting spurious pre-symmetrization asymmetry ($\sim 1.8 \times 10^{-5}$ at $r = 3$) and negative eigenvalues into $\tilde{K}$.

* In `build_blagoveshchenskii_kernels(basis, grid, quadrature="auto")` (and any KKLO $\tilde{E}$ kernel builder using `grid.shifts`):
  * If `quadrature == "simpson"` and `grid.substeps_per_spline % 2 != 0`, raise a `ValueError` explaining that shifted B-spline quadrature under Simpson requires an even `substeps_per_spline`.
  * Keep `quadrature_weights()` backward-compatible for direct 1D callers, while enforcing the parity check wherever `RecordingGrid` shifts are applied.

### 1.2 Make `quadrature="auto"` Clamp-Aware (`src/bcm/temporal.py`, `src/bcm/connecting.py`)
Change the default `quadrature` argument in `build_blagoveshchenskii_kernels` (and its callers in `connecting.py`) from `"simpson"` to `"auto"`, resolving as follows:
* **`basis.right_unclamped == 0` (clamped):** Select `"trapezoidal"`. Because all splines and their first $p - 1$ derivatives vanish at $0, T, 2T$ and knot breakpoints align with recording nodes, Euler-Maclaurin superconvergence makes `"trapezoidal"` $20\times$ to $90\times$ more accurate than `"simpson"` on $\tilde{K}$ (and $4\times$ to $21\times$ more accurate on KKLO $\tilde{E}$) with no parity constraint.
* **`basis.right_unclamped > 0` (right-unclamped):** Select `"simpson"` if `grid.substeps_per_spline % 2 == 0`; otherwise raise `ValueError` recommending an even `substeps_per_spline` (or explicit `quadrature="trapezoidal"` with a `UserWarning` that trapezoidal stalls at $\mathcal{O}(\Delta t_r^2)$ and can produce negative eigenvalues in $\tilde{K}$).
* Apply the same clamp-aware rule to `contract_receiver_functional` (for $S_1, S_{x^1}, S_{x^2}$) so the quadrature rule matches `connecting.py`.

---

## 2. Cubic Spline Temporal Resampling for Non-Commensurate Stepping (`src/bcm/forward.py`)

When $\Delta t_{\text{fem}}$ does not divide $\Delta t_r$ (inverse-crime-free IC-1 runs):
* **Upgrade trace interpolation:** Replace any linear temporal interpolation (`np.interp`) used to resample $D(t_n)$ and $S_\varphi(t_n)$ onto `grid.times` with `scipy.interpolate.CubicSpline(t_fem, trace, axis=...)` (with exact zero padding for $t < 0$ or $t > t_{\text{fem}}[-1]$ if needed). Linear interpolation degrades `suzuki4` + $p = 5$ D-to-N Blagoveshchenskii accuracy by $> 1000\times$ ($\sim 3.7 \times 10^{-4}$ vs. $\sim 3.4 \times 10^{-7}$).
* **Warn on cubic ($p = 3$) non-commensurate D-to-N:** If `bc_type == "dirichlet"`, `mass_lumping == False`, `basis.degree == 3`, and `dt_s / stepper.dt` is non-integer (beyond `1e-9` tolerance), emit a `UserWarning` noting that $\psi_0''$ slope discontinuities across spline knots cause an indefinite $\tilde{K}$ floor ($\sim 10^{-4}$) under non-commensurate stepping, and recommend `degree=4` or `5`.

---

## 3. Resolution Sizing Helper & Consistent-Mass D-to-N Guardrails

### 3.1 Add `recommend_forward_dt(...)` (`src/bcm/temporal.py` or `src/wave_solver/config.py`)
Add a pure-Python advisory helper with the following signature and constants:

```python
@dataclass(frozen=True)
class TemporalResolutionRecommendation:
    dt_fem: float
    substeps_per_knot: int
    substeps_per_spline_rec: int
    quadrature: str
    f_cut_norm: float
    estimated_phase_error_rad: float
    notes: tuple[str, ...]

def recommend_forward_dt(
    basis: BSplineBasis,
    *,
    bc_type: str = "neumann",
    method: str = "suzuki4",
    beta: float = 0.25,
    mass_lumping: bool = False,
    phase_tol_rad: float = 0.01,
    dt_crit: float | None = None,
    cfl_safety: float = 0.85,
) -> TemporalResolutionRecommendation:
    ...
```

Use the exact 99.9% spectral energy cutoffs $f_{\text{cut}}\Delta t_s$ and leading phase-error constants $|C_q|$:
* **99.9% energy cutoff $f_{\text{cut}}\Delta t_s$:**
  * Neumann forcing or lumped-mass Dirichlet ($M_{IB} = 0$): `p=3 -> 0.587`, `p=4 -> 0.534`, `p=5 -> 0.494` (fallback for higher `p`: `0.494`).
  * Consistent-mass Dirichlet (`bc_type == "dirichlet"` and `not mass_lumping`): `p=3 -> 2.429`, `p=4 -> 0.707`, `p=5 -> 0.642`.
* **Integrator order $q$ and $|C_q|$:**
  * `newmark` ($\beta = 0.5$): $q = 2$, $|C_2| = 5/24 \approx 0.20833$
  * `newmark` ($\beta = 0.25$): $q = 2$, $|C_2| = 1/12 \approx 0.08333$
  * `newmark` ($\beta = 0.0$, central difference): $q = 2$, $|C_2| = 1/24 \approx 0.04167$
  * `yoshida4`: $q = 4$, $|C_4| = 6.573 \times 10^{-2}$
  * `rk4`: $q = 4$, $|C_4| = 8.216 \times 10^{-3}$
  * `suzuki4`: $q = 4$, $|C_4| = 1.110 \times 10^{-3}$
  * `yoshida6`: $q = 6$, $|C_6| = 1.887 \times 10^{-3}$
* **Formula over $2T = 2 N_{\text{int}} \Delta t_s$:**
  $$s_{\text{phase}} = \left\lceil 2\pi (f_{\text{cut}}\Delta t_s)\left(\frac{4\pi N_{\text{int}} (f_{\text{cut}}\Delta t_s) |C_q|}{\text{phase\_tol\_rad}}\right)^{1/q} \right\rceil$$
  Clamp `dt_fem = basis.dt_s / max(s_phase, 4)`. If `dt_crit` is provided for an explicit method (`rk4` or `beta == 0`), clamp `dt_fem = min(dt_fem, cfl_safety * dt_crit)`.
* **Recording grid recommendation:** `substeps_per_spline_rec = 10` (even), `quadrature = "trapezoidal"` if `basis.right_unclamped == 0` else `"simpson"`.

### 3.2 Runtime Guardrail Warnings (`src/bcm/forward.py`)
Emit non-fatal `UserWarning`s (never breaking existing callers) when `bc_type == "dirichlet"` and `mass_lumping == False`:
1. `basis.degree < 4`: Warn about $P_2$/$P_3$ optical-branch flux ringing from piecewise-linear $\psi_0''$; recommend `degree=4` or `5`.
2. `stepper.method == "newmark"` and (`stepper.beta == 0.5` or `basis.dt_s / stepper.dt < 20.0`): Warn that 2nd-order Newmark under-resolves consistent-mass D-to-N lifting; recommend `TimeStepperConfig.suzuki4` (`dt <= dt_s / 10` for `degree=5`, `dt_s / 12` for `degree=4`) or `TimeStepperConfig.yoshida6`.

---

## 4. Benchmark Preset Audit (`scripts/`, `experiments/`)

Scan `scripts/` and `experiments/` for consistent-mass D-to-N or long-$2T$ configs using `newmark_half` ($\beta = 0.5$) or coarse `average_acceleration` ($s \le 10$). Where safe, migrate default presets to `suzuki4` (and `degree=4` or `5` for consistent-mass D-to-N) and document any migrated presets in the PR/commit summary.

---

## 5. Evaluation & Regression Test Suite

Implement a structured test suite split into fast default `pytest` tests and `@pytest.mark.slow` benchmark evaluations, plus an optional summary runner script if helpful for printing comparison tables.

### 5.1 Unit & Guardrail Tests (`tests/test_temporal.py`)
1. **`test_simpson_odd_substeps_raises`:** `BSplineBasis(T=1.2, n_ts=9, degree=3)` (`n_intervals=12`), `grid = basis.recording_grid(substeps_per_spline=5)` -> assert `build_blagoveshchenskii_kernels(basis, grid, quadrature="simpson")` raises `ValueError`.
2. **`test_auto_quadrature_clamp_aware`:** Verify `quadrature="auto"` resolves to `"trapezoidal"` when `right_unclamped == 0` and `"simpson"` when `right_unclamped == degree` (and raises on odd `substeps_per_spline` when unclamped).
3. **`test_recommend_forward_dt_ordering`:** Verify `suzuki4` requires fewer total solves (`s * stages`) than `newmark(0.25)` and `yoshida4` at `phase_tol_rad=0.01`, `N_int=40`, and that `degree=5` D-to-N requires far fewer steps than `degree=3` D-to-N.
4. **`test_dton_guardrail_warnings`:** Assert `pytest.warns(UserWarning)` when configuring consistent-mass D-to-N with `degree=3` or coarse `newmark(beta=0.25)` or non-commensurate `degree=3`.

### 5.2 Forward Solver Temporal Resolution Suite (`tests/test_temporal_resolution_forward.py`)
Evaluate the forward solver and Stage-0 operator identities directly on a coarse curved 2D unit disk ($P_2$ consistent mass, smoothly varying non-constant $c(x)$ so $\nabla c \neq 0$, `pde_form="non_divergence"`):

1. **Integrator & Degree Convergence Matrix (`test_forward_integrator_and_degree_matrix`):**
   * Parametrize over `(bc_type, degree, method, substeps)` covering:
     * N-to-D: `(degree=3, newmark(0.25), s=10)` vs. `(degree=3, suzuki4, s=10)`.
     * D-to-N: `(degree=3, newmark(0.25), s=10)` (baseline) vs. `(degree=5, suzuki4, s=10)` and `(degree=5, yoshida6, s=8)`.
   * For each run, record and assert:
     * **Discrete reciprocity** (`check_discrete_reciprocity`): $< 10^{-10}$ for N-to-D; $< 10^{-5}$ for `suzuki4`/`yoshida6` D-to-N (`degree=5`).
     * **Blagoveshchenskii identity** (`check_blagoveshchenskii_identity`): $< 10^{-3}$ for all valid configs, and $< 10^{-5}$ for `suzuki4`/`yoshida6` with `degree=5`.
     * **Harmonic functional identities** (`check_harmonic_functional_identity` for $\varphi \in \{1, x^1, x^2\}$): $< 10^{-3}$ (and strictly tighter for `suzuki4` + `degree=5`).
     * **$\tilde{K}$ positivity floor:** Verify $\min(0, \lambda_{\min}(\tilde{K})) / \lambda_{\max}(\tilde{K}) > -10^{-5}$ for `suzuki4`/`yoshida6` + `degree=5`.
2. **D-to-N Reciprocity Convergence Order (`test_dton_reciprocity_order`):**
   * On consistent-mass $P_2$ D-to-N (`degree=5`), halve $\Delta t_{\text{fem}}$ across two step sizes (e.g., $s \in \{6, 12\}$):
     * `newmark(0.25)` reciprocity error drops by $\sim 4\times$ (2nd-order).
     * `suzuki4` reciprocity error drops by $\sim 16\times$ (4th-order).
3. **Clamped vs. Right-Unclamped Quadrature Fidelity (`test_clamped_vs_unclamped_quadrature`):**
   * Compare `right_unclamped=0` (`quadrature="auto"` -> trapezoidal) vs. `right_unclamped=degree` (`quadrature="auto"` -> even-$r$ Simpson) on both N-to-D and D-to-N. Assert Stage-0 Blagoveshchenskii error $< 10^{-4}$ and pre-symmetrization asymmetry $< 10^{-5}$ for both.
4. **Non-Commensurate IC-1 Stepping (`test_non_commensurate_ic1_dton`):**
   * Run consistent-mass $P_2$ D-to-N with non-integer ratio $\Delta t_s / \Delta t_{\text{fem}} = 13.7$, `degree=5`, `suzuki4`, `substeps_per_spline=10`, and cubic spline resampling.
   * Assert Blagoveshchenskii error $< 10^{-5}$, reciprocity $< 10^{-5}$, and $\tilde{K}$ strictly SPD (or negative eigenvalue floor $< 10^{-6}$).
5. **Lumped-Mass Explicit `rk4` Sanity (`test_lumped_rk4_dton_reciprocity`):**
   * On a $P_1$ lumped-mass mesh (or 3D hex GLL SEM if fast), run D-to-N with `TimeStepperConfig.rk4` respecting `0.85 * dt_crit`; assert machine-precision reciprocity ($< 10^{-12}$) and Blagoveshchenskii error $< 10^{-4}$.

### 5.3 End-to-End Wave Speed Reconstruction Suite (`tests/test_temporal_resolution_wavespeed.py`)
Evaluate Proposition 6 wave speed recovery (`pde_form="non_divergence"`, coordinate transform $\Phi_{c,h}$ + spline differentiation $\hat{c}$) to confirm forward temporal resolution gains translate directly into cleaner inversions:

1. **Fast CI — Constant-Speed Unit Disk ($c \equiv 1$, `test_wavespeed_constant_disk_temporal_configs`):**
   * Run both:
     * **N-to-D:** `degree=3`, `suzuki4`, `dt_fem = dt_s / 10`, `right_unclamped=0`, `quadrature="auto"`.
     * **D-to-N:** `degree=5`, `suzuki4`, `dt_fem = dt_s / 10`, `right_unclamped=5` (or `0` if wave caps stay away from $t = T$), `quadrature="auto"`, `substeps_per_spline=10`.
   * Assert Stage-0 checks pass, $\Phi_{c,h}(y, s)$ matches $(1 - (s + h/2))y$ on interior depths, and $\text{RMSE}(\hat{c}, 1.0) < 0.05$ for both BC types.
2. **Fast CI — IC-1 Decoupled Wave Speed Recovery (`test_wavespeed_ic1_non_commensurate_dton`):**
   * Generate D-to-N traces on a **finer, non-nested mesh** with a **non-commensurate** time step ($\Delta t_s / \Delta t_{\text{fem}} = 13.7$), `degree=5`, `suzuki4`, cubic spline resampling, and optionally inject $10^{-3}$ relative Gaussian noise into $D$ and $S_\varphi$.
   * Reconstruct $\hat{c}$ on the independent geometric boundary basis (`GeometricBoundaryBasis`) and verify stable recovery ($\text{RMSE}(\hat{c}, c_{\text{true}}) < 0.06$ on interior depths, no blowup at small $\alpha$).
3. **`@pytest.mark.slow` — Heterogeneous `TWO_LENS_SPEED` Comparison (`test_wavespeed_two_lens_temporal_ablation`):**
   * Compare D-to-N wave speed reconstruction on `TWO_LENS_SPEED` across two temporal configurations:
     * **Coarse baseline:** `degree=3`, `newmark(0.25)`, `s=10`.
     * **Recommended:** `degree=5`, `suzuki4`, `s=10` (and optionally `yoshida6`, `s=8`).
   * Across a relative-$\alpha$ sweep (e.g., $\alpha / \|\tilde{K}\|_2 \in \{10^{-4}, 10^{-5}, 10^{-6}\}$), log and assert:
     * Recommended config has a strictly smaller negative-eigenvalue floor $|\min(0, \lambda_{\min}(\tilde{K}))| / \lambda_{\max}(\tilde{K})$ and lower Stage-0 Blagoveshchenskii/harmonic-functional error.
     * Recommended config achieves equal or better $\hat{c}$ RMSE on interior depths (especially at smaller $\alpha \le 10^{-5}$, where coarse `newmark` + `degree=3` degrades from discretization noise).

### 5.4 Acceptance Criteria
* All existing tests pass with zero regressions.
* Fast suites (`pytest tests/test_temporal.py tests/test_temporal_resolution_forward.py tests/test_temporal_resolution_wavespeed.py -m "not slow"`) run cleanly in CI.
* Slow benchmark (`pytest tests/test_temporal_resolution_wavespeed.py -m slow -s`) prints a concise summary table of `(config, reciprocity, blag_err, harm_err, neg_eig_floor, c_rmse)` for verification.