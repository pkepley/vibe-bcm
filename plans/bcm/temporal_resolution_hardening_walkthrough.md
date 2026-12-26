# Temporal & Spatial Resolution Hardening — Current State & Evaluation Results (`vibe-bcm`)

**Branch:** `feat/temporal-resolution-hardening` (branched from `main` at `32fd4ed`)  
**Status:** Implemented, evaluated, and verified (`8e377ff`..`HEAD`)  
**Scope:** Hardened temporal quadrature, forward time-step recommendations, D-to-N runtime guardrails, non-commensurate `run_control_to_T`, rigorous Cholesky SPD floor verification, forward Dirichlet wave-solve benchmarks, temporal/spatial discretization sweeps, and updated defaults + regenerated outputs across all 9 D-to-N demos in `examples/bcm/`.

---

## 1. Commit History (`main..HEAD`)

| Commit | Summary |
|---|---|
| `8e377ff` | Harden shifted temporal quadrature (`auto`, strict even-substep Simpson validation, clamp-aware warnings), separate shifted vs. receiver quadrature resolvers, fix Benchmark 4 odd `substeps_per_spline=5 -> 6`, and add `recommend_forward_dt`. |
| `610dc97` | Add Nitsche-aware D-to-N temporal guardrails in trace recording and local `CubicSpline` interpolation at `t = T` in `run_control_to_T` for non-commensurate grids. |
| `99cd7ff` | Register `slow` pytest marker in `pyproject.toml`; update wavespeed demos to `quadrature="auto"` and `--spline-degree` default `5` (D-to-N) / `3` (N-to-D). |
| `91c0304` | Add temporal unit/guardrail tests (`tests/test_bcm_temporal.py`) and forward Dirichlet accuracy + Stage-0 suite (`tests/test_temporal_resolution_forward.py`). |
| `a3c8ed1` | Add D-to-N wave speed temporal resolution suite (`tests/test_temporal_resolution_wavespeed.py`: constant disk, IC-1 non-commensurate clean/noisy, slow heterogeneous before/after ablation). |
| `8fad524` | Update remaining 6 D-to-N demos (`demo_bcm_validation_2d`, `demo_bcm_control_wave_gif`, `demo_bcm_two_lenses_gif`, `demo_bdf_curves`, `demo_bdf_two_lenses`, `demo_obstacle_oksanen`) to quintic `p=5` and `quadrature="auto"`. |
| `4b1f190` | Add Stage 1 constant-speed disk ($c \equiv 1$) Proposition 6 wave speed demo (`examples/bcm/demo_wavespeed_constant_disk.py`). |
| `831eac7` | Refine D-to-N temporal spline resolution ($W = 6\Delta t_s \le h_{\text{cap}}$) and default `right_unclamped=3` in the 3 wavespeed demos. |
| `cee0038` | Incorporate spatial mesh refinement ($\ge 2$ boundary FEM edges per control panel), $1.5\times$ finer $\Delta t_s$, and `right_unclamped=3` defaults across all 8 impacted D-to-N demos. |
| `7ee1ae2` | Guard `check_generalized_spectrum` trailing temporal block via Cauchy interlacing and catch `LinAlgError` in `BCVolumeEstimator._try_slab_schur_volume`. |
| `9fb87fe` | Add rigorous Cholesky SPD floor verification and bracket bisection to `check_generalized_spectrum`. |
| `99a5f58` | Document temporal and spatial resolution hardening state and D-to-N results (`plans/bcm/temporal_resolution_hardening_walkthrough.md`). |
| `e14d5d1` | Default `--reg-norm` to Sobolev `h1` for D-to-N (`l2` for N-to-D) across BCM demos (evaluated across all 9 D-to-N demos). |
| `455c10d` | Restrict D-to-N `h1` default to wave-speed, noisy-volume, and two-lens control-wave demos; restore `l2` default on localized BDF wave-cap and quarter-arc demos where tangential `H1` regressed accuracy. |

---

## 2. Core Library Changes (`src/bcm/`)

### 2.1 Clamp-Aware Temporal Quadrature (`src/bcm/temporal.py`, `connecting.py`, `control.py`, `focusing/operators.py`, `inversion/harmonic_functional.py`)
- **`resolve_shifted_quadrature(quadrature, right_unclamped, substeps_per_spline)`** (for $\tilde{K}$, $\tilde{E}$, $K_{\partial_t}$):
  - `"auto"` selects **`"trapezoidal"`** when `right_unclamped == 0` (21×–90× more accurate on clamped smooth $B$-splines via Euler–Maclaurin boundary cancellation) and **`"simpson"`** when `right_unclamped > 0` (6×–37× more accurate at the $t = T$ truncation boundary).
  - Raises `ValueError` whenever `"simpson"` is requested with odd `substeps_per_spline` (eliminating silent $O(\Delta t_r)$ fallback); warns if explicit `"trapezoidal"` is used with `right_unclamped > 0`.
- **`resolve_receiver_quadrature(quadrature, substeps_per_spline)`** (for `contract_receiver_functional`, `build_volume_rhs_from_dataset`, `build_harmonic_functionals`):
  - `"auto"` selects even-substep **`"simpson"`** regardless of clamping, because $(T - t) S_\varphi(t - t_i)$ has nonzero derivative $-S_\varphi(T - t_i)$ at $t = T$ even when clamped (where trapezoidal is 139×–2,000× worse).
- **`recommend_forward_dt(basis, *, method, bc_type, mass_lumping, dirichlet_method, target_rel_tol)`**:
  - Uses exact leading Taylor truncation constants from `wave_solver` for `newmark_half`, `average_acceleration`, `yoshida4`, `suzuki4`, `yoshida6`, `rk4`, and `central_difference`, accounting for `bc_type` and `dirichlet_method="lifting"|"nitsche"`.

### 2.2 D-to-N Guardrails & Non-Commensurate Control (`src/bcm/forward.py`)
- **`_warn_dton_temporal_guardrails`**: Emits actionable `UserWarning`s once per `record_response_tensor` call (and on direct `record_dirichlet_source` calls) when consistent-mass Dirichlet **lifting** is used with $p < 4$ (piecewise-linear/discontinuous $\psi_0''$ optical-branch ringing) or an under-resolved 2nd-order / 4th-order time step. Suppresses $\psi_0''$ warnings under `dirichlet_method="nitsche"`.
- **Non-commensurate `run_control_to_T`**: When `t = T` does not land on an exact forward step $n \Delta t_{\text{fem}}$, evaluates `u(T)` (and `v(T)`) using local 4-point `scipy.interpolate.CubicSpline` over bracketing steps instead of snapping to the nearest grid point.

### 2.3 Rigorous Generalized SPD Floor (`src/bcm/validation.py`, `src/bcm/control.py`)
- In `check_generalized_spectrum`, unshifted Lanczos (`n_lanczos=50`) on high-condition-number ($\lambda_{\max}/|\lambda_{\min}| \sim 10^7$) quintic right-unclamped matrices missed a `-2.65e-6` Schur-complement negative eigenvalue coupling the `r=3` right-endpoint block to interior modes.
- Added a trailing-block Cauchy-interlacing check plus Cholesky SPD verification + bracket bisection on dense matrices so `spd_alpha_floor` guarantees $K_{\tilde{}} + (\text{floor} + \varepsilon) G \succ 0$ across every nested mask.
- Hardened `BCVolumeEstimator._try_slab_schur_volume` to catch `LinAlgError` and fall back cleanly to `solve_for_tau`.

---

## 3. Forward Dirichlet Wave-Solve Accuracy Assessment

### 3.1 Exact Causal Plane Wave (Curved $P_2$ Unit Disk, $c=1$, $h_{\text{scale}}=0.11$, $T=2.4$)
From `tests/test_temporal_resolution_forward.py`:

| Config | Interior $L^2_{\text{rel}}$ | Interior $H^1_{\text{rel}}$ | Boundary $\partial_\nu u$ Flux $L^2_{\text{rel}}$ |
|---|---:|---:|---:|
| `lifting_nm50_dt04` | `6.107e-02` | `1.625e-01` | `5.845e-02` |
| `lifting_cn_dt04` | `2.433e-02` | `6.636e-02` | `2.845e-02` |
| `lifting_cn_dt02` | `5.508e-03` | `2.312e-02` | `1.855e-02` |
| `lifting_y4_dt04` | `2.444e-03` | `1.999e-02` | `1.836e-02` |
| `lifting_suz4_dt04` | **`1.519e-03`** | **`1.897e-02`** | `1.768e-02` |
| `lifting_suz4_dt02` | `1.557e-03` | `1.900e-02` | `1.768e-02` |
| `lifting_y6_dt04` | `1.540e-03` | `1.898e-02` | `1.768e-02` |
| `nitsche4_cn_dt02` | `5.537e-03` | `2.317e-02` | `1.060e-02` |
| `nitsche4_suz4_dt02` | **`1.535e-03`** | **`1.897e-02`** | **`9.146e-03`** |
| `nitsche16_suz4_dt02` | `1.552e-03` | `1.899e-02` | `1.472e-02` |

- `suzuki4` and `yoshida6` hit the $P_2$ spatial error floor immediately at $\Delta t = 0.04$ (`16×` better than CN, `40×` better than `newmark_half`).
- Symmetric Nitsche (`gamma_factor=4.0`) matches lifting's interior accuracy while cutting boundary normal-flux error ~2× (`9.15e-3` vs `1.77e-2`).
- Heterogeneous two-lens separable Dirichlet MMS ($h_{\text{scale}}: 0.26 \to 0.13$, quintic $B_5$) achieves textbook $O(h^3)$ convergence (`7.33×` lifting, `7.21×` Nitsche `gamma=4`) for both `non_divergence` and `divergence`.

### 3.2 Pure Forward Temporal Error on Actual Fast-Varying BCM Basis Pulses $\psi_0(t)\phi_0(x)$
Measured on a fixed curved $P_2$ `TWO_LENS_SPEED` disk ($\Delta t_s = 0.0125$, strong Dirichlet lifting) against a converged `yoshida6(s=40)` semi-discrete reference:

| Stepper | `sub` | $\Delta t_{\text{fem}}$ | `p=3` $u(T)\,L^2$ | `p=3` Flux Trace | `p=5` $u(T)\,L^2$ | `p=5` Flux Trace | `p=5` Observed Order |
|---|---:|---:|---:|---:|---:|---:|---|
| `newmark_half` | `10` | `1.25e-3` | `1.03e-1` | `6.54e-2` | `9.54e-2` | `1.01e-1` | — |
| `newmark_half` | `20` | `6.25e-4` | `2.60e-2` | `1.66e-2` | `2.42e-2` | `2.54e-2` | `4.0×` ($O(\Delta t^2)$) |
| `CN (avg_accel)` | `10` | `1.25e-3` | `4.15e-2` | `2.64e-2` | `3.86e-2` | `4.06e-2` | — |
| `CN (avg_accel)` | `20` | `6.25e-4` | `1.04e-2` | `6.63e-3` | `9.69e-3` | `1.02e-2` | `4.0×` ($O(\Delta t^2)$) |
| `yoshida4` | `10` | `1.25e-3` | `9.03e-4` | `6.89e-4` | `4.72e-4` | `4.47e-4` | — |
| `yoshida4` | `20` | `6.25e-4` | `1.84e-4` *(4.9×)* | `1.59e-4` | `2.99e-5` | `2.82e-5` | **`15.8×`** ($O(\Delta t^4)$) |
| `suzuki4` | `6` | `2.08e-3` | `5.68e-5` | `3.28e-5` | `5.17e-5` | `4.89e-5` | — |
| `suzuki4` | `10` | `1.25e-3` | `7.50e-6` | `4.39e-6` | `6.73e-6` | `6.36e-6` | **`7.69×`** ($O(\Delta t^4)$) |
| `suzuki4` | `20` | `6.25e-4` | `1.12e-6` *(6.7×)* | `9.10e-7` | **`4.21e-7`** | **`3.98e-7`** | **`16.0×`** ($O(\Delta t^4)$) |
| `yoshida6` | `6` | `2.08e-3` | `4.20e-5` | `2.92e-5` | `5.34e-6` | `4.68e-6` | — |
| `yoshida6` | `10` | `1.25e-3` | `1.50e-5` *(2.8×)* | `1.10e-5` | **`2.55e-7`** | **`2.24e-7`** | **`20.9×`** ($O(\Delta t^6)$) |
| `yoshida6` | `20` | `6.25e-4` | `3.02e-6` | `2.41e-6` | **`4.00e-9`** | **`3.60e-9`** | **`63.8×`** ($O(\Delta t^6)$) |

- On `p=3`, piecewise-linear $C^0$ kinks in $\psi_0''(t)$ degrade 4th/6th-order convergence; on `p=5` ($C^3$-smooth $\psi_0''$), `suzuki4` hits exact $O(\Delta t^4)$ and `yoshida6` hits exact $O(\Delta t^6)$ down to `4.0e-9` (**750×** tighter than `p=3`).
- At `suzuki4(s=10)`, forward temporal error on an actual basis pulse is already `~6e-6`, orders of magnitude below spatial FEM error.

---

## 4. Discretization Findings Across All Three Axes (D-to-N)

### 4.1 Forward Time-Stepper Ablation (`tests/test_temporal_resolution_wavespeed.py`)
On heterogeneous `TWO_LENS_SPEED` (`n_panels=52, h_scale=0.12`, blind first-arrival picker):
- **Stage-0:** `before_p3_cn_s10_simp` → `after_p5_suz4_s10_auto` cuts reciprocity **278×** (`1.22e-4 → 4.37e-7`), Blagoveshchenskii **12,156×** (`1.82e-3 → 1.50e-7`), and negative eigenvalue floor **3,647×** (`5.49e-6 → 1.51e-9`).
- **End-to-end wave speed ($\alpha_{\text{rel}} = \alpha / \lambda_{\max}(\tilde{K}, G)$):**
  - At $\alpha_{\text{rel}} = 3\times 10^{-3}$: $\Phi_{\text{RMSE}}$ drops **`0.0101 → 0.0056`** (**1.80×**), $c_{\text{RMSE}}$ drops **`0.0407 → 0.0299`** (**1.36×**).
  - At $\alpha_{\text{rel}} = 10^{-3}$: $\Phi_{\text{RMSE}}$ drops **`0.0130 → 0.0059`** (**2.20×**), $c_{\text{RMSE}}$ drops **`0.0498 → 0.0346`** (**1.44×**).

### 4.2 Control Temporal Resolution ($\Delta t_s$ & `right_unclamped=3`)
- At fixed $\Delta t_s$, quintic `p=5` has $1.5\times$ wider support ($W = 6\Delta t_s$) than cubic `p=3` ($4\Delta t_s$) and vanishes as $(T-t)^5$ when clamped (`right_unclamped=0`), slightly smoothing thin wave caps ($h_{\text{cap}} \approx 4\text{–}5\,\Delta t_s$).
- **Refining $\Delta t_s$** while keeping physical wave-cap thickness $h_{\text{cap}} \approx 0.05\text{–}0.06$ (so $W = 6\Delta t_s \le h_{\text{cap}}$) and pairing with `right_unclamped=3`:
  - Constant disk (`c=1`, `h_scale=0.06`, `n_panels=36`): halving $\Delta t_s$ (`0.015 → 0.0075`) cuts $c_{\text{RMSE}}$ **2.16×** (`0.0490 → 0.0227`), shallow $c$ ($s<0.25$) **2.4×** (`0.0294 → 0.0122`), and $\Phi_{\text{RMSE}}$ **4×** (`0.0157 → 0.0038`). Meanwhile `p=3` starts degrading at $\Delta t_s = 0.0075$ (`Phi_RMSE: 0.0053 → 0.0087`) from $P_2$ optical-branch dispersion.
  - Two-lens disk (`h_scale=0.085`, `n_panels=52`, plain $L^2$): `p5_dt0125_clamped` (`11.65%`) → `p5_dt0083_u3` (`10.38%`) → `p5_dt00625_u3` (`9.70%`), beating every `p=3` config.
  - Shrinking $h_{\text{cap}}$ itself below $\sim 0.045$ hurts $c_{\text{RMSE}}$ because Proposition 6 radial differentiation needs sufficient cap-volume SNR.

### 4.3 Spatial Mesh Resolution & Azimuthal Moiré Aliasing
- **Root cause of constant-disk radial spokes under D-to-N:** Under strong Dirichlet lifting, the 1-element unstructured boundary ring contributes an $O(1/h_\perp(\theta))$ direct feedthrough $P^T K_{BB} P\,\psi_0(t)$ to $D_{j,j}(t)$ (causing `5.8%–13%` azimuthal variation in $\|D_{j,j}\|$ vs `0.5%` for N-to-D, regardless of `nodal` vs `l2` prolongation). When $N_{\text{bdy}}$ is not a multiple of $N_{\text{panels}}$, this produces exactly $|N_{\text{bdy}} \bmod N_{\text{panels}}|$ azimuthal Moiré spokes:
  - `h090_unif` (`70` edges, beat `2`): `azim_std = 0.0205`
  - `h060_unif` (`105` edges, beat `3`): `azim_std = 0.0178`
  - `h060_bref6` (`216 = 6 × 36`, beat `0`): **`azim_std = 0.0027`** (**7.6×** more radially symmetric; zero spokes!)
  - `h030_unif` (`210` edges, beat `6`): `azim_std = 0.0068`, **`c_RMSE = 0.0259`**, `Cartesian RMSE = 0.0288`.
- **Two-lens & half-space spatial bottleneck:** Both original demos had $< 1$ boundary FEM edge per control panel (`74` edges for `80` panels in two-lens; `58` edges for `72` panels in half-space!). Refining to $\ge 2$ edges/panel eliminated streaking and produced the largest single end-to-end accuracy jump.

### 4.4 Regularization Norm (`L2` vs. Sobolev `H1`) Across All D-to-N Demos
Empirical A/B testing of `--reg-norm h1` against `--reg-norm l2` on the cached hardened D-to-N datasets revealed a sharp **two-regime split**:

- **Where Sobolev `H1` clearly wins (kept as D-to-N default):**
  - `demo_wavespeed_constant_disk.py`: `c_RMSE` `0.0259 → 0.0241` (`max`: `0.0860 → 0.0674`, `-22%`; `Cart`: `0.0288 → 0.0251`; `H1+wspl`: `0.0235 / 0.0231`).
  - `demo_wavespeed_two_lenses.py`: `c_RMSE` `0.0867 (8.10%) → 0.0578 (5.40%)` (`H1+wspl`, `Cart=0.0726`).
  - `demo_wavespeed_halfspace.py`: `c_RMSE` `0.0293 → 0.0291`, `Cart` `0.0307 → 0.0292` (`H1+wspl`).
  - `demo_bcm_two_lenses_gif.py`: `u^f(T)` range collapses **14×** (`[-17.24, +26.97] → [-0.75, +2.41]`) with `beta_t=1e-4, alpha=2e-3`, producing a crisp flat `u ≈ 1` plateau bounded by $\partial M_c(T)$.
  - `demo_bcm_validation_2d.py`: ties cleanly at `noise=0` and `1e-3`, and improves **3.5×** at `1%` noise (`full_err: 5.21% → 1.48%`, `max_curve_err: 25.55% → 18.31%`).
  - `demo_obstacle_oksanen.py`: already defaults to space-time `H1` (`beta_t=1e-3, beta_x=1e-3`) and beats N-to-D on heterogeneous Benchmark 3 (`0.758` vs `0.720`).
- **Where Sobolev `H1` regresses vs. `L2` (reverted to `l2` default):**
  - `demo_bdf_two_lenses.py`: **2.1×–2.75× worse** under `H1` + L-curve (`s=0.30` Base `0.0156 → 0.0429`, Tier 3 `0.0112 → 0.0244`; `s=0.50` Base `0.0194 → 0.0401`, Tier 3 `0.0177 → 0.0382`). Tangential stiffness $\beta_x K_x$ heavily penalizes spatially localized wave-cap controls $V_y(s, h)$ (collapsing `Vy_err` to `-86%`..`-97%`) and flattens the L-curve so it selects `1000×` larger $\alpha$.
  - `demo_bdf_curves.py`: Test 1 regresses `+17%` (`0.0156 → 0.0183`, `max: 0.0267 → 0.0353`); Test 2 `0.0186 → 0.0189`; Test 3 ties (`0.0159 → 0.0157`).
  - `demo_bcm_control_wave_gif.py`: full disk ties (`0.091%`), but quarter-arc regresses on both volume (`19.26% → 25.75%`) and field overshoot (`[-0.56, +1.88] → [-0.51, +2.28]`) at fixed `alpha=1e-3` because tangential $H^1$ fights the partial-arc endpoint jump.

---

## 5. Final Before / After Demo Results (`examples/bcm/`)

| Demo (`bc=dirichlet`) | Metric | Original Baseline (`p=3`, coarse mesh, `simpson`) | **Final Hardened (`p=5`, finer $\Delta t_s$, $\ge 2$ edges/panel, `r=3`, `auto`)** | Gain |
|---|---|---:|---:|---|
| `demo_wavespeed_constant_disk.py` (`H1` / `H1+wspl`) | $c$ / Cart. RMSE | `0.0637` / `0.0598` *(CN, L2)* | **`0.0241` / `0.0251`** (`wspl`: **`0.0235` / `0.0231`**) | **2.71× / 2.59×** |
| `demo_wavespeed_two_lenses.py` (`L2`) | $c$ RMSE (`rel%`) | `0.1262` (`11.79%`) | **`0.0867` (`8.10%`)**, `Phi=0.0288` | **1.46×** |
| `demo_wavespeed_two_lenses.py` (`H1+wspl`) | $c$ / Cart. RMSE | `0.0920` (`8.57%`) / `0.0970` | **`0.0578` (`5.40%`) / `0.0726`** | **1.59× / 1.34×** |
| `demo_wavespeed_halfspace.py` (`L2`) | $c$ / Cart. RMSE | `0.1507` (`14.1%`) / `0.1102` | **`0.0293` (`2.76%`) / `0.0307`** | **5.14× / 3.59×** |
| `demo_wavespeed_halfspace.py` (`H1+wspl`) | $c$ / Cart. RMSE | `0.0996` (`9.32%`) / `0.0764` | **`0.0291` (`2.74%`) / `0.0292`** | **3.42× / 2.62×** |
| `demo_bcm_validation_2d.py` (`H1`, Sec. 6 disc.) | Clean / `1%` noise vol err | `2.81%` / — *(L2 `1%`: `5.21%`)* | **`0.09%` / `1.48%`** (`rec=3.33e-7`) | **31× clean / 3.5× noisy** |
| `demo_bcm_control_wave_gif.py` (`L2`, full disk) | Vol err / $u^f(T)$ range | `2.79%` / `[-2.64, +3.84]` | **`0.091%` / `[0.86, 1.12]`** (target `1.0`) | **31× / 25× flatter** |
| `demo_bcm_control_wave_gif.py` (`L2`, quarter-arc) | Vol err / $u^f(T)$ range | `24.1%` / `[-13.05, +13.32]` | **`19.3%` / `[-0.56, +1.88]`** | **11× tighter** |
| `demo_bcm_two_lenses_gif.py` (`H1`, $\beta_t=10^{-4}$) | Recip. / $u^f(T)$ range | `1.27e-4` / `[-29.7, +38.3]` *(L2)* | **`1.59e-6` / `[-0.75, +2.41]`** | **80× recip. / 21× tighter** |
| `demo_bdf_curves.py` (`L2`, Tests 1 / 2 / 3) | Pure BC RMSE | `0.0179` / `0.0233` / `0.0220` | **`0.0156` / `0.0186` / `0.0159`** | **-13% to -28%** |
| `demo_bdf_two_lenses.py` (`L2`, `s=0.30` Base / T3) | Pure BC RMSE | `0.0222` / `0.0190` | **`0.0156` / `0.0112`** (`slab -3.75%`) | **1.42× / 1.70×** |
| `demo_bdf_two_lenses.py` (`L2`, `s=0.50` Base / T3) | Pure BC RMSE | `0.0411` / `0.0320` | **`0.0194` / `0.0177`** | **2.12× / 1.81×** |
| `demo_obstacle_oksanen.py` (`H1`, `p=5, r=3`) | B1 / B2-full / B3 IoU | — | **`0.923` / `0.961` / `0.758`** | B3 beats N-to-D (`0.720`) |

---

## 6. Recommended Operating Recipe for D-to-N BCM

1. **Temporal basis & stepper:** `BSplineBasis(..., degree=5, right_unclamped=3)`, `suzuki4` with `substeps_per_spline=10` (even), and `quadrature="auto"` (trapezoidal if clamped, even-substep Simpson if right-unclamped; even-substep Simpson for receiver functionals).
2. **Temporal control resolution:** Choose $\Delta t_s$ so quintic support $W = 6\Delta t_s \le h_{\text{cap}}$ (typically $h_{\text{cap}} \approx 6\text{–}8\,\Delta t_s \approx 0.05\text{–}0.06$), rather than shrinking $h_{\text{cap}}$ with $\Delta t_s$.
3. **Spatial mesh resolution:** Keep **$\ge 2$ boundary FEM edges per control panel** (via global `h_scale` or `BoundaryRefinementSpec(elements_per_panel >= 2.0)`). On uniform circles, clean integer multiples ($N_{\text{bdy}} = k N_{\text{panels}}$) eliminate lifting Moiré spokes completely.
4. **Regularization norm (`L2` vs. Sobolev `H1`):** Match the Tikhonov penalty to the spatial support of the control and the target quantity (see §6.1 below).
5. **Parallelism hygiene:** Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` whenever running multi-worker recordings or concurrent Python processes to avoid OpenBLAS spinlock livelock on high-core machines.

### 6.1 Guidance for Selecting Regularization Going Forward

Because the Dirichlet-to-Neumann (D-to-N) control norm naturally lives in a stronger trace space than $L^2(\Gamma \times [0, T])$, adding Sobolev derivatives to the Tikhonov Gram matrix $G_{\text{sob}} = G_t \otimes G_x + \beta_t K_t \otimes G_x + \beta_x G_t \otimes K_x$ often stabilizes D-to-N inversions—but **only when the underlying target control is globally smooth along $\Gamma$**. Use the decision table below when configuring new D-to-N (or N-to-D) experiments:

| Problem / Control Regime | Recommended Norm | Weights & $\alpha$ Strategy | Why |
|---|---|---|---|
| **N-to-D (Neumann) problems** | **`L2`** (default) | $\beta_t = 0, \beta_x = 0$; standard $\alpha$ or L-curve | Neumann boundary control is already well-matched to $L^2$; spatial $H^1$ is rarely needed. |
| **D-to-N Proposition 6 wave speed** (global / wide-arc sweeps) | **Spatial `H1`** | $\beta_x = (2 h_x)^2$, $\beta_t = 0$; $\alpha$ auto-scaled to $\lambda_{\max}(\tilde{K}, G)$ | Suppresses high-frequency Dirichlet boundary chatter across panels and improves both radial $c$ and Cartesian RMSE without distorting broad wave-cap volumes. |
| **D-to-N noisy volume recovery** (full-boundary sweeps) | **Spatial `H1`** | $\beta_x = (2 h_x)^2$, $\beta_t = 0$; $\alpha$ scaled or swept | Ties `L2` on noiseless data while cutting volume error ~`3.5×` at `1%` noise (`demo_bcm_validation_2d`). |
| **D-to-N obstacle imaging / focusing** (Oksanen et al.) | **Space-time `H1`** | $\beta_x \approx 10^{-3}$ (or $(2 h_x)^2$), $\beta_t \approx 10^{-3}$; $\alpha$ scaled to $\lambda_{\max}$ | Smooths both spatial and temporal boundary ringing in focusing controls (`demo_obstacle_oksanen`). |
| **D-to-N interior control-wave replay / visualization** (`u^f(T)` fields) | **Space-time `H1`** | $\beta_x = (2 h_x)^2$, $\beta_t \approx 10^{-4}$; $\alpha \sim 10^{-3}\text{–}2\times 10^{-3}$ | Plain `L2` can satisfy scalar volume targets while producing violent interior speckle (`[-17, +27]`); adding mild $\beta_t$ collapses overshoot `14×` to a crisp `u ≈ 1` plateau (`demo_bcm_two_lenses_gif`). |
| **D-to-N localized BDF wave-cap overlap** ($V_y(s, h)$ around single $y \in \Gamma$) | **`L2`** (keep default) | $\beta_t = 0, \beta_x = 0$; L-curve or fixed $\alpha$ | Tangential $\beta_x K_x$ heavily penalizes spatially localized cap controls (collapsing `Vy_err` to `-86%..-97%`) and flattens the L-curve corner so L-curve jumps `~1000×` in $\alpha$ (`demo_bdf_two_lenses`, `demo_bdf_curves`). |
| **D-to-N partial-arc / sharp-window controls at fixed $\alpha$** | **`L2`** (or retune $\alpha$ carefully if using `H1`) | Avoid reusing an `L2` fixed $\alpha$ with `H1` | Tangential $H^1$ fights sharp spatial cutoffs at partial-arc endpoints (`demo_bcm_control_wave_gif` quarter-arc regressed from `19.3% → 25.8%`). |

**Practical Checklist & Diagnostic Red Flags When Evaluating `H1` on a New Problem:**
1. **Always rescale $\alpha$ when switching `L2` $\to$ `H1`:** `H1` changes $\lambda_{\max}(\tilde{K}, G)$ and shifts the effective regularization scale. Always parameterize $\alpha$ relative to $\lambda_{\max}(\tilde{K}, G)$ (or re-sweep $\alpha$) rather than keeping a fixed `L2` $\alpha$ constant.
2. **Watch L-curve under `H1`:** Adding $\beta_x K_x$ flattens the generalized spectrum and can cause L-curve selectors to jump orders of magnitude in $\alpha$. Always log the selected $\alpha$ and verify individual localized volumes (`Vy_err`, slab volume error) whenever pairing `H1` with L-curve.
3. **Check whether spatial localization is required:** If the target control must vanish sharply outside a few panels (BDF wave caps, small boundary patches), do **not** apply tangential $\beta_x K_x$. If temporal chatter still appears in a localized problem, test purely temporal smoothing ($\beta_t > 0, \beta_x = 0$) rather than tangential $H^1$.
4. **Distinguish scalar volume accuracy from field smoothness:** If you only need scalar volume functionals on clean data, `L2` and `H1` often tie; if you replay the control forward to inspect or focus `u^f(T)` in the interior, test space-time `H1` ($\beta_t \approx 10^{-4}$).

---

## 7. Verification Status & Potential Follow-Ups

- **Lint:** `.pixi/envs/default/bin/ruff check src examples tests` — **0 issues**.
- **Tests:** Full fast suite (`pytest -v -m "not slow"`): **247/247 passed**; slow ablation (`pytest -v -m slow`): **1/1 passed**; post-fix targeted suite (`test_bcm_temporal.py`, `test_bcm_noise_and_alpha.py`, `test_dton_hardening.py`): **22/22 passed**.
- **Potential follow-ups:**
  1. Benchmark `dirichlet_method="nitsche"` on the constant-speed disk to test whether eliminating the 1-element lifting strip removes azimuthal Moiré spokes even on non-integer-multiple unstructured boundary meshes.
  2. Investigate decoupling D-to-N Tikhonov scaling from $O(1/h_\perp)$ boundary-strip lifting stiffness $\lambda_{\max}(\tilde{K}, G)$ when heavy boundary-only refinement (`elements_per_panel >= 6`) is used.
  3. Port the `p=5`, `quadrature="auto"`, and $\ge 2$ edges/panel D-to-N guidelines to 3D when 3D D-to-N support is added.
