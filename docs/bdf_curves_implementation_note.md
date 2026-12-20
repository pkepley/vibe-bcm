# Implementation Note: Boundary Distance Functions (BDF) & Swappable Travel-Time Oracles

This note summarizes what was implemented for [plans/bcm/bdf_curves.md](../plans/bcm/bdf_curves.md), how each component integrates with the existing Boundary Control (BC) solver in `src/bcm/`, and the key mathematical and numerical findings that shaped the final design.

> [!NOTE]
> **Inverse-crime remediation completed (2026-12-19).** The BC-data BDF pipeline now defaults to
> mesh-independent discrete receiver acquisition (`GeometricBoundaryBasis`, non-commensurate
> $\Delta t_{\text{fem}}$), recovers $\hat d|_{\Gamma \times \Gamma}$ directly from recorded traces
> via [first_arrival.py](../src/bcm/bdf/first_arrival.py), enforces a hard guard rejecting
> `TravelTimeOracle` in BC-data calls (IC-3), and uses independent finer meshes for eikonal
> evaluation ceilings (IC-5). See the oracle-free re-validation results in Section 3.3 and
> [bcm_inverse_crime_deficiencies.md](bcm_inverse_crime_deficiencies.md).

---

## 1. What Was Built

### 1.1 BC Solver & Geometry Extensions (`src/bcm/`)
- **[src/bcm/geometries.py](../src/bcm/geometries.py)**:
  - `create_adapted_rectangle_with_active_top_2d(...)`: Gmsh OCC generator for Test 1 ($\Omega = [-3, 3] \times [-1.5, 0]$, active top segment $\Gamma = [-1.5, 1.5] \times \{0\}$ tagged `1`, inactive boundary tagged `2`), placing exact vertices at the endpoints of $\Gamma$.
  - Smooth boundary-graded sizing (`h_gamma`, `transition_width`) added to both `create_adapted_rectangle_with_active_top_2d` and `create_adapted_disk_with_arc_2d` so fine spatial control resolution along $\Gamma$ does not blow up interior FEM DOF counts.
  - Optional `include_midpoint_vertex: bool = False` on `create_adapted_disk_with_arc_2d`: when `True` (used in Tests 2–3), enforces an even active-arc split count `n_act` so symmetric arcs have an exact mesh vertex at their midpoint; defaulting to `False` preserves exact bit-for-bit DOF alignment with previously archived two-lens Q1-arc HDF5 trace datasets.
  - Added exact analytical `c_and_grad(pt)` to `GaussianLensSpeed` so existing multi-lens speeds work directly with `TravelTimeOracle.normal_geodesic_point` and `true_bdf`.
  - `AffineGaussianSpeed` and `make_test3_speed()`: picklable heterogeneous speed $c(x_1, x_2) = 1.0 + 0.25 x_1 + 0.35\exp(-((x_1-0.2)^2+(x_2-0.25)^2)/0.09)$ implementing both FEniCSx `(3, M) -> (M,)` evaluation and exact `c_and_grad(pt)` for Hamiltonian geodesic tracing.
- **[src/bcm/spatial.py](../src/bcm/spatial.py)**:
  - Added `nodal_tau_values(tau)` and `interpolate_boundary_values(values)` on `BoundaryControlSpace` alongside existing `min_tau_on_supports(tau)`.
- **[src/bcm/control.py](../src/bcm/control.py)**:
  - Extended `compute_support_mask(..., support_mode="strict" | "nodal" | "centered")` (defaulting to `"strict"` for full backwards compatibility).
  - Added `BCVolumeEstimator` exposing `compute_domain_volume(tau_fn, alpha) -> float` and `solve_for_tau(tau_fn, alpha) -> ControlSolveResult`, pre-converting `G` to CSC, hashing discrete active masks `I_tau` to skip redundant linear solves during bisection, and optimizing dense Cholesky solves (`overwrite_a=True`, sparse COO addition, optional `compute_residual=False` during volume-only evaluations).

### 1.2 Swappable Travel-Time Oracle (`src/bcm/travel_time/`)
- **[base.py](../src/bcm/travel_time/base.py)**: `TravelTimeOracle` ABC, `BoundaryDistanceProvider` protocol `(pts_gamma) -> D_gamma`, shared `normal_geodesic_point` (`scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-10, atol=1e-12)` with domain-exit guard), shared `true_bdf` (with cut-locus assertion $|d_g(x(y,s), \Gamma) - s| < \text{cut\_locus\_tol}$), and `build_travel_time_oracle(backend, **kwargs)` factory.
- **[analytical.py](../src/bcm/travel_time/analytical.py)**: `AnalyticalOracle` for Test 1 (`flat_rectangle`) and Test 2 (`disk`, using exact interior chord distance $2R\sin(|\Delta\theta|/2)/c_0$). Implements exact 1D slice integration (exact merged 1D intervals / polar angular arcs with exact circle-circle intersection breakpoints via `scipy.integrate.quad`) for `TauProfile` volumes, achieving $\sim 10^{-12}$ accuracy in $< 1\text{ ms}$, plus a general quadrature fallback for arbitrary callables.
- **[fenicsx_eikonal.py](../src/bcm/travel_time/fenicsx_eikonal.py)** & **[_eikonal_worker.py](../src/bcm/travel_time/_eikonal_worker.py)**: `FEniCSxEikonalOracle` implementing:
  - Factored viscous eikonal $u(x) = u_0(x)\tau(x)$ via reusable DOLFINx 0.11 `fem.petsc.NonlinearProblem` (PETSc SNES `newtonls`/`bt` + LU) with viscosity continuation and `EikonalSolveDiagnostics`.
  - Varadhan screened-Poisson warm start + viscous eikonal polish + deferred-correction smooth-region de-biasing for `distance_to_gamma`.
  - Subdivided curved-cell composite Gauss quadrature for `exact_domain_volume` (unweighted Euclidean measure `dx`).
  - In-memory and optional `.npz` disk caching, plus single-core subprocess parallelism (`OMP_NUM_THREADS=1`) for `boundary_distance_matrix`.

### 1.3 BDF Reconstruction Pipeline (`src/bcm/bdf/`)
- **[tau_profiles.py](../src/bcm/bdf/tau_profiles.py)**: `TauProfile` (clamped to $[0, T]$, compatible with FEniCSx `(3, M)` coordinates and carrying Lemma 7 slab/peak metadata), `BoundaryDistanceLookup` (unifying continuous oracles and injectable discrete `BoundaryDistanceProvider` matrices via piecewise-linear interpolation along $\Gamma$), and `make_tau_cone`, `make_tau_slab`, `make_tau_cap`, `make_tau_union_caps`.
- **[wave_cap_volume.py](../src/bcm/bdf/wave_cap_volume.py)**: `VolumeCache` (keyed by `(s, alpha)` for slabs and `(y, s, h, alpha)` for source caps, asserting $V_y > 0$), `compute_cap_volume`, and `compute_intersection_volume` (Lemma 7 inclusion-exclusion requiring only 2 volume solves per trial $r$).
- **[first_arrival.py](../src/bcm/bdf/first_arrival.py)**: Self-calibrated first-positive-peak arrival picker (`pick_boundary_distances_from_traces`, `make_first_arrival_provider`) extracting symmetric boundary-to-boundary travel times $\hat d|_{\Gamma \times \Gamma}$ directly from recorded traces (preferring point-sampled `U_rec`), excluding overlapping spatial basis supports ($G_x[k,j] \ne 0$) and enforcing Floyd–Warshall triangle-inequality closure.
- **[distance_estimator.py](../src/bcm/bdf/distance_estimator.py)**: `estimate_single_distance` (with hard IC-3 guard rejecting `TravelTimeOracle` on `BCVolumeEstimator` unless explicitly overridden for metric ablations, conservative data-driven bracketing with symmetric upper/lower widening, out-of-horizon detection, bisection and `coarse_then_bisect` modes), `compute_boundary_distance_curve`, and `compute_overlap_curve` with Pool Adjacent Violators Algorithm (PAVA) isotonic regression for Check 4 diagnostics.

### 1.4 Tests, Demo & Tasks
- **[tests/test_fenicsx_eikonal.py](../tests/test_fenicsx_eikonal.py)**: Check 0 (SNES convergence & $\varepsilon$-stability, $D_\Gamma$ symmetry/caching/parallelism, analytical & disk wave-cap volume agreement, backend swappability) and Check 1 (Tests 1–2 analytical BDF, Test 3 cut-locus agreement, mesh convergence, symmetry breaking, and ray-exit error).
- **[tests/test_bdf_validation.py](../tests/test_bdf_validation.py)**: Check 2 (exact-volume distortion, overlap monotonicity, Test 1 $h$-convergence, `VolumeCache` & $V_y \le 0$ guard), Check 3 (4-profile and $V_y$ spot checks across Tests 1–3), Check 4 (overlap curves & isotonic crossing across Tests 1–3), and Check 5 (end-to-end BDF RMSE/max error, $\alpha$-stability across $\{10^{-5}, 10^{-4}, 10^{-3}\}$, Test 2 curved-boundary arc-length regression, and Test 3 heterogeneous asymmetry).
- **[examples/bcm/demo_bdf_curves.py](../examples/bcm/demo_bdf_curves.py)**, **[examples/bcm/demo_bdf_two_lenses.py](../examples/bcm/demo_bdf_two_lenses.py)** & **[pyproject.toml](../pyproject.toml)**: Headless CLI benchmarks generating Check 2/4/5 figures, two-lens Baseline vs. Tier 3 comparisons with automatic $\alpha$-selection, and polar-coordinate BDF plots in `outputs/` with HDF5/NPZ caching, wired to `pixi run test-eikonal`, `pixi run test-bdf`, `pixi run demo-bdf`, and `pixi run demo-bdf-two-lenses`.

---

## 2. Why Key Numerical & Design Decisions Were Made

### 2.1 Single-Compile Factored Eikonal & Deferred-Correction `distance_to_gamma`
- **Why UFL `u_0` with `fem.Constant`s:** Representing $u_0(x) = \sqrt{\|x - x_0\|^2 + \eta^2}/c(x_0)$ directly via `ufl.SpatialCoordinate` and updating `x0`, `c0`, `eps` via `fem.Constant`s (and mutating the `bcs` list passed to DOLFINx 0.11's `NonlinearProblem`) avoids FFCx JIT recompilation across source points and gives exact analytical $\nabla u_0$ at quadrature points. For constant $c$, $\tau \equiv 1$ is the exact solution with zero cone-interpolation error.
- **Why deferred correction for `distance_to_gamma`:** On the unit disk, $d_g(x, \Gamma) = 1 - r$ has $\Delta u = -1/r$, creating a $O(\varepsilon \ln(1/r))$ viscous underestimate under uniform Galerkin viscosity $\varepsilon \nabla u \cdot \nabla v$, while decreasing $\beta$ below $\sim 0.08$ stalls Newton's line search at the point cut locus ($r = 0$, where $|\nabla u| \to 0$). Adding two deferred-correction polish steps at well-conditioned $\beta = 0.16$ that subtract $0.98\,\phi_{\text{smooth}}(u_{\text{prev}})\nabla u_{\text{prev}}$ (where $\phi_{\text{smooth}}$ ramps from $0$ at $c|\nabla u| \le 0.70$ to $1$ at $c|\nabla u| \ge 0.95$) keeps full stabilizing viscosity at the cut locus while canceling the $O(\varepsilon)$ smooth-region bias — converging in 3–4 Newton iterations to $\sim 10^{-15}$ residual, cutting $d_\Gamma$ error by ~10×, and reducing curved-disk wave-cap area error from ~4.4% to $< 1\%$.

### 2.2 Avoiding `dolfinx.mesh.refine` on Curved Meshes
- Direct testing showed `dolfinx.mesh.refine()` aborts (`SIGABRT`) on curved `mesh_order=2` meshes in DOLFINx 0.11.0.
- For Check 1 mesh convergence we build a finer curved Gmsh mesh (`h_scale / 2`), and for `FEniCSxEikonalOracle.exact_domain_volume` we construct a subdivided reference-triangle composite Gauss quadrature rule ($k^2$ sub-triangles per cell pushed forward through each curved cell's isoparametric `cmap` and Jacobian $|\det J|$), eliminating staircasing on thin wave caps without refining the mesh.

### 2.3 Support Masking (`strict` vs. `nodal` vs. `centered`) & B-Spline Discretization
- **Strict masking on narrow cones:** Under strict support masking $t_i \ge T - \min_{x \in \operatorname{supp}(\phi_j)} \tau(x)$, every P1 basis function of half-width $h_x$ shifts a unit-slope cone $\tau_A$ down by $h_x$. When $h = \Delta t_s = 0.025$ and $T - s \in \Delta t_s\mathbb{Z}$, $I_{\tau_A}$ collapses identically onto $I_{\tau_{\text{slab}}}$ ($\hat{V}_y = 0$). Also, in Test 3, $T = 0.75$ is not an integer multiple of $\Delta t_s = 0.020$ ($37.5$). We align $\Delta t_s$ to exact divisors of $T$ (`0.0125` for $T=1.0, 0.75$; `0.015` for $T=0.9$).
- **Why `"centered"` (FWHM) mode beats `"nodal"` for BDF curves:** In `"nodal"` mode, each P1 hat function $\phi_j$ centered at $z_j$ leaks spatially by $+h_x$ beyond the cone boundary, causing wide probe cones $\tau_B(\cdot; r)$ to arrive early by $\Delta d \approx -h_x \sin\alpha$ at oblique incidence angles $\alpha$ (up to $-0.035$ at large offsets). Using `"centered"` mode $\tau_{\text{eff}}(j) = \frac{1}{2}(\min_{\operatorname{supp}(\phi_j)} \tau + \tau(z_j))$ — the full-width-at-half-maximum core of $\phi_j$ — cancels the leading-order $\pm h_x$ cone shift while remaining identical to `"strict"` on constant slabs, cutting Test 1 pure BC RMSE nearly in half (from `0.0256` to `0.0132`).
- **Unclamped cubic B-spline boundary layer:** Because `CubicBSplineBasis` vanishes to 3rd order at $t = T$ and $t = T - \tau$, individual BC volumes have a $\sim 1.2\Delta t_s$ edge attenuation (making smaller $\Delta t_s$ essential for Check 3's $< 5\%$ slab and $< 15\%$ cap-volume checks), whereas in Lemma 9's ratio $\rho(r) = V_\cap(r) / V_y$ this attenuation largely cancels, giving accurate BDF curves even at modest $h$.

### 2.4 Convex-Domain Chord vs. Arc-Length Property (Test 2)
- On a convex unit disk, boundary arc length satisfies $d_{\text{arc}}(z', z) \ge d_{\text{chord}}(z', z)$ everywhere with equality at $z' = z$. Consequently $\tau_z^{\text{arc}} \le \tau_z^{\text{chord}}$ with $\tau_z^{\text{arc}}(z) = R$, which implies $M(\tau_z^{\text{arc}}) = B(z, R) = M(\tau_z^{\text{chord}})$ **identically in the continuum**.
- Therefore, substituting arc length on a convex disk degrades BC reconstruction strictly through **shrinking the discrete control support** $S_{\tau^{\text{arc}}} \subsetneq S_{\tau^{\text{chord}}}$ (most pronounced at shallow depth $s$ / larger probe radius $r$, where $\Delta\theta - 2\sin(\Delta\theta/2) \approx \Delta\theta^3 / 24$ grows substantially). Check 5 verifies both the geometric profile discrepancy on $\Gamma$ and the strictly worse BC RMSE at $s = 0.15$.

---

## 3. Executed Demos & What Each Demo Tests

### 3.1 Specification Suite Demo (`examples/bcm/demo_bdf_curves.py`)
- **Command:** `pixi run demo-bdf` (supports `--tests 1 2 3`, `--quick`, `--workers`, `--no-cache-traces`, `--output-dir`).
- **What it tests:**
  1. **Check 2 ($h$-convergence on Test 1):** Runs the exact-volume oracle (`AnalyticalOracle`) across $h \in \{0.05, 0.025, 0.0125\}$ at $s = 0.30$ and plots $d_h^{\text{exact}}(z_1)$ and $d_h^{\text{exact}}(z_1) - \sqrt{z_1^2 + s^2}$ in `outputs/bdf_test1_h_convergence.png` (verified $O(h)$ max errors `0.0319 -> 0.0159 -> 0.0079`).
  2. **Check 4 (Normalized overlap quality):** Plots $\hat{\rho}(r) = \hat{V}_\cap(r)/\hat{V}_y$, PAVA isotonic fit, and exact $\rho(r)$ at three offsets ($z = y$, small, moderate) in `outputs/bdf_overlap_diagnostics.png`.
  3. **Check 5 (End-to-end BDF accuracy & $\alpha$-stability):** Records/caches HDF5 traces (`outputs/bdf_test{1,2,3}_traces.h5`) and plots $\hat{d}_h$ across $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}\}$ alongside $d_h^{\text{exact}}$ and $r_{x(y,s)}$ in `outputs/bdf_curves_test{1,2,3}.png` (including the Test 2 arc-length regression curve).
  - Verified smoke run (`pixi run demo-bdf --tests 1 --quick`): `RMSE(bc, dh_exact) = 0.0172`, `max = 0.0308`, `RMSE(bc, true) = 0.0252`.

### 3.2 Two-Lens Disk Demo: Auto $\alpha$-Selection & Baseline vs. Tier 3 (`examples/bcm/demo_bdf_two_lenses.py`)
- **Command:** `pixi run demo-bdf-two-lenses` (supports `--alpha-method morozov | l_curve | quasi_optimality`, `--depths`, `--h`, `--n-receivers`, `--support-mode`, `--xtol`, and instant `--plot-only` reloading from `outputs/bdf_two_lenses_results.npz`).
- **What it tests:**
  - Uses the exact variable-$c$ two-lens curved P2 unit disk from [demo_bcm_two_lenses_gif.py](../examples/bcm/demo_bcm_two_lenses_gif.py): Q1 active arc $\Gamma = \{\theta \in [0, \pi/2]\}$, $T = 1.05$, wide fast lens at $(-0.25, +0.35)$ ($c_{\max} \approx 1.75$), narrow slow lens at $(+0.30, -0.25)$ ($c_{\min} \approx 0.50$), anchor $y = (\cos\frac{\pi}{4}, \sin\frac{\pi}{4})$ at $\theta_y = 45^\circ$, depths $s \in \{0.30, 0.50\}$, cap height $h = 0.04$.
  - Loads both already-archived HDF5 trace tiers (`outputs/bcm_disk_two_lenses_traces.h5` for **Baseline**, $N = 6{,}018$, $\Delta t_s = 0.0100$; and `outputs/bcm_disk_two_lenses_tier3_traces.h5` for **Tier 3**, $N = 11{,}097$, $\Delta t_s = 0.0075$), verifying `0.000e+00` DOF coordinate alignment and reciprocity $\le 2.15 \times 10^{-14}$.
  - **Principled automatic $\alpha$-selection:** Calls `select_regularization_parameter` once per `(tier, depth)` on the slab support mask $I_{\tau_{\text{slab}}}$ (default `morozov` with `noise_level_rel=1e-4`, `morozov_tau=1.05` — zero ground truth used), then holds that tier's $\alpha^*$ fixed across all four profiles ($\tau_{\text{slab}}, \tau_A, \tau_B, \tau_{A \cup B}$) during Lemma 9 root-finding so boundary-endpoint regularization bias cancels in inclusion-exclusion.
  - Compares Baseline vs. Tier 3 against both the high-resolution `FEniCSxEikonalOracle` exact-volume ceiling $d_h^{\text{exact}}$ and the true geodesic distance curve $r_{x(y,s)}(\theta)$.

#### Quantitative Results (`--n-receivers 11 --xtol 3e-3`, `morozov`, `mode="centered"`, $h = 0.04$)

| Depth $s$ | Tier | Auto $\alpha^*$ | Slab Area Err | Pure BC RMSE | Max Err | Total RMSE vs. True |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.30` | Baseline ($N=6{,}018$) | `1.44e-08` | `-0.04%` | `0.0160` | `0.0285` | `0.0272` |
| `0.30` | **Tier 3** ($N=11{,}097$) | `3.89e-08` | `-1.59%` | **`0.0087`** (−46%) | **`0.0182`** | **`0.0166`** (−39%) |
| `0.50` | Baseline ($N=6{,}018$) | `1.26e-07` | `-2.14%` | `0.0171` | `0.0314` | `0.0315` |
| `0.50` | **Tier 3** ($N=11{,}097$) | `1.79e-07` | `-3.27%` | **`0.0131`** (−23%) | **`0.0299`** | **`0.0222`** (−30%) |

#### Generated Figures & What the Polar Plot Represents
1. `outputs/bdf_two_lenses_geometry.png`: Two-panel physical view showing $c(x)$, the active Q1 arc $\Gamma$, the curved normal geodesic $t \mapsto x(y, t)$, the slab wavefronts $d_g(\cdot, \Gamma) = s$, the highlighted wave caps $\operatorname{cap}_\Gamma(y, s, h)$, and the warped FEniCSx eikonal travel-time contours $d_g(x(y, 0.50), \cdot)$.
2. `outputs/bdf_two_lenses_alpha_selection.png`: Side-by-side Baseline vs. Tier 3 L-curve, Morozov discrepancy crossing, and slab area stability $\hat{m}(\tau_{\text{slab}}; \alpha)$.
3. `outputs/bdf_two_lenses_tier_comparison.png`: Cartesian BDF curves $d(\theta_z)$, pure BC and total error curves, and Check 4 normalized overlap curves $\rho(r)$ at $\theta_z = 1.35\text{ rad}$ for both depths.
4. **`outputs/bdf_two_lenses_polar.png` (Polar-Coordinate BDF Plot):**
   - Each subplot is a **polar coordinate graph** over the Q1 active boundary sector $\theta_z \in [0^\circ, 90^\circ]$ (one subplot per depth $s \in \{0.30, 0.50\}$).
   - **Polar angle $\theta_z$** denotes the receiver position $z(\theta_z) = (\cos\theta_z, \sin\theta_z) \in \Gamma$ along the active quarter-circle arc:
     - $\theta_z = 0^\circ$ is the $(1, 0)$ endpoint adjacent to the **slow lens** ($c_{\min} \approx 0.50$);
     - $\theta_z = 45^\circ$ (green dotted radial ray) is the **anchor point** $y = (\frac{\sqrt{2}}{2}, \frac{\sqrt{2}}{2})$ from which the normal geodesic $x(y, s)$ is launched;
     - $\theta_z = 90^\circ$ is the $(0, 1)$ endpoint adjacent to the **wide fast lens** ($c_{\max} \approx 1.75$).
   - **Polar radius $r = d(\theta_z)$** denotes the **Riemannian travel-time distance** from the fixed interior point $x(y, s)$ to receiver $z(\theta_z)$ (note: this is travel-time distance, not physical Cartesian radius inside the unit disk).
   - **How to read the curves:**
     - The curve pinches closest to the origin at $\theta_z = 45^\circ$ (minimum distance $d(45^\circ) = s$ directly along the normal geodesic to $y$) and sweeps outward toward larger radii near $0^\circ$ and $90^\circ$.
     - Comparing against the dotted gray **homogeneous $c \equiv 1$** reference (which is symmetric about $45^\circ$), the heterogeneous two-lens BDF visibly **pulls inward** near $90^\circ$ (shorter travel times accelerated through the fast lens) while staying pushed outward near $0^\circ$ (slower propagation near the slow lens).
     - Both Baseline (blue circles) and Tier 3 (red squares) track the exact-volume ceiling $d_h^{\text{exact}}$ (dashed black) and true geodesic curve $r_{x(y,s)}$ (solid black), with Tier 3 hugging $d_h^{\text{exact}}$ markedly more tightly across the full $90^\circ$ sector.
5. `outputs/bdf_two_lenses_results.npz`: Cached arrays (`thetas`, `r_true`, `r_homog`, `d_exact`, Baseline & Tier 3 `d_hat`, `alpha*`, RMSEs, overlap curves, `acquisition_mode`, and `trace_noise_rel`) so `--plot-only` regenerates both Cartesian and polar plots with accurate mode/noise labels in `< 1s`.

### 3.3 Oracle-Free Discrete-Receiver Re-Validation Results (2026-12-19)

All BDF tests (`tests/test_bdf_oracle_free.py` 3/3, `tests/test_bdf_validation.py` 8/8) and demos were re-validated under default `--acquisition-mode discrete_receivers` (non-commensurate $\Delta t_{\text{fem}} = 0.83\,\Delta t_r$, $c$-independent `GeometricBoundaryBasis`, data-picked $\hat d|_{\Gamma \times \Gamma}$, and independent finer eikonal meshes for evaluation only):

- **Example 7 (`demo_bdf_curves.py`, P1 geometric basis, $2\times$ discrete receivers, `1e-3` trace noise):**
  - Test 1 (flat, $N_{x,s}=95$, $\alpha=1.1\times 10^{-4}$): pure BC RMSE `0.0170` (`max=0.0377`), total RMSE **`0.0271`** (`0.0270` noise-free).
  - Test 2 (curved disk $c\equiv 1$, $N_{x,s}=121$, $\alpha=2.0\times 10^{-4}$): pure BC RMSE `0.0156` (`max=0.0312`), total RMSE **`0.0268`** (`0.0266` noise-free).
  - Test 3 (heterogeneous disk, $N_{x,s}=121$, $\alpha=2.0\times 10^{-4}$): pure BC RMSE `0.0178` (`max=0.0364`), total RMSE **`0.0281`** (`0.0281` noise-free).
- **Example 8 (`demo_bdf_two_lenses.py`, P2 geometric basis, $2\times$ trapezoidal receivers, `1e-3` trace noise, `operator_floor`, independent `h_scale=0.028` eikonal ceiling):**
  - $s=0.30$: Baseline ($\alpha^*=5.82\times 10^{-3}$) pure BC RMSE `0.0668` / total `0.0783`; Tier 3 ($\alpha^*=4.73\times 10^{-3}$) pure BC RMSE `0.0698` / total `0.0812`.
  - $s=0.50$: Baseline pure BC RMSE `0.0953` / total `0.1096`; Tier 3 pure BC RMSE `0.1020` / total `0.1161`.
  - The higher error compared to Example 7 is driven by the `~6.4%` trapezoidal quadrature floor on P2 quadratic midpoint bubbles at $2\times$ oversampling (forcing $\alpha \sim 5\times 10^{-3}$ and attenuating thin $h=0.04$ caps), confirming why higher-order boundary controls need denser receiver sampling (`--receiver-oversampling 4.0`) or P1 controls for thin wave caps.

