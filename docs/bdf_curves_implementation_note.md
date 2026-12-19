# Implementation Note: Boundary Distance Functions (BDF) & Swappable Travel-Time Oracles

This note summarizes what was implemented for [plans/bcm/bdf_curves.md](../plans/bcm/bdf_curves.md), how each component integrates with the existing Boundary Control (BC) solver in `src/bcm/`, and the key mathematical and numerical findings that shaped the final design.

---

## 1. What Was Built

### 1.1 BC Solver & Geometry Extensions (`src/bcm/`)
- **[src/bcm/geometries.py](../src/bcm/geometries.py)**:
  - `create_adapted_rectangle_with_active_top_2d(...)`: Gmsh OCC generator for Test 1 ($\Omega = [-3, 3] \times [-1.5, 0]$, active top segment $\Gamma = [-1.5, 1.5] \times \{0\}$ tagged `1`, inactive boundary tagged `2`), placing exact vertices at the endpoints of $\Gamma$.
  - Smooth boundary-graded sizing (`h_gamma`, `transition_width`) added to both `create_adapted_rectangle_with_active_top_2d` and `create_adapted_disk_with_arc_2d` so fine spatial control resolution along $\Gamma$ does not blow up interior FEM DOF counts.
  - Updated `create_adapted_disk_with_arc_2d` to use an even active-arc split count `n_act`, guaranteeing symmetric active arcs (like $[-2\pi/3, 2\pi/3]$) have an exact mesh vertex at the anchor midpoint $\theta = 0$ ($y = (1, 0)$).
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
- **[distance_estimator.py](../src/bcm/bdf/distance_estimator.py)**: `estimate_single_distance` (triangle-inequality bracketing, out-of-horizon detection, bisection and `coarse_then_bisect` modes), `compute_boundary_distance_curve`, and `compute_overlap_curve` with Pool Adjacent Violators Algorithm (PAVA) isotonic regression for Check 4 diagnostics.

### 1.4 Tests, Demo & Tasks
- **[tests/test_fenicsx_eikonal.py](../tests/test_fenicsx_eikonal.py)**: Check 0 (SNES convergence & $\varepsilon$-stability, $D_\Gamma$ symmetry/caching/parallelism, analytical & disk wave-cap volume agreement, backend swappability) and Check 1 (Tests 1–2 analytical BDF, Test 3 cut-locus agreement, mesh convergence, symmetry breaking, and ray-exit error).
- **[tests/test_bdf_validation.py](../tests/test_bdf_validation.py)**: Check 2 (exact-volume distortion, overlap monotonicity, Test 1 $h$-convergence, `VolumeCache` & $V_y \le 0$ guard), Check 3 (4-profile and $V_y$ spot checks across Tests 1–3), Check 4 (overlap curves & isotonic crossing across Tests 1–3), and Check 5 (end-to-end BDF RMSE/max error, $\alpha$-stability across $\{10^{-5}, 10^{-4}, 10^{-3}\}$, Test 2 curved-boundary arc-length regression, and Test 3 heterogeneous asymmetry).
- **[examples/bcm/demo_bdf_curves.py](../examples/bcm/demo_bdf_curves.py)** & **[pyproject.toml](../pyproject.toml)**: Headless CLI benchmark generating Check 2/4/5 figures in `outputs/` with HDF5 trace caching, wired to `pixi run test-eikonal`, `pixi run test-bdf`, and `pixi run demo-bdf`.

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
