# Implementation Spec: Non-Divergence Forward Mode & Wave Speed Recovery (Proposition 6)

**Target repository:** `vibe-bcm` (`src/bcm/`)  
**Reference paper:** M. V. de Hoop, P. Kepley, and L. Oksanen, *"Recovery of a Smooth Metric via Wave Field and Coordinate Transformation Reconstruction"* (arXiv:1710.02749), Lemma 2, Proposition 6, and Section 6.

---

## 1. Mathematical Formulation & Sign Conventions

### 1.1 Non-Divergence Acoustic Wave Equation
Proposition 6 requires the **non-divergence** (2D Laplace–Beltrami) acoustic wave equation so that $c^2(x)$ factors outside the Euclidean Laplacian and cancels against the $L^2(\Omega; c^{-2}\,dx)$ weight:

$$\begin{cases}
\partial_t^2 u(t, x) - c^2(x)\,\Delta u(t, x) = 0, & (t, x) \in (0, 2T) \times \Omega, \\
\partial_\nu u(t, x) = f(t, x), & (t, x) \in (0, 2T) \times \partial\Omega, \\
u(0, x) = \partial_t u(0, x) = 0, & x \in \Omega,
\end{cases}$$

where $f$ is supported on $[0, T] \times \Gamma$ ($\Gamma \subset \partial\Omega$) and $\nu = \nu_{\text{out}}$ is the **outward** Euclidean unit normal to $\partial\Omega$.

* **FEniCSx weak form:** Multiply by $c^{-2}(x)\,v(x)$ and integrate by parts:
  $$\int_\Omega c^{-2}(x)\,\ddot{u}\,v\,dx + \int_\Omega \nabla u \cdot \nabla v\,dx = \int_\Gamma f\,v\,dS_e(x).$$
  Compared to the existing `"divergence"` mode ($\int \ddot{u} v\,dx + \int c^2 \nabla u \cdot \nabla v\,dx = \int_\Gamma f v\,dS_e$), only the $c$ weighting moves:
  * Mass matrix: $M_h[p, q] = \int_\Omega c^{-2}(x)\,\varphi_p \varphi_q\,dx$
  * Stiffness matrix: $K_h[p, q] = \int_\Omega \nabla\varphi_p \cdot \nabla\varphi_q\,dx$
  * Boundary coupling matrix $C$ and Blagoveshchenskii assembly of $\tilde{K}$ are **unchanged**.
* **Volume measure:** $\Delta_c = c^2 \Delta$ is self-adjoint on $L^2(\Omega; c^{-2}\,dx)$. The BC volume functional $\hat{m}(\tau) = \mathbf{f}_\alpha^T \mathbf{b}_\tau$ now estimates the **Riemannian volume**
  $$\operatorname{Vol}_g(M(\tau)) = \int_{M(\tau)} c^{-2}(x)\,dx$$
  rather than unweighted Euclidean area.
* **Normal orientation guard:**
  * $\partial_\nu u = f$ and $\partial_\nu \varphi = \nu_{\text{out}} \cdot \nabla \varphi$ use the **outward** unit normal $\nu_{\text{out}}$.
  * Normal geodesic ray tracing $x(y, s) = \gamma(s; y, \nu_{\text{in}})$ in `TravelTimeOracle` continues to use the **inward** unit normal $\nu_{\text{in}} = -\nu_{\text{out}}$.

### 1.2 Harmonic Boundary Functional $B(f, \varphi)$ (Proposition 6, Eq. 13–15)
For any Euclidean harmonic function $\varphi \in C^\infty(\overline{\Omega})$ ($\Delta \varphi = 0$) and any boundary source $f \in L^2([0, T] \times \Gamma)$,

$$\langle u^f(T, \cdot), \varphi \rangle_{L^2(\Omega; c^{-2}\,dx)} = B(f, \varphi) := \langle f, b\varphi \rangle_{L^2([0,T]\times\Gamma)} - \langle \Lambda_{\Gamma,R}^T f, b\,\partial_\nu \varphi \rangle_{L^2([0,T]\times R)},$$

where $b(t) = T - t$ and $R \subset \partial\Omega$ satisfies $\{x \in \partial\Omega : d_g(x, \Gamma) \le T\} \subset R$ so that $\Lambda^T f$ vanishes outside $R$ by finite speed of propagation.

### 1.3 Coordinate Transform & Wave Speed Recovery (Eq. 28–29 & Section 6.2)
For a grid point $(y_i, s_j) \in \Gamma \times (0, T - h)$ and wave-cap height $h > 0$:
1. Define $\tau_1 = s_j \mathbf{1}_\Gamma$ and $\tau_2 = \tau_{y_i}^{s_j + h} \vee s_j \mathbf{1}_\Gamma$, where $\tau_y^R(z) = \max(R - d_g(y, z), 0)$.
2. Solve the two regularized BC systems $(\tilde{K}_{\tau_m} + \alpha G_{\tau_m})\,\mathbf{f}_{\alpha, m} = \mathbf{b}_{\tau_m}$ ($m = 1, 2$) and form the wave-cap control $\boldsymbol{\psi}_{i,j} = \mathbf{f}_{\alpha, 2} - \mathbf{f}_{\alpha, 1}$ embedded in the full control space.
3. Evaluate the harmonic averages for the Cartesian coordinate functions $\varphi \in \{x^1, x^2\}$:
   $$H_{c,h}\varphi(y_i, s_j) := \frac{B(\psi_{i,j}, \varphi)}{B(\psi_{i,j}, 1)}, \qquad \Phi_{c,h}(y_i, s_j) := \big(H_{c,h}x^1(y_i, s_j),\; H_{c,h}x^2(y_i, s_j)\big).$$
   Because $\psi_{i,j}$ approximates $\mathbf{1}_{\operatorname{cap}_\Gamma(y_i, s_j, h)}$, $\Phi_{c,h}(y_i, s_j)$ tracks $\Phi_c(y_i, s_j + h/2)$ more accurately than $\Phi_c(y_i, s_j)$ (Section 6.1–6.2).
4. For each fixed $y_i$, fit a 1D cubic smoothing spline in $s$ to each coordinate $k \in \{1, 2\}$, differentiate with respect to $s$, and compute
   $$\hat{c}\!\left(\Phi_{c,h}(y_i, s_j)\right) = \sqrt{\left(\partial_s \hat{x}^1(y_i, s_j)\right)^2 + \left(\partial_s \hat{x}^2(y_i, s_j)\right)^2}.$$

---

## 2. Changes to Existing Modules

### 2.1 `src/bcm/forward.py` & `TraceDataset`
1. **Add `pde_form: Literal["divergence", "non_divergence"] = "divergence"`** to the forward solver assembly and `WaveSolverWorkerFactory`:
   * When `"divergence"` (existing behavior): `M = u * v * dx`, `K = c**2 * inner(grad(u), grad(v)) * dx`.
   * When `"non_divergence"`: `M = (1.0 / c**2) * u * v * dx`, `K = inner(grad(u), grad(v)) * dx`.
   * Newmark matrix $A = M + \frac{\Delta t^2}{4} K$ and cached Cholesky/MUMPS factor work identically.
2. **Record `pde_form` in `TraceDataset` metadata** (and HDF5/NPZ serialization). Raise a `ValueError` if wave speed recovery (`src/bcm/inversion/`) is invoked on a dataset with `pde_form != "non_divergence"`.
3. **Optional extended receiver aperture $R \supset \Gamma$ (for half-space / partial-boundary problems):**
   * When $\Gamma = R = \partial\Omega$ (e.g., closed disk), no extra recording is needed: the existing trace tensor `D` already covers all of $R$.
   * When $\Gamma \subsetneq R$ (e.g., paper Section 6 half-space), add optional recording of two scalar boundary-normal response arrays during the forward solve:
     $$S_k[j, n] = \int_R u^{\varphi_{0,j}}(t_n, x)\,(\nu_{\text{out}}(x) \cdot \mathbf{e}_k)\,dS_e(x), \qquad k \in \{0, 1\},$$
     computed at each step via `S_k[j, n] = w_dnu[k] @ u_owned`, where `w_dnu[k]` is assembled once on the forward mesh as `ufl.FacetNormal(mesh)[k] * v * ds(R_tag)`. This has zero projection error on curved boundaries and adds negligible storage ($2 \times N_{x,s} \times N_{t,r}$ floats).

### 2.2 `src/bcm/travel_time/` (Oracle Volume Measure)
* Add `volume_weight: Literal["euclidean", "riemannian"] = "euclidean"` (or pass `pde_form`) to `TravelTimeOracle.exact_domain_volume(...)`:
  * `"euclidean"` $\implies \int_{M(\tau)} 1\,dx$ (for `"divergence"` mode).
  * `"riemannian"` $\implies \int_{M(\tau)} c^{-2}(x)\,dx$ (for `"non_divergence"` mode).
* Keep `TravelTimeOracle.normal_geodesic_point(...)` unchanged (it already uses $g = c^{-2}\,dx^2$ and inward normal $\nu_{\text{in}}$).

---

## 3. New Package: `src/bcm/inversion/`

Create a new subpackage with the following files and public interfaces:

### 3.1 `src/bcm/inversion/harmonic_functional.py`
Precomputes linear functional vectors $\mathbf{q}_\varphi = \mathbf{b}_\varphi - \mathbf{r}_\varphi \in \mathbb{R}^{N_{t,s} N_{x,s}}$ for $\varphi \in \{1, x^1, x^2\}$ so that $B(f, \varphi) = \mathbf{q}_\varphi^T \mathbf{f}$ for any control vector $\mathbf{f}$.

```python
@dataclass(frozen=True)
class HarmonicFunctionalVectors:
    """Precomputed dual vectors q_phi such that B(f, phi) = q_phi @ f."""
    q_one: np.ndarray     # shape (N_t * N_x,), equals b_one (since d_nu(1) = 0)
    q_x1: np.ndarray      # shape (N_t * N_x,)
    q_x2: np.ndarray      # shape (N_t * N_x,)
    b_x1: np.ndarray      # source term <f, b * x1>
    r_x1: np.ndarray      # receiver term <Lambda^T f, b * d_nu(x1)>
    b_x2: np.ndarray
    r_x2: np.ndarray
```

**Assembly formulas:**
1. **Source-side vectors $\mathbf{b}_\varphi$ (exact Kronecker product):**
   * Reuse $b_{t,i} = \int_0^T (T - t)\,\psi_i(t)\,dt$ from `BoundaryControlSpace`.
   * Assemble $b_{x,j}^{(\varphi)} = \int_\Gamma \varphi(x)\,\phi_j(x)\,dS_e(x)$ on the boundary control space (for $\varphi = 1, x^1, x^2$; note `b_x_one` already exists).
   * Form $\mathbf{b}_\varphi = \mathbf{b}_t \otimes \mathbf{b}_x^{(\varphi)}$ matching the `(i, j)` flattening order of `BoundaryControlSpace`.
2. **Receiver-side vectors $\mathbf{r}_\varphi$:**
   * Let $g_j^{(\varphi)}(t_n) = \int_R (\Lambda \varphi_{0,j})(t_n, x)\,(\partial_\nu \varphi)(x)\,dS_e(x)$ for $t_n \in [0, T]$:
     * **Path 1 (preferred if `S_k` was recorded on $R$):** $g_j^{(x^k)}(t_n) = S_k[j, n]$ directly.
     * **Path 2 (when $R = \Gamma$ using existing trace tensor $D$):** Assemble $d_k^{(x^m)} = \int_\Gamma \nu_{\text{out},m}(x)\,\phi_k(x)\,dS_e(x)$ on the boundary submesh (using outward facet normal from the parent mesh—verify sign against `(x - centroid) · nu_out > 0` on convex domains), solve $G_x \boldsymbol{\gamma}^{(x^m)} = \mathbf{d}^{(x^m)}$, and set $g_j^{(x^m)}(t_n) = \sum_k \gamma_k^{(x^m)} D_{k,j}(t_n)$.
     * **Path 3 (point-sampled receivers on $R$, IC-1 compliant):** $g_j^{(x^m)}(t_n) = \sum_p w_{x,p}\,\nu_{\text{out},m}(x_{r,p})\,u_j(t_n, x_{r,p})$.
   * Contract in time against $b(t) = T - t$ (with $g_j^{(\varphi)}(\tau) = 0$ for $\tau < 0$):
     $$[\mathbf{r}_\varphi]_{i,j} = \int_0^T (T - t)\,g_j^{(\varphi)}(t - t_i)\,dt.$$
     Implement with the same temporal quadrature rule (trapezoidal / Simpson on `t_r`) and shift indexing used in `src/bcm/connecting.py` so temporal discretization error is consistent with $\tilde{K}$.
   * Set $\mathbf{q}_1 = \mathbf{b}_1$, $\mathbf{q}_{x^1} = \mathbf{b}_{x^1} - \mathbf{r}_{x^1}$, $\mathbf{q}_{x^2} = \mathbf{b}_{x^2} - \mathbf{r}_{x^2}$.

```python
def build_harmonic_functionals(
    space: BoundaryControlSpace,
    dataset: TraceDataset,
    outward_normals_gamma: np.ndarray | None = None,
) -> HarmonicFunctionalVectors:
    """Build q_1, q_x1, q_x2 for Proposition 6. Raises if dataset.pde_form != 'non_divergence'."""
```

---

### 3.2 `src/bcm/inversion/coord_transform.py`
Reconstructs $\Phi_{c,h}(y_i, s_j)$ on a user-specified grid `(y_coords, s_grid)` using cached depth-only solves and a pluggable `BoundaryDistanceProvider` (never hard-coding a ground-truth oracle).

```python
@dataclass
class CoordinateTransformResult:
    y_coords: np.ndarray       # shape (N_y, 2), base points y_i on Gamma
    s_grid: np.ndarray         # shape (N_s,), nominal depths s_j
    s_eff: np.ndarray          # shape (N_s,), shifted depths s_j + 0.5 * h
    h: float                   # wave-cap height
    alpha: float               # Tikhonov regularization parameter
    coords: np.ndarray         # shape (N_y, N_s, 2), Phi_{c,h}(y_i, s_j)
    volumes: np.ndarray        # shape (N_y, N_s), B(psi_{i,j}, 1)
    valid_mask: np.ndarray     # shape (N_y, N_s), bool (positive volume & finite coords)
    solve_info: dict           # iteration counts, residuals, timing
```

**Algorithm (`reconstruct_coordinate_transform`):**
1. **Validate inputs:** Assert `dataset.pde_form == "non_divergence"`, `h > 0`, `s_grid.max() + h < T`.
2. **Precompute depth-only controls $\mathbf{f}_{\alpha, 1}^{(j)}$ (once per $s_j$):**
   * For each $s_j$ ($j = 0, \dots, N_s - 1$), build $\tau_1 = s_j \mathbf{1}_\Gamma$ and solve $(\tilde{K}_{\tau_1} + \alpha G_{\tau_1})\,\mathbf{f}_{\alpha, 1}^{(j)} = \mathbf{b}_{\tau_1}$ using `src/bcm/control.py`.
   * Store the three pre-evaluated scalars $v_1^{(j)} = \mathbf{q}_1^T \mathbf{f}_{\alpha, 1}^{(j)}$, $n_{1,1}^{(j)} = \mathbf{q}_{x^1}^T \mathbf{f}_{\alpha, 1}^{(j)}$, $n_{1,2}^{(j)} = \mathbf{q}_{x^2}^T \mathbf{f}_{\alpha, 1}^{(j)}$ (no need to retain the full $\mathbf{f}_{\alpha, 1}^{(j)}$ vectors in memory).
3. **Evaluate wave-cap controls $\mathbf{f}_{\alpha, 2}^{(i,j)}$ across $(y_i, s_j)$:**
   * Query $d_g(y_i, \cdot)$ on the control boundary nodes via the injected `BoundaryDistanceProvider` (data-driven first-arrival picker for blind inversion; `TravelTimeOracle` only for verification).
   * For each $(i, j)$, form $\tau_2 = \tau_{y_i}^{s_j + h} \vee s_j \mathbf{1}_\Gamma$ using `src/bcm/bdf/tau_profiles.py`, solve $(\tilde{K}_{\tau_2} + \alpha G_{\tau_2})\,\mathbf{f}_{\alpha, 2}^{(i,j)} = \mathbf{b}_{\tau_2}$, and compute:
     $$V_{i,j} = \mathbf{q}_1^T \mathbf{f}_{\alpha, 2}^{(i,j)} - v_1^{(j)}, \qquad \Phi_{c,h}^{(k)}(y_i, s_j) = \frac{\mathbf{q}_{x^k}^T \mathbf{f}_{\alpha, 2}^{(i,j)} - n_{1,k}^{(j)}}{V_{i,j}} \quad (k = 1, 2).$$
   * **Validity mask:** Mark `valid_mask[i, j] = (V_{i,j} > vol_tol)` where `vol_tol` defaults to `1e-8 * np.nanmedian(volumes[volumes > 0])` (or a user-supplied absolute floor).
   * **Parallelism:** Parallelize the $(i, j)$ solves across CPU workers (`OMP_NUM_THREADS=1`, read-only shared $\tilde{K}, G$ or worker-local views), matching `src/bcm/bdf/` conventions.

---

### 3.3 `src/bcm/inversion/wavespeed.py`
Differentiates $\Phi_{c,h}(y_i, s_j)$ along each normal geodesic $y_i$ via 1D cubic smoothing splines to recover $\hat{c}$.

```python
@dataclass
class WaveSpeedResult:
    coords: np.ndarray           # shape (N_y, N_s, 2), evaluation points (raw or smoothed)
    coords_smoothed: np.ndarray  # shape (N_y, N_s, 2), spline-evaluated Phi_hat(y_i, s_j)
    dphi_ds: np.ndarray          # shape (N_y, N_s, 2), spline derivatives d/ds Phi_hat
    c_hat: np.ndarray            # shape (N_y, N_s), |dphi_ds|_e
    valid_mask: np.ndarray       # shape (N_y, N_s), bool
    spline_params: dict          # smoothing lam / s_smooth used per ray
```

**Algorithm (`recover_wave_speed`):**
1. **Per-ray 1D smoothing spline fit (for each $i = 0, \dots, N_y - 1$):**
   * Select valid indices `mask_i = result.valid_mask[i]`. Require at least 4 valid points along the ray.
   * **Optional surface anchor (`anchor_boundary: bool = True`):** Prepend `(s_eff = 0.0, coord = y_coords[i])` to stabilize the derivative near $s \to 0$ (this uses only the known boundary geometry $\Gamma$, zero information about $c$).
   * Fit a cubic smoothing spline to `(s_fit, x_k_fit)` for $k \in \{0, 1\}$ using `scipy.interpolate.make_smoothing_spline(s_fit, x_k_fit, lam=lam)`:
     * `lam=None` uses Generalized Cross-Validation (GCV) automatically; allow passing an explicit scalar `lam` for deterministic parameter sweeps.
   * Evaluate the spline and its first derivative `spl.derivative(1)` at `result.s_eff` (shifting $s$ by a constant $h/2$ does not change $\partial_s$, so evaluating at `s_eff` is consistent with the $s = 0$ boundary anchor).
2. **Speed magnitude:**
   $$\hat{c}_{i,j} = \sqrt{\left(\partial_s \hat{x}^1_{i,j}\right)^2 + \left(\partial_s \hat{x}^2_{i,j}\right)^2}.$$
3. **Optional cut-locus / fold check:** Compute the 2D finite-difference Jacobian determinant $\det[\partial_y \hat{\Phi},\; \partial_s \hat{\Phi}]$ across adjacent rays and flag any sign flip in `valid_mask` (optional flag `mask_jacobian_folds: bool = False`).
4. **Cartesian interpolation helper:** Provide `interpolate_to_cartesian(ws_result, x1_grid, x2_grid)` using `scipy.interpolate.LinearNDInterpolator` on valid points (returning `NaN` outside the convex hull / valid region) for Cartesian comparison plots and error norms.

---

## 4. Validation & Benchmark Suite

Implement the following tests in `tests/test_wavespeed_recovery.py` and demo scripts in `examples/bcm/`. Run in order; do not debug Stage 3 until Stages 0–2 pass.

### Stage 0 — Harmonic Functional Identity (`src/bcm/validation.py`)
Add `check_harmonic_functional_identity(forward_solver, space, dataset, functionals, rng)`:
* Draw 3 random smooth controls $\mathbf{f}$ supported in $[0, T] \times \Gamma$.
* Run the `"non_divergence"` forward solver directly to $t = T$ to obtain the FEM state $u^f(T, \cdot)$.
* Compute exact interior weighted inner products $I_{\text{exact}}(\varphi) = \int_\Omega u^f(T, x)\,\varphi(x)\,c^{-2}(x)\,dx$ for $\varphi \in \{1, x^1, x^2\}$.
* **Pass criterion:** Relative error $|B(f, \varphi) - I_{\text{exact}}(\varphi)| / |I_{\text{exact}}(\varphi)| < 10^{-3}$ for all three $\varphi$ (catches outward/inward normal sign flips, missing $c^{-2}$ weights, or insufficient receiver aperture $R$).

### Stage 1 — Constant Speed $c \equiv 1$ on the Unit Disk
* **Domain:** Unit disk $x_1^2 + x_2^2 \le 1$, $\Gamma = R = \partial\Omega$, $c \equiv 1$, $T = 0.75$.
* **Exact reference:** $\Phi_1(y, s_{\text{eff}}) = (1 - s_{\text{eff}})\,y$, $c_{\text{true}} \equiv 1.0$.
* **Parameters:** $h = 2\Delta t_s$, $s_j \in [0.05, 0.55]$, $\alpha = 10^{-4}$.
* **Pass criteria:**
  * $\text{RMSE}(\Phi_{c,h}, \Phi_1(\cdot, s_{\text{eff}})) < 1.5 \times 10^{-2}$ (and verify that comparing against $s_{\text{eff}} = s + h/2$ beats unshifted $s$).
  * $\text{RMSE}(\hat{c}, 1.0) < 0.05$ over interior depths $s_j \in [0.10, 0.45]$.
  * Verify curved-boundary normal derivatives ($\partial_\nu x^1 = \cos\theta$, $\partial_\nu x^2 = \sin\theta$) produce radially symmetric errors independent of $\theta$.

### Stage 2 — Heterogeneous Benchmark: Existing Disk `TWO_LENS_SPEED` (`examples/bcm/demo_wavespeed_two_lenses.py`)
* **Why first:** $\Gamma = R = \partial\Omega$ requires no absorbing boundary conditions or oversized box.
* **Reference:** Trace exact semi-geodesic grid $\Phi_c(y_i, s_j + h/2)$ via `TravelTimeOracle.normal_geodesic_point` (skipping points past the cut locus where $|d_g(x(y_i, s_j + h/2), \Gamma) - (s_j + h/2)| > 5 \times 10^{-3}$).
* **Outputs (mirroring Figs. 4–6 of the paper):**
  1. Reconstructed coordinate grid $\Phi_{c,h}(y_i, s_j)$ overlaid on exact $\Phi_c(y_i, s_j + h/2)$.
  2. 2D reconstructed wave speed $\hat{c}$ plotted at $\Phi_{c,h}(y_i, s_j)$ alongside true $c$.
  3. 1D slices of $\hat{c}$ vs. $c_{\text{true}}(\Phi_{c,h}(y_i, s_j))$ along 3–4 representative rays $y_i$ (passing through the slow/fast lenses and background).

### Stage 3 — Paper Reproduction: Half-Space Eq. (26) (`examples/bcm/demo_wavespeed_halfspace.py`)
* **Wave speed (Eq. 26):**
  $$c(x_1, x_2) = 1 + \frac{1}{2}(-x_2) - \frac{1}{2}\exp\!\left(-4\left(x_1^2 + (-x_2 - 0.375)^2\right)\right) \quad \text{for } x_2 \le 0$$
  *(Note: paper uses depth $x_2 \ge 0$ downward in Eq. 26 / Figs. 4–6; keep sign consistent with the half-space mesh orientation.)*
* **Geometry:** $\Omega = [-L_x, L_x] \times [-L_y, 0]$ sized large enough that reflections from the bottom/sides do not reach $R$ before $2T$; $T = 1.0$, $\Gamma = [-3.0, 3.0] \times \{0\}$, $R = [-4.5, 4.5] \times \{0\}$.
* **Reconstruction grid:** $y_i \in [-1.5, 1.5]$, $s_j \in [0.05, 0.65]$, $h = 2\Delta t_s$, $\alpha \approx 10^{-5}\text{–}10^{-4}$.

### Stage 4 — Inverse-Crime Guards (Aligned with `inverse_crime_todo.md`)
* Never pass a ground-truth `TravelTimeOracle` directly into `reconstruct_coordinate_transform`; accept only a `BoundaryDistanceProvider` callable `(y_pt, target_pts) -> dists` so data-driven first-arrival picking can drop in without modifying the inversion code.
* Support running the full pipeline with injected relative Gaussian noise on `D` (and `S_k`) at $10^{-3}$ and $10^{-2}$ and sweeping `lam` / $\alpha$ to verify smooth degradation rather than blow-up.