# Boundary Distance Function (BDF) & Swappable Travel-Time Oracle Plan

This specification extends your existing constant-wave Boundary Control (BC) solver to compute boundary distance functions $r_{x(y,s)}(z) := d_g(x(y,s), z)$ for interior points $x(y,s)$ in semi-geodesic coordinates, following de Hoop, Kepley, and Oksanen (2016), adapted for general domains $\Omega$, curved boundaries $\Gamma \subset \partial\Omega$, and heterogeneous wave speeds $c(x)$.

---

## 1. Solver Assumptions & Volume Measure

- **PDE:** Divergence-form acoustic wave equation $\partial_t^2 u - \nabla \cdot (c(x)^2 \nabla u) = 0$ on a general domain $\Omega \subset \mathbb{R}^2$ (flat or curved boundary $\partial\Omega$), with active boundary $\Gamma \subset \partial\Omega$ and flux Neumann condition $c^2 \partial_\nu u = f$.
- **Travel-time metric:** Conformally Euclidean $g = c(x)^{-2} dx^2$.
- **Volume measure (CRITICAL):** Because $\Delta_c u = \nabla \cdot (c^2 \nabla u)$ is self-adjoint on $L^2(\Omega; dx)$, the BC solver's volume functional $\hat{m}(\tau) = \mathbf{f}_\alpha^T \mathbf{b}_\tau$ estimates **unweighted Euclidean volume** $\operatorname{Vol}_e(M(\tau)) = \int_{M(\tau)} dx$ (not $\int c^{-2} dx$). All exact-volume oracle checks must integrate unweighted Euclidean area.
- **Existing BC Primitive:** We assume the BC solver exposes:
  ```python
  def compute_domain_volume(tau_fn, alpha: float) -> float:
      """
      Solves the regularized BC linear system on S_tau for a wave approximating
      1_{M(tau)} at time T, and returns the estimated Euclidean volume m(tau).
      """
  ```

---

## 2. Mathematical Formulation (BDF Determination)

### 2.1 Support Constraint Profiles ($\tau$ Functions)
Given interior Riemannian boundary-to-boundary distances $d_g(y, z)$ for $y, z \in \Gamma$, define the continuous cone-like profile (Lemma 7):
$$\tau_y^R(z') := \max\bigl(R - d_g(z', y),\, 0\bigr), \qquad z' \in \Gamma.$$

For a fixed interior point $x(y,s)$ (depth $s > 0$, cap height $h > 0$, $s+h < \sigma_\Gamma(y)$), a target boundary point $z \in \Gamma$, and a trial excess radius $r \ge 0$, construct four support profiles (all clamped to $[0, T]$):
1. **Slab:** $\tau_{\text{slab}}(z') = s$
2. **Source cap ($y$):** $\tau_A(z') = \max(\tau_y^{s+h}(z'),\, s)$
3. **Probe cap ($z$):** $\tau_B(z'; r) = \max(\tau_z^{s+r}(z'),\, s)$
4. **Union of caps:** $\tau_{A \cup B}(z'; r) = \max(\tau_y^{s+h}(z'),\, \tau_z^{s+r}(z'),\, s)$

### 2.2 Wave Cap Volumes & Inclusion-Exclusion
The wave cap is $\operatorname{cap}_\Gamma(y, s, h) := M(y, s+h) \setminus M^\circ(\Gamma, s)$. Using Lemma 7, its volume and intersection volume are:
- **Source cap volume:** $V_y(s, h) = m(\tau_A) - m(\tau_{\text{slab}})$
- **Probe cap volume:** $V_z(s, r) = m(\tau_B(\cdot; r)) - m(\tau_{\text{slab}})$
- **Union volume:** $V_{y \cup z}(s, h, r) = m(\tau_{A \cup B}(\cdot; r)) - m(\tau_{\text{slab}})$
- **Intersection volume:**
  $$V_{\cap}(r) := \operatorname{Vol}_e\bigl(\operatorname{cap}_\Gamma(y, s, h) \cap \operatorname{cap}_\Gamma(z, s, r)\bigr) = m(\tau_A) + m(\tau_B(\cdot; r)) - m(\tau_{A \cup B}(\cdot; r)) - m(\tau_{\text{slab}})$$

### 2.3 Half-Volume Root-Finding (Lemma 9)
For fixed $(y, s, h)$ and target $z \in \Gamma$, define the normalized overlap and residual:
$$\rho(r) := \frac{V_{\cap}(r)}{V_y(s, h)}, \qquad F(r) := V_{\cap}(r) - \frac{1}{2} V_y(s, h).$$
Solve $F(r_h) = 0$ for $r_h \ge 0$. The estimated boundary distance is:
$$d_h(y, s; z) := s + r_h \approx r_{x(y,s)}(z) = d_g(x(y,s), z),$$
with $d_h \to d_g(x(y,s), z)$ as $h \to 0$.

---

## 3. BDF Algorithmic Pipeline

1. **Precompute & Cache Shared Volumes:**
   - Compute and cache $m_{\text{slab}} = m(s\mathbf{1}_\Gamma)$ **once per depth $s$** (keyed by `(s, alpha)`).
   - Compute and cache $m_A = m(\tau_A)$ and $V_y = m_A - m_{\text{slab}}$ **once per $(y, s, h)$** (keyed by `(y, s, h, alpha)`).
   - Assert $V_y > 0$; if $V_y \le 0$, $h$ is too small relative to the discretization/regularization scale.
2. **Trivial Case ($z = y$):**
   - For $d_g(y, z) = 0$, either return $d_h = s$ directly or run the root-finder explicitly when checking positive geometric distortion bias ($0 < d_h(y) - s < h$).
3. **Bracket the Root $r_h$:**
   - By the triangle inequality, set:
     $$r_{\min} = \max\bigl(0,\, d_g(y, z) - 2s - h\bigr), \qquad r_{\max} = \min\bigl(T - s - \Delta t_s,\, d_g(y, z) + h\bigr).$$
   - Verify $F(r_{\min}) < 0$ and $F(r_{\max}) > 0$. If $F(r_{\max}) \le 0$, flag $z$ as out-of-horizon for $T$.
4. **1D Root-Finding:**
   - Each evaluation of $F(r)$ requires **2 BC solves**: $m(\tau_B(\cdot; r))$ and $m(\tau_{A \cup B}(\cdot; r))$ using the **same $\alpha$** so boundary-endpoint instabilities cancel.
   - Use **Bisection** (or coarse sweep on $2\Delta t_s$ followed by bisection to `xtol = 1e-3`–`5e-3`). Bisection is robust against small non-monotonic jitter from regularization or wave-cap corner instabilities.
5. **Sweep Over $z_i \in \Gamma$:**
   - Loop (or parallelize) over receiver locations $z_i \in \Gamma$ to assemble the full BDF curve $z_i \mapsto d_h(y, s; z_i)$.

---

## 4. Swappable Travel-Time Oracle Architecture

Because $c(x)$ and $\Omega$ are general, analytical BDF formulas cannot be assumed. Decouple all BDF, wave-cap, and validation logic from how travel times are computed: every consumer must depend **only** on the `TravelTimeOracle` protocol—never on FEniCSx eikonal internals directly.

This allows swapping between:
1. `FEniCSxEikonalOracle` (default general backend for arbitrary curved domains and $c(x)$)
2. `AnalyticalOracle` (fast exact reference for Test 1 & Test 2 unit tests)
3. Future backends (e.g., mesh-based FIM, Cartesian factored Fast Sweeping, or a data-driven first-arrival picker from $D_{k,j}(t_n)$)

### 4.1 Core Interface (`travel_time/base.py`)
```python
from abc import ABC, abstractmethod
from typing import Callable
import numpy as np

class TravelTimeOracle(ABC):
    """Solver-agnostic interface for Riemannian travel times d_g(x, y) under g = c^{-2} e."""

    @abstractmethod
    def distance_from_point(self, x0: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
        """Return d_g(x0, p) for each point p in eval_pts of shape (M, d)."""

    @abstractmethod
    def distance_to_gamma(self, eval_pts: np.ndarray) -> np.ndarray:
        """Return d_g(p, Gamma) for each point p in eval_pts of shape (M, d)."""

    @abstractmethod
    def boundary_distance_matrix(self, pts_gamma: np.ndarray) -> np.ndarray:
        """Return symmetric (N, N) matrix D[i, j] = d_g(pts_gamma[i], pts_gamma[j])."""

    @abstractmethod
    def exact_domain_volume(self, tau_fn: Callable[[np.ndarray], np.ndarray]) -> float:
        """Return unweighted Euclidean volume Vol_e(M(tau)) for validation checks."""

    def normal_geodesic_point(
        self,
        y: np.ndarray,
        inward_normal: np.ndarray,
        s: float,
        c_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> np.ndarray:
        """
        Integrate the Hamiltonian normal geodesic ODE from t=0 to t=s:
            dx/dt = c(x)^2 * p,   dp/dt = -grad_c(x) / c(x),
            x(0) = y,             p(0) = inward_normal / c(y).
        Use scipy.integrate.solve_ivp(..., method='DOP853', rtol=1e-10, atol=1e-12).
        Terminate early with an error if the ray exits Omega.
        """
        ...

    def true_bdf(
        self,
        y: np.ndarray,
        inward_normal: np.ndarray,
        s: float,
        z_pts: np.ndarray,
        c_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        cut_locus_tol: float = 5e-3,
    ) -> np.ndarray:
        """Trace x(y, s), assert |d_g(x(y,s), Gamma) - s| < cut_locus_tol, return d_g(x(y,s), z_pts)."""
        ...
```

- Provide a factory `build_travel_time_oracle(backend: str, **kwargs) -> TravelTimeOracle` supporting `"fenicsx"` (default) and `"analytical"`.
- Keep boundary distance estimation for $\tau_y^R$ injectable via a separate `BoundaryDistanceProvider` callable `(pts_gamma) -> D_gamma` so data-driven first-arrival picking can replace the oracle later without touching the BDF solver.

### 4.2 Default Backend: `FEniCSxEikonalOracle` (`travel_time/fenicsx_eikonal.py`)
Reuse the existing curved `dolfinx.mesh.Mesh`, boundary `meshtags` (for $\Gamma$), and wave-speed `dolfinx.fem.Function` $c(x)$.

1. **Function Space & Mesh:**
   - Use continuous Lagrange space $V_{\text{eik}}$ (`P1` or `P2`) on the existing curved mesh (optionally 1x uniformly refined if needed to meet the $2 \times 10^{-3}$ distance tolerance).
   - Compute characteristic mesh size $h_{\text{mesh}}$ (median cell circumradius) and $c_{\min}, c_{\max}$ once at initialization.

2. **Point-Source Solve (`distance_from_point`) — Factored Viscous Eikonal:**
   - Factor $u(x) = u_0(x)\,\tau(x)$ with $u_0(x) = \sqrt{\|x - x_0\|_e^2 + \eta^2} / c(x_0)$, $\eta = 10^{-10} h_{\text{mesh}}$, to eliminate the 2D point-Dirichlet singularity.
   - Solve the regularized weak form for $\tau \in V_{\text{eik}}$:
     $$F(\tau; v) = \int_\Omega \left(\sqrt{|\tau \nabla u_0 + u_0 \nabla \tau|^2 + \delta^2} - \frac{1}{c(x)}\right) v \, dx + \varepsilon \int_\Omega \nabla \tau \cdot \nabla v \, dx = 0,$$
     with natural Neumann BC $\partial_\nu \tau = 0$ on $\partial\Omega$, $\delta = 10^{-6}/c_{\max}$, and $\tau = 1.0$ pinned via Dirichlet BC on the mesh DOF(s) closest to $x_0$.
   - **Continuation schedule (PETSc SNES):** Initialize $\tau^{(0)} \equiv 1.0$. Solve sequentially for $\varepsilon_k = \beta_k h_{\text{mesh}} / c_{\min}$ with $\beta_k \in [4.0, 1.5, 0.5, 0.25]$, warm-starting each step. Use `snes_type="newtonls"`, `snes_linesearch_type="bt"`, `ksp_type="preonly"`, `pc_type="lu"`. Fall back to $\tau^{(k-1)}$ with a warning if a smaller $\varepsilon_k$ fails to converge.
   - Recover $u(x) = u_0(x)\,\tau(x)$ and evaluate at `eval_pts` via cached `dolfinx.geometry.bb_tree`.

3. **Boundary-Set Solve (`distance_to_gamma`) — Varadhan Warm Start + Viscous Eikonal:**
   - **Warm start:** Solve one linear SPD screened-Poisson problem for $w \in V_{\text{eik}}$ with $w|_{\Gamma} = 1$:
     $$\int_\Omega \left(\varepsilon_0^2 c(x)^2 \nabla w \cdot \nabla v + w v\right) dx = 0, \qquad \varepsilon_0 = 2.0\,h_{\text{mesh}} / c_{\min},$$
     and set $u^{(0)}(x) = -\varepsilon_0 \ln(\max(w(x), 10^{-15}))$.
   - **Polish:** Solve $\int_\Omega (\sqrt{|\nabla u|^2 + \delta^2} - 1/c) v \, dx + \varepsilon \int_\Omega \nabla u \cdot \nabla v \, dx = 0$ with $u|_{\Gamma} = 0$ and continuation $\beta_k \in [1.5, 0.5, 0.25]$.

4. **Exact Euclidean Volume (`exact_domain_volume`):**
   - Cache the full fields $u_j(x) = d_g(x, z_j)$ for boundary nodes $z_j \in \Gamma$.
   - At high-order quadrature points $x_q \in \Omega$ (degree 4–6, or 1x-refined mesh to minimize staircasing on small wave caps), evaluate $\phi_\tau(x_q) = \min_j (u_j(x_q) - \tau(z_j))$.
   - Integrate $\mathbf{1}_{\{\phi_\tau(x_q) \le 0\}}$ against unweighted curved FEM quadrature weights `dx`.

5. **Caching & Parallelism:**
   - Cache `u_j` DOF vectors and `D_gamma` in memory and optionally to disk (`.npz` / HDF5 keyed by mesh/$\Gamma$/$c$ hash).
   - Parallelize `boundary_distance_matrix` across independent source points $z_j$ using multi-process workers (`OMP_NUM_THREADS=1`).

---

## 5. Module Layout

```text
travel_time/
  base.py              # TravelTimeOracle ABC, normal_geodesic_point, true_bdf, factory
  analytical.py        # AnalyticalOracle (flat constant & disk constant)
  fenicsx_eikonal.py   # FEniCSxEikonalOracle (factored SNES eikonal + Varadhan + caching)
bdf/
  tau_profiles.py      # make_tau_cone, make_tau_slab, make_tau_cap, make_tau_union_caps
  wave_cap_volume.py   # VolumeCache, compute_cap_volume, compute_intersection_volume
  distance_estimator.py# estimate_single_distance, compute_boundary_distance_curve
tests/
  test_fenicsx_eikonal.py
  test_bdf_validation.py
```

---

## 6. Concrete Test Suite (Geometry, Wave Speeds & Control Parameters)

| Parameter | Test 1: Flat Constant (Baseline) | Test 2: Curved Disk Constant (Chord Distance) | Test 3: Curved Disk Heterogeneous (No Analytical BDF) |
| :--- | :--- | :--- | :--- |
| **Domain $\Omega$** | $[-3.0, 3.0] \times [-1.5, 0.0]$ | Unit disk $x_1^2 + x_2^2 \le 1$ (curved $P_2$/$P_3$ mesh) | Unit disk $x_1^2 + x_2^2 \le 1$ (curved $P_2$/$P_3$ mesh) |
| **Active Boundary $\Gamma$** | $[-1.5, 1.5] \times \{0\}$ | Partial arc $\theta \in [-\frac{2\pi}{3}, \frac{2\pi}{3}]$ | Partial arc $\theta \in [-\frac{2\pi}{3}, \frac{2\pi}{3}]$ |
| **Wave Speed $c(x_1, x_2)$** | $1.0$ | $1.0$ | $1.0 + 0.25 x_1 + 0.35 \exp\!\left(-\frac{(x_1-0.2)^2 + (x_2-0.25)^2}{0.09}\right)$ |
| **Control Time $T$** | $1.0$ (forward run to $2T = 2.0$) | $0.9$ (forward run to $2T = 1.8$) | $0.75$ (forward run to $2T = 1.5$) |
| **Anchor Point $y \in \Gamma$** | $(0.0, 0.0)$ | $(1.0, 0.0)$ ($\theta_y = 0$) | $(1.0, 0.0)$ ($\theta_y = 0$) |
| **Target Depths $s$** | $\{0.15, 0.30, 0.45\}$ | $\{0.15, 0.30, 0.50\}$ | $\{0.15, 0.25, 0.35\}$ |
| **Cap Height $h$** | $0.025$ (convergence: $\{0.05, 0.025, 0.0125\}$) | $0.025$ | $0.025$ |
| **Eval Points $z_i \in \Gamma$** | Uniform on $[-0.75, 0.75] \times \{0\}$, $\Delta z = 0.05$ | Uniform $\theta_i \in [-\frac{\pi}{3}, \frac{\pi}{3}]$, $\Delta\theta = \frac{\pi}{24}$ | Uniform $\theta_i \in [-\frac{\pi}{3}, \frac{\pi}{3}]$, $\Delta\theta = \frac{\pi}{24}$ |
| **Temporal Knot $\Delta t_s$** | $0.025$ | $0.025$ | $0.020$ |
| **Regularization $\alpha$** | $10^{-4}$ (sweep: $\{10^{-5}, 10^{-4}, 10^{-3}\}$) | $10^{-4}$ (sweep: $\{10^{-5}, 10^{-4}, 10^{-3}\}$) | $10^{-4}$ (sweep: $\{10^{-5}, 10^{-4}, 10^{-3}\}$) |
| **Reference BDF** | Analytical: $\sqrt{z_1^2 + s^2}$ | Analytical: $\sqrt{1 + (1-s)^2 - 2(1-s)\cos\theta_z}$ | `TravelTimeOracle.true_bdf(y, s, z_pts)` |

**Design notes:**
- **Test 1:** $\partial\Omega \setminus \Gamma$ is at distance $1.5 > T = 1.0$ from $\Gamma$, guaranteeing reflection-free traces up to $2T = 2.0$.
- **Test 2:** On the unit disk, $d_g(y, z) = 2\sin(|\theta_y - \theta_z|/2) < |\theta_y - \theta_z|$; explicitly verify $\tau_y^R$ uses interior chord distance, not boundary arc length.
- **Test 3:** $c(x) \in [0.75, 1.60]$ on the unit disk; the off-center Gaussian breaks $\theta_z \mapsto -\theta_z$ symmetry and forces curved geodesics. Filter `z_pts` to those satisfying $d_{\text{eik}}(x(y, s), z_i) < T - 2\Delta t_s$.

---

## 7. Tiered Verification Checks & Pass/Fail Criteria

Run these checks in order; do not debug Check 5 until Checks 0–3 pass.

### Check 0: FEniCSx Eikonal Backend (`tests/test_fenicsx_eikonal.py`)
1. **SNES convergence & $\varepsilon$-stability:** All continuation steps converge with residual $< 10^{-10}$, and the final two $\varepsilon$ steps differ by $< 10^{-3}$ in $L^\infty(\Gamma)$.
2. **Symmetry of $D_\Gamma$:** $\|D_\Gamma - D_\Gamma^T\|_\infty < 10^{-3}$.
3. **Analytical agreement (Test 1 & Test 2):** Max error $< 2 \times 10^{-3}$ against exact Euclidean and disk-chord distances; exact wave-cap area agrees within $1\%$ on a constant-speed disk.
4. **Swappability:** Running the BDF pipeline on Test 1 with `backend="analytical"` vs. `backend="fenicsx"` produces `d_h_exact` curves agreeing to within $2 \times 10^{-3}$.

### Check 1: Travel-Time Oracle Self-Consistency (Pre-BC)
- **Test 1 & Test 2:** $\max_{z_i} |d_{\text{eik}}(x(y, s), z_i) - r^{\text{exact}}_{x(y,s)}(z_i)| < 2 \times 10^{-3}$.
- **Test 3:**
  - Cut-locus & ray/eikonal agreement: $|d_{\text{eik}}(x(y, s), \Gamma) - s| < 3 \times 10^{-3}$ for all $s \in \{0.15, 0.25, 0.35\}$.
  - Mesh convergence: doubling eikonal resolution changes $d_{\text{eik}}(x(y, s), z_i)$ by $< 10^{-3}$ everywhere.
  - Symmetry breaking: $\max_i |r_{x(y,s)}(\theta_i) - r_{x(y,s)}(-\theta_i)| > 10^{-2}$.

### Check 2: Exact-Volume Geometric Distortion Oracle (Bypasses BC Solver)
Feed `exact_domain_volume(tau)` into the Lemma 9 root-finder to compute $d_h^{\text{exact}}(z_i)$:
- Exact normalized overlap $V_\cap^{\text{exact}}(r) / V_y^{\text{exact}}$ is monotonically non-decreasing from $0$ to $1$.
- At $z = y$, $0 < d_h^{\text{exact}}(y) - s < h$ (expected positive geometric distortion).
- **$h$-convergence (Test 1):** As $h$ decreases ($0.05 \to 0.025 \to 0.0125$), $\max_i |d_h^{\text{exact}}(z_i) - r_{x(y,s)}(z_i)|$ decreases monotonically.
- Save $d_h^{\text{exact}}(z_i)$ as the theoretical accuracy ceiling for Check 5 at fixed $h$.

### Check 3: BC Volume & Wave-Cap Spot Check
For one fixed $(s, z)$ pair (e.g., $s = 0.30$, offset $|z - y| \approx 0.3$) and $r$ near the expected crossing:
- $|\hat{m}(\tau_k) - \operatorname{Vol}_e(M(\tau_k))| / \operatorname{Vol}_e(M(\tau_k)) < 0.05$ for all four profiles ($\tau_{\text{slab}}, \tau_A, \tau_B, \tau_{A \cup B}$).
- Target wave-cap volume $\hat{V}_y = \hat{m}(\tau_A) - \hat{m}(\tau_{\text{slab}}) > 0$, within $15\%$ of $\operatorname{Vol}_e(\operatorname{cap}_\Gamma(y, s, h))$.

### Check 4: Normalized Overlap Curve Quality
For 2–3 diagnostic offsets ($z = y$, small offset, moderate offset), log/plot $\rho(r) = \hat{V}_\cap(r) / \hat{V}_y$ alongside the exact overlap curve from Check 2:
- $\rho(r_{\min}) \in [-0.15, 0.15]$ and $\rho(r_{\max}) \in [0.85, 1.15]$.
- Unique upward crossing of $\rho = 0.5$ (warn if multiple crossings occur; record both first-crossing and monotone-isotonic-fit crossing to diagnose regularization).

### Check 5: End-to-End BDF Accuracy & $\alpha$-Stability
Compare BC-reconstructed $\hat{d}_h(z_i)$ against both $d_h^{\text{exact}}(z_i)$ (pure BC error) and $r_{x(y,s)}(z_i)$ (total error) at $\alpha = 10^{-4}, h = 0.025$:
- **Pure BC error:** $\text{RMSE}(\hat{d}_h, d_h^{\text{exact}}) < 0.02$ (max error $< 0.04$ away from the $T$-horizon).
- **Total BDF error:** $\text{RMSE}(\hat{d}_h, r_{x(y,s)}) < 0.03$.
- **$\alpha$-stability:** Across $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}\}$, $\hat{d}_h$ curves remain qualitatively consistent without wild oscillation at $\alpha = 10^{-5}$ or severe over-smoothing bias at $\alpha = 10^{-3}$.
- **Curved-boundary regression (Test 2):** Re-running Test 2 with boundary arc length $|\theta_y - \theta_z|$ instead of interior chord distance $d_g(y, z)$ must produce a measurably worse RMSE.