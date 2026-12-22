# Implementation Spec: Inverse Obstacle Problem via Boundary Control (arXiv:1210.0689)

**Target repository:** `vibe-bcm` (`src/bcm/`, `src/wave_solver/`)  
**Reference paper:** L. Oksanen, *"Solving an Inverse Obstacle Problem for the Wave Equation by Using the Boundary Control Method"* (arXiv:1210.0689).

---

## Step 0: Discovery Checklist (Read Before Editing)

Before writing code, inspect the existing `vibe-bcm` modules to match exact local signatures, data structures, and conventions—do not assume unverified names:
1. **`src/wave_solver/meshing.py` & `src/bcm/geometries.py`**: Inspect how Gmsh domains (rectangle, disk), physical facet tags (`Gamma`, `R`, outer boundary), and curved $P_2$/$P_3$ meshes are constructed.
2. **`src/bcm/forward.py`**: Inspect how `bc_type` (`"neumann"` vs. `"dirichlet"`) and `pde_form` (`"divergence"` vs. `"non_divergence"`) partition DOFs into boundary (`B`) vs. interior (`I`). **Specifically verify** whether Dirichlet clamping (`B` DOFs) is restricted to tagged outer boundary facets $\partial M$ or applied to all topological exterior facets (which would accidentally clamp an interior cutout $\partial\Sigma$).
3. **`src/bcm/connecting.py` & `src/bcm/control.py`**: Inspect the exact signatures for assembling $\tilde{K}$, building the volume RHS $\mathbf{q}_1$ (geometric $\mathbf{b}_1$ for N-to-D, data-dependent $-\mathbf{r}_1$ for D-to-N), and solving regularized volume controls $(\tilde{K}_\tau + \alpha G_\tau)\mathbf{f}_\alpha = \mathbf{q}_{1,\tau}$.
4. **`src/bcm/bdf/tau_profiles.py` & `src/bcm/travel_time/fenicsx_eikonal.py`**: Inspect how cone profiles $\tau_{r, y}(x) = \max(r - d_g(x, y), 0)$ and geodesic distances $d_g(x, y)$ are computed and cached.
5. **`src/bcm/noise.py` & `src/bcm/validation.py`**: Inspect the additive Gaussian noise helpers and existing operator checks (`check_discrete_reciprocity`, `check_blagoveshchenskii_identity`).

---

## 1. Mathematical Formulation & Supported PDE / BC Scope

We consider a bounded domain $M \subset \mathbb{R}^2$ with known smooth wave speed $c(x) > 0$, containing an unknown **sound-hard** obstacle $\Sigma \subset M^{\text{int}}$. Let $\Omega_\Sigma := M \setminus \Sigma$ and $\Gamma \subset \partial M$ be the accessible measurement boundary.

### 1.1 Supported Forms Matrix

| Dimension | Supported? | Notes & Conventions |
| :--- | :--- | :--- |
| **Outer BC: N-to-D** (`bc_type="neumann"`) | **Yes** | Primary formulation in arXiv:1210.0689. Volume RHS $\mathbf{q}_1 = +\mathbf{b}_1$ (geometry only); measurements needed on $\Gamma$ only. |
| **Outer BC: D-to-N** (`bc_type="dirichlet"`) | **Yes** | Uses `vibe-bcm`'s convention $\Lambda_{\text{D2N}} f := -\mathcal{N}u^f|_R$. Volume RHS $\mathbf{q}_1 = -\mathbf{r}_1$ (data-dependent). Requires extended causal receiver aperture $R \supset \{x \in \partial M : d_g(x, \Gamma) \le T\}$ when $\Gamma \subsetneq \partial M$, plus $H_0^1(\Gamma)$ endpoint clamping. |
| **Obstacle BC ($\partial\Sigma$)** | **Sound-hard only** ($\mathcal{N}u|_{\partial\Sigma} = 0$) | **Sound-soft ($u|_{\partial\Sigma} = 0$) is NOT supported**: the unknown flux $\int_{\partial\Sigma} \mathcal{N}u^f\,dS_e \neq 0$ breaks the constant-target volume identity. |
| **Divergence form** (`pde_form="divergence"`) | **Yes** | $\partial_t^2 u - \nabla\cdot(c^2\nabla u) = 0$, $\mathcal{N}u = c^2\partial_{\nu_{\text{out}}} u$, volume measure $dV = dx$. |
| **Non-divergence form** (`pde_form="non_divergence"`) | **Yes** | $\partial_t^2 u - c^2\Delta u = 0$, $\mathcal{N}u = \partial_{\nu_{\text{out}}} u$, volume measure $dV = c^{-2}dx$. |

Because $\Delta_{g,\mu} 1 \equiv 0$ in both PDE forms and $\mathcal{N}u|_{\partial\Sigma} = 0$ vanishes on a sound-hard obstacle, both the Blagoveshchenskii identity and the volume identity
$$\langle u^f(T, \cdot), 1 \rangle_{L^2(\Omega_\Sigma; dV)} = \mathbf{q}_1^T \mathbf{f}$$
hold identically on $\Omega_\Sigma = M \setminus \Sigma$ without modification to `src/bcm/connecting.py` or `src/bcm/control.py`.

### 1.2 Regularized Volume Estimation & Background Calibration (Sec. 2–3.3)
For any continuous boundary profile $\tau: \Gamma \to [0, T]$, let $M_\Sigma(\tau) \subset \Omega_\Sigma$ and $M(\tau) \subset M$ be the domains of influence with and without the obstacle, respectively. By Lemma 2 of arXiv:1210.0689:
$$M(\tau)^{\text{int}} \cap \Sigma^{\text{int}} \neq \emptyset \iff V(M_\Sigma(\tau)) < V(M(\tau)),$$
which holds for any strictly positive smooth volume measure $V$ ($dx$ or $c^{-2}dx$).

In discrete Tikhonov-regularized BC control, we solve:
$$(\tilde{K}_\tau + \alpha G_\tau)\,\mathbf{f}_\alpha = \mathbf{q}_{1,\tau}, \qquad \hat{V}_\alpha(\tau) := \mathbf{f}_\alpha^T \mathbf{q}_{1,\tau}.$$
Because regularization ($\alpha > 0$) introduces a systematic underestimation bias—especially at low SNR (e.g., 7 dB)—compute the **background-calibrated volume difference** against a simulated obstacle-free dataset $\Lambda_\emptyset$ using the same control space and regularization $\alpha$:
$$\Delta \hat{V}_\alpha(\tau) := \hat{V}_\alpha^{\Sigma}(\tau) - \hat{V}_\alpha^{\emptyset}(\tau).$$
*(Note: $\Delta \hat{V}_\alpha(\tau) \approx 0$ when $M(\tau)$ misses $\Sigma$, and $\Delta \hat{V}_\alpha(\tau) < 0$ when $M(\tau)$ intersects $\Sigma$.)*

### 1.3 Geodesic Ball Probing & Accessible Hull (Sec. 3.4)
For a probe point $y \in \Gamma$ and radius $r \in (0, T]$, define the Riemannian cone profile:
$$\tau_r^y(x) := \max\!\big(r - d_g(x, y),\, 0\big), \qquad x \in \Gamma,$$
whose background domain of influence is the geodesic ball $M(\tau_r^y) = B_g(y, r) := \{x \in M : d_g(x, y) \le r\}$.

1. **Obstacle-free radius estimate:** Sweep $r_1 < r_2 < \dots < r_L \le T$ and estimate
   $$\tilde{R}_T(y) := \max\big\{r_l : \big|\Delta \hat{V}_\alpha(\tau_{r_l}^y)\big| \le \epsilon\big\}$$
   (or first-crossing variant: largest $r_l$ before $\Delta \hat{V}_\alpha(\tau_{r_k}^y) < -\epsilon$ persists).
2. **Reconstructed accessible obstacle-free region & hull:**
   $$\tilde{U}_\Sigma(\Gamma) := \bigcup_{m=1}^{N_y} B_g(y_m, \tilde{R}_T(y_m)), \qquad \tilde{H}_\Sigma(\Gamma) := M \setminus \tilde{U}_\Sigma(\Gamma).$$
3. **Theoretical ground-truth accessible hull:**
   $$R_T^{\text{exact}}(y) := \sup\big\{r \in (0, T] : B_g(y, r)^{\text{int}} \cap \Sigma^{\text{int}} = \emptyset\big\}, \qquad H_\Sigma(\Gamma) := M \setminus \bigcup_{y \in \Gamma} B_g(y, R_T^{\text{exact}}(y)).$$
   Single-sided probing from $\Gamma$ can only recover $H_\Sigma(\Gamma)$ (the region shadowed behind $\Sigma$ is inaccessible). Evaluate reconstruction quality via pixel-wise / quadrature-point false positives ($\tilde{H}_\Sigma \setminus H_\Sigma$), false negatives ($H_\Sigma \setminus \tilde{H}_\Sigma$), and IoU / Dice score against $H_\Sigma(\Gamma)$.

---

## 2. Perforated-Domain Meshing & Forward Solver Guards

### 2.1 Perforated Mesh Helpers (`src/wave_solver/meshing.py` & `src/bcm/geometries.py`)
Add support for subtracting one or more interior cutouts $\Sigma = \bigcup_k \Sigma_k$ (disks, ellipses, or polygons/rotated squares) from a base domain $M$ (rectangle or disk) in Gmsh:
* **Outer boundary tagging:** Tag $\Gamma$ (and extended receiver aperture $R$ when needed) strictly on $\partial M$ using the same physical tag conventions as existing obstacle-free meshes.
* **Obstacle boundary tagging:** Leave $\partial\Sigma$ untagged (or give it a dedicated distinct tag `OBSTACLE_TAG` that is **never** included in $\Gamma$ or $R$) so that homogeneous Neumann ($\mathcal{N}u = 0$) is enforced naturally in FEM.

### 2.2 Critical D-to-N Guard (`src/bcm/forward.py`)
In `bc_type="dirichlet"` mode, verify that the Dirichlet boundary DOF set `B` is constructed **exclusively** from the outer boundary $\partial M$ facet tags—**never** from `dolfinx.mesh.exterior_facet_indices(mesh.topology)`.
* Any DOF on $\partial\Sigma$ **must remain in the free interior DOF set `I`**.
* If $\partial\Sigma$ is accidentally placed in `B`, the obstacle becomes sound-soft ($u|_{\partial\Sigma} = 0$) and the Stage 0 constant-target volume identity will immediately fail.

---

## 3. Proposed Module Layout: `src/bcm/obstacle/`

Create a new subpackage `src/bcm/obstacle/` that reuses `src/bcm/connecting.py`, `src/bcm/control.py`, `src/bcm/bdf/tau_profiles.py`, and `src/bcm/travel_time/`:

| File | Responsibility |
| :--- | :--- |
| `src/bcm/obstacle/__init__.py` | Public API exports (`CalibratedVolumeEstimator`, `ObstacleProbeResult`, `probe_obstacle_radii`, `reconstruct_accessible_hull`, `compute_exact_accessible_hull`, `evaluate_hull_metrics`). |
| `src/bcm/obstacle/calibration.py` | Wraps a pair of datasets $(\Lambda_\Sigma, \Lambda_\emptyset)$ (same `bc_type`, `pde_form`, and `BoundaryControlSpace`) to compute $\hat{V}_\alpha^\Sigma(\tau)$, $\hat{V}_\alpha^\emptyset(\tau)$, and $\Delta\hat{V}_\alpha(\tau) = \hat{V}_\alpha^\Sigma(\tau) - \hat{V}_\alpha^\emptyset(\tau)$ for arbitrary profiles $\tau$. Supports both constant slab profiles $\tau_r \equiv r$ and cone profiles $\tau_r^y$. |
| `src/bcm/obstacle/probing.py` | Sweeps $(y_m, r_l)$ over probe points $y_m \in \Gamma$ and radii $r_l \in [r_{\min}, r_{\max}]$, querying $d_g(y_m, \cdot)$ via a pluggable distance provider (analytical for $c \equiv 1$ or `FEniCSxEikonalOracle` for heterogeneous $c(x)$). Extracts $\tilde{R}_T(y_m)$ using threshold $\epsilon$ (supporting both `abs(dV) <= eps` and one-sided `dV >= -eps` rules). |
| `src/bcm/obstacle/hull.py` | Evaluates $\tilde{H}_\Sigma(\Gamma)$ and ground-truth $H_\Sigma(\Gamma)$ on a 2D evaluation grid (using $d_g(x, y_m)$ for general $c(x)$ or Euclidean distance for $c \equiv 1$), and computes false-positive area, false-negative area, and IoU/Dice metrics. |

---

## 4. Benchmark Suite (4 Progressive Tests)

Implement the following four benchmarks (as pytest cases in `tests/test_obstacle_bcm.py` and an illustrative demo script in `examples/bcm/demo_obstacle_oksanen.py`):

| Benchmark | Domain $M$ & Known $c(x)$ | Accessible $\Gamma$ | Sound-Hard Obstacle(s) $\Sigma$ | PDE / BC Scope | Key Objective |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Paper Exact** | $[0, 1]^2$, $c \equiv 1$, $T = 1.0$ | Bottom edge $(0, 1) \times \{0\}$ | **(a)** Disk $\Sigma_\circ$: center $(0.5, 0.5)$, $r = 0.3$<br>**(b)** Rotated square $\Sigma_\diamond$: center $(0.5, 0.5)$, side $0.424$, rotated $\pi/4$ | N-to-D (paper exact); optional D-to-N with extended $R$ | Direct match to Figs. 1–5 of arXiv:1210.0689 (slab calibration, disk probing, noiseless / 14 dB / 7 dB SNR). |
| **2. Curved Disk (Constant)** | Unit disk $\{\|x\| \le 1\}$, $c \equiv 1$, $T = 1.0$ | **(a)** Full $\partial M$<br>**(b)** Partial arc $\theta \in [-\frac{2\pi}{3}, \frac{2\pi}{3}]$ | Off-center disk: center $(0.2, 0.25)$, $r = 0.25$ | Both N-to-D & D-to-N | Curved meshing, interior chord distance vs. arc length, full-aperture vs. partial-aperture hull, D-to-N free-DOF verification on $\partial\Sigma$. |
| **3. Heterogeneous Disk** | Unit disk $\{\|x\| \le 1\}$, known `TWO_LENS_SPEED`, $T = 0.9$ | Full $\partial M$ (or partial arc) | Off-center disk: center $(-0.25, 0.1)$, $r = 0.2$ | Both `divergence` ($dV=dx$) & `non_divergence` ($dV=c^{-2}dx$); N-to-D & D-to-N | Curved geodesic probing balls $B_g(y, r)$ via `fenicsx_eikonal.py`; verifies identical hull $H_\Sigma(\Gamma)$ under both PDE forms. |
| **4. Multi-Obstacle / Non-Convex** | $[0, 1]^2$ or unit disk, $c \equiv 1$, $T = 1.0$ | Single-sided vs. full $\partial M$ | Two disjoint disks: centers $(0.3, 0.55)$ and $(0.7, 0.55)$, $r = 0.15$ | N-to-D | Corridor resolution between obstacles; verifies hull vs. obstacle distinction. |

---

## 5. Staged Verification Plan (`tests/test_obstacle_bcm.py`)

Run stages sequentially—do not debug Stage 1+ until Stage 0 passes cleanly.

### Stage 0: Perforated-Domain Operator & Identity Sanity
On both a perforated unit square and a perforated unit disk, parametrized over `bc_type in ["neumann", "dirichlet"]` and `pde_form in ["divergence", "non_divergence"]`:
1. **`check_discrete_reciprocity`**: $\max_n \|D(t_n) - D(t_n)^T\|_F / \|D(t_n)\|_F < 10^{-10}$.
2. **`check_blagoveshchenskii_identity`**: Relative error $< 10^{-3}$ for random smooth controls, and $\lambda_{\min}(\tilde{K}) / \lambda_{\max}(\tilde{K}) > -10^{-4}$.
3. **Sound-hard volume identity**:
   $$\frac{\left|\mathbf{q}_1^T \mathbf{f} - \int_{M\setminus\Sigma} u^f(T, x)\,dV(x)\right|}{\left|\int_{M\setminus\Sigma} u^f(T, x)\,dV(x)\right|} < 10^{-3}.$$
   *(This immediately catches any accidental Dirichlet clamping on $\partial\Sigma$ in D-to-N mode.)*

### Stage 1: Exact Paper Reproduction (Benchmark 1)
* **Inverse-crime guard:** Generate $\Lambda_\emptyset$ and $\Lambda_\Sigma$ on **independent, non-nested meshes** (different $h_{\text{fem}}$ or unaligned Gmsh seeds) so regularization-bias cancellation is genuine.
* **Slab calibration ($\tau_r \equiv r$, $r \in [0.1, 0.5]$):**
  * Verify $\Delta \hat{V}_\alpha(\tau_r) \approx 0$ for $r \le 0.2$ (before hitting $\Sigma_\circ$) and $\Delta \hat{V}_\alpha(\tau_r) < 0$ for $r > 0.2$.
  * Test noiseless, **14 dB SNR**, and **7 dB SNR** (via `src/bcm/noise.py`), verifying that Tikhonov regularization ($\alpha > 0$) stabilizes 7 dB while calibration removes its systematic bias.
* **Disk probing & hull ($\Sigma_\circ$ and $\Sigma_\diamond$):**
  * Sweep $y_m \in \Gamma$ and $r_l \in [0.1, 0.5]$; verify reconstructed hull $\tilde{H}_\Sigma(\Gamma)$ achieves high IoU (e.g., $> 0.85$ noiseless, $> 0.75$ at 14 dB) against the analytical accessible hull $H_\Sigma(\Gamma)$.

### Stage 2: Curved & Heterogeneous Generalization (Benchmarks 2 & 3)
* **Benchmark 2:** Verify full-aperture $\Gamma = \partial M$ recovers the obstacle with no shadow region, while partial-aperture $\Gamma$ recovers $H_\Sigma(\Gamma)$; verify N-to-D and D-to-N agree.
* **Benchmark 3:** Run the same obstacle under both `pde_form="divergence"` and `pde_form="non_divergence"`. Verify that while raw volume curves differ ($dx$ vs. $c^{-2}dx$), the recovered radii $\tilde{R}_T(y_m)$ and hull $\tilde{H}_\Sigma(\Gamma)$ agree.

### Stage 3: Multi-Obstacle Resolution (Benchmark 4)
* Verify that two disjoint disks are separated in $\tilde{H}_\Sigma(\Gamma)$ when the gap between them is reachable by probing balls from $\Gamma$, and that the shadowed region behind the pair matches $H_\Sigma(\Gamma)$.