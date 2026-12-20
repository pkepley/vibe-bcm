# Implementation Spec: Artificial Point Source Focusing (KKLO) in `vibe-bcm`

**Target repository:** `vibe-bcm` (`src/bcm/focusing/`)  
**Reference paper:** A. Kirpichnikova, J. Korpela, M. Lassas, and L. Oksanen, *"Construction of Artificial Point Sources for a Linear Wave Equation in Unknown Medium"* (KKLO).

> **Revision Note (aligned with actual `vibe-bcm` architecture):**
> The initial draft of this spec was revised after auditing against the codebase:
> 1. **Decoupled temporal/spatial spaces:** Replaced nonexistent `bcm.space.BoundaryControlSpace` with `vibe-bcm`'s actual decoupled types: `CubicBSplineBasis` + `RecordingGrid` ([`src/bcm/temporal.py`](../../src/bcm/temporal.py)) and `SpatialBasisProtocol` (`GeometricBoundaryBasis` / `BoundaryControlSpace` / `GeometricAcquisitionSpace` in [`src/bcm/boundary_basis.py`](../../src/bcm/boundary_basis.py) and [`src/bcm/spatial.py`](../../src/bcm/spatial.py)), preserving mesh-free inversion from archived `TraceDataset` files.
> 2. **Temporal B-splines already satisfy $H_0^1(0, T)$:** Every spline $\psi_i(t) = B_3((t - i\Delta t_s)/\Delta t_s)$ in `CubicBSplineBasis` has compact support $[i\Delta t_s, (i+4)\Delta t_s] \subset [0, T]$ and vanishes to $C^2$ order at both $t = 0$ and $t = T$. Thus $Y_h = V_h$ as a vector space (differing only in the $H_0^1$ Gram matrix $G_Y = (G_t + S_t)\otimes G_x$), $\tilde{K}_Y = \tilde{K}$, and $S_t$ has an exact closed-form 7-diagonal Toeplitz representation.
> 3. **Integer `active_indices` & narrow-cap masking:** Aligned Stage 1 masks with `compute_support_mask` (`int64` index arrays) and `make_tau_slab` / `make_tau_local_cap` / `make_tau_cap` ([`src/bcm/bdf/tau_profiles.py`](../../src/bcm/bdf/tau_profiles.py)), defaulting metric-free local caps to `support_mode="nodal"` (preventing empty differences when `gamma_radius < h_x`) and supporting both `cap_alignment="kklo"` (default) and `"centered"`.
> 4. **Galerkin vs. pointwise boundary traces:** Distinguished `synthesize_galerkin_trace` (dual trace $\langle \phi_k, (\Lambda f)(t_n)\rangle_\Gamma$ needed inside `apply_cross_connecting_rhs`) from `synthesize_boundary_response` (pointwise trace via `U_rec` or $G_x^{-1}\mathbf{d}$).
> 5. **Grid/solver alignment & exact controllability horizon ($T > 2R$):** Matched `connecting.py` / `control.py` signatures (`(D, basis, grid, quadrature="simpson")`, `solver="cg" | "direct"` with `gram_lu` preconditioning, generalized SPD floor diagnostics). Crucially, simultaneously focusing $(u^f(T), \partial_t u^f(T)) \to (0, \delta_{\hat{x}})$ requires the Bardos–Lebeau–Rauch / Tataru / KKLO exact controllability horizon $T > 2R = 2.0$ on the unit disk (so waves converge on $\hat{x}$ from all directions; $T = 1.2$ stalls at $\|u\|_{H^1}/\|\partial_t u\|_{L^2} \approx 0.55$). Updating Test 4 to $T = 2.1$ achieves $\|u\|_{H^1}/\|\partial_t u\|_{L^2} \approx 0.03$, `< 2%` Stage 1/Stage 2 volume consistency, and full-circle virtual arrivals in $(T, 2T]$. Also updated Test 1's projection target from $\sin(\pi t/T)$ to $\sin^3(\pi t/T)$ to match `CubicBSplineBasis`'s $C^2$-vanishing endpoint conditions.

---

## 1. Mathematical Formulation & `vibe-bcm` Simplifications

### 1.1 Goal
Construct a boundary source $f \in Y := H_0^1((0, T); L^2(\Gamma))$ (with $f(0, \cdot) = f(T, \cdot) = 0$) from the Neumann-to-Dirichlet trace tensor $D$ alone such that at $t = T$:
$$\big(u^f(\cdot, T),\; \partial_t u^f(\cdot, T)\big) \;\approx\; \left(0,\; \frac{1}{\mu(\Omega_k)}\,1_{\Omega_k}\right) \;\longrightarrow\; (0, \delta_{\hat{x}}),$$
where $\Omega_k$ is a small neighborhood of $\hat{x} = \gamma_{\hat{z}, \nu_{\text{in}}}(\hat{t}) \in M$. For $t > T$ (with $f \equiv 0$), $u^f(x, t)$ radiates outward as Green's function $G(x, t; \hat{x}, T)$, and its boundary trace $(\Lambda f)(t, y)$ for $t \in (T, 2T)$ has first arrival at $T_{\hat{x}, T}(y) = d_M(y, \hat{x}) + T$.

### 1.2 PDE Compatibility & Sign Conventions
This module works identically for **both** `vibe-bcm` PDE modes (no new forward solves are needed to compute $f$):
* **`"divergence"`:** $\partial_t^2 u - \nabla\cdot(c^2\nabla u) = 0$, $c^2\partial_{\nu_{\text{out}}} u = f$, inner product $L^2(M; dx)$, $E(u, T) = \|\partial_t u(T)\|_{L^2}^2 + \|c\nabla u(T)\|_{L^2}^2$.
* **`"non_divergence"`:** $\partial_t^2 u - c^2\Delta u = 0$, $\partial_{\nu_{\text{out}}} u = f$, inner product $L^2(M; c^{-2}dx)$, $E(u, T) = \|\partial_t u(T)\|_{L^2(c^{-2}dx)}^2 + \|\nabla u(T)\|_{L^2}^2$.

Note that `WaveSolver.compute_energy()` returns mechanical energy $\frac{1}{2}(\dot{\mathbf{u}}^T M_h \dot{\mathbf{u}} + \mathbf{u}^T K_h \mathbf{u}) = \frac{1}{2} E(u, T)$.

**Outward normal sign guard:** KKLO uses the *inward* normal $\nu_{\text{in}}$, giving $E(a, T) = -2\langle a, \hat{P}\partial_t \Lambda a \rangle_V$. Because `vibe-bcm` uses the **outward** normal $\nu_{\text{out}}$, the energy identity has the opposite sign:
$$E(a, T) = +2 \int_0^T \langle a(t), \partial_t(\Lambda a)(t) \rangle_\Gamma\,dt = -2 \int_0^T \langle \partial_t a(t), (\Lambda a)(t) \rangle_\Gamma\,dt.$$

### 1.3 Two-Stage Weak-Form System (No $Q$, No $N_Y$, No Numerical $\partial_t D$)
1. **Stage 1 (Existing $L^2$ Control):** Solve the two existing constant-wave control problems $(\tilde{K}_{\tau_m} + \alpha G_{\tau_m})\mathbf{h}_{\alpha, m} = \mathbf{b}_{\tau_m}$ ($m = 1, 2$) for two nested target sets $N_1 \subset N_2$ with $\Omega_k = N_2 \setminus N_1$, and form the difference control in the full space $V_h$:
   $$\boldsymbol{\psi}_\alpha = E_2 \mathbf{h}_{\alpha, 2} - E_1 \mathbf{h}_{\alpha, 1}, \qquad u^{\psi_\alpha}(T) \approx 1_{\Omega_k}.$$
   *(Linearity shortcut: forming $\boldsymbol{\psi}_\alpha$ first cuts Stage 2 solves in half compared to KKLO's separate solves for $N_1, N_2$.)*

2. **Stage 2 (Weak-Form Energy Focusing):** Let $Y_h \subset H_0^1((0, T); L^2(\Gamma))$ be spanned by $\varphi_{i, j}(t, x) = \psi_i(t)\phi_j(x)$ restricted to interior temporal B-splines satisfying $\psi_i(0) = \psi_i(T) = 0$. For `CubicBSplineBasis`, all $N_{ts}$ basis functions already satisfy $\psi_i(0) = \psi'_i(0) = \psi_i(T) = \psi'_i(T) = 0$, so $Y_h = V_h$ as a vector space and $\tilde{K}_Y = \tilde{K}$. Minimizing
   $$F_2(a; \beta, \psi_\alpha) = \|\partial_t u^a(T) - u^{\psi_\alpha}(T)\|_{L^2_\mu}^2 + \|u^a(T)\|_{H^1_\mu}^2 + \beta\|a\|_Y^2$$
   where $\|u^a(T)\|_{H^1_\mu}^2 = \|u^a(T)\|_{L^2_\mu}^2 + \|u^a(T)\|_K^2$, combines $\|\partial_t u^a(T)\|_{L^2_\mu}^2 + \|u^a(T)\|_K^2 = E(u^a, T) = \mathbf{a}^T \tilde{E} \mathbf{a}$ and $\|u^a(T)\|_{L^2_\mu}^2 = \mathbf{a}^T \tilde{K}_Y \mathbf{a}$, eliminating KKLO's $N_Y Q$ Riesz map and yielding a single **SPD linear system**:
   $$\big(\tilde{E} + \tilde{K}_Y + \beta G_Y\big)\,\mathbf{a} = K_{\partial_t}\,\boldsymbol{\psi}_\alpha.$$

3. **Exact Integration-by-Parts Operators:**
   * **$H_0^1$ Gram matrix:** $G_Y = (G_{t, Y} + S_{t, Y}) \otimes G_x$, where $[S_{t, Y}]_{i', i} = \int_0^T \psi'_{i'}(t)\psi'_i(t)\,dt$ has exact 7-diagonal Toeplitz entries $\frac{1}{\Delta t_s}\cdot\left(\frac{2}{3}, -\frac{1}{8}, -\frac{1}{5}, -\frac{1}{120}\right)$ for $d = 0, 1, 2, 3$.
   * **Energy matrix $\tilde{E}$:** Integrating by parts in time using $\psi_{i'}(0) = \psi_{i'}(T) = 0$:
     $$[M_E]_{(i', k), (i, j)} = \int_0^T \psi'_{i'}(t)\,D_{k, j}(t - t_i)\,dt, \qquad \tilde{E} = -\big(M_E + M_E^T\big).$$
   * **Cross-connecting matrix $K_{\partial_t}$:** Representing $\langle \partial_t u^{\varphi_{i', k}}(T), u^{\varphi_{i, j}}(T) \rangle_{L^2_\mu}$ for $i' \in \mathcal{I}_Y$ and $i \in \{0, \dots, N_{ts} - 1\}$:
     $$[K_{\partial_t}]_{(i', k), (i, j)} = \frac{1}{2}\int_0^{2T} \psi_{i'}\!\big(\min(s, 2T - s)\big)\,D_{k, j}(s - t_i)\,ds \;-\; \frac{1}{2}\int_0^T \psi_i(t)\,D_{j, k}(t - t_{i'})\,dt.$$
   * **Volume normalization:** $\hat{V}_{\psi} = \mathbf{b}_1^T \boldsymbol{\psi}_\alpha$ and diagnostic $\hat{V}_a = \langle \partial_t u^a(T), 1\rangle_\mu = \int_0^T \int_\Gamma a(t, x)\,dS\,dt = (\mathbf{1}_t^T \otimes \mathbf{b}_x^T)\,\mathbf{a}$ where $[\mathbf{1}_t]_{i'} = \int_0^T \psi_{i'}(t)\,dt = \Delta t_s$. Set $\mathbf{f} = \mathbf{a} / \hat{V}_{\psi}$.

---

## 2. Module Layout & Function Signatures

### 2.0 Supporting Additions in Existing Modules
* `src/bcm/temporal.py`: `eval_cubic_bspline_derivative(xi)`, `CubicBSplineBasis.eval_derivative_matrix(times)`, `CubicBSplineBasis.stiffness_matrix() -> sp.csc_matrix`, `CubicBSplineBasis.integral_vector() -> np.ndarray`.
* `src/wave_solver/solver.py`: `WaveSolver.stiffness_inner_product(u1, u2) -> float`.
* `src/bcm/forward.py`: `WaveSolverForwardAdapter.stiffness_inner_product(u1, u2)`, `energy_inner_product(u1, v1, u2=None, v2=None)`, `run_control_to_T(..., return_velocity=False)`, and `run_control_trajectory(..., t_end=None, record_every=1)` returning `(times, u_snaps, v_snaps)`.

### 2.1 `src/bcm/focusing/spaces.py`
```python
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from bcm.temporal import CubicBSplineBasis, RecordingGrid


@dataclass(frozen=True)
class FocusingTemporalSpace:
    """Interior H_0^1(0, T) temporal B-spline subspace of CubicBSplineBasis."""
    interior_t_indices: np.ndarray   # shape (N_t_y,), indices into full temporal basis
    is_full_space: bool              # True when all n_ts splines vanish at 0 and T
    G_t_y: sp.csc_matrix             # shape (N_t_y, N_t_y), exact L^2 temporal Gram on Y_h
    S_t_y: sp.csc_matrix             # shape (N_t_y, N_t_y), exact H^1 semi-norm \int psi'_i psi'_j dt
    int_psi_y: np.ndarray            # shape (N_t_y,), exact \int_0^T psi_i(t) dt (for V_a diagnostic)
    psi_on_tr: np.ndarray            # shape (N_ts, N_tr_T), psi_i(t_n) on [0, T]
    dpsi_y_on_tr: np.ndarray         # shape (N_t_y, N_tr_T), psi'_i(t_n) on [0, T]
    psi_y_folded_on_2T: np.ndarray   # shape (N_t_y, N_tr), psi_i(min(s_n, 2T - s_n)) on [0, 2T]


def build_focusing_temporal_space(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    boundary_tol: float = 1e-12,
) -> FocusingTemporalSpace: ...


def assemble_focusing_gram(
    tspace: FocusingTemporalSpace,
    G_x: sp.spmatrix | np.ndarray,
) -> sp.csc_matrix: ...
```

### 2.2 `src/bcm/focusing/operators.py`
```python
import numpy as np
import scipy.sparse as sp
from bcm.focusing.spaces import FocusingTemporalSpace
from bcm.temporal import CubicBSplineBasis, RecordingGrid


def assemble_energy_matrix(
    D: np.ndarray,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "simpson",
) -> np.ndarray: ...


def assemble_cross_connecting_matrix(
    D: np.ndarray,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "simpson",
) -> np.ndarray: ...


def synthesize_galerkin_trace(
    D: np.ndarray,
    f_full: np.ndarray,
    grid: RecordingGrid,
) -> np.ndarray: ...


def apply_cross_connecting_rhs(
    D: np.ndarray,
    psi_alpha: np.ndarray,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "simpson",
) -> np.ndarray: ...


def synthesize_boundary_response(
    D: np.ndarray,
    f_full: np.ndarray,
    grid: RecordingGrid,
    *,
    G_x: sp.spmatrix | None = None,
    U_rec: np.ndarray | None = None,
) -> np.ndarray: ...
```

### 2.3 `src/bcm/focusing/solver.py`
```python
from dataclasses import dataclass
from typing import Literal
import numpy as np
import scipy.sparse as sp
from bcm.bdf.tau_profiles import BoundaryDistanceLookup
from bcm.boundary_basis import SpatialBasisProtocol
from bcm.connecting import ConnectingLinearOperator
from bcm.focusing.spaces import FocusingTemporalSpace
from bcm.temporal import CubicBSplineBasis, RecordingGrid


@dataclass
class FocusingResult:
    f_full: np.ndarray          # shape (N_ts, N_xs), normalized focusing source in V_h
    a_y: np.ndarray             # shape (N_t_y * N_xs,), unnormalized Stage 2 solution in Y_h
    psi_alpha: np.ndarray       # shape (N_ts * N_xs,), Stage 1 difference control in V_h
    vol_stage1: float           # b_1^T psi_alpha
    vol_stage2: float           # <d_t u^a(T), 1>_mu = \int_0^T \int_Gamma a dS dt
    alpha: float
    beta: float
    active_1: np.ndarray        # sorted int64 active indices for N_1
    active_2: np.ndarray        # sorted int64 active indices for N_2
    stage1_info: dict
    stage2_info: dict           # converged, n_iters, rel_residual, solve_time, spd_beta_floor


def build_metric_free_cap_indices(
    basis: CubicBSplineBasis,
    control_space: SpatialBasisProtocol,
    z_hat: np.ndarray,
    t_hat: float,
    h_time: float,
    gamma_radius: float,
    *,
    support_mode: str = "nodal",
    cap_alignment: Literal["kklo", "centered"] = "kklo",
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]: ...


def build_wave_cap_indices(
    basis: CubicBSplineBasis,
    control_space: SpatialBasisProtocol,
    z_hat: np.ndarray,
    t_hat: float,
    h_time: float,
    dist_lookup: BoundaryDistanceLookup,
    *,
    support_mode: str = "centered",
    cap_alignment: Literal["kklo", "centered"] = "kklo",
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]: ...


def solve_focusing_source(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G_full: sp.spmatrix,
    b_one: np.ndarray,
    E_tilde: np.ndarray,
    G_Y: sp.spmatrix,
    tspace: FocusingTemporalSpace,
    D: np.ndarray,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    b_x: np.ndarray,
    active_1: np.ndarray,
    active_2: np.ndarray,
    *,
    alpha: float = 1e-3,
    beta: float = 1e-4,
    quadrature: str = "simpson",
    solver: Literal["cg", "direct"] = "cg",
    preconditioner: str = "gram_lu",
    rtol: float = 1e-10,
    maxiter: int = 2000,
    check_spd: bool = False,
) -> FocusingResult: ...
```

---

## 3. Exact NumPy Tensor Contractions

Assume:
* `D` has shape `(N_xs, N_xs, N_tr)` with `grid.times[0] = 0`, `grid.times[grid.n_tr_T - 1] = T`, `grid.times[-1] = 2T`.
* `grid.shifts` has shape `(N_ts,)` (integer indices $s_i \ge 0$ such that $t_i = s_i \Delta t_r$).
* Flattening order is `(i, j) -> i * N_xs + j` (row-major, matching `connecting.py` and `control.py`).

### 3.1 Energy Matrix $\tilde{E}$
```python
W_dpsi = tspace.dpsi_y_on_tr * w_T[None, :]  # (N_t_y, N_tr_T)
M_E = np.zeros((N_t_y, N_xs, N_t_y, N_xs), dtype=np.float64)
for loc_i, s_i in enumerate(shift_y):
    L = n_tr_T - int(s_i)
    if L > 0:
        M_E[:, :, loc_i, :] = np.tensordot(
            W_dpsi[:, s_i:n_tr_T], D[:, :, :L], axes=([1], [2])
        )
M_E_2d = M_E.reshape(N_t_y * N_xs, N_t_y * N_xs)
E_tilde = -(M_E_2d + M_E_2d.T)
```

### 3.2 Cross-Connecting Matrix $K_{\partial_t}$ (Dense & Matrix-Free)
```python
W_fold = 0.5 * tspace.psi_y_folded_on_2T * w_2T[None, :]  # (N_t_y, N_tr)
W_psi  = 0.5 * tspace.psi_on_tr * w_T[None, :]            # (N_ts, N_tr_T)
K_dt = np.zeros((N_t_y, N_xs, N_ts, N_xs), dtype=np.float64)

for i, s_i in enumerate(shifts):
    L = n_tr - int(s_i)
    if L > 0:
        K_dt[:, :, i, :] += np.tensordot(W_fold[:, s_i:n_tr], D[:, :, :L], axes=([1], [2]))

for loc_ip, s_ip in enumerate(shift_y):
    L = n_tr_T - int(s_ip)
    if L > 0:
        term2 = np.tensordot(W_psi[:, s_ip:n_tr_T], D[:, :, :L], axes=([1], [2]))
        K_dt[loc_ip, :, :, :] -= term2.transpose(2, 0, 1)  # (i, j, k) -> (k, i, j)
```

**Matrix-free RHS `apply_cross_connecting_rhs(D, psi_alpha, basis, grid, ...)`:**
1. Synthesize the Galerkin trace $d^{\psi_\alpha}_k(t_n) = \sum_{i, j} [\psi_\alpha]_{i, j} D_{k, j}[n - s_i]$ for $n \in [0, N_{tr})$ (shape `(N_xs, N_tr)`).
2. **Term 1:** `r1 = W_fold @ d_psi.T` $\to$ shape `(N_t_y, N_xs)`.
3. **Term 2:** Form `W_psi_alpha = (psi_alpha_2d.T @ W_psi)` of shape `(N_xs, N_tr_T)`; for each `loc_ip, s_ip`, `r2[loc_ip, :] = np.tensordot(W_psi_alpha[:, s_ip:n_tr_T], D[:, :, :L], axes=([0, 1], [0, 2]))`.
4. Return `(r1 - r2).reshape(N_t_y * N_xs)`.

---

## 4. `pytest` Verification Cases (`tests/test_focusing.py`)

### Test 1: `test_focusing_temporal_space_boundary_values_and_stiffness`
* Verifies $|\psi_i(0)| \le 10^{-12}$ and $|\psi_i(T)| \le 10^{-12}$ for all selected splines.
* Verifies exact closed-form `S_t_y` matches Gauss-Legendre quadrature to $< 10^{-13}$, is SPD, and for $g(t) = \sin^3(\pi t / T)$ (vanishing to $C^2$ at $0, T$) projected onto $Y_h$, $\mathbf{c}^T S_{t, Y} \mathbf{c}$ matches $9\pi^2 / (16T)$ within $10^{-4}$.

### Test 2: `test_energy_identity_against_forward_solver` *(Both `"divergence"` & `"non_divergence"`)*
* Random smooth $\mathbf{a} \in Y_h$; run forward solver to $t = T$ for $(u^a(T), \partial_t u^a(T))$; compute $E_{\text{fem}} = \dot{\mathbf{u}}^T M_h \dot{\mathbf{u}} + \mathbf{u}^T K_h \mathbf{u}$.
* Assert $|\mathbf{a}^T \tilde{E} \mathbf{a} - E_{\text{fem}}| / E_{\text{fem}} < 10^{-3}$, symmetry $< 10^{-14}$, and numerical PSD $\lambda_{\min}(\tilde{E}) > -10^{-5} \lambda_{\max}(\tilde{E})$.

### Test 3: `test_cross_blagoveshchenskii_identity_and_matrix_free_equivalence` *(Both PDE modes)*
* Random smooth $\mathbf{a} \in Y_h$, $\mathbf{h} \in V_h$; assert $|\mathbf{a}^T K_{\partial_t} \mathbf{h} - \dot{\mathbf{u}}_a(T)^T M_h \mathbf{u}_h(T)| / (\|\dot{\mathbf{u}}_a\|_{M_h} \|\mathbf{u}_h\|_{M_h}) < 10^{-3}$.
* Assert `np.allclose(K_dt @ h, apply_cross_connecting_rhs(..., h), rtol=1e-12, atol=1e-12)`.

### Test 4: `test_constant_disk_focusing_and_greens_function_arrivals`
* Constant-speed unit disk ($c \equiv 1$, $T = 2.1 > 2R$ for full exact controllability), $\hat{z} = (1, 0)$, $\hat{t} = 0.4$ ($\hat{x} = (0.6, 0)$), metric-free cap, $\alpha = 10^{-3}$, $\beta = 10^{-4}$.
* Assert `vol_stage1 > 0`, `abs(vol_stage2 - vol_stage1) / vol_stage1 < 0.15`, $\|u^f(T)\|_{H^1} / \|\partial_t u^f(T)\|_{L^2} < 0.25$, and spatial peak of $|\partial_t u^f(T, x)|$ within $0.12$ of $\hat{x}$.
* Synthesize virtual seismogram on $t \in (T, 2T]$ from $D$ alone; verify direct Green's function arrival (rising half-maximum of the first positive pulse) aligns with $T + \sqrt{1 + 0.6^2 - 1.2\cos\theta}$ across the full unit circle.

### Test 5: `test_noise_robustness_smoke`
* Inject $10^{-3}$ relative Gaussian noise into $D$ (seeded), lift $\beta$ above `1.5 * spd_alpha_floor` from `check_generalized_spectrum(E_tilde + K_tilde, G_Y)`, and assert clean CG convergence, `vol_stage1 > 0`, and spatial peak of $|\partial_t u^f(T, x)|$ within $0.15$ of $\hat{x}$.

---

## 5. Dual-Field Demo Plots (`examples/bcm/demo_bcm_focusing_2d.py`)
Replays the synthesized focusing source $f$ over $t \in [0, 2T]$ (with $f \equiv 0$ on $(T, 2T]$) on an independent finer curved P2 mesh, recording **both** $u^f(t, x)$ and $\partial_t u^f(t, x)$:
* `outputs/bcm_focusing_snapshots.png`: 2-row × 6-column strip showing $u^f(t, x)$ (top) and $\partial_t u^f(t, x)$ (bottom) across focusing ($t < T$), focus instant ($t = T$), and Green's function radiation ($t > T$).
* `outputs/bcm_focusing_diagnostics.png`: 2×2 diagnostics (1D cross-sections of $u$ and $\partial_t u$ at $t=T$, $\|u(t)\|_{H^1}$ vs. $\|\partial_t u(t)\|_{L^2}$ over $[0, 2T]$, virtual boundary seismogram $(\Lambda f)(t > T)$ from $D$ with analytical arrival overlay, and control $f(t, \theta)$).
* `outputs/bcm_focusing_disk.gif`: Dual-field side-by-side animated GIF of $u^f(t, x)$ and $\partial_t u^f(t, x)$ with live 1D cross-sections and control cursor.
