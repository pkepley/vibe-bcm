# Implementation Spec: Exact Redatuming (arXiv:1612.02383) for `vibe-bcm`

**Target repository:** `vibe-bcm`  
**Paper:** M. V. de Hoop, P. Kepley, and L. Oksanen, *An Exact Redatuming Procedure for the Inverse Boundary Value Problem for the Wave Equation*, arXiv:1612.02383.  
**Scope:** Implement two-stage exact redatuming—**Step 1 (Moving Receivers, $L$)** and **Step 2 (Moving Sources, $\mathcal{L}$)**—on top of `vibe-bcm`'s existing N-to-D forward solver, `BoundaryControlSpace`, `TraceDataset`, and `connecting.py`, in a **`pde_form`-agnostic** manner (`"divergence"` and `"non_divergence"`).

---

## 0. Pre-Implementation Discovery Step (Required)

> **Note:** Direct inspection of the live `vibe-bcm` repository was not available while drafting this spec. Before writing code, inspect the repository to confirm exact file paths, class names, and function signatures for:

1. **`src/bcm/forward.py`**:
   - How FEM matrices $(M, K, C)$ are assembled for `pde_form in ["divergence", "non_divergence"]`.
   - The time-stepping loop interface (e.g., implicit Newmark with cached PETSc MUMPS Cholesky in `WaveSolverWorkerFactory`, or any other steppers) and how a time-dependent RHS vector $\mathbf{f}(t_n)$ is injected at each step.
   - How `TraceDataset` stores `D`, `t_r`, `t_s`, `T`, and `pde_form`.
2. **`src/bcm/connecting.py`**:
   - Exact signature for assembling $\tilde{K}$ from a `TraceDataset` and `BoundaryControlSpace`, and whether it supports truncating a $2T$ dataset to a sub-horizon $\tau = T/2$.
3. **`src/bcm/control.py`**:
   - Exact interface for the space-time Gram matrix $G$, temporal/spatial basis flattening order `(i, j)`, and regularized control solves $(P^T \tilde{K} P + \alpha P^T G P)\mathbf{h} = P^T \mathbf{b}$.
4. **`src/bcm/validation.py`**:
   - Existing operator-identity test helpers (`check_discrete_reciprocity`, `check_blagoveshchenskii_identity`).

Extend existing abstractions directly; do not duplicate forward-assembly or connecting-operator code.

---

## 1. Unified Mathematical Conventions (`pde_form`-Agnostic)

Keep `vibe-bcm`'s **outward** unit normal $\nu_{\text{out}}$ and N-to-D boundary condition $\mathcal{N}u^f = f$ on $\Gamma$, $0$ on $\partial M \setminus \Gamma$, where:

| `pde_form` | PDE | Conormal Flux $\mathcal{N}u$ | Volume Measure $dV(x)$ | Inner Product $\langle u, v \rangle_{L^2(M; dV)}$ |
| :--- | :--- | :--- | :--- | :--- |
| `"divergence"` | $\partial_t^2 u - \nabla \cdot (c^2 \nabla u) = F$ | $c^2 \partial_{\nu_{\text{out}}} u$ | $dx$ | $\int_M u v\,dx$ |
| `"non_divergence"` | $\partial_t^2 u - c^2 \Delta u = F$ | $\partial_{\nu_{\text{out}}} u$ | $c^{-2}(x)\,dx$ | $\int_M u v\,c^{-2}(x)\,dx$ |

In both forms, the semi-discrete FEM mass matrix is $M_{pq} = \int_M \varphi_p \varphi_q\,dV(x)$ and the stiffness matrix $K$ is symmetric positive semi-definite. Because Green's second identity, time-translation invariance, and the Blagoveshchenskii identity hold identically with respect to $dV(x)$, the entire redatuming pipeline is **agnostic to `pde_form`** once $dV(x)$ is passed to the collar quadrature rule and local/validation FEM assembly.

**Weak-form Tikhonov convention (`vibe-bcm`):**  
For horizon $\tau \in \{T, T/2\}$, active collar-time restriction matrix $P_\tau$ (selecting basis functions supported in $[\tau - r, \tau] \times \Gamma$), weak connecting operator $\tilde{K}^\tau_{mn} = \langle K^\tau \phi_m, \phi_n \rangle$, and Gram matrix $G^\tau_{mn} = \langle \phi_m, \phi_n \rangle$, the discrete regularized control system is:

$$\big(P_\tau^T \tilde{K}^\tau P_\tau + \alpha\, P_\tau^T G^\tau P_\tau\big)\,\mathbf{h}_{\alpha} = P_\tau^T \mathbf{b}_{\text{weak}}.$$

---

## 2. Interior & Local Forward Solver Details (`src/bcm/forward.py` & `src/bcm/redatuming/local_solver.py`)

Two interior-related forward capabilities are needed:
1. **Local Collar Propagator** (production redatuming): propagates boundary controls $h \in S_{\tau - r}^\tau$ to interior points $\{p_k\} \subset M(\Gamma, r)$ using **only** $c|_{M(\Gamma, r)}$.
2. **Interior-Source Forward Solver** (Stage 2 validation oracle only): solves the full-domain wave equation with an interior source $F(t, x)$ and homogeneous Neumann BCs to generate ground-truth $w^F(t, x)$ and $w^F(t, \cdot)|_\Gamma$.

### 2.1 Interior-Source Forward Solver Hook (Extend `src/bcm/forward.py`)

Consider the interior-source initial-boundary value problem:
$$\partial_t^2 w^F - A w^F = F \quad \text{in } (0, T) \times M, \qquad \mathcal{N}w^F|_{\partial M} = 0, \qquad w^F|_{t=0} = \partial_t w^F|_{t=0} = 0.$$

**Unified `pde_form`-agnostic weak form:**  
Multiply by a test function $v \in V_h$ and integrate against $dV(x)$:
- **Divergence** ($dV = dx$): $\int_M \ddot{w}^F v\,dx + \int_M c^2 \nabla w^F \cdot \nabla v\,dx = \int_M F(t, x)\,v(x)\,dx$.
- **Non-divergence** ($dV = c^{-2}dx$): $\int_M c^{-2}\ddot{w}^F v\,dx + \int_M \nabla w^F \cdot \nabla v\,dx = \int_M c^{-2}(x)\,F(t, x)\,v(x)\,dx$.

In **both** cases, if $F(t, \cdot)$ is interpolated onto the FEM space $V_h$ as a nodal vector $\mathbf{F}_{\text{nodal}}(t)$, the discrete load vector is simply:
$$\mathbf{f}_{\text{int}}(t) = M\,\mathbf{F}_{\text{nodal}}(t),$$
because $M$ already carries the $dV(x)$ weight!

**Implementation pattern in `src/bcm/forward.py`:**
Add a helper function (e.g., `solve_interior_source(...)`) that reuses the **exact same** $(M, K, C)$ assembly and time stepper (e.g., implicit Newmark + cached Cholesky) already in `src/bcm/forward.py`:
- **Separable source fast path** $F(t, x) = g(t)\,s(x)$ (covers the paper's Gaussian $F(t, x) = \exp(-((t - t_c)^2 + |x - x_c|^2)/\sigma^2)$):
  1. Interpolate $s(x)$ onto $V_h$ to get $\mathbf{s}_{\text{nodal}}$, and compute $\mathbf{b}_s = M\,\mathbf{s}_{\text{nodal}}$ once before the time loop.
  2. At each time step $t_n$, pass $\mathbf{f}_{\text{int}}(t_n) = g(t_n)\,\mathbf{b}_s$ to the existing stepper.
- **General non-separable source** $F(t, x)$:
  - Accept a callable `rhs_fn(t: float) -> np.ndarray` returning $\mathbf{F}_{\text{nodal}}(t)$ (or pre-assembled $\mathbf{f}_{\text{int}}(t)$), and evaluate $\mathbf{f}_{\text{int}}(t_n) = M\,\mathbf{F}_{\text{nodal}}(t_n)$ inside the time loop.
- **Outputs at recording times $t_n \in [0, T]$:**
  - **Boundary trace** projected onto the control basis: $W_\Gamma[:, n] = C\,\mathbf{w}(t_n)$ (reusing the existing boundary coupling matrix $C$ for validating Eq. 40).
  - **Collar snapshots** at $\{p_k\}_{k=1}^{N_p} \subset M(\Gamma, r)$: $W_{\text{collar}}[:, n] = E_{\text{collar}}\,\mathbf{w}(t_n)$, where $E_{\text{collar}}$ is the sparse point-evaluation matrix described below.

### 2.2 Sparse Point-Evaluation Matrix $E_{\text{collar}}$ (FEniCSx)

Avoid calling `dolfinx.fem.Function.eval()` inside the time loop for every time step and basis function. Instead, build a sparse evaluation matrix $E_{\text{collar}} \in \mathbb{R}^{N_p \times N_{\text{fem}}}$ **once** per mesh and collar point set $\{p_k\}_{k=1}^{N_p}$:
1. Build a `dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)` and locate one owning cell `cell_k` for each point $p_k \in M(\Gamma, r)$ via `compute_collisions_points` + `compute_colliding_cells`.
2. Pull $p_k$ back to the reference cell coordinates $\hat{p}_k$ using `mesh.geometry.cmap.pull_back(...)`.
3. Tabulate the scalar Lagrange basis functions of $V_h$ at $\hat{p}_k$ via `V.element.tabulate(0, X_ref)` and assemble the $N_{\text{dofs\_per\_cell}}$ nonzeros per row into a `scipy.sparse.csr_matrix` of shape `(N_p, N_fem)`.
4. Evaluating any FEM state $\mathbf{u}$ at all $N_p$ collar points is then a single `E_collar @ u_vec` call (microseconds).

### 2.3 Local Collar Propagator (`src/bcm/redatuming/local_solver.py`)

To prevent inverse crimes by construction and accelerate $L_{\text{tensor}}$ evaluation by $\sim N_{t,s}\times$:

1. **Truncated local mesh $\Omega_{\text{loc}}$:**
   - Build a local mesh covering $M(\Gamma, r + \delta)$ with a small geometric buffer $\delta > 0$ (e.g., $\delta \ge 2 h_{\text{mesh}}$) and homogeneous Neumann BCs on $\partial \Omega_{\text{loc}} \setminus \Gamma$.
   - *Causality guarantee:* Any wave emitted from $\Gamma$ at $t \ge \tau - r$ travels at most travel-time distance $r$ by time $\tau$. Therefore, the artificial boundary $\partial\Omega_{\text{loc}} \setminus \Gamma$ (at distance $\ge r + \delta$) is strictly outside the causal domain of $M(\Gamma, r)$ over duration $r$, and $c$ is **never** queried outside $M(\Gamma, r + \delta)$.
2. **Precompute local basis responses $U_{\text{loc}}$:**
   - Reuse `src/bcm/forward.py`'s assembly and time stepper on $\Omega_{\text{loc}}$ for duration $r$ only (not $2T$).
   - Run **once per spatial basis function** $\phi_{0, j}$ ($j = 0, \dots, N_{x,s}-1$), recording:
     $$U_{\text{loc}}[j, m, k] := (E_{\text{collar}}^{\text{loc}}\,\mathbf{u}^{\phi_{0, j}}(m\,\Delta t_s))_k, \qquad m = 0, \dots, N_r.$$
   - Because $\Omega_{\text{loc}}$ is small and the horizon is only $r$, all $N_{x,s}$ solves complete in a few seconds across workers.
3. **Fast linear contraction for any collar control $\mathbf{h} \in S_{\tau - r}^\tau$:**
   - Given active collar control coefficients $h_{i, j}$ (for $i \in I_{\text{collar}}(\tau, r)$), evaluate $u^h(\tau, p_k)$ with zero additional FEM solves:
     $$u^h(\tau, p_k) = \sum_{i \in I_{\text{collar}}} \sum_{j=0}^{N_{x,s}-1} h_{i, j}\, U_{\text{loc}}[j,\; N_\tau - i,\; k].$$
   - Used identically in **Step 1** ($\tau = T$) and **Step 2** ($\tau = T/2$).

---

## 3. Redatuming Modules (`src/bcm/redatuming/`)

Create a new subpackage `src/bcm/redatuming/` with four focused modules:

### 3.1 `src/bcm/redatuming/collar.py`
- `CollarGrid` dataclass:
  - `points: np.ndarray` — shape `(N_p, 2)` interior sampling points $\{p_k\} \subset M(\Gamma, r)$.
  - `quad_weights: np.ndarray` — shape `(N_p,)` geometric quadrature weights $w_k$ (e.g., 2D tensor-product trapezoidal rule on structured collar grids, matching paper Section 4.1).
  - `dV_weights: np.ndarray` — shape `(N_p,)` measure-weighted quadrature weights: `quad_weights` for `"divergence"`, `quad_weights / c(points)**2` for `"non_divergence"`.
  - `r: float`, `pde_form: Literal["divergence", "non_divergence"]`.
- `build_collar_grid(...)`: constructs `CollarGrid` and verifies all points satisfy $d_g(p_k, \Gamma) \le r$.

### 3.2 `src/bcm/redatuming/moving_receivers.py` (Step 1: $L$)
- `shift_control_coefficients(f_coeffs, shift_steps, N_t_tau)`: implements $Z_{\tau - t}$ on `BoundaryControlSpace` by shifting temporal index $i \mapsto i + \text{shift\_steps}$ with zero-padding for grid-aligned $t_l = l\,\Delta t_s$.
- `solve_collar_control(K_tau, G_tau, active_idx, rhs_weak, alpha, factor=None)`:
  - Forms $A_{\text{reg}} = P_\tau^T \tilde{K}^\tau P_\tau + \alpha\, P_\tau^T G^\tau P_\tau$.
  - Supports passing a precomputed Cholesky factor (via `scipy.linalg.cho_factor` / `cho_solve`) so solving for all $(j, l)$ right-hand sides reuses one factorization.
- `move_receiver_snapshot(f_coeffs, t_idx, K_T, G_T, active_idx_T, local_prop, alpha)`:
  - Solves Eq. (38) for $\mathbf{h}_{\alpha, t}$ and evaluates $u^f(t, p_k) \approx \texttt{local\_prop.evaluate}(\mathbf{h}_{\alpha, t})$.
- `build_moving_receivers_operator(K_T, G_T, active_idx_T, local_prop, alpha)`:
  - Runs batched Eq. (38) solves for $\phi_{0, j}$ ($j = 0, \dots, N_{x,s}-1$) across $l = 0, \dots, N_{t,s}-1$ and contracts with `local_prop` to produce `L_tensor` of shape `(N_x_s, N_t_s, N_p)`.

### 3.3 `src/bcm/redatuming/moving_sources.py` (Step 2: $\mathcal{L}$)
- `synthesize_boundary_trace(F_vals, L_tensor, collar, G_T, dt_s)`:
  - Implements Eq. (40): computes $\text{rhs}_{i, j} = \langle L\phi_{i, j}, R F \rangle_{L^2([0, T]\times M(\Gamma, r); dV)}$ using `collar.dV_weights` and time-translation invariance of `L_tensor`.
  - Solves $G^T \mathbf{c}_{Rw} = \mathbf{rhs}$ and time-reverses to return the boundary trace coefficients $\mathbf{c}_w$ of $w^F|_{[0, T]\times\Gamma}$ in $S^T$.
- `assemble_mixed_blagoveshchenskii_rhs(F_t_vals, c_w_t, L_tensor, collar, G_x, dt_s, T)`:
  - Implements Section 4.4's double integral for $[\mathbf{b}_t]_{i, j} = \langle \phi_{i, j}, (W^{T/2})^* w^{F_t}(T/2) \rangle$:
    $$[\mathbf{b}_t]_{i, j} = \frac{1}{2} \int_0^{T/2} \int_\tau^{T - \tau} \Big( \langle F_t(\tau), (L \Theta \phi_{i, j})(\sigma) \rangle_{M(\Gamma, r); dV} - \langle w^{F_t}(\tau)|_\Gamma, (\Theta \phi_{i, j})(\sigma) \rangle_\Gamma \Big)\, d\sigma\, d\tau.$$
  - Vectorized via `np.einsum` over `collar.dV_weights` and precomputed 2D trapezoidal weights on $\{0 \le \tau \le T/2,\; \tau \le \sigma \le T - \tau\}$.
- `move_source_snapshot(F_vals, t_idx, L_tensor, collar, K_half, G_half, G_T, active_idx_half, local_prop, alpha)`:
  - Shifts $F \mapsto F_t = Z_{T/2 - t} F$, synthesizes $w^{F_t}|_\Gamma$, assembles $\mathbf{b}_t$, solves Eq. (42) on $[0, T/2]$, and propagates via `local_prop.evaluate(...)` to return $w^F(t, p_k)$.

### 3.4 Sub-Horizon Connecting Operator Helper (`src/bcm/connecting.py`)
- Add a lightweight helper (or `T_end` argument) to assemble $\tilde{K}^{T/2}$ directly from the first $[0, T]$ slice of an existing $[0, 2T]$ `TraceDataset`, avoiding any second full-domain forward simulation.

---

## 4. Staged Verification & `pytest` Plan (`tests/test_redatuming.py`)

Run stages sequentially so each operator is validated in isolation before composing them:

### Stage 0 — Operator & Identity Checks (Coarse Mesh, Both `pde_form`s)
Parametrize over `pde_form in ["divergence", "non_divergence"]`:
1. **Local propagator exactness:** For random $h \in S_{T-r}^T$, verify `local_prop.evaluate(h)` matches a direct full-domain forward solve on $M(\Gamma, r)$ to relative error $< 10^{-10}$ (confirming zero artificial-boundary reflection and exactness of $U_{\text{loc}}$).
2. **Interior-source solver reciprocity / Eq. (40) identity:** Using ground-truth $L_{\text{true}}$ from the full-domain solver and $w^F$ from `solve_interior_source`, verify $\langle \phi_{i, j}, R w^F \rangle_\Gamma = \langle L_{\text{true}} \phi_{i, j}, R F \rangle_{M(\Gamma, r); dV}$ to $< 10^{-3}$.
3. **Mixed Blagoveshchenskii identity:** Using $L_{\text{true}}$, verify $\mathbf{b}_t^T \mathbf{h}$ matches $\mathbf{w}^{F_t}(T/2)^T M \mathbf{u}^h(T/2)$ for random $h \in S^{T/2}$ to $< 10^{-3}$.

### Stage 1 — Moving Receivers Benchmark (Paper Section 4.1 & 4.3)
- **Setup:** Rectangle $M = [-L, L] \times [-1, 0]$ with $c(x, y) = 1 - y$, $T = 2.0$, $r = 0.5$, $\Gamma = [-3.1, 3.1] \times \{0\}$ (plus a fast-CI coarse variant).
- **Source:** $f(t, x) = \exp(-((t - 0.25)^2 + x^2)/0.1^2)$, $\alpha \approx 5 \times 10^{-5}$.
- **Pass criterion:** Reconstruct $u^f(t, \cdot)|_{M(\Gamma, r)}$ for $t \in \{0.5, 1.0, 1.25, 1.5, 1.75\}$ and verify the bottom-boundary reflection arriving at $t \ge 1.25$ (having traversed the unknown region $M \setminus M(\Gamma, r)$) matches the full-domain reference.

### Stage 2 — Moving Sources Benchmark (Paper Section 4.5)
- **Setup:** Assemble `L_tensor` on $M(\Gamma, r)$ with $\alpha = 10^{-4}$; place Gaussian interior source $F$ at $t_c = 0.1$, $(x_c, y_c) = (0, -0.25) \in M(\Gamma, r)$.
- **Pass criterion:**
  1. Synthesized boundary trace $w^F|_{[0, T]\times\Gamma}$ (Eq. 40) matches `solve_interior_source`'s boundary trace $W_\Gamma$.
  2. Redatumed interior wavefield $w^F(t, \cdot)|_{M(\Gamma, r)}$ (Eq. 42) matches `solve_interior_source`'s collar snapshots $W_{\text{collar}}$ for $t \in [0, T/2]$ within expected regularized $L^2(M(\Gamma, r))$ error.