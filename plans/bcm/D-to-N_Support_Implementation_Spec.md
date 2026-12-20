# Implementation Spec: Dirichlet-to-Neumann (D-to-N) Support for BDF & Wave Speed Recovery

**Target repository:** `vibe-bcm`  
**Scope:** Extend the forward wave solver (integrator-agnostic) and the Boundary Control (BC) pipeline to support Dirichlet-to-Neumann (D-to-N) boundary data for both:
1. **Divergence-form BDF recovery** (`bdf_current.pdf`, $\partial_t^2 u - \nabla \cdot (c^2 \nabla u) = 0$)
2. **Non-divergence-form wave speed recovery** (arXiv:1710.02749 Proposition 6, $\partial_t^2 u - c^2 \Delta u = 0$)

---

## 0. Pre-Implementation Discovery Step (Required)

Before modifying code, inspect the current repository to locate the exact file paths and signatures for:
1. **Time-stepping backends** in `src/bcm/forward.py` (and any companion solver modules): list all supported integrators (explicit/implicit, consistent/lumped mass, first-order/second-order) and their step/state interfaces.
2. **Non-divergence PDE mode & Proposition 6 wave-speed recovery module**: locate where the non-divergence weak form, harmonic boundary functionals $B(f, \varphi)$, coordinate transform reconstruction, and spline differentiation are currently implemented.
3. **`BoundaryControlSpace` & `TraceDataset`**: confirm exact field names, serialization format, and flattening order of $(i, j)$ space-time indices.

Do not duplicate existing abstractions; extend the discovered interfaces directly.

---

## 1. Unified Mathematical Conventions (N-to-D vs. D-to-N)

Keep `vibe-bcm`'s **outward** Euclidean unit normal $\nu_{\text{out}}$ across all modes. Define the conormal flux operator by PDE form:

$$\mathcal{N}u := \begin{cases}
c^2 \partial_{\nu_{\text{out}}} u & \text{(divergence form, self-adjoint on } L^2(\Omega; dx)\text{)}, \\
\partial_{\nu_{\text{out}}} u & \text{(non-divergence form, self-adjoint on } L^2(\Omega; c^{-2}dx)\text{)}.
\end{cases}$$

Define the D-to-N map with the **negative outward conormal flux**:

$$\Lambda_{\text{D2N}}^{2T} f := -\mathcal{N}u^f\big|_{(0, 2T) \times R}, \qquad u^f\big|_{(0, 2T)\times\partial\Omega} = f, \quad u^f|_{t=0} = \partial_t u^f|_{t=0} = 0,$$

where $f$ is supported on $[0, T] \times \Gamma$ and $R \subset \partial\Omega$ satisfies $\{x \in \partial\Omega : d_g(x, \Gamma) \le T\} \subset R$ so that $\Lambda^T f$ vanishes outside $R$ by finite speed of propagation.

With this sign choice, all four `(bc_type, pde_form)` combinations unify cleanly:

| Quantity | N-to-D (`bc_type="neumann"`) | D-to-N (`bc_type="dirichlet"`) |
| :--- | :--- | :--- |
| **Boundary source** | $\mathcal{N}u^f = f$ on $\Gamma$, $0$ on $\partial\Omega\setminus\Gamma$ | $u^f = f$ on $\Gamma$, $0$ on $\partial\Omega\setminus\Gamma$ |
| **Recorded trace $\Lambda f$** | $+u^f\big|_R$ | $-\mathcal{N}u^f\big|_R$ |
| **Connecting operator $K$** | $J\Lambda^{2T}\Theta - R\Lambda^T RJ\Theta$ | $J\Lambda^{2T}\Theta - R\Lambda^T RJ\Theta$ (identical) |
| **Discrete reciprocity** | $D(t_n) = D(t_n)^T$ | $D(t_n) = D(t_n)^T$ (identical) |
| **Harmonic functional $B(f, \varphi)$** | $+\langle f, b\varphi \rangle_\Gamma - \langle \Lambda_{\Gamma,R}^T f, b\,\mathcal{N}\varphi \rangle_R$ | $-\langle \Lambda_{\Gamma,R}^T f, b\varphi \rangle_R - \langle f, b\,\mathcal{N}\varphi \rangle_\Gamma$ |
| **Control / volume RHS ($\varphi \equiv 1$)** | $\mathbf{q}_1 = +\mathbf{b}_1$ (geometry only) | $\mathbf{q}_1 = -\mathbf{r}_1$ (data-dependent on $R$) |

Here $b(t) = T - t$.

> **Sign guard vs. arXiv:1710.02749 Lemma 2:** The paper uses the *inward* normal $\nu_{\text{in}}$, so its Eq. (3) defines $\Lambda_{\text{D2N}} f = -\partial_{\nu_{\text{in}}} u^f = +\partial_{\nu_{\text{out}}} u^f$, giving $\tilde{b} = +(\Lambda_{\Gamma,R}^T)^* b$. Under `vibe-bcm`'s *outward* normal ($\Lambda_{\text{D2N}} f = -\mathcal{N}u^f$), the volume RHS is **negative**: $\mathbf{q}_1 = -\mathbf{r}_1$ so that $\mathbf{q}_1^T \mathbf{f} = +\int_\Omega u^f(T)\,dV > 0$.

---

## 2. Integrator-Agnostic Forward Solver Extension (`src/bcm/forward.py`)

Add `bc_type: Literal["neumann", "dirichlet"] = "neumann"` orthogonal to both the PDE form and the time-stepping backend.

### 2.1 Boundary Regularity Guard on Partial $\Gamma$ ($H_0^1(\Gamma)$)
* **Closed boundary ($\Gamma = \partial\Omega$, e.g., full disk):** All boundary DOFs are active; no basis change.
* **Partial boundary ($\Gamma \subsetneq \partial\Omega$):** Because $u^f = 0$ on $\partial\Omega \setminus \Gamma$, any $H^1(\Omega)$ Dirichlet control must satisfy $f|_{\partial\Gamma} = 0$. Drop the endpoint DOFs on $\partial\Gamma$ from the active Dirichlet control space (or enforce zero prolongation at $\partial\Gamma$) so no jump discontinuity is injected at the corners of $\Gamma$.

### 2.2 Semi-Discrete Lifting (Works for All Time Steppers)
Partition the global FEM DOFs into interior DOFs $I$ and boundary DOFs $B$ (with active source DOFs $B_\Gamma \subset B$ and homogeneous DOFs $\mathbf{u}_{B \setminus B_\Gamma} \equiv \mathbf{0}$). The full semi-discrete FEM system for either PDE form is:

$$\begin{bmatrix} M_{II} & M_{IB} \\ M_{BI} & M_{BB} \end{bmatrix}
\begin{bmatrix} \ddot{\mathbf{u}}_I \\ \ddot{\mathbf{u}}_B \end{bmatrix}
+ \begin{bmatrix} K_{II} & K_{IB} \\ K_{BI} & K_{BB} \end{bmatrix}
\begin{bmatrix} \mathbf{u}_I \\ \mathbf{u}_B \end{bmatrix}
= \begin{bmatrix} \mathbf{0} \\ \mathbf{r}_B(t) \end{bmatrix},$$

where $[\mathbf{r}_B(t)]_p = \int_{\partial\Omega} (\mathcal{N}u(t))\,\varphi_p^{\text{fem}}\,dS_e$ is the variational conormal flux.

For a single spatial control basis function $\phi_j$ prolonged to the boundary FEM space via $\mathbf{p}_j := P_{:, j}$ (where $P: V_{\text{ctrl}}(\Gamma) \to V_{\text{fem}}(\partial\Omega)$, with $P = I$ on direct trace spaces), set $\mathbf{u}_B(t) = \psi_0(t)\,\mathbf{p}_j$, where $\psi_0$ is the $C^2$ cubic B-spline temporal basis function satisfying $\psi_0(0) = \psi_0'(0) = \psi_0''(0) = 0$. The interior block reduces to a standard homogeneous-BC forced ODE:

$$M_{II}\,\ddot{\mathbf{u}}_I(t) + K_{II}\,\mathbf{u}_I(t) = \mathbf{f}_I(t), \qquad \mathbf{f}_I(t) := -\psi_0''(t)\,\mathbf{m}_j - \psi_0(t)\,\mathbf{k}_j,$$

with $\mathbf{m}_j := M_{IB}\mathbf{p}_j$ and $\mathbf{k}_j := K_{IB}\mathbf{p}_j$ precomputed once per source $j$.

**Integration across all existing steppers:**
* Every time stepper already solves $M_{\text{act}}\ddot{\mathbf{u}}_{\text{act}} + K_{\text{act}}\mathbf{u}_{\text{act}} = \mathbf{f}_{\text{act}}(t)$ with zero initial data:
  * **Neumann:** `act = all DOFs`, $\mathbf{f}_{\text{act}}(t) = \psi_0(t)\,C_{j,:}^T$.
  * **Dirichlet:** `act = interior DOFs I`, $\mathbf{f}_{\text{act}}(t) = -\psi_0''(t)\,\mathbf{m}_j - \psi_0(t)\,\mathbf{k}_j$.
* **Analytical $\psi_0''(t)$:** Add `bspline_d2(t, dt_s)` (piecewise linear second derivative of the cubic B-spline) alongside the existing `psi_0(t)` evaluator. Evaluate $\mathbf{f}_I(t)$ analytically at any step or intermediate Runge–Kutta stage time; do **not** finite-difference $\mathbf{u}_B$ to obtain $\ddot{\mathbf{u}}_B$.
* **Implicit steppers** (e.g., Newmark, generalized-$\alpha$, Crank–Nicolson): form and cache factorizations on $(M_{II}, K_{II})$ once per worker in `WaveSolverWorkerFactory`, identical to the Neumann path.
* **Explicit / lumped-mass steppers:** When $M$ is diagonal (lumped), $M_{IB} = \mathbf{0}$, so $\mathbf{f}_I(t)$ automatically simplifies to $-\psi_0(t)\,\mathbf{k}_j$.
* **Do not use Nitsche's method** for Dirichlet enforcement: strong lifting adds no penalty parameter $\gamma/h$ (which would restrict explicit CFL limits and perturb boundary flux accuracy).

### 2.3 Integrator-Agnostic Variational Flux Extraction
At each recording time $t_n \in [0, 2T]$, compute the boundary reaction vector directly from the boundary block of the semi-discrete equation:

$$\mathbf{r}_B(t_n) = M_{BI}\,\ddot{\mathbf{u}}_I(t_n) + M_{BB}\,\ddot{\mathbf{u}}_B(t_n) + K_{BI}\,\mathbf{u}_I(t_n) + K_{BB}\,\mathbf{u}_B(t_n).$$

* **Accelerations $\ddot{\mathbf{u}}_I(t_n)$ by stepper class:**
  * *Acceleration-tracking steppers* (e.g., Newmark, generalized-$\alpha$): pass $\ddot{\mathbf{u}}_I(t_n)$ directly.
  * *Displacement/velocity-only steppers with consistent $M$* (e.g., first-order / RK): compute $\ddot{\mathbf{u}}_I(t_n) = M_{II}^{-1}\big(\mathbf{f}_I(t_n) - K_{II}\mathbf{u}_I(t_n)\big)$ only at recording times $t_n$ (using a cached $M_{II}$ factor or CG).
  * *Lumped-mass steppers (diagonal $M$):* $M_{BI} = \mathbf{0}$, so $\ddot{\mathbf{u}}_I(t_n)$ drops out completely: $\mathbf{r}_B(t_n) = M_{BB}\,\ddot{\mathbf{u}}_B(t_n) + K_{BI}\,\mathbf{u}_I(t_n) + K_{BB}\,\mathbf{u}_B(t_n)$.
* **Reciprocity invariant:** Always use the exact same $M$ (consistent or lumped) in the stepper and in $\mathbf{r}_B(t_n)$. Because lifting uses $(M_{IB}, K_{IB})$ and extraction uses $(M_{BI}, K_{BI}) = (M_{IB}^T, K_{IB}^T)$, discrete reciprocity holds for every integrator.

Project $\mathbf{r}_B(t_n)$ onto the control basis and the extended receiver aperture $R$:

$$D_{:, j}(t_n) = -P^T \mathbf{r}_B(t_n), \qquad S_\varphi[j, n] = -\boldsymbol{\varphi}_R^T \mathbf{r}_B(t_n),$$

where $\boldsymbol{\varphi}_R$ is the nodal evaluation vector of $\varphi \in \{1, x^1, x^2\}$ on the boundary DOFs of $R$ (and $0$ outside $R$):
* For **divergence form** (BDF), record $S_1[j, n]$ ($1 \times N_{x,s} \times N_{t,r}$).
* For **non-divergence form** (wave speed), record $S_1, S_{x^1}, S_{x^2}$ ($3 \times N_{x,s} \times N_{t,r}$).
* Note: On a closed domain ($\Gamma = R = \partial\Omega$) where $P$ spans all of $V_{\text{fem}}(\partial\Omega)$, $S_\varphi$ can also be recovered from $D$, but recording $S_\varphi$ directly is exact on $R \supset \Gamma$ and avoids an extra projection solve.

### 2.4 `TraceDataset` Metadata & Validation
* Add `bc_type: Literal["neumann", "dirichlet"] = "neumann"` (defaulting to `"neumann"` for backward compatibility with existing saved datasets).
* Add optional `S_one`, `S_x1`, `S_x2` arrays (each shape `(N_x, N_t_r)` or `None`).
* Persist `bc_type` and `S_*` in `TraceDataset` save/load routines.

---

## 3. BC Method Extensions (`src/bcm/`)

### 3.1 Connecting Operator (`src/bcm/connecting.py`)
* **Assembly unchanged:** Because $\Lambda_{\text{D2N}} = -\mathcal{N}u^f$, the Blagoveshchenskii assembly of $\tilde{K}$ from $D$ is algebraically identical to N-to-D.
* **Diagnostics:** Keep/expose pre-symmetrization asymmetry $\|M - M^T\|_F / \|M\|_F$ and $\lambda_{\min}(\tilde{K})$.
* **Temporal resolution note:** $\Lambda_{\text{D2N}}$ is order $+1$ (direct arrival behaves like $-\psi_0'(t)$). Ensure `dt_r <= dt_s / 10` (and internal `dt_fem <= dt_r`). If Stage 0 shows the Blagoveshchenskii residual is limited by temporal quadrature on $[0, 4\Delta t_s]$, check whether upgrading the time quadrature in `connecting.py` from trapezoidal to Simpson improves it.

### 3.2 Data-Dependent Volume RHS & Control Solver (`src/bcm/control.py`)
Add a helper to build the time-contracted receiver functional vector from any scalar trace array $S_\varphi$ of shape `(N_x, N_t_r)`:

$$[\mathbf{r}_\varphi]_{i,j} = \int_0^T (T - t)\, S_\varphi[j](t - t_i)\,dt, \qquad i = 0, \dots, N_{t,s}-1,\;\; j = 0, \dots, N_{x,s}-1,$$

with $S_\varphi[j](\tau) = 0$ for $\tau < 0$, using the exact same temporal quadrature rule and shift indexing as `src/bcm/connecting.py`.

**NumPy contraction pattern:**

```python
def contract_receiver_functional(
    S_phi: np.ndarray,       # shape (N_x, N_t_r), sampled on t_r in [0, 2T]
    t_r: np.ndarray,         # recording grid
    t_s: np.ndarray,         # knot/shift times t_i for i = 0..N_t_s - 1
    T: float,
) -> np.ndarray:
    """Return r_phi of shape (N_t_s, N_x) with r_phi[i, j] = int_0^T (T - t) S_phi[j](t - t_i) dt."""
    mask_T = t_r <= T + 1e-12
    t_T = t_r[mask_T]
    # Trapezoidal weights on [0, T] (match connecting.py's quadrature rule)
    w_T = np.empty_like(t_T)
    w_T[0] = 0.5 * (t_T[1] - t_T[0])
    w_T[-1] = 0.5 * (t_T[-1] - t_T[-2])
    w_T[1:-1] = 0.5 * (t_T[2:] - t_T[:-2])
    wb = w_T * (T - t_T)  # shape (N_T,)

    N_t_s = len(t_s)
    N_x = S_phi.shape[0]
    r_phi = np.zeros((N_t_s, N_x), dtype=np.float64)
    for i, ti in enumerate(t_s):
        tau = t_T - ti
        valid = tau >= -1e-12
        if not np.any(valid):
            continue
        tau_v = np.clip(tau[valid], 0.0, t_r[-1])
        idx = np.rint(tau_v / (t_r[1] - t_r[0])).astype(int)
        if np.allclose(tau_v, t_r[idx], atol=1e-11):
            r_phi[i] = S_phi[:, idx] @ wb[valid]
        else:
            from scipy.interpolate import interp1d
            interp_vals = interp1d(
                t_r, S_phi, axis=1, kind="cubic", bounds_error=False, fill_value=0.0
            )(tau_v)
            r_phi[i] = interp_vals @ wb[valid]
    return r_phi  # flatten to match BoundaryControlSpace (i, j) ordering
```

**Changes to `src/bcm/control.py` and `src/bcm/bdf/`:**
* Define the volume RHS vector `q_one`:
  * If `dataset.bc_type == "neumann"`: `q_one = b_one` (existing geometric vector $\mathbf{b}_t \otimes \mathbf{b}_x$).
  * If `dataset.bc_type == "dirichlet"`: `q_one = -contract_receiver_functional(dataset.S_one, ...)` (flattened to match `BoundaryControlSpace`).
* Update the control solver / volume estimator in `src/bcm/control.py` so the full-space RHS vector defaults to `q_one` (instead of assuming geometric `b_one`), and volume evaluation computes $\hat{m}(\tau) = \mathbf{f}_\alpha^T (P_\tau \mathbf{q}_1)$.
* **BDF pipeline (`src/bcm/bdf/tau_profiles.py`, `src/bcm/bdf/distance_estimator.py`):** No mathematical changes needed—`compute_boundary_distance_curve` and `compute_overlap_curve` consume `volume_fn` directly.
* **Regularization scaling:** Because $W_{\text{D2N}}: L^2 \to L^2$ is order $0$ (unlike compact $W_{\text{N2D}}$), $\|\tilde{K}_{\text{D2N}}\|_2$ differs significantly from $\|\tilde{K}_{\text{N2D}}\|_2$. When sweeping $\alpha$ or comparing BC types, report both raw $\alpha$ and relative $\alpha / \|\tilde{K}\|_2$ (or $\alpha / (\operatorname{tr}(\tilde{K}) / \operatorname{tr}(G))$).

### 3.3 Wave Speed Recovery (Existing Non-Divergence / Proposition 6 Module)
Locate the existing harmonic functional builder from Step 0 and branch on `dataset.bc_type` (retaining the assertion `dataset.pde_form == "non_divergence"`):
* **`bc_type == "neumann"`:** Keep existing $\mathbf{q}_1 = \mathbf{b}_1$, $\mathbf{q}_{x^k} = \mathbf{b}_{x^k} - \mathbf{r}_{\partial_\nu x^k}$.
* **`bc_type == "dirichlet"`:**
  $$\mathbf{q}_1 = -\mathbf{r}_1, \qquad \mathbf{q}_{x^k} = -\mathbf{r}_{x^k} - \mathbf{b}_{\nu_{\text{out}, k}} \quad (k = 1, 2),$$
  where:
  * $\mathbf{r}_\varphi = \texttt{contract\_receiver\_functional}(S_\varphi, \dots)$ for $\varphi \in \{1, x^1, x^2\}$ (using `dataset.S_one`, `dataset.S_x1`, `dataset.S_x2`).
  * $[\mathbf{b}_{\nu_{\text{out}, k}}]_{i,j} = b_{t,i} \int_\Gamma \nu_{\text{out}, k}(x)\,\phi_j(x)\,dS_e(x)$ (Kronecker product of existing $b_t$ with the outward-normal boundary load vector on $\Gamma$).
* Pass `q_one` as the control RHS for the two wave-cap solves ($\tau_1, \tau_2$). Downstream coordinate transform evaluation $\Phi_{c,h}^{(k)} = \mathbf{q}_{x^k}^T \boldsymbol{\psi} / (\mathbf{q}_1^T \boldsymbol{\psi})$ and smoothing-spline differentiation $\hat{c} = \|\partial_s \hat{\Phi}\|_e$ require no changes.

---

## 4. Staged Verification & `pytest` Plan

Extend `src/bcm/validation.py` (`check_discrete_reciprocity`, `check_blagoveshchenskii_identity`, and the harmonic functional identity check) to accept `bc_type="dirichlet"`, and add `tests/test_dton_bcm.py` running these stages in order:

### Stage 0 — Operator & Functional Identities (Parametrized Over All Time Steppers)
Parametrize over `(pde_form, stepper)` for `pde_form in ["divergence", "non_divergence"]` and **every** time-stepper backend discovered in Step 0, on a coarse curved unit disk ($c$ spatially varying, e.g., smooth off-center perturbation so $\nabla c \neq 0$):
1. **Discrete reciprocity (`check_discrete_reciprocity`):**
   $\max_n \|D(t_n) - D(t_n)^T\|_F / \|D(t_n)\|_F < 10^{-10}$ (or temporal-interpolation tolerance if decoupled).
2. **Blagoveshchenskii identity (`check_blagoveshchenskii_identity`):**
   For 3 random smooth controls $\mathbf{f}, \mathbf{h}$, verify $|\mathbf{f}^T \tilde{K} \mathbf{h} - \mathbf{u}^f(T)^T M \mathbf{u}^h(T)| / |\mathbf{u}^f(T)^T M \mathbf{u}^h(T)| < 10^{-3}$ and $\lambda_{\min}(\tilde{K}) / \lambda_{\max}(\tilde{K}) > -10^{-4}$.
3. **Volume & harmonic functional identities:**
   * `"divergence"`: $|\mathbf{q}_1^T \mathbf{f} - \int_\Omega u^f(T)\,dx| / |\int_\Omega u^f(T)\,dx| < 10^{-3}$.
   * `"non_divergence"`: $|\mathbf{q}_\varphi^T \mathbf{f} - \int_\Omega u^f(T)\,\varphi\,c^{-2}\,dx| / |\int_\Omega u^f(T)\,\varphi\,c^{-2}\,dx| < 10^{-3}$ for all $\varphi \in \{1, x^1, x^2\}$.
   * *Cross-stepper consistency:* Confirm all supported time steppers agree on $D$ and $\mathbf{q}_\varphi$ to within their expected temporal convergence order.

### Stage 1 — Constant-Speed Unit Disk ($c \equiv 1$, $\Gamma = R = \partial\Omega$)
* **D-to-N BDF (`divergence`):** Recover $\hat{d}_h(z_i)$ and verify RMSE against exact disk BDF matches the existing N-to-D baseline (e.g., $< 0.03$).
* **D-to-N Wave Speed (`non_divergence`):** Verify $\Phi_{c,h}(y, s) \approx (1 - (s + h/2))y$ with radially symmetric error and $\text{RMSE}(\hat{c}, 1.0) < 0.05$ on interior depths.

### Stage 2 — Heterogeneous `TWO_LENS_SPEED` Disk (D-to-N vs. N-to-D Comparison)
* Run both BDF (`divergence`) and wave speed (`non_divergence`) with D-to-N data on `TWO_LENS_SPEED`, comparing:
  * Condition number and spectrum of $\tilde{K}_{\text{D2N}}$ vs. $\tilde{K}_{\text{N2D}}$
  * Reconstruction accuracy across a relative-$\alpha$ sweep
  * Noise robustness with $10^{-3}$ and $10^{-2}$ relative Gaussian noise injected into both $D$ and $S_\varphi$ (ensuring no ground-truth oracle is passed into the BC-data BDF path).

### Stage 3 — Partial Boundary & Extended Aperture $R \supset \Gamma$
* On a partial-boundary geometry (e.g., partial arc on disk or half-space box where $d_g(\Gamma, \partial\Omega\setminus R) > T$):
  * Verify $H_0^1(\Gamma)$ endpoint clamping eliminates corner blowup in $\mathbf{r}_B$.
  * Verify Stage 0 volume and harmonic functional identities fail if $S_\varphi$ is truncated to $\Gamma$ instead of $R$, and pass ($< 10^{-3}$) when integrated over $R$.