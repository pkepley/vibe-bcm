# Boundary Control (BC) Solver Architecture & Implementation Guide

This document specifies a geometry- and time-integrator-agnostic discretization and implementation plan for solving Boundary Control (BC) problems for the acoustic wave equation using an existing **FEniCSx** forward solver (supporting both flat and curved boundary elements).

## 1. Continuous Problem & Inner-Product Conventions

We consider the divergence-form acoustic wave equation on a domain $\Omega \subset \mathbb{R}^d$ ($d=2$ initially) with wave speed $c(x) > 0$ and active boundary subset $\Gamma \subset \partial \Omega$:

$$
\begin{aligned}
\partial_t^2 u - \nabla \cdot (c(x)^2 \nabla u) &= 0 && \text{in } (0, 2T) \times \Omega, \\
c(x)^2 \partial_\nu u &= f && \text{on } (0, 2T) \times \Gamma, \\
c(x)^2 \partial_\nu u &= 0 && \text{on } (0, 2T) \times (\partial \Omega \setminus \Gamma), \\
u\vert_{t=0} = \partial_t u\vert_{t=0} &= 0 && \text{in } \Omega.
\end{aligned}
$$

* **Self-adjointness & Measures:** Because $\Delta_c u := \nabla \cdot (c^2 \nabla u)$ is self-adjoint with respect to the **Euclidean** volume measure $dx$, prescribing the **flux** $c^2 \partial_\nu u = f$ ensures that:
  1. The boundary inner product is the unweighted Euclidean $L^2([0, T] \times \Gamma; dt\,dS_e)$.
  2. The connecting operator $K = W^* W$ satisfies $\langle u^f(T, \cdot), u^h(T, \cdot) \rangle_{L^2(\Omega; dx)} = \langle f, K h \rangle_{L^2([0, T] \times \Gamma; dt\,dS_e)}$.
  3. The volume estimate $m(\tau) = \lim_{\alpha \to 0} \langle f_\alpha, P_\tau b \rangle$ (with $b(t, x) = T - t$) recovers the **Euclidean volume** of the domain of influence $M(\tau)$.
* **Precision:** Use **`float64`** throughout the entire pipeline (forward solver, trace storage, $K$ assembly, and control solves). Do not use `float32` due to cancellation between the two Blagoveshchenskii terms and small Tikhonov regularization $\alpha \sim 10^{-5}\text{–}10^{-4}$.

## 2. Geometry-Agnostic Space-Time Control Basis

Construct the control space $V_{\text{ctrl}} \subset L^2([0, T] \times \Gamma)$ as a tensor product of a structured 1D temporal basis and an unstructured FEM boundary trace basis:

$$
\varphi_{i, j}(t, x) = \psi_i(t)\,\phi_j(x), \qquad i = 0, \dots, N_{t,s}-1, \quad j = 0, \dots, N_{x,s}-1.
$$

### 2.1 Temporal Basis: Uniformly Shifted Cubic B-Splines

* **Why:** Unlike Ricker wavelets (which have two vanishing moments and annihilate $b(t) = T - t$) and Gaussians (which have infinite tails), cubic B-splines have **exact compact support**, reproduce $b(t) = T - t$ **exactly**, have $\mathcal{O}(\omega^{-4})$ spectral decay (gentle $\Delta t$ requirements), and yield a sparse 7-diagonal Gram matrix $G_t$.
* **Definition:** On a uniform temporal knot spacing $\Delta t_s$, define the reference cubic B-spline $B_3(\xi)$ supported on $[0, 4]$:

$$
B_3(\xi) = \frac{1}{6} \begin{cases}
\xi^3, & 0 \le \xi < 1, \\
-3\xi^3 + 12\xi^2 - 12\xi + 4, & 1 \le \xi < 2, \\
3\xi^3 - 24\xi^2 + 60\xi - 44, & 2 \le \xi < 3, \\
(4 - \xi)^3, & 3 \le \xi \le 4, \\
0, & \text{otherwise.}
\end{cases}
$$

* Set $\psi_0(t) := B_3(t / \Delta t_s)$, supported on $[0, 4\Delta t_s]$, and define shifted basis functions $\psi_i(t) := \psi_0(t - t_i)$ with $t_i = i\,\Delta t_s$ such that $\text{supp}(\psi_i) = [t_i, t_i + 4\Delta t_s] \subset [0, T]$.
* **Time-translation invariance:** Because $\psi_i(t) = \psi_0(t - t_i)$, the forward solver only needs to be run **once per spatial basis function** $\phi_j$ ($N_{x,s}$ solves total, not $N_{t,s} \times N_{x,s}$).

### 2.2 Spatial Basis: FEniCSx Boundary Submesh Trace Space

* Extract $\Gamma \subset \partial \Omega$ as a codimension-1 submesh via `dolfinx.mesh.create_submesh`. This automatically inherits the curved geometry map from the parent mesh.
* Define a continuous Lagrange `functionspace` $V_\Gamma$ (`P1` or `P2`) on the submesh (either directly as the trace of the forward mesh, or on a coarser boundary mesh).
* Assemble the spatial Gram matrix directly on the submesh:

$$
[G_x]_{k, j} = \int_\Gamma \phi_k(x)\,\phi_j(x)\,dS_e(x).
$$

* The full space-time Gram matrix is the Kronecker product $G = G_t \otimes G_x$ (sparse and well-conditioned).

## 3. Solver-Agnostic Forward Interface: Galerkin Injection & Trace Recording

Avoid point-evaluation / bounding-box lookups on curved boundaries. Instead, precompute a single sparse **boundary coupling matrix** $C \in \mathbb{R}^{N_{x,s} \times N_{\text{fem}}}$:

$$
C_{k, p} = \int_\Gamma \phi_k^{\text{ctrl}}(x)\,\varphi_p^{\text{fem}}(x)\,dS_e(x).
$$

*(If $V_\Gamma$ is the direct trace space of the forward mesh, $C$ is simply the restriction of the parent boundary mass matrix $M_\Gamma^{\text{fem}}$ to the $\Gamma$ DOFs.)*

### Forward Solver Contract

Any time-stepping scheme (explicit RK, leapfrog, spectral-element, implicit Newmark, BDF, etc.) can be plugged into the BC pipeline as long as it implements the following interface:

* **Inputs:**
  * Spatial Neumann load vector $\mathbf{g}_j := C_{j, :}^T \in \mathbb{R}^{N_{\text{fem}}}$ (fixed in time for solve $j$).
  * Scalar temporal source callable $\psi_0(t)$ (evaluated at whatever stage/substep times $t$ the integrator requires; zero for $t > 4\Delta t_s$).
  * Uniform recording grid $t_n = n\,\Delta t_r \in [0, 2T]$ ($n = 0, \dots, N_{t,r}-1$), where $\Delta t_r$ divides $\Delta t_s$ (e.g., $\Delta t_r = \Delta t_s / 10$).
* **Output:**
  * Projected Dirichlet trace slice $D_{:, j, :} \in \mathbb{R}^{N_{x,s} \times N_{t,r}}$, where at each recording time $t_n$:

$$
D_{k, j, n} := \langle \phi_k, u^{\psi_0 \phi_j}(t_n, \cdot) \rangle_{L^2(\Gamma; dS_e)} = \big(C\,\mathbf{u}_j(t_n)\big)_k.
$$

* **Decoupling $\Delta t_{\text{fem}}$ from $\Delta t_r$:** The internal solver time step $\Delta t_{\text{fem}}$ does **not** need to equal $\Delta t_r$. Explicit or high-order solvers can take an integer number of substeps per $\Delta t_r$ (or sample/interpolate onto $t_n$), only invoking the sparse matvec `C @ u_vec` at the recording instants $t_n$.
* **Archive $D$ to disk** (HDF5/Zarr). All downstream BC experiments (varying $\tau$, $\alpha$, or control targets) operate solely on $D$.

## 4. Weak-Form Assembly of the Connecting Matrix $\tilde{K}$

Instead of inverting $G$ and projecting $R J \Theta \varphi$ onto the basis, assemble the **symmetric weak-form connecting matrix** directly:

$$
M_{(i', k), (i, j)} = \langle \varphi_{i', k}, K \varphi_{i, j} \rangle_{L^2([0, T] \times \Gamma)}.
$$

Using the Blagoveshchenskii identity $K = J\Lambda^{2T}\Theta - R\Lambda^T R J \Theta$ and the adjoint property $(R\Lambda^T R)^* = \Lambda^T$:

$$
M_{(i', k), (i, j)} = \langle \varphi_{i', k}, J\Lambda^{2T}\Theta \varphi_{i, j} \rangle - \langle \Lambda^T \varphi_{i', k}, J \Theta \varphi_{i, j} \rangle.
$$

Swapping the order of integration in $J g(t) = \frac{1}{2}\int_t^{2T-t} g(s)\,ds$ yields two 1D temporal integrals against the recorded tensor $D$:

$$
M_{(i', k), (i, j)} = \underbrace{\int_0^{2T} \Psi_{i'}(s)\, D_{k, j}(s - t_i)\,ds}_{\text{Term 1}} \;-\; \underbrace{\int_0^{T} \Phi_i(t)\, D_{j, k}(t - t_{i'})\,dt}_{\text{Term 2}},
$$

where $D_{k, j}(\tau) = 0$ for $\tau < 0$, and the two 1D temporal kernels are evaluated analytically (piecewise degree-4 polynomials for cubic B-splines):

$$
\Psi_{i'}(s) := \frac{1}{2} \int_0^{\min(s, 2T - s)} \psi_{i'}(t)\,dt, \qquad \Phi_i(t) := \frac{1}{2} \int_t^{T} \psi_i(s)\,ds.
$$

### Discrete Contraction Sketch (NumPy / BLAS)

Let $t_n = n\,\Delta t_r$ ($n = 0, \dots, N_{t,r}-1$) with quadrature weights $w_n$ (e.g., trapezoidal or Simpson's rule), and let $m_i = t_i / \Delta t_r$ be an integer shift.

```python
import numpy as np

# D has shape (N_xs, N_xs, N_tr) where D[k, j, n] = <phi_k, u^{psi_0 * phi_j}(t_n)>
# Psi has shape (N_ts, N_tr): Psi[i_p, n] = w_n * Psi_{i_p}(t_n) on [0, 2T]
# Phi has shape (N_ts, N_tr_T): Phi[i, n] = w_n * Phi_i(t_n) on [0, T]
# shifts[i] = int(round(t_i / dt_r))

M = np.zeros((N_ts, N_xs, N_ts, N_xs), dtype=np.float64)

# Term 1: integral_0^{2T} Psi_{i'}(s) * D_{k, j}(s - t_i) ds
for i in range(N_ts):
    s = shifts[i]
    M[:, :, i, :] += np.tensordot(Psi[:, s:], D[:, :, :N_tr - s], axes=([1], [2]))

# Term 2: - integral_0^T Phi_i(t) * D_{j, k}(t - t_{i'}) dt
# Note the transpose (j, k) -> (k, j) in D
for i_p in range(N_ts):
    s = shifts[i_p]
    if s < N_tr_T:
        term2 = np.tensordot(Phi[:, s:N_tr_T], D[:, :, :N_tr_T - s], axes=([1], [2]))
        # term2 has shape (N_ts [i], N_xs [j], N_xs [k]); transpose to (k, i, j)
        M[i_p, :, :, :] -= term2.transpose(2, 0, 1)

# Reshape to 2D matrix (N, N) with N = N_ts * N_xs and explicitly symmetrize
N = N_ts * N_xs
M_mat = M.reshape(N, N)
K_tilde = 0.5 * (M_mat + M_mat.T)
```

*(Note: For $N > 40{,}000$, avoid forming `K_tilde` densely and instead implement the action $\mathbf{v} \mapsto \tilde{K}\mathbf{v}$ matrix-free using 1D FFTs over the time axis.)*

## 5. Solving the Regularized Control Problem

For a given support constraint function $\tau: \Gamma \to [0, T]$ with $S_\tau = \{(t, x) : T - \tau(x) \le t \le T\}$:

1. **Strict support masking ($P_\tau$):** Include basis index $(i, j)$ in the active set $\mathcal{I}_\tau$ **only if** its entire space-time support lies in $S_\tau$:

$$
t_i \ge T - \min_{x \in \text{supp}(\phi_j)} \tau(x).
$$

2. **Exact RHS vector $\mathbf{b}$:** For the volume control problem ($b(t, x) = T - t$):

$$
[\mathbf{b}]_{i, j} = \left(\int_0^T (T - t)\,\psi_i(t)\,dt\right)\left(\int_\Gamma \phi_j(x)\,dS_e(x)\right).
$$

3. **SPD Linear System:** Extract the active submatrices $\tilde{K}_\tau = \tilde{K}[\mathcal{I}_\tau, \mathcal{I}_\tau]$, $G_\tau = G[\mathcal{I}_\tau, \mathcal{I}_\tau]$, and $\mathbf{b}_\tau = \mathbf{b}[\mathcal{I}_\tau]$. Solve:

$$
(\tilde{K}_\tau + \alpha G_\tau)\,\mathbf{f}_\alpha = \mathbf{b}_\tau.
$$

4. **Solver:** Use **Preconditioned Conjugate Gradient (PCG)** (e.g., `scipy.sparse.linalg.cg`) with $G_\tau$ (sparse Cholesky/LU) or diagonal/block-Jacobi as the preconditioner.
5. **Volume Estimate:**

$$
\hat{m}(\tau) = \mathbf{f}_\alpha^T \mathbf{b}_\tau.
$$

## 6. Hardware, Performance & Forward Solver Guidelines

Target workstation: **AMD Ryzen 9 3950X (16 cores / 32 threads), 64 GB RAM**.

* **Spatial & Temporal Accuracy Requirements:**
  * Use **`P2` or `P3` Lagrange elements** (or equivalent high-order/spectral elements) to match curved boundary elements and keep numerical dispersion low (~4–6 DOFs per wavelength at the $10^{-6}$ spectral cutoff of $\psi_0$).
  * Prefer **energy-conserving / low-dissipation** time integrators (whether explicit or implicit). Any artificial numerical damping breaks the time-reversal symmetry assumed by the Blagoveshchenskii identity and shows up directly in the validation tests below.
  * Reuse solver setup (mass-matrix lumping/inverse, stiffness operator, or cached matrix factorizations) across all $N_{x,s}$ solves since the PDE coefficients are time-independent.
* **Parallelization strategy:**
  * For 2D meshes (~20k–150k DOFs), do **not** MPI-parallelize a single forward solve. Instead, run **8–16 independent single-core workers** (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) via `multiprocessing` or GNU Parallel, each handling a disjoint subset of the $N_{x,s}$ spatial sources.
* **Problem-size guidelines (64 GB RAM, `float64`):**
  * **Prototype / Validation:** $N_{x,s} \approx 80, N_{t,s} \approx 50$ ($N = 4{,}000$; $D \approx 100\text{ MB}$, $\tilde{K} \approx 128\text{ MB}$).
  * **Production 2D:** $N_{x,s} \approx 250, N_{t,s} \approx 80$ ($N = 20{,}000$; $D \approx 1.0\text{ GB}$, $\tilde{K} \approx 3.2\text{ GB}$).

## 7. Mandatory Validation Tests

Run these three checks on a small curved domain (e.g., disk or quarter-annulus, $c \equiv 1$, $N \approx 4{,}000$) before running full inverse experiments:

1. **Discrete Reciprocity Check:**
   Verify $\max_n \|D(:, :, n) - D(:, :, n)^T\|_F / \|D(:, :, n)\|_F \lesssim 10^{-10}$ (or at your linear-solver tolerance). Failure indicates a bug in the curved boundary Jacobian, coupling matrix $C$, or boundary conditions.
2. **Blagoveshchenskii Identity Check:**
   Pick two random control vectors $\mathbf{f}, \mathbf{h} \in \mathbb{R}^N$. Run the forward solver directly with $f = \sum f_{i,j}\varphi_{i,j}$ and $h = \sum h_{i,j}\varphi_{i,j}$ to obtain $u^f(T, \cdot)$ and $u^h(T, \cdot)$, and verify:

$$
\frac{\left| \mathbf{u}^f(T)^T M_{\Omega} \mathbf{u}^h(T) - \mathbf{f}^T \tilde{K} \mathbf{h} \right|}{\left| \mathbf{u}^f(T)^T M_{\Omega} \mathbf{u}^h(T) \right|} \ll 1.
$$

   This directly measures combined forward-solver + temporal-quadrature accuracy and is a great way to benchmark your different time-stepping schemes against each other.
3. **Symmetry & PSD Check on $\tilde{K}$:**
   Verify that $\|M_{\text{mat}} - M_{\text{mat}}^T\|_F / \|M_{\text{mat}}\|_F \lesssim 10^{-3}$ and that $\lambda_{\min}(\tilde{K}) \ge -\epsilon$ with $\epsilon \ll \alpha$.