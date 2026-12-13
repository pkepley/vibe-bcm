# Higher-Order CG Finite Elements: Technical Explainer & 2D Inhomogeneous Disk Convergence

This document explains the architectural, mathematical, and numerical extensions added to `wave_solver` to support higher-order Continuous Galerkin simplicial elements ($P_p$, $p \ge 2$) alongside a reproducible convergence benchmark on an inhomogeneous 2D disk.

All tables and figures below are reproducible via [`examples/forward/demo_high_order_disk_2d.py`](../examples/forward/demo_high_order_disk_2d.py):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run demo-high-order-disk
```

---

## 1. Why Higher-Order Elements Require More Than Bumping `degree`

Setting `degree=2` or `degree=3` with consistent mass (`mass_lumping=False`) already assembles valid Galerkin matrices $M$ and $K$ in FEniCSx. However, naively increasing `degree` hits five bottlenecks that either stall convergence or waste compute:

1. **Row-sum mass lumping breaks on $P_p$ simplices ($p \ge 2$)**: Row sums $\int_\Omega \phi_i \, dx$ vanish at vertices for 2D $P_2$ triangles and become negative on 3D $P_2$ tetrahedra and higher-order simplices. `WaveSolver` guards against this and uses the consistent mass matrix $M$ for all $p \ge 2$.
2. **Temporal accuracy bottleneck**: Spatial $L^2$ error decays as $O(h^{p+1})$ ($O(h^3)$ for $P_2$, $O(h^4)$ for $P_3$), while Newmark-$(\beta, \gamma)$ is capped at $O(\Delta t^2)$. Matching spatial accuracy with a 2nd-order integrator forces $\Delta t \sim h^{(p+1)/2}$, eroding high-order efficiency.
3. **Geometric boundary crime on curved domains**: Straight-sided (order-1) triangular/tetrahedral meshes approximate curved boundaries to $O(h^2)$, capping $P_2$/$P_3$ $L^2$ convergence at $O(h^2)$ whenever physical boundary conditions live on the true curve. Even worse, on curved order-3 Gmsh triangles, default interior node placement can violate the Lenoir/Bernardi derivative bound $|D^3 F_K| = O(h^3)$ and degrade $P_3$ convergence unless transfinite blending is applied.
4. **Basis conditioning & linear solver overhead**: Equispaced Lagrange nodes suffer from Runge oscillations and worsening condition numbers for $p \ge 3$; meanwhile, solving $M$ with full Cholesky or BoomerAMG wastes setup time as bandwidth grows with $p$.
5. **High-order visualization**: Downsampling $P_p$ fields to CG1 vertices throws away intra-element structure on coarse high-order meshes, and straight-triangle triangulation code breaks on curved meshes (`mesh_order >= 2`).

---

## 2. What Was Added & How Each Piece Works

### 2.1 Higher-Order Time Integrators ([`config.py`](../src/wave_solver/config.py), [`solver.py`](../src/wave_solver/solver.py))

All new integrators live on `TimeStepperConfig` alongside the existing 2nd-order Newmark schemes:

| Method | Factory | Order | Stages | Stability | Discrete Energy ($F=f=0$) | Linear Systems per Step |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Newmark CN** | `average_acceleration` | 2 | 1 | Unconditional | Exact ($\sim 10^{-15}$) | 1 real SPD ($A$) |
| **Yoshida 4** | `yoshida4` | 4 | 3 | Unconditional | Exact ($\sim 10^{-15}$) | 3 solves, **2 unique** real SPD $A_k$ |
| **Suzuki 4** | `suzuki4` | 4 | 5 | Unconditional | Exact ($\sim 10^{-15}$) | 5 solves, **2 unique** real SPD $A_k$ |
| **Yoshida 6** | `yoshida6` | 6 | 7 | Unconditional | Exact ($\sim 10^{-15}$) | 7 solves, **4 unique** real SPD $A_k$ |
| **Explicit RK4** | `rk4` | 4 | 4 | $\Delta t < \frac{2\sqrt{2}}{\sqrt{\lambda_{\max}}}$ | Bounded (small $O(\Delta t^5)$ drift) | 4 solves with $M$ (2 RHS assemblies) |

#### Why Symmetric Composition of Crank–Nicolson?
Crank–Nicolson ($\beta = 1/4, \gamma = 1/2$) on the acceleration-form wave system is **time-reversible (symmetric)** and **unitary** on the imaginary axis ($|R(i \omega h)| = 1$ for *both* positive and negative $h$). Composing $s$ CN substeps with symmetric weights $(w_1, \dots, w_s)$ summing to $1$ automatically yields:
- **Unconditional stability** regardless of negative intermediate weights $w_j < 0$.
- **Strictly real symmetric positive definite (SPD)** stage matrices $A_k = M + \tfrac{1}{4}(w_k \Delta t)^2 K$, because $A_k$ depends only on $w_k^2 > 0$. This avoids the complex or $2n \times 2n$ non-symmetric block systems of implicit Gauss–Legendre Runge–Kutta while keeping **exact discrete energy conservation**.
- **Full order on time-dependent $F(t,x)$ and $f(t,x)$**, since each substep maintains exact consistency $M a + K u = b(t_{\text{sub}})$.
- **Matrix deduplication**: Symmetric weights repeat $|w_j|$, so `yoshida4` and `suzuki4` assemble/factorize only **2** distinct matrices, and `yoshida6` only **4**.

**Practical note on `suzuki4` vs. `yoshida4`**:
- `yoshida4` has a negative middle step ($w_1 \approx 1.3512, w_2 \approx -1.7024$), so intermediate times briefly step outside $[t_n, t_{n+1}]$ ($c_k \in [-0.351, 1.351]$).
- `suzuki4` ($s = 1/(4 - 4^{1/3}) \approx 0.4145$, weights $(s, s, 1-4s, s, s)$) keeps **every intermediate evaluation strictly inside $[t_n, t_{n+1}]$** ($c_k \in [0.171, 0.829]$) and has a **~20–60× smaller error constant** than `yoshida4`, making it an ideal default 4th-order implicit stepper for $P_2$/$P_3$.

#### Explicit RK4 Optimization
`rk4` integrates the first-order system $\dot{u} = v$, $M\dot{v} = b(t) - K u$. Stage 1 reuses $b(t_n)$ from the previous step's Stage 4, and Stages 2–3 share $b(t_n + \Delta t / 2)$, cutting RHS assembly from 4× to **2× per step**. Its imaginary-axis stability limit is $2\sqrt{2}$ ($\sqrt{2}\times$ larger than central difference), reflected directly in `solver.dt_crit`.

---

### 2.2 Well-Conditioned High-Order Basis (`gll_warped`) ([`sources.py`](../src/wave_solver/sources.py))

`create_lagrange_space(mesh, degree, lagrange_variant="auto")` builds the CG space using:
- `equispaced` for $p \le 2$ (identical to GLL nodes), and
- `basix.LagrangeVariant.gll_warped` for $p \ge 3$ (Warburton / Gauss–Lobatto–Legendre warped simplex nodes), preventing Runge oscillations and poor matrix conditioning at high $p$.

---

### 2.3 Isoparametric Curved Gmsh Meshes & Gordon–Hall Transfinite Blending ([`meshing.py`](../src/wave_solver/meshing.py))

All Gmsh mesh builders (`create_adapted_gmsh_mesh`, `create_adapted_disk_2d`, `create_adapted_ball_3d`, `create_adapted_rectangle_2d`, `create_adapted_box_3d`) now accept `mesh_order: int = 1` and `high_order_optimize: int = 2`:
- When `mesh_order > 1`, Gmsh elevates the mesh (`setOrder(mesh_order)`) and optimizes curved elements (`HighOrderOptimize`).
- **Curved 2D cubic (`mesh_order == 3`) interior node fix**: Gmsh's OCC surface mesher places the interior bubble node (local node 9) of curved boundary triangles using CAD surface parameters rather than transfinite blending, which violates the Lenoir/Bernardi bound $|D^3 F_K| = O(h^3)$ and degrades $P_3$ $H^1$ convergence from $O(h^3)$ to $\sim O(h^{2.3})$. For 2D order-3 meshes, `create_adapted_gmsh_mesh` places each triangle's interior node via exact **Gordon–Hall transfinite blending**:
  $$x_9 = \frac{1}{4}\sum_{e=3}^{8} x_e - \frac{1}{6}\sum_{v=0}^{2} x_v,$$
  which leaves straight interior triangles untouched (exact barycenter) while restoring full **$O(h^4)$ $L^2$** and **$O(h^3)$ $H^1$** convergence on curved boundaries.
- `compute_cell_sizes` and `compute_cell_midpoints` safely slice the first `tdim + 1` corner vertices on curved meshes; `CFLDiagnostics` adds `degree` and $p^2$-scaled CFL properties (`p_scaled_local_cfl`, `p_scaled_cfl_max`); and `estimate_critical_dt` adds a relative convergence tolerance (`tol=1e-4`, default `n_iter=80`).

---

### 2.4 Linear Solver, Quadrature & Assembly Improvements ([`solver.py`](../src/wave_solver/solver.py))

- **Single FFCx compilation for stage matrices**: The stiffness weight $\alpha$ in $A(\alpha) = M + \alpha K$ is wrapped in a `fem.Constant`, so FFCx compiles the C kernel once and reuses it across all composition stages and step sizes.
- **Smart mass matrix solver (`mass_solver="auto"`)**:
  - For implicit schemes (`newmark` $\beta > 0$, `yoshida4`, `suzuki4`, `yoshida6`), $M^{-1}$ is only needed once at $t = 0$ for $a_0$ (and skipped altogether when $b(0) - K u_0 = 0$). In `"auto"` mode, `WaveSolver` uses lightweight ICC/Jacobi-preconditioned CG (`rtol=1e-13, atol=1e-15`) instead of factorizing $M$ with MUMPS or setting up BoomerAMG.
  - For explicit schemes with `linear_solver="direct"`, `M` is solved every step (1–4×), so `"auto"` keeps pre-factorized Cholesky.
- **High-order CG tuning**: Tightens KSP tolerances (`rtol=1e-13, atol=1e-15`) for `degree >= 2` and configures BoomerAMG strong threshold `0.5` for 3D $p \ge 2$ runs.
- **Optional `quadrature_degree`**: Override on `SolverConfig` so non-polynomial $c(x)$, $F(t,x)$, and $f(t,x)$ avoid under-integration at high $p$.

---

### 2.5 High-Order & Curved 2D Visualization ([`visualization.py`](../src/wave_solver/visualization.py))

- **Vectorized sub-triangulation (`subdivide: int | None = None`)**: For $p \ge 2$ or curved meshes (`mesh_order >= 2`), each triangle is subdivided into $m^2$ sub-triangles ($m = \max(p, \text{mesh\_order})$ by default). Both the coordinate map and FE basis are tabulated once on the reference triangle, so rendering curved boundaries and intra-element $P_p$ fields reduces to a single vectorized matrix multiply per frame.
- **Curved element overlays**: `show_mesh=True` draws deduplicated curved element edges (`LineCollection` sampled at $m+1$ points per edge) rather than internal sub-triangle lines.
- **Auto-inferred space & diagnostics fix**: `plot_snapshots_grid_2d`, `animate_2d`, and `plot_spacetime_1d` now infer `(degree, lagrange_variant)` from `history.metadata` when `V=None`; `plot_adaptive_mesh_diagnostics` slices `geom_dofmap[:, :3]` to support curved meshes.

---

## 3. Demo: 2D Inhomogeneous Disk Convergence Study

### Problem Setup
- **Domain**: Unit disk $\Omega = \{x^2 + y^2 \le 1\}$, meshed with variable-$c$ CFL-adapted Gmsh triangles (`create_adapted_disk_2d`).
- **Inhomogeneous wave speed** (off-center slow acoustic inclusion, $c \in [0.85, 1.40]$):
  $$c(x, y) = 1.4 - 0.55 \exp\!\left(-\frac{(x - 0.25)^2 + (y + 0.15)^2}{2 \cdot 0.35^2}\right).$$
- **Exact solution** (smooth, non-radial, with exact $\partial_r u = 0$ identically on the true unit circle $r = 1$):
  $$u(t, x, y) = \cos(2.2 t + 0.3)\Big[\cos(\pi r^2) + 0.45\,(1 - r^2)^2 (x - 0.6 y)\Big], \qquad r^2 = x^2 + y^2.$$
- **Physical boundary condition**: Homogeneous Neumann **$f = 0$** imposed on $\partial \Omega_h$ (rather than evaluating an artificial polygonal flux). This directly tests how geometric boundary accuracy impacts PDE convergence.

### Experiment 1: Spatial Convergence & Accuracy per DOF ($t_{\text{end}} = 0.25$)

![2D Inhomogeneous Disk Convergence](../outputs/high_order_disk_convergence.png)

| Discretization | `h_scale` | Mean $h$ | Global DOFs | Disk Area Error | $L^2$ Error | $H^1$ Semi-Error | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **P1** (order-1 mesh, CN) | 0.320 | 0.1922 | 39 | `9.11e-02` | `2.615e-01` | `1.626e+00` | 0.047 |
| | 0.160 | 0.1057 | 120 | `2.45e-02` | `9.197e-02` | `9.833e-01` | 0.047 |
| | 0.080 | 0.0545 | 423 | `6.36e-03` | `2.598e-02` | `5.303e-01` | 0.092 |
| | 0.040 | 0.0276 | 1,598 | `1.59e-03` | `6.442e-03` | `2.648e-01` | 0.430 |
| *Observed EOC (P1)* | | | | | **`[1.75, 1.91, 2.05]`** | **`[0.84, 0.93, 1.02]`** | |
| **P2 (straight order-1 mesh)**, Suzuki4 | 0.360 | 0.2310 | 96 | `1.21e-01` | `2.102e-01` | `1.171e+00` | 0.046 |
| | 0.180 | 0.1157 | 375 | `3.05e-02` | `5.290e-02` | `3.000e-01` | 0.068 |
| | 0.090 | 0.0603 | 1,338 | `7.95e-03` | `1.376e-02` | `8.452e-02` | 0.217 |
| | 0.045 | 0.0310 | 4,983 | `1.99e-03` | `3.433e-03` | `2.105e-02` | 1.297 |
| *Observed EOC (P2 straight)* | | | | | **`[1.99, 2.06, 2.09]`** *(stalled!)* | **`[1.97, 1.94, 2.09]`** | |
| **P2 (curved order-2 mesh)**, Suzuki4 | 0.360 | 0.2310 | 96 | `3.56e-04` | `5.375e-02` | `8.837e-01` | 0.046 |
| | 0.180 | 0.1157 | 375 | `2.23e-05` | `6.312e-03` | `2.105e-01` | 0.069 |
| | 0.090 | 0.0603 | 1,338 | `1.51e-06` | `9.137e-04` | `5.631e-02` | 0.227 |
| | 0.045 | 0.0310 | 4,983 | `9.45e-08` | **`1.171e-04`** | `1.438e-02` | 1.392 |
| *Observed EOC (P2 curved)* | | | | | **`[3.10, 2.96, 3.09]`** | **`[2.07, 2.02, 2.05]`** | |
| **P3 `gll_warped` (curved order-3)**, Yoshida6 | 0.440 | 0.2628 | 157 | `1.01e-04` | `1.453e-02` | `2.863e-01` | 0.051 |
| | 0.220 | 0.1423 | 541 | `7.74e-06` | `7.796e-04` | `3.187e-02` | 0.090 |
| | 0.110 | 0.0734 | 2,008 | `4.86e-07` | **`5.954e-05`** | **`4.462e-03`** | 0.369 |
| *Observed EOC (P3 curved)* | | | | | **`[4.77, 3.88]`** | **`[3.58, 2.97]`** | |

**Key Takeaways**:
- **Polygonal boundary stall**: P2 on a straight-sided order-1 mesh stalls at $O(h^2)$ (`L2 EOC ~ 2.09`) — worse *per DOF* than P1 — because the polygonal chords do not lie on $r = 1$. Switching to `mesh_order=2` at the **exact same 4,983 DOFs** cuts area error by **21,000×** and $L^2$ error by **29×** (`3.43e-3` $\to$ `1.17e-4`), recovering exact $O(h^3)$ convergence.
- **High-order efficiency**: Curved **P3** (`gll_warped`, `mesh_order=3`) reaches `7.80e-4` $L^2$ error with only **541 DOFs in 0.090s** — **8.3× more accurate than P1** at 1,598 DOFs (0.430s). At 2,008 DOFs (0.369s), curved P3 hits **`5.95e-5`** (**108× lower error than P1** at comparable DOFs).

---

### Experiment 2: Pure Temporal Order & Energy Conservation on the Curved Disk ($t_{\text{end}} = 0.4$)

Measured on a fixed curved order-2 P2 inhomogeneous disk against a fine-$\Delta t$ semi-discrete reference (`yoshida6`, 160 steps), plus free-wave energy conservation ($F = 0, f = 0$, $t \in [0, 1]$):

![Temporal Order and Energy Conservation](../outputs/high_order_disk_temporal_and_energy.png)

| Integrator | $\Delta t$ Sequence | $L^2$ Temporal Errors | Observed Rates | Free-Wave Energy Drift |
| :--- | :--- | :--- | :--- | ---: |
| **CN (Newmark $\beta=1/4$)** | `0.1, 0.05, 0.025, 0.0125` | `2.57e-2, 1.56e-2, 4.60e-3, 1.26e-3` | `[0.73, 1.76, 1.87]` | `2.42e-15` |
| **Yoshida 4** (3-stage) | `0.1, 0.05, 0.025, 0.0125` | `2.34e-2, 1.02e-2, 1.37e-3, 1.25e-4` | `[1.19, 2.90, 3.46]` | `2.23e-15` |
| **Suzuki 4** (5-stage) | `0.1, 0.05, 0.025, 0.0125` | `3.52e-3, 3.93e-4, 3.01e-5, 1.98e-6` | **`[3.16, 3.71, 3.92]`** | `2.42e-15` |
| **RK4** (explicit) | `0.01, 0.005, 0.0025` | `6.41e-6, 4.24e-7, 2.76e-8` | **`[3.92, 3.94]`** | *(explicit)* |
| **Yoshida 6** (7-stage) | `0.1, 0.05, 0.025, 0.0125` | `6.60e-3, 6.70e-4, 2.84e-5, 6.29e-7` | **`[3.30, 4.56, 5.50]`** | `1.67e-15` |
| **Newmark $\beta=1/2$** | `dt = 0.02` (energy only) | — | — | `3.94e-03` |

Notice that at $\Delta t = 0.0125$, `Suzuki4` achieves **`1.98e-6`** (**636× lower temporal error than CN** and **63× lower than Yoshida4**), while all three CN compositions conserve discrete energy to **`~2e-15`**.

---

### Experiment 3: High-Order Curved Rendering & Pointwise Boundary Error Elimination

![Curved Disk High-Order Fields and Boundary Error](../outputs/high_order_disk_fields.png)

- **Top row**: Off-center slow acoustic inclusion $c(x,y)$ and coarse curved P3 solution rendered via reference-triangle sub-triangulation (`subdivide=4`) with curved element edges overlaid (`show_mesh=True`).
- **Bottom row** (shared color scale): Pointwise $|u_h - u_{\text{exact}}|$ for P2 on a straight-sided order-1 mesh (`L2 = 8.20e-2`, bright error ring concentrated along every polygonal boundary chord) vs. an isoparametric order-2 mesh (`L2 = 1.48e-2`, boundary error ring eliminated).
