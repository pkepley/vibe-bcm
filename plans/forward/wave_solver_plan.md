# Implementation Plan: General-Purpose FEniCSx Wave Equation Solver

## Goal Description

Implement a general-purpose, dimension- and geometry-agnostic finite element solver for the scalar time-dependent wave equation in divergence form using **FEniCSx (`dolfinx`)**, as specified in [WAVE.md](file:///home/publius/projects/vibe-bcm/guidance/forward/WAVE.md):

$$
\begin{aligned}
\partial_{tt} u(t, x) &= \nabla \cdot \big(c(x)^2 \nabla u(t, x)\big) + F(t, x) && \text{in } (0, T) \times \Omega, \\
c(x)^2 \partial_\nu u(t, x) &= f(t, x) && \text{on } (0, T) \times \partial\Omega, \\
u(0, x) &= u_0(x), \qquad \partial_t u(0, x) = v_0(x) && \text{in } \Omega.
\end{aligned}
$$

Key capabilities:
- **Spatial discretization**: Standard Galerkin Continuous Galerkin (CG) FEM on simplicial meshes (1D intervals, 2D triangles, 3D tetrahedra), defaulting to degree $p = 1$ (CG1) and configurable for higher degrees.
- **Temporal discretization**: Unified **Newmark-$(\beta, \gamma)$** time integrator in acceleration form supporting:
  - Implicit unconditionally stable 2nd-order schemes ($\gamma = 1/2$, $\beta = 1/2$ and $\beta = 1/4$ average acceleration / Crank-Nicolson) with exact or lumped mass matrices and one-time PETSc factorization.
  - Explicit 2nd-order central difference / leapfrog ($\gamma = 1/2$, $\beta = 0$) with a purely diagonal, solve-free fast path when mass lumping is enabled (or pre-factorized exact mass).
- **Adaptive meshing & CFL diagnostics**: Variable-$c(x)$ adaptive mesh generation ($h(x) \propto c(x)$) via Gmsh (2D/3D) and equidistribution (1D), plus dimension-agnostic local CFL inspection and matrix-free critical time step ($\Delta t_{\text{crit}}$) estimation.
- **Method of Manufactured Solutions (MMS) verification**: Automated symbolic computation of $(F, f, u_0, v_0)$ from analytical $u_{\text{exact}}(t, x)$ and $c(x)$ using UFL differentiation (`ufl.grad`, `ufl.div`, `ufl.FacetNormal`), verifying machine-precision polynomial exactness and $O(h^2)/O(\Delta t^2)$ convergence across 1D, 2D, and 3D.
- **ParaView-free visualization**: Headless Matplotlib plots & GIF animations for 1D, 2D unstructured meshes, and 3D slices, plus an optional PyVista 3D renderer.

---

## User Review Required

> [!IMPORTANT]
> **Installing Pixi**: `pixi` is not currently installed on this machine. Approving this plan authorizes installing the `pixi` CLI into `~/.pixi/bin` (standard user-local install) and creating a project-local `.pixi/` conda-forge environment containing `fenics-dolfinx`, `mpich`, `petsc4py`, `python-gmsh`, `numpy`, `scipy`, `matplotlib`, `pillow`, and `pytest` (plus an optional `viz3d` feature for `pyvista`). Existing `.envrc` and `.python-version` files will be left untouched unless you ask to integrate Pixi with `direnv`.

> [!NOTE]
> **Mass Lumping Behavior Across Time-Stepping Regimes**:
> - For **CG1 simplices** (1D/2D/3D), row-sum mass lumping yields a strictly positive diagonal matrix $(M_L)_{ii} = \int_\Omega \phi_i \, dx$ that preserves $O(h^2)$ $L^2$ spatial accuracy.
> - With **implicit Newmark** ($\beta > 0$, e.g., $\beta = 1/2$ or $\beta = 1/4$), the effective system matrix $A = M_L + \beta \Delta t^2 K$ remains sparse (not diagonal), so we assemble and factorize $A$ once before time stepping (for fixed $\Delta t$).
> - With **explicit Newmark** ($\beta = 0$), mass lumping eliminates the linear solve completely ($O(N)$ per step), subject to the CFL condition $\Delta t \le \Delta t_{\text{crit}}$.
> - For **CG degree $p \ge 2$ on simplices**, standard row-sum lumping produces zero/negative diagonal entries and will raise an explicit `ValueError` with an explanation rather than failing silently.

---

## Architecture & Mathematical Formulation

### System Architecture

```mermaid
flowchart TD
    Config["config.py\n(TimeStepperConfig, SolverConfig)"] --> Solver
    Sources["sources.py\n(c(x), u0, v0, F(t,x), f(t,x)\nCallables & UFL expressions)"] --> Solver
    Meshing["meshing.py\n(Gmsh h(x) ~ c(x) adaptive meshes,\n1D/2D/3D helpers, CFL & dt_crit)"] --> Solver
    Solver["solver.py\n(WaveSolver: Newmark-(beta, gamma)\nExact & Lumped Mass, PETSc KSP / Diagonal)"] --> History["SolutionHistory\n(snapshots, times, energies)"]
    Solver --> MMS["mms.py\n(Automated UFL Manufactured Solutions\n& L2/H1 convergence rates)"]
    History --> Viz["visualization.py\n(Matplotlib 1D/2D/3D-slice & GIF,\noptional PyVista 3D)"]
    Meshing --> Viz
```

### Weak Form and Semi-Discrete System

Multiplying $\partial_{tt} u - \nabla \cdot (c^2 \nabla u) = F$ by $w \in V_h \subset H^1(\Omega)$ and integrating by parts using $c^2 \partial_\nu u = f$ on $\partial\Omega$:

$$
\int_\Omega \ddot{u}(t) w \, dx + \int_\Omega c(x)^2 \nabla u(t) \cdot \nabla w \, dx
= \int_\Omega F(t, x) w \, dx + \int_{\partial\Omega} f(t, x) w \, ds.
$$

In matrix form: $M \ddot{\mathbf{u}}(t) + K \mathbf{u}(t) = \mathbf{b}(t)$, where:
- $M_{ij} = \int_\Omega \phi_j \phi_i \, dx$ (exact) or $(M_L)_{ii} = \int_\Omega \phi_i \, dx$ (row-sum lumped for CG1 simplices).
- $K_{ij} = \int_\Omega c(x)^2 \nabla \phi_j \cdot \nabla \phi_i \, dx$.
- $b_i(t) = \int_\Omega F(t, x) \phi_i \, dx + \int_{\partial\Omega} f(t, x) \phi_i \, ds$ (supporting either full-boundary $f$ or subdomain-tagged Neumann sources via `facet_tags`).

### Newmark-$(\beta, \gamma)$ Time-Stepping Algorithm (Acceleration Form)

1. **Initialization ($t = 0$)**:
   - Project/interpolate $u_0, v_0 \in V_h$.
   - Compute consistent initial acceleration by solving $M \mathbf{a}_0 = \mathbf{b}(0) - K \mathbf{u}_0$ (diagonal division if lumped, else pre-factorized $M$).
2. **Pre-loop setup (for constant $\Delta t$)**:
   - If $\beta = 0$ and `mass_lumping=True`: store reciprocal diagonal vector $\mathbf{m}_L^{-1}$ (no linear solver needed).
   - Otherwise: assemble constant SPD matrix $A = M + \beta \Delta t^2 K$ once (using exact $M$ or adding diagonal $\mathbf{m}_L$ to $\beta \Delta t^2 K$) and initialize a reusable PETSc `KSP` (defaulting to direct `preonly` + `cholesky`/`lu` for 1D/2D and small 3D, with configurable iterative `cg` + `hypre`/`gamg` for large 3D meshes).
3. **Time step ($t_n \to t_{n+1} = t_n + \Delta t$)**:
   $$
   \begin{aligned}
   \tilde{\mathbf{u}}_{n+1} &= \mathbf{u}_n + \Delta t \, \mathbf{v}_n + \Delta t^2 \left(\tfrac{1}{2} - \beta\right) \mathbf{a}_n, \\
   \tilde{\mathbf{v}}_{n+1} &= \mathbf{v}_n + \Delta t \, (1 - \gamma) \mathbf{a}_n, \\
   \mathbf{r}_{n+1} &= \mathbf{b}(t_{n+1}) - K \tilde{\mathbf{u}}_{n+1}, \\
   A \mathbf{a}_{n+1} &= \mathbf{r}_{n+1} \qquad (\text{or } \mathbf{a}_{n+1} = \mathbf{m}_L^{-1} \odot \mathbf{r}_{n+1} \text{ if } \beta=0 \text{ & lumped}), \\
   \mathbf{u}_{n+1} &= \tilde{\mathbf{u}}_{n+1} + \beta \Delta t^2 \mathbf{a}_{n+1}, \\
   \mathbf{v}_{n+1} &= \tilde{\mathbf{v}}_{n+1} + \gamma \Delta t \, \mathbf{a}_{n+1}.
   \end{aligned}
   $$
4. **Discrete energy diagnostic** (for $F=0, f=0$ validation):
   $$
   E_h(t_n) = \frac{1}{2} \mathbf{v}_n^T M \mathbf{v}_n + \frac{1}{2} \mathbf{u}_n^T K \mathbf{u}_n.
   $$

---

## Proposed Changes

### 1. Project & Environment Configuration

#### [NEW] [pyproject.toml](file:///home/publius/projects/vibe-bcm/pyproject.toml)
Unified Python package metadata (`wave-solver`, `src/` layout) and `[tool.pixi.*]` configuration:
- Channels: `conda-forge`
- Core dependencies: `python >=3.11,<3.14`, `fenics-dolfinx >=0.9`, `mpich`, `petsc4py`, `python-gmsh`, `numpy`, `scipy`, `matplotlib`, `pillow`, `pytest`.
- Optional feature `viz3d`: `pyvista` (so users can run `pixi run -e viz3d ...` for 3D PyVista rendering without bloating the base install).
- Convenient Pixi tasks: `test`, `demo`, `lint`.

---

### 2. Core Wave Solver Package (`src/wave_solver/`)

#### [NEW] [__init__.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/__init__.py)
Public exports for `WaveSolver`, `SolverConfig`, `TimeStepperConfig`, `SolutionHistory`, meshing/CFL utilities, MMS helpers, and visualization functions.

#### [NEW] [config.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/config.py)
Typed configuration dataclasses:
- `TimeStepperConfig(beta: float = 0.25, gamma: float = 0.5, dt: float = 0.01, t_end: float = 1.0)` with convenience classmethods:
  - `TimeStepperConfig.newmark_half(dt, t_end)` ($\beta = 1/2, \gamma = 1/2$ — matches `WAVE.md`'s $\beta = 1/2$)
  - `TimeStepperConfig.average_acceleration(dt, t_end)` ($\beta = 1/4, \gamma = 1/2$ — Crank-Nicolson / trapezoidal)
  - `TimeStepperConfig.central_difference(dt, t_end)` ($\beta = 0, \gamma = 1/2$ — explicit leapfrog)
- `SolverConfig(degree: int = 1, mass_lumping: bool = False, linear_solver: str = "direct", petsc_options: dict | None = None, record_every: int = 1, record_velocity: bool = False, compute_energy: bool = False, check_cfl: bool = True)`.
- `SolutionHistory`: stores `times`, `u_snapshots` (numpy vertex/DOF arrays), optional `v_snapshots`, optional `energies`, and wall-clock timing metadata (`setup_time`, `solve_time`, `n_steps`).

#### [NEW] [sources.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/sources.py)
Flexible representation of PDE coefficients and forcing data that stays dimension-agnostic and avoids JIT recompilation inside the time loop:
- `UFLTimeExpression`: wraps a factory `(t_const: fem.Constant, x: ufl.SpatialCoordinate, n: ufl.FacetNormal) -> ufl.Expr` so $t$ is updated in-place via `t_const.value = t_next` with zero interpolation error at quadrature points.
- `CallableTimeSource`: wraps a Python function `func(t: float, x: np.ndarray) -> np.ndarray` and interpolates it into a cached `dolfinx.fem.Function` (on $V_h$ or optional higher-order quadrature/CG space) at each step.
- `BoundarySource`: supports either a single source on all of $\partial\Omega$ (`ufl.ds`) OR a mapping `dict[int, Source]` combined with `facet_tags` (`ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)`).
- `WaveProblem`: bundles `mesh`, `c` (scalar, callable, `fem.Function`, or UFL expression), `u0`, `v0`, `F` (interior source, default `0`), `f` (Neumann boundary source, default `0`), and optional `facet_tags`.

#### [NEW] [meshing.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/meshing.py)
Dimension-agnostic mesh generation, variable-$c(x)$ adaptation, and CFL diagnostics:
- **DOLFINx 0.9 / 0.10 compatibility layer** for `dolfinx.io.gmsh` vs `dolfinx.io.gmshio` (`model_to_mesh` returning `MeshData` vs 3-tuple).
- **Variable-$c$ adaptive meshing ($h(x) \propto c(x)$)**:
  - `create_adapted_mesh_1d(a, b, c_func, h_scale, h_min, h_max)`: builds a 1D interval mesh with nodes equidistributed by $\int_a^x \frac{d\xi}{c(\xi)}$ so $h_K / c_K \approx \text{const}$.
  - `create_adapted_gmsh_mesh(geometry_fn, c_func, gdim, h_scale, h_min, h_max, comm)`: general Gmsh builder using `gmsh.model.mesh.setSizeCallback` with `MeshSizeExtendFromBoundary=0`, `MeshSizeFromPoints=0`, `MeshSizeFromCurvature=0` so interior & boundary triangles/tetrahedra strictly satisfy $h(x) = \operatorname{clip}(h_{\text{scale}} \cdot c(x), h_{\min}, h_{\max})$.
  - Built-in geometry convenience wrappers: `create_adapted_rectangle_2d`, `create_adapted_disk_2d`, `create_adapted_box_3d`, `create_adapted_ball_3d`.
  - Standard uniform simplex helpers: `create_uniform_mesh(dim, n, bounds)` wrapping DOLFINx's built-in interval/triangle/tetrahedron meshes.
- **CFL & stability diagnostics**:
  - `compute_cell_sizes(mesh)`: dimension-agnostic local mesh size $h_K$ (exact edge length in 1D; inradius $2A/P$ or minimum altitude in 2D; inscribed diameter $6V/\sum A_{\text{face}}$ in 3D).
  - `compute_cfl_diagnostics(mesh, c, dt)`: returns `CFLDiagnostics` dataclass with `local_cfl` per cell, `cfl_min`, `cfl_max`, `cfl_mean`, `uniformity_ratio = cfl_max / cfl_min`, and `recommended_dt`.
  - `estimate_critical_dt(M_op, K_mat, n_iter=60)`: matrix-free power iteration estimating $\lambda_{\max}(M^{-1} K)$ and returning $\Delta t_{\text{crit}} = 2 / \sqrt{\lambda_{\max}}$ for any unstructured 1D/2D/3D mesh and mass matrix choice.

#### [NEW] [solver.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/solver.py)
Main `WaveSolver` class:
```python
class WaveSolver:
    def __init__(
        self,
        problem: WaveProblem,
        time_config: TimeStepperConfig,
        solver_config: SolverConfig | None = None,
    ) -> None: ...

    def assemble(self) -> None:
        """Assemble M (or lumped diagonal m_L), K, RHS form, and pre-factorize A = M + beta*dt^2*K."""

    def solve(
        self,
        callback: Callable[[int, float, fem.Function, fem.Function], None] | None = None,
    ) -> SolutionHistory:
        """Run Newmark-(beta, gamma) from t=0 to t_end and return SolutionHistory."""

    def compute_energy(self, u_vec: PETSc.Vec, v_vec: PETSc.Vec) -> float:
        """Compute discrete energy 0.5 * (v^T M v + u^T K u)."""
```
Implementation details:
- **MPI-safe & version-safe PETSc assembly**: uses `dolfinx.fem.petsc.assemble_matrix` and `assemble_vector` with ghost updates (`scatter_reverse(ADD)` / `scatter_forward()`). Uses `Function(V).x.petsc_vec.duplicate()` for creating compatible PETSc vectors cleanly across DOLFINx 0.9 and 0.10.
- **Row-sum lumped mass**: assembled via the linear form `fem.form(ufl.TestFunction(V) * ufl.dx)` — exact partition-of-unity row sum for CG1 simplices in 1D/2D/3D, strictly positive, no sparse mass matrix allocation needed!
- **Matrix construction for $A = M + \beta \Delta t^2 K$**:
  - Exact mass, $\beta > 0$: assemble combined UFL bilinear form `(u * w + beta * dt**2 * c**2 * dot(grad(u), grad(w))) * dx` directly in one pass!
  - Lumped mass, $\beta > 0$: assemble `beta * dt**2 * c**2 * dot(grad(u), grad(w)) * dx` and add lumped diagonal vector `m_L` via `A.setDiagonal(m_L_vec, addv=PETSc.InsertMode.ADD_VALUES)`.
  - Explicit ($\beta = 0$) + lumped mass: skip building `A` and `KSP` altogether; precompute `inv_m_L = 1.0 / m_L` and execute `a_next = inv_m_L * (b(t_{n+1}) - K @ u_tilde)` via pure PETSc `Vec.pointwiseMult`!
- **CFL safety guard**: when $\beta < 1/4$ (conditionally stable) and `check_cfl=True`, estimates $\Delta t_{\text{crit}}$ via power iteration and emits a clear warning if $\Delta t > 0.99 \, \Delta t_{\text{crit}}$.
- **Consistent `u`, `v`, `a` state access**: exposes final `dolfinx.fem.Function` objects (`self.u`, `self.v`, `self.a`) for direct error evaluation (`fem.assemble_scalar`) and visualization.

#### [NEW] [mms.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/mms.py)
Automated Method of Manufactured Solutions toolkit:
- `ManufacturedSolution`: accepts:
  - `u_expr(t, x)` (analytical UFL expression using `t: fem.Constant`, `x: ufl.SpatialCoordinate`)
  - `u_t_expr(t, x)` and `u_tt_expr(t, x)` (or automatically differentiated from a SymPy expression `u_sym(t, x, y, z)`!)
  - `c_expr(x)` (analytical UFL or SymPy expression for variable wave speed $c(x)$)
  - Automatically computes:
    - $F(t, x) = u_{tt}(t, x) - \nabla \cdot (c(x)^2 \nabla u(t, x))$ using `ufl.div(c**2 * ufl.grad(u))`
    - $f(t, x) = c(x)^2 \nabla u(t, x) \cdot \nu$ using `ufl.FacetNormal(mesh)`
    - $u_0(x) = u(0, x)$, $v_0(x) = u_t(0, x)$
  - Wait: using UFL `ufl.diff(u, t_const)` or `sympy` for time derivatives means the user only needs to supply ONE expression `u(t, x)` and ONE expression `c(x)`! We'll support `ufl.diff` (or `sympy` if needed, though `ufl.diff(expr, t_var)` works directly in UFL when `t_var = ufl.variable(t_const)` — we'll verify `ufl.diff` with `fem.Constant` during execution and keep explicit derivative override as well!).
- Error computation utilities:
  - `compute_errors(u_num, u_exact_ufl, t_val, degree_raise=3)` computing exact quadrature-integrated $L^2(\Omega)$ error, relative $L^2$ error, and $H^1(\Omega)$ seminorm/norm error on arbitrary meshes/dimensions.
  - `compute_convergence_rates(hs, errors)` returning empirical order $\log(e_k / e_{k+1}) / \log(h_k / h_{k+1})$.

#### [NEW] [visualization.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/visualization.py)
ParaView-free visualization utilities (using Matplotlib `Agg` backend safely in headless environments):
- **2D**:
  - `plot_snapshot_2d(mesh, values, ax=None, show_mesh=False, cmap="RdBu_r", vmin=None, vmax=None, title=None, save_path=None)` using `matplotlib.tri.Triangulation` constructed from `mesh.geometry.x` and `mesh.topology.connectivity(2, 0)`.
  - `plot_snapshots_grid_2d(mesh, history, indices=None, ncols=4, save_path=None)`.
  - `animate_2d(mesh, history, save_path, fps=20, show_mesh=False, cmap="RdBu_r")` writing animated GIF (via Pillow) or MP4.
  - `plot_adaptive_mesh_diagnostics(mesh, c_func, dt, save_path=None)`: 3-panel plot of wave speed $c(x)$, mesh triangulation, and local CFL histogram/heatmap.
- **1D**:
  - `plot_snapshot_1d`, `plot_spacetime_1d` (2D color plot over $(x, t)$), and `animate_1d`.
- **3D**:
  - `evaluate_on_points(mesh, u_func, points)` using `dolfinx.geometry.bb_tree` + `compute_collisions_points` + `compute_colliding_cells`.
  - `plot_slice_3d(mesh, u_func, axis="z", position=0.5, resolution=80, save_path=None)` via Matplotlib `imshow`/`pcolormesh` (zero OpenGL needed).
  - `plot_pyvista_3d(mesh, u_func, save_path=None, ...)` lazy-importing `pyvista` with a helpful message if the optional `viz3d` feature is not installed.

---

### 3. Automated Test Suite (`tests/`)

#### [NEW] [test_mms_2d.py](file:///home/publius/projects/vibe-bcm/tests/test_mms_2d.py)
- **Polynomial exactness test**: $u(t, x, y) = (1 + 0.5 t + 0.25 t^2)(1 + 2x - 3y)$ with constant $c$, inhomogeneous Neumann BC, and non-zero $F, u_0, v_0$ — asserts $L^2$ error $< 10^{-11}$ for all combinations of $\beta \in \{0, 1/4, 1/2\}$ and `mass_lumping` $\in \{\text{False}, \text{True}\}$.
- **2D variable-$c$ convergence study**: smooth non-constant $c(x, y) = 1.0 + 0.4 \sin(\pi x)\cos(\pi y)$ and non-zero Neumann boundary flux on all 4 edges of $[0, 1]^2$; refines $(h, \Delta t)$ together and asserts:
  - $L^2$ convergence rate $\ge 1.85$ (theoretical $2.0$) and $H^1$ rate $\ge 0.90$ (theoretical $1.0$) for:
    - Newmark $\beta = 1/2$ (exact mass & lumped mass)
    - Newmark $\beta = 1/4$ (exact mass & lumped mass)
    - Explicit central difference $\beta = 0$ (lumped mass & exact mass, under CFL)
- **Curved 2D geometry (Gmsh disk)**: verifies MMS accuracy on a circular domain with non-axisymmetric $c(x, y)$ and inhomogeneous Neumann boundary source.

#### [NEW] [test_temporal_and_energy.py](file:///home/publius/projects/vibe-bcm/tests/test_temporal_and_energy.py)
- **Pure temporal order test**: spatially linear exact solution $u(t, x, y) = \cos(2\pi t)(1 + 0.5x + 0.3y)$ (zero spatial error in CG1) refined in $\Delta t$ alone — asserts temporal rate $\in [1.95, 2.05]$ for $\beta \in \{0, 1/4, 1/2\}$.
- **Discrete energy conservation test**: free wave ($F = 0, f = 0$) with smooth $u_0$, non-constant $c(x)$ — verifies bounded/conserved energy over long integration for $\gamma = 1/2$ ($\beta = 1/4, 1/2, 0$).
- **Edge cases & validation**: verifies `ValueError` when requesting row-sum mass lumping on CG2 simplicial meshes, and verifies CFL warning fires when $\beta = 0$ violates $\Delta t_{\text{crit}}$.

#### [NEW] [test_meshing_cfl.py](file:///home/publius/projects/vibe-bcm/tests/test_meshing_cfl.py)
- **Adaptive mesh uniformity**: on a domain with $4\times$ contrast in $c(x)$ (e.g., low-speed inclusion), verifies that `create_adapted_rectangle_2d` and `create_adapted_mesh_1d` achieve significantly lower CFL uniformity ratio ($\max \text{CFL}_K / \min \text{CFL}_K$) than a uniform mesh of comparable DOF count.
- **Power-iteration $\Delta t_{\text{crit}}$ accuracy**: compares `estimate_critical_dt` against exact scipy dense/sparse generalized eigenvalue computation on a small 2D mesh (within 2%) and verifies explicit $\beta=0$ stability at $0.9 \Delta t_{\text{crit}}$ vs instability at $1.15 \Delta t_{\text{crit}}$.
- **MMS accuracy on adaptive Gmsh mesh**: runs solver on an adapted variable-$c$ mesh and checks error against exact solution.

#### [NEW] [test_dimensions.py](file:///home/publius/projects/vibe-bcm/tests/test_dimensions.py)
- **1D interval test**: variable $c(x)$ + inhomogeneous Neumann BC at $x = 0, 1$ — asserts $O(h^2)$ $L^2$ convergence.
- **3D tetrahedral test**: unit cube (`CellType.tetrahedron`) with variable $c(x, y, z)$, non-zero boundary Neumann source, testing both exact and lumped mass with Newmark $\beta = 1/2$ and $\beta = 0$ — asserts accurate recovery of the manufactured solution and convergence across two mesh levels.

#### [NEW] [test_visualization.py](file:///home/publius/projects/vibe-bcm/tests/test_visualization.py)
- Headless smoke tests writing to `tmp_path`:
  - 2D snapshot PNG, 2D multi-panel grid PNG, 2D adaptive mesh diagnostics PNG, and 2D animated GIF.
  - 1D space-time plot PNG.
  - 3D Matplotlib slice PNG.
  - Asserts all output files exist and are non-empty.

---

### 4. Example / Demo Script (`examples/forward/`)

#### [NEW] [demo_boundary_source_2d.py](file:///home/publius/projects/vibe-bcm/examples/forward/demo_boundary_source_2d.py)
End-to-end demonstration tailored to `WAVE.md`:
- Builds a 2D domain with a smoothly varying wave speed $c(x, y)$ (e.g., a slow lens/inclusion with $2.5\times$ speed contrast) using adaptive Gmsh meshing ($h(x) \propto c(x)$).
- Drives the wave from a localized, time-dependent Neumann boundary pulse $f(t, x)$ on one edge (zero initial state $u_0 = v_0 = 0$, $F = 0$).
- Runs and compares timings/solutions across:
  1. Implicit Newmark ($\beta = 1/2$, exact mass)
  2. Implicit Newmark ($\beta = 1/2$, lumped mass)
  3. Implicit Newmark ($\beta = 1/4$, exact mass)
  4. Explicit Central Difference ($\beta = 0$, lumped mass)
- Saves plots and an animated GIF into `outputs/` (gitignored) so you can inspect the wave refracting through the variable-$c$ medium without ParaView.

---

## Verification Plan

### Automated Tests
After setting up Pixi and implementing all modules, run the full test suite and demo:

```bash
# Install dependencies via Pixi
pixi install

# Run full pytest suite
pixi run pytest -v

# Run the 2D boundary-source demo and generate visual outputs
pixi run python examples/forward/demo_boundary_source_2d.py
```

### Manual Verification
1. Inspect the generated figures and animated GIF in `outputs/` from `demo_boundary_source_2d.py`:
   - Confirm the adaptive mesh is visibly finer inside the low-speed region and coarser in the high-speed region, with roughly uniform local CFL.
   - Confirm the wave enters cleanly from the Neumann boundary source, refracts/slows inside the low-$c$ region, and reflects cleanly off the remaining homogeneous Neumann boundaries with no spurious oscillations or blow-up.
2. Review the printed convergence tables and timing benchmarks from pytest and the demo script comparing exact vs. lumped mass and $\beta \in \{0, 1/4, 1/2\}$.
