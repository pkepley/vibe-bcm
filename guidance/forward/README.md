# wave-solver (FEniCSx)

A general-purpose, dimension- and geometry-agnostic finite element solver for the variable-speed scalar wave equation in divergence form, built on **FEniCSx (`dolfinx`)**, **PETSc**, and **Gmsh**.

## Problem Formulation

The solver integrates the initial-boundary value problem on $\Omega \subset \mathbb{R}^d$ ($d \in \{1, 2, 3\}$):

$$
\begin{aligned}
\partial_{tt} u(t, x) &= \nabla \cdot \big(c(x)^2 \nabla u(t, x)\big) + F(t, x) && \text{in } (0, T) \times \Omega, \\
c(x)^2 \partial_\nu u(t, x) &= f(t, x) && \text{on } (0, T) \times \partial\Omega, \\
u(0, x) &= u_0(x), \qquad \partial_t u(0, x) = v_0(x) && \text{in } \Omega,
\end{aligned}
$$

using Continuous Galerkin (CG) simplicial finite elements ($P_p$, $p \ge 1$: intervals / triangles / tetrahedra, with automatic `gll_warped` nodes for $p \ge 3$ and optional isoparametric curved Gmsh meshes) and 2nd-, 4th-, or 6th-order time integration:

- **Implicit Newmark ($\beta = 1/2, \gamma = 1/2$)**: unconditionally stable, 2nd-order accurate (`TimeStepperConfig.newmark_half`).
- **Implicit Average Acceleration / Crank-Nicolson ($\beta = 1/4, \gamma = 1/2$)**: unconditionally stable, 2nd-order accurate, exact discrete energy conservation (`TimeStepperConfig.average_acceleration`).
- **Implicit 4th/6th-Order Composition of Crank-Nicolson**: unconditionally stable, strictly real SPD solves, exact discrete energy conservation — `TimeStepperConfig.yoshida4` (3 stages, 4th-order), `TimeStepperConfig.suzuki4` (5 stages, 4th-order, all substeps strictly inside $[t_n, t_{n+1}]$), and `TimeStepperConfig.yoshida6` (7 stages, 6th-order).
- **Explicit Central Difference / Leapfrog ($\beta = 0, \gamma = 1/2$)**: 2nd-order accurate, CFL-limited, diagonal solve-free fast path when combined with CG1 mass lumping (`TimeStepperConfig.central_difference`).
- **Explicit Classical RK4**: 4th-order accurate, CFL-limited with $\Delta t_{\text{crit}} = 2\sqrt{2}/\sqrt{\lambda_{\max}(M^{-1}K)}$ (`TimeStepperConfig.rk4`).
- **Exact or Lumped Mass**: consistent mass $M$ for all degrees $p \ge 1$ (with lightweight Jacobi/ICC-CG default for one-off or iterative mass solves), and CG1 row-sum lumped mass $M_L = \operatorname{diag}(\int_\Omega \phi_i \, dx)$ for $p = 1$.

---

## Setup

This project uses [Pixi](https://pixi.sh/) with `conda-forge` so FEniCSx, PETSc, MPI, and Gmsh work natively in a self-contained `.pixi/` directory:

```bash
# Install environment (uses ~/.pixi/bin/pixi if not yet on PATH)
pixi install

# Run the full test suite (61 tests across 1D/2D/3D, high-order, MMS, CFL, visualization)
pixi run test

# Run the 2D variable-speed boundary-source demo (writes PNGs & GIF to outputs/)
pixi run demo

# Run the exact vs. lumped mass comparison demo (writes comparison PNGs & GIF to outputs/)
pixi run demo-mass-lumping

# Run the higher-order 2D curved disk convergence demo (writes PNGs to outputs/)
pixi run demo-high-order-disk

# Run the exact-mass explicit vs. implicit benchmark (writes PNGs to outputs/)
pixi run demo-exact-mass
```

For optional 3D PyVista rendering (`plot_pyvista_3d`), use the `viz3d` environment:

```bash
pixi run -e viz3d python your_script.py
```

---

## Quickstart Usage

### 1. Variable-Speed 2D Wave with Adaptive Mesh & Localized Boundary Source

```python
import numpy as np
import ufl

from wave_solver import (
    SolverConfig,
    TimeStepperConfig,
    UFLTimeExpression,
    WaveProblem,
    WaveSolver,
    animate_2d,
    create_adapted_rectangle_2d,
    plot_adaptive_mesh_diagnostics,
    plot_snapshots_grid_2d,
)

# Variable wave speed c(x, y): slow lens at (1.0, 0.5)
def c_func(x):
    r2 = (x[0] - 1.0) ** 2 + (x[1] - 0.5) ** 2
    return 2.0 - 1.3 * np.exp(-r2 / (2.0 * 0.18**2))

# Build a 2D mesh adapted so h(x) ~ h_scale * c(x) for uniform local CFL
# Boundary facet tags: 1=bottom, 2=right, 3=top, 4=left
bundle = create_adapted_rectangle_2d(
    x0=0.0, y0=0.0, lx=2.0, ly=1.0,
    c_func=c_func, h_scale=0.025, h_min=0.012, h_max=0.08,
)

# Time-dependent Neumann boundary source on left edge (tag=4): Ricker pulse in t, Gaussian in y
f_left = UFLTimeExpression(
    lambda t, x: (
        (1.0 - 2.0 * (np.pi * 2.5 * (t - 0.35)) ** 2)
        * ufl.exp(-((np.pi * 2.5 * (t - 0.35)) ** 2))
        * ufl.exp(-((x[1] - 0.5) ** 2) / (2.0 * 0.12**2))
    )
)

problem = WaveProblem(
    mesh=bundle.mesh,
    c=c_func,
    u0=0.0,
    v0=0.0,
    F=0.0,
    f={4: f_left},
    facet_tags=bundle.facet_tags,
)

# Choose time stepper & mass matrix:
#   TimeStepperConfig.newmark_half(dt, t_end)          -> beta=1/2, gamma=1/2 (2nd-order implicit)
#   TimeStepperConfig.average_acceleration(dt, t_end)  -> beta=1/4, gamma=1/2 (2nd-order implicit, exact energy)
#   TimeStepperConfig.yoshida4(dt, t_end)              -> 4th-order implicit CN composition (3 stages, exact energy)
#   TimeStepperConfig.suzuki4(dt, t_end)               -> 4th-order implicit CN composition (5 stages, t in [t_n, t_{n+1}])
#   TimeStepperConfig.yoshida6(dt, t_end)              -> 6th-order implicit CN composition (7 stages, exact energy)
#   TimeStepperConfig.central_difference(dt, t_end)    -> beta=0,   gamma=1/2 (2nd-order explicit)
#   TimeStepperConfig.rk4(dt, t_end)                   -> 4th-order explicit RK4
time_cfg = TimeStepperConfig.newmark_half(dt=0.005, t_end=1.25)
solver_cfg = SolverConfig(
    degree=1,                # >= 1; p >= 3 auto-selects Basix gll_warped nodes
    mass_lumping=False,      # True for CG1 lumped mass (not supported on degree >= 2 simplices)
    linear_solver="direct",  # "direct", "cg", or "custom" (with petsc_options)
    mass_solver="auto",      # "auto", "same", "direct", "cg_jacobi", or "cg_icc"
    quadrature_degree=None,  # optional explicit quadrature degree override
    record_every=2,
    compute_energy=False,
)

with WaveSolver(problem, time_cfg, solver_cfg) as solver:
    history = solver.solve()
    V = solver.V

# ParaView-free headless visualization
plot_adaptive_mesh_diagnostics(bundle.mesh, c_func, dt=time_cfg.dt, save_path="outputs/cfl.png")
plot_snapshots_grid_2d(bundle.mesh, history, save_path="outputs/snapshots.png", V=V)
animate_2d(bundle.mesh, history, save_path="outputs/wave.gif", fps=20, V=V)
```

### 2. Python Callable Sources (No UFL Required)

`c`, `u0`, `v0`, `F`, and `f` all accept standard NumPy callables following DOLFINx's `(3, N)` coordinate convention:

```python
problem = WaveProblem(
    mesh=mesh,
    c=lambda x: 1.0 + 0.5 * np.sin(np.pi * x[0]),
    u0=lambda x: np.exp(-20.0 * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2)),
    v0=lambda x: np.zeros(x.shape[1]),
    F=lambda t, x: np.sin(2.0 * np.pi * t) * np.cos(np.pi * x[0]),
    f=lambda t, x: np.zeros(x.shape[1]),  # or dict {facet_tag: callable}
)
```

### 3. Adaptive Meshing & CFL Diagnostics (1D / 2D / 3D)

```python
from wave_solver import (
    compute_cfl_diagnostics,
    create_adapted_ball_3d,
    create_adapted_box_3d,
    create_adapted_disk_2d,
    create_adapted_gmsh_mesh,
    create_adapted_mesh_1d,
    create_uniform_mesh,
)

# 1D equidistributed mesh, 2D disk (with optional curved mesh_order >= 2), 3D box/ball, or custom Gmsh geometry
mesh_1d = create_adapted_mesh_1d(0.0, 1.0, c_func=lambda x: 0.5 + 1.5 * x[0], h_scale=0.05)
disk_2d = create_adapted_disk_2d(radius=1.0, c_func=c_func, h_scale=0.06, mesh_order=2)
box_3d = create_adapted_box_3d(lengths=(1.0, 1.0, 1.0), c_func=c_func, h_scale=0.15)

# Inspect cell-wise local CFL = c_K * dt / h_K (and p^2-scaled CFL for degree >= 2)
diag = compute_cfl_diagnostics(disk_2d.mesh, c_func, dt=0.005, degree=2)
print(diag.cfl_min, diag.cfl_max, diag.uniformity_ratio, diag.p_scaled_cfl_max)
```

For conditionally stable schemes ($\beta < 1/4$), `WaveSolver` automatically estimates the exact generalized-eigenvalue critical timestep $\Delta t_{\text{crit}} = 2 / \sqrt{\lambda_{\max}(M^{-1} K)}$ via matrix-free power iteration (`solver.dt_crit`) and warns if `dt > 0.99 * dt_crit`.

### 4. Method of Manufactured Solutions (MMS) Verification

`ManufacturedSolution` symbolically differentiates $u(t, x)$ via UFL (`ufl.diff`, `ufl.div`, `ufl.FacetNormal`) to generate exact $(F, f, u_0, v_0)$ in 1D, 2D, or 3D on arbitrary geometries:

```python
import math
import ufl
from wave_solver import (
    ManufacturedSolution,
    SolverConfig,
    TimeStepperConfig,
    WaveSolver,
    compute_errors,
    create_uniform_mesh,
)

mms = ManufacturedSolution(
    u_fn=lambda t, x: ufl.cos(2.0 * t + 0.3) * ufl.sin(2.0 * x[0] + 0.5) * ufl.cos(1.5 * x[1] - 0.2),
    c_fn=lambda x: 1.0 + 0.4 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
)

mesh = create_uniform_mesh(dim=2, n=16)
problem = mms.build_problem(mesh)
with WaveSolver(problem, TimeStepperConfig.newmark_half(dt=0.025, t_end=0.4), SolverConfig()) as solver:
    history = solver.solve()
    err = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
    print(f"L2 error: {err.l2_error:.3e}, H1 semi-error: {err.h1_semi_error:.3e}")
```

### 5. Visualization Without ParaView

- **2D**: `plot_snapshot_2d`, `plot_snapshots_grid_2d`, `animate_2d` (with automatic high-order/curved sub-triangulation via `subdivide` and automatic degree inference from `SolutionHistory`), `plot_adaptive_mesh_diagnostics`
- **1D**: `plot_snapshot_1d`, `plot_spacetime_1d`
- **3D**: `evaluate_on_points`, `plot_slice_3d` (headless Matplotlib slices), and optional `plot_pyvista_3d`

---

## Project Layout

```text
.
├── pyproject.toml                       # Package & Pixi environment config
├── guidance/
│   ├── forward/
│   │   ├── WAVE.md                      # Original forward solver specification
│   │   └── README.md                    # Forward solver usage guide (this file)
│   └── bcm/                             # Inverse problem (BCM) guidance
├── docs/
│   ├── exact_mass_explicit_vs_implicit.md
│   └── higher_order_elements_explainer.md
├── plans/forward/
│   ├── wave_solver_plan.md              # Implementation plan
│   └── wave_solver_walkthrough.md       # Implementation & validation walkthrough
├── src/wave_solver/
│   ├── __init__.py                      # Public exports
│   ├── config.py                        # TimeStepperConfig, SolverConfig, SolutionHistory
│   ├── sources.py                       # WaveProblem, UFL & callable source adapters
│   ├── meshing.py                       # Uniform & variable-c adaptive meshes, CFL, dt_crit
│   ├── solver.py                        # WaveSolver (Newmark, CN compositions, RK4, exact & lumped M)
│   ├── mms.py                           # Automated UFL ManufacturedSolution & error metrics
│   └── visualization.py                 # Headless Matplotlib 1D/2D/3D-slice & optional PyVista
├── tests/
│   ├── test_mms_2d.py                   # 2D exactness, convergence, callable/tagged BCs, disk
│   ├── test_temporal_and_energy.py      # O(dt^2) temporal order, energy conservation, guards
│   ├── test_meshing_cfl.py              # Adaptive mesh CFL uniformity & dt_crit accuracy
│   ├── test_dimensions.py               # 1D interval & 3D tetrahedral verification
│   ├── test_high_order.py               # Higher-order P2/P3, curved meshes, Yoshida/Suzuki/RK4
│   └── test_visualization.py            # Headless PNG/GIF smoke tests
└── examples/forward/
    ├── demo_boundary_source_2d.py                 # 2D slow-lens boundary-source benchmark & visuals
    ├── demo_mass_lumping_comparison.py            # Exact vs. lumped mass dispersion, convergence & 2D comparison
    ├── demo_high_order_disk_2d.py                 # Higher-order curved disk convergence & visuals
    └── demo_explicit_vs_implicit_exact_mass.py    # Exact-mass explicit vs. implicit benchmarks
```
