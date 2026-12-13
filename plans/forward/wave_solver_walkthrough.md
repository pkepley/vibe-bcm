# Walkthrough: General-Purpose FEniCSx Wave Equation Solver

Implemented a general-purpose, dimension- and geometry-agnostic finite element solver for the divergence-form variable-speed wave equation with inhomogeneous time-dependent Neumann boundary sources in **FEniCSx (`dolfinx 0.11.0`)**, following [WAVE.md](../../guidance/forward/WAVE.md) and [wave_solver_plan.md](wave_solver_plan.md).

---

## Summary of Changes

### Environment & Project Setup
- `pyproject.toml`: Pixi conda-forge project environment (`fenics-dolfinx 0.11.0`, `ufl 2026.1.0`, `gmsh 4.15.2`, `mpich`, `petsc4py`, `numpy`, `scipy`, `matplotlib`, `pillow`, `pytest`, plus optional `viz3d` feature for `pyvista`) with tasks `pixi run test` and `pixi run demo`.
- `plans/forward/wave_solver_plan.md`: Saved copy of the approved implementation plan.
- `.gitignore`: Ignores `.pixi/`, `outputs/`, caches, and mesh/VTK artifacts.

### Core Solver Package (`src/wave_solver/`)
- `src/wave_solver/config.py`: `TimeStepperConfig` (presets: `newmark_half` $\beta=1/2$, `average_acceleration` $\beta=1/4$, `central_difference` $\beta=0$, all with $\gamma=1/2$), `SolverConfig`, and `SolutionHistory`.
- `src/wave_solver/sources.py`: `WaveProblem`, `UFLSpatialExpression`, `UFLTimeExpression` (in-place `fem.Constant` time updates for zero-recompilation exact quadrature), Python callable source adapters, and boundary-tag-mapped Neumann sources.
- `src/wave_solver/meshing.py`:
  - Dimension-agnostic uniform simplex meshes (1D/2D/3D) and variable-$c(x)$ adaptive meshes ($h(x) \propto c(x)$) via 1D equidistribution (`create_adapted_mesh_1d`) and Gmsh `setSizeCallback` (`create_adapted_gmsh_mesh`, `create_adapted_rectangle_2d`, `create_adapted_disk_2d`, `create_adapted_box_3d`, `create_adapted_ball_3d`).
  - Local cell-size and CFL diagnostics (`compute_cell_sizes`, `compute_cfl_diagnostics`) and matrix-free power-iteration critical timestep estimation (`estimate_critical_dt`).
- `src/wave_solver/solver.py`: `WaveSolver` implementing Newmark-$(\beta, \gamma)$ in acceleration form with consistent initial acceleration $M a_0 = b(0) - K u_0$, exact mass and CG1 row-sum lumped mass ($m_L = \int_\Omega \phi_i \, dx$), one-time pre-factorized PETSc `KSP` for implicit steps ($\beta > 0$), allocation-free diagonal fast path for explicit lumped steps ($\beta = 0$), discrete energy computation, CG2 lumped validation, and CFL stability warnings.
- `src/wave_solver/mms.py`: `ManufacturedSolution` (automatic symbolic differentiation via `ufl.variable` + `ufl.diff` + `ufl.div` + `ufl.FacetNormal`), elevated-quadrature `compute_errors` ($L^2$ and $H^1$), and `compute_convergence_rates`.
- `src/wave_solver/visualization.py`: Headless Matplotlib plotting & Pillow GIF animations using DOF-aligned triangulation (`plot_snapshot_2d`, `plot_snapshots_grid_2d`, `animate_2d`, `plot_adaptive_mesh_diagnostics`, `plot_snapshot_1d`, `plot_spacetime_1d`, `evaluate_on_points`, `plot_slice_3d`) plus optional `plot_pyvista_3d`.
- `src/wave_solver/__init__.py`: Top-level public API exports.

### Automated Tests & Demo
- `tests/test_mms_2d.py`: Polynomial exactness, 2D variable-$c$ inhomogeneous Neumann convergence across all 6 $(\beta, \text{mass\_lumping})$ combinations, callable + facet-tagged boundary sources, and curved Gmsh disk MMS.
- `tests/test_temporal_and_energy.py`: Pure $O(\Delta t^2)$ temporal convergence, discrete energy conservation, CG2 lumped `ValueError`, and unstable explicit `RuntimeWarning`.
- `tests/test_meshing_cfl.py`: 1D/2D adaptive mesh CFL uniformity vs. uniform meshes, power-iteration $\Delta t_{\text{crit}}$ vs. exact `scipy.linalg.eigvalsh`, explicit stability threshold, and MMS on adapted meshes.
- `tests/test_dimensions.py`: 1D interval and 3D tetrahedral variable-$c$ MMS convergence, plus 3D adapted box meshing.
- `tests/test_visualization.py`: Headless PNG/GIF smoke tests across 1D, 2D, and 3D slices.
- `examples/forward/demo_boundary_source_2d.py`: 2D variable-speed acoustic lens with localized Neumann boundary pulse comparing 4 time-stepping / mass-lumping combinations.

---

## Validation Results

### Automated Test Suite
Command: `pixi run pytest -v`

- **Result**: **40 passed in 42.36s** (0 failed, 0 warnings).
- Verified highlights:
  - Polynomial exactness to $< 10^{-11}$ in $L^2$ across all 6 $(\beta \in \{0.5, 0.25, 0.0\}, \text{mass\_lumping} \in \{\text{False}, \text{True}\})$ configurations.
  - 2D variable-$c$ inhomogeneous Neumann convergence: $L^2$ rate $\ge 1.85$ ($\approx 2.0$), $H^1$ semi-norm rate $\ge 0.90$ ($\approx 1.0$) for all 6 configurations.
  - Pure temporal convergence order $\in [1.90, 2.10]$ for $\beta \in \{0.5, 0.25, 0.0\}$.
  - Exact discrete energy conservation ($< 10^{-10}$ drift) for trapezoidal $\beta = 1/4$ and bounded energy for $\beta = 1/2$ and $\beta = 0$.
  - 1D interval ($L^2$ rate $\ge 1.85$) and 3D tetrahedral ($> 3.2\times$ error drop per halving) MMS convergence.

### 2D Variable-Speed Boundary Source Demo
Command: `pixi run demo`

- **Mesh adaptation** ($c \in [0.7, 2.0]$ slow circular lens in $[0, 2] \times [0, 1]$):
  - Adapted mesh (2,534 cells): local CFL $\min = 0.291$, $\max = 0.498$, uniformity ratio **1.71**
  - Comparable uniform mesh (2,500 cells): local CFL $\min = 0.150$, $\max = 0.427$, uniformity ratio **2.84**
- **Solver benchmark ($t \in [0, 1.25]$, explicit $\Delta t_{\text{crit}} = 0.01359$)**:

| Method | Steps | $\Delta t$ | Setup (s) | Solve (s) | Rel $L^2$ vs. $\beta=1/4$ exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Implicit Newmark ($\beta=1/2$, exact $M$) | 250 | 0.00500 | 0.193 | 0.197 | $2.81 \times 10^{-2}$ |
| Implicit Newmark ($\beta=1/2$, lumped $M$) | 250 | 0.00500 | 0.157 | 0.198 | $3.48 \times 10^{-1}$ |
| Implicit Newmark ($\beta=1/4$, exact $M$) | 250 | 0.00500 | 0.170 | 0.391 | $0.00$ (reference) |
| Explicit Central Diff ($\beta=0$, lumped $M$) | 123 | 0.01016 | 0.008 | **0.004** | $2.77 \times 10^{-1}$ |

### Generated Visual Outputs
Running `pixi run demo` writes:
- `outputs/adaptive_mesh_cfl.png` — wave speed $c(x)$, adapted triangulation colored by $h_K$, and local CFL field
- `outputs/wave_snapshots_2d.png` — multi-panel wave propagation through the low-speed lens
- `outputs/wave_propagation_2d.gif` — animated GIF of the boundary-driven wave field
