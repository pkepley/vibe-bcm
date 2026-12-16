# Implementation Plan: Boundary Control (BC) Solver

## Goal Description

Implement the geometry- and time-integrator-agnostic **Boundary Control (BC) solver** specified in [boundary_control_solver_specification_fenicsx.md](boundary_control_solver_specification_fenicsx.md) as a sibling package `src/bcm/` integrated with the existing FEniCSx forward solver `src/wave_solver/`.

The pipeline solves the Boundary Control problem for the divergence-form acoustic wave equation on flat or curved domains $\Omega \subset \mathbb{R}^d$ ($d = 2$ primary, dimension-agnostic where applicable) with active boundary $\Gamma \subset \partial\Omega$ in strict `float64` precision:
1. **Space-time control basis** $V_{\text{ctrl}} = \text{span}\{\psi_i(t)\phi_j(x)\}$: uniformly shifted compactly supported cubic B-splines in time (enabling time-translation invariance: only $N_{x,s}$ forward solves) tensored with a FEniCSx curved boundary trace space (supporting both direct boundary submesh traces of configurable degree and projection from an independent coarser curved boundary mesh).
2. **Solver-agnostic forward recording & archiving**: Galerkin Neumann load injection $\mathbf{g}_j = C_{j,:}^T$ and projected Dirichlet trace recording $D_{k,j,n} = (C\mathbf{u}_j(t_n))_k$ via a reusable, pre-factorized `WaveSolver` adapter, single-core parallel worker execution across spatial sources, and HDF5 (`.h5`, primary via `h5py`) / `.npz` disk archiving.
3. **Weak-form connecting operator $\tilde{K}$**: direct Blagoveshchenskii assembly via analytical degree-4 B-spline kernels ($\Psi_{i'}$, $\Phi_i$) and 1D composite Simpson/trapezoidal quadrature — implemented both densely (NumPy/BLAS for $N \lesssim 40{,}000$) and matrix-free via batched 1D FFTs (`ConnectingLinearOperator` for $N > 40{,}000$).
4. **Support-masked regularized control & volume estimation**: strict support masking $P_\tau$, sparse Kronecker Gram matrix $G = G_t \otimes G_x$, exact volume RHS $\mathbf{b}$, PCG solver with sparse $G_\tau$ LU / Jacobi preconditioning (plus dense Cholesky verification option), and Euclidean volume estimate $\hat{m}(\tau) = \mathbf{f}_\alpha^T \mathbf{b}_\tau$.
5. **Mandatory validation suite & demo**: discrete reciprocity, Blagoveshchenskii identity across multiple non-dissipative time integrators, $\tilde{K}$ symmetry & PSD spectrum, matrix-free vs. dense equivalence, parallel recording consistency, and curved unit-disk Euclidean volume recovery $\hat{m}(\tau) \approx \pi\tau(2-\tau)$.

### End-to-End Architecture

```mermaid
flowchart LR
    subgraph SpaceTime["1. Space-Time Basis"]
        T["bcm.temporal\nCubicBSplineBasis\nG_t, Psi, Phi, b_t"]
        S["bcm.spatial\nBoundaryControlSpace\nsubmesh / coarse proj P\nC, G_x, b_x"]
    end

    subgraph Forward["2. Forward Recording"]
        WS["wave_solver.WaveSolver\nsolve_with_rhs_callable\n(CN / Suzuki4 / Yoshida / RK4)"]
        AD["bcm.forward\nWaveSolverForwardAdapter\nsingle-core worker pool\nD[k, j, n]"]
        IO["TraceDataset\nHDF5 (.h5) / .npz"]
    end

    subgraph Inverse["3. Connecting Op & Control"]
        K["bcm.connecting\nDense K_tilde &\nFFT LinearOperator"]
        CTRL["bcm.control\nStrict P_tau mask\nPCG (K_tau + alpha G_tau) f = b_tau\nm_hat(tau) = f^T b_tau"]
    end

    subgraph Verify["4. Validation"]
        VAL["bcm.validation\nReciprocity, Blagoveshchenskii,\nSpectrum & Volume Recovery"]
    end

    S -->|"g_j = C[j, :]^T, C"| AD
    T -->|"psi_0(t), t_n"| AD
    WS --> AD --> IO
    IO --> K
    T --> K
    K --> CTRL
    T --> CTRL
    S --> CTRL
    IO --> VAL
    K --> VAL
    WS --> VAL
```

---

## Key Design Decisions

- **Package layout**: Sibling package `src/bcm/` alongside `src/wave_solver/` (matching `plans/bcm/`, `guidance/bcm/`, `examples/bcm/`), exported via `[tool.hatch.build.targets.wheel]` in `pyproject.toml`.
- **Trace archive format**: HDF5 (`.h5`/`.hdf5`) via `h5py` as primary format (chunked with `lzf` compression), with `.npz` fallback.
- **Minimal `WaveSolver` refactor**: Extract shared private `_run_time_loop(...)` so `solve()` remains 100% backward-compatible while `solve_with_rhs_callable(...)` reuses all pre-assembled matrices and pre-factorized PETSc KSP solvers with zero UFL reassembly.
- **Coarse curved boundary mesh consistency**: For independent coarser curved boundary meshes $\Gamma_H$, construct curved closest-point isoparametric prolongation $P: V_{\Gamma,\text{coarse}} \to V_{\Gamma,\text{fine}}$ and form $C = P^T C_{\text{fine}}$ and $G_x = P^T G_{x,\text{fine}} P$, preserving partition of unity ($C\mathbf{1} = G_x\mathbf{1}$), exact boundary measure $|\Gamma_h|$, and machine-precision discrete reciprocity.

---

## Component Breakdown

1. **`pyproject.toml`**: Add `"src/bcm"` to wheel packages, `h5py = "*"` to Pixi dependencies, and `test-bcm` / `demo-bcm` tasks.
2. **`src/wave_solver/solver.py`**: Add `_run_time_loop(...)`, `solve_with_rhs_callable(...)`, and `mass_inner_product(...)`.
3. **`src/bcm/temporal.py`**: `CubicBSplineBasis`, `RecordingGrid`, `eval_cubic_bspline`, `eval_cubic_bspline_antiderivative`, exact 7-diagonal $G_t$, exact $\mathbf{b}_t$, composite Simpson/trapezoidal `quadrature_weights`, and analytical `build_blagoveshchenskii_kernels`.
4. **`src/bcm/spatial.py`**: `BoundaryControlSpace` (`from_domain` via DOLFINx 0.11 `create_submesh` + `entity_maps`, `from_coarse_boundary_mesh` via `build_coarse_to_fine_prolongation`, `min_tau_on_supports`) and `coarsen_boundary_mesh_1d`.
5. **`src/bcm/geometries.py`**: `create_adapted_quarter_annulus_2d` curved validation mesh with tagged outer/inner arcs and radial edges.
6. **`src/bcm/forward.py` & `src/bcm/_worker.py`**: `ForwardRunnerProtocol`, `WaveSolverForwardAdapter`, `WaveSolverWorkerFactory`, `TraceDataset` (HDF5/NPZ), and `record_response_tensor` (serial + single-core subprocess workers).
7. **`src/bcm/connecting.py`**: Dense BLAS `assemble_connecting_matrix` and matrix-free 1D FFT `ConnectingLinearOperator` (with `apply_M`, `apply_M_T`, and `restricted`).
8. **`src/bcm/control.py`**: `build_spacetime_gram`, `build_volume_rhs`, `compute_support_mask`, `solve_control_problem` (PCG `gram_lu`/`jacobi` + dense Cholesky `direct`), and `estimate_volume_curve`.
9. **`src/bcm/validation.py`**: Section 7 validation checks (`check_discrete_reciprocity`, `check_blagoveshchenskii_identity`, `check_connecting_matrix_spectrum`).
10. **Tests & Demo**: `tests/test_bcm_temporal.py`, `tests/test_bcm_spatial.py`, `tests/test_bcm_pipeline.py`, and `examples/bcm/demo_bcm_validation_2d.py`.

---

## Verification Plan

1. `pixi run test` — run the full test suite (61 existing `wave_solver` tests + 22 new `bcm` tests) with zero regressions.
2. `pixi run demo-bcm` — run the 2D curved disk & quarter-annulus validation benchmark and inspect console metrics plus generated plots in `outputs/bcm_validation_diagnostics.png` and `outputs/bcm_disk_volume_recovery.png`.
