# Walkthrough: Boundary Control (BC) Solver (`src/bcm/`)

Implemented the geometry- and time-integrator-agnostic Boundary Control (BC) solver for the divergence-form acoustic wave equation on flat and curved domains in **FEniCSx (`dolfinx 0.11.0`)**, following [boundary_control_solver_specification_fenicsx.md](boundary_control_solver_specification_fenicsx.md) and [bcm_solver_plan.md](bcm_solver_plan.md).

---

## Summary of Changes

### Environment & Forward Solver Extension
- `pyproject.toml` & `pixi.lock`: Added `h5py` (`3.16.0`) to `[tool.pixi.dependencies]`, exported `src/bcm` alongside `src/wave_solver` in `[tool.hatch.build.targets.wheel]`, and added Pixi tasks `pixi run test-bcm` and `pixi run demo-bcm`.
- `plans/bcm/bcm_solver_plan.md`: Saved copy of the approved implementation plan.
- `src/wave_solver/solver.py`: Refactored `WaveSolver.solve()` onto a shared private `_run_time_loop(...)` and added:
  - `solve_with_rhs_callable(...)`: drives any configured integrator (`newmark`, `yoshida4`, `suzuki4`, `yoshida6`, `rk4`) from a pre-assembled RHS vector callable with zero UFL reassembly, reusing all pre-factorized PETSc KSP solvers.
  - `mass_inner_product(u1, u2)`: computes $\mathbf{u}_1^T M_\Omega \mathbf{u}_2$ directly with the solver's mass operator for Blagoveshchenskii identity checks.

### Boundary Control Package (`src/bcm/`)
- `src/bcm/temporal.py`:
  - `CubicBSplineBasis`: uniformly shifted compactly supported cubic B-splines $\psi_i(t) = B_3((t - t_i)/\Delta t_s)$ on $[0, T]$ with $(N_{t,s} + 3)\Delta t_s = T$, fast $O(1)$ active-spline evaluation `eval_active(t)`, exact 7-diagonal rational Gram matrix $G_t$, and exact volume RHS $\mathbf{b}_t$.
  - `RecordingGrid`, `quadrature_weights` (composite Simpson $O(\Delta t_r^4)$ and trapezoidal $O(\Delta t_r^2)$), and exact analytical degree-4 Blagoveshchenskii kernels `build_blagoveshchenskii_kernels` ($\Psi_{i'}(s)$ on $[0, 2T]$ and $\Phi_i(t)$ on $[0, T]$).
- `src/bcm/spatial.py`:
  - `BoundaryControlSpace.from_domain(...)`: extracts codimension-1 curved boundary submesh via DOLFINx 0.11 `create_submesh`, assembling exact coupling $C_{k,p} = \int_\Gamma \phi_k^{\text{ctrl}} \varphi_p^{\text{fem}}\,dS_e$ via native `entity_maps` and spatial Gram matrix $G_x$ directly on the curved submesh for configurable control degree and arbitrary active subsets $\Gamma \subset \partial\Omega$.
  - `BoundaryControlSpace.from_coarse_boundary_mesh(...)` & `coarsen_boundary_mesh_1d(...)`: builds curved closest-point isoparametric prolongation $P: V_{\Gamma,\text{coarse}} \to V_{\Gamma,\text{fine}}$ (using `cKDTree` shortlisting + damped Gauss-Newton with Basix geometry tabulation) and forms $C = P^T C_{\text{fine}}$, $G_x = P^T G_{x,\text{fine}} P$, preserving exact partition of unity, exact fine curved boundary measure $|\Gamma_h|$, and machine-precision discrete reciprocity.
  - `min_tau_on_supports(tau)`: geometry-agnostic evaluation of $\min_{x \in \text{supp}(\phi_j)} \tau(x)$ for constant, callable, or `fem.Function` support constraints.
- `src/bcm/geometries.py`: `create_adapted_quarter_annulus_2d(...)` curved isoparametric quarter-annulus mesh generator with tagged outer arc (`1`), inner arc (`2`), and radial edges (`3`, `4`).
- `src/bcm/forward.py` & `src/bcm/_worker.py`:
  - `ForwardRunnerProtocol` and `WaveSolverForwardAdapter`: strict `float64` enforcement, exact integer-substep decoupling of $\Delta t_{\text{fem}}$ from $\Delta t_r$, $O(\text{nnz}(g_j))$ sparse load updates with compact-support short-circuiting for $t > 4\Delta t_s$, and `run_control_to_T(...)` for direct forward Blagoveshchenskii verification.
  - `TraceDataset`: HDF5 (`.h5`/`.hdf5`, chunked `lzf` compression) primary archiving and `.npz` fallback.
  - `record_response_tensor(...)` & `WaveSolverWorkerFactory`: runs parallel source chunks via independent single-core `subprocess` workers (`python -m bcm._worker`) with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` set in the OS environment *before* Python starts (avoiding OpenBLAS/MPI thread-pool contention during `import numpy` and avoiding pickle pipe bottlenecks for large $D$ tensors).
- `src/bcm/connecting.py`:
  - `assemble_connecting_matrix(...)`: dense `float64` NumPy/BLAS contraction of Blagoveshchenskii Term 1 & Term 2 with raw asymmetry diagnostics and explicit symmetrization $\tilde{K} = \frac{1}{2}(M + M^T)$.
  - `ConnectingLinearOperator`: matrix-free zero-padded 1D `rfft`/`irfft` operator implementing exact $M\mathbf{v}$, $M^T\mathbf{v}$, $\tilde{K}\mathbf{v}$, and active-set restriction `restricted(active_indices)` for large control dimensions ($N > 40{,}000$).
- `src/bcm/control.py`: `build_spacetime_gram` ($G = G_t \otimes G_x$), `build_volume_rhs`, strict support masking `compute_support_mask`, SPD regularized solver `solve_control_problem` (PCG with sparse `gram_lu` or `jacobi` preconditioning + dense Cholesky `direct`), and `estimate_volume_curve`.
- `src/bcm/validation.py`: reusable Section 7 validation diagnostics (`check_discrete_reciprocity`, `check_blagoveshchenskii_identity`, `check_connecting_matrix_spectrum`).
- `src/bcm/__init__.py`: public package exports.

### Automated Tests & Benchmark Demo
- `tests/test_bcm_temporal.py`: 6 unit tests (B-spline compact support, partition of unity, linear reproduction of $T - t$, `eval_active`, analytical $G_t$/$\mathbf{b}_t$/$\Psi$/$\Phi$ vs. `scipy.integrate.quad`, Simpson $O(\Delta t_r^4)$ vs. trapezoidal $O(\Delta t_r^2)$ order).
- `tests/test_bcm_spatial.py`: 6 unit tests (curved P2/P3 disk direct submesh coupling & Gram, quarter-annulus partial curved boundary, coarse curved boundary projection on closed disk & open arc, strict support masking for constant & spatially varying $\tau(x)$).
- `tests/test_bcm_pipeline.py`: 10 end-to-end tests (Section 7 mandatory checks on direct curved disk, 2x coarser curved disk, and partial-boundary quarter-annulus; integrator-agnostic Blagoveshchenskii across Crank-Nicolson, Suzuki4, and RK4; matrix-free FFT vs. dense equivalence & PCG/Cholesky solver consistency; HDF5 & NPZ round-trip; multi-worker parallel vs. serial identity; curved unit-disk Euclidean volume recovery).
- `examples/bcm/demo_bcm_validation_2d.py`: 2D curved disk (direct & 2x coarse) and quarter-annulus validation suite, integrator benchmark, HDF5 archive test, and volume-recovery visualization saving headless PNGs to `outputs/`.

---

## Validation Results

### Automated Test Suite
Command: `pixi run test`

- **Result**: **83 passed in 89.66s** (0 failed, 0 warnings — 61 existing `wave_solver` tests + 22 new `bcm` tests).

### 2D Curved-Domain Validation Benchmark
Command: `pixi run demo-bcm` (4 single-core subprocess workers, curved P2 unit disk $h_{\text{scale}} = 0.14$, $N_{x,s} = 45$, $N_{t,s} = 33$, $N = 1{,}485$, $N_{\text{fem}} = 832$, $T = 1.2$, HDF5 archive `outputs/bcm_disk_traces.h5` = `9.44 MB`):

| Experiment | Metric | Observed | Spec Target |
| :--- | :--- | :--- | :--- |
| Curved P2 Disk (direct, Suzuki4) | Discrete reciprocity | `7.564e-14` | $\lesssim 10^{-10}$ |
| Curved P2 Disk (direct, Suzuki4) | Blagoveshchenskii identity | `5.997e-08` | $\ll 1$ |
| Curved P2 Disk (direct, Suzuki4) | $\|M - M^T\|_F / \|M\|_F$ | `1.876e-15` | $\lesssim 10^{-3}$ |
| Curved P2 Disk (direct, Suzuki4) | $\lambda_{\min}(\tilde{K}) / \lambda_{\max}(\tilde{K})$ | `-1.500e-16` / `4.722e-03` | $\lambda_{\min} \ge -\epsilon \ll \alpha$ |
| Curved P2 Disk (direct, Suzuki4) | Matrix-free FFT vs. dense $\tilde{K}$ | `6.943e-16` | Machine precision |
| Curved P2 Disk (coarse 2x, $N_{x,s}=22$) | Discrete reciprocity | `2.358e-14` | $\lesssim 10^{-10}$ |
| Curved P2 Disk (coarse 2x, $N_{x,s}=22$) | Blagoveshchenskii identity | `2.022e-07` | $\ll 1$ |
| Curved P2 Disk (coarse 2x, $N_{x,s}=22$) | $\|M - M^T\|_F / \|M\|_F$ / $\lambda_{\min}$ | `1.650e-15` / `-8.306e-19` | $\lesssim 10^{-3}$ / PSD |
| Curved P2 Quarter-Annulus (outer arc $\Gamma$) | Discrete reciprocity | `2.185e-13` | $\lesssim 10^{-10}$ |
| Curved P2 Quarter-Annulus (outer arc $\Gamma$) | Blagoveshchenskii identity | `3.943e-06` | $\ll 1$ |
| Curved P2 Quarter-Annulus (outer arc $\Gamma$) | $\|M - M^T\|_F / \|M\|_F$ / $\lambda_{\min}$ | `1.720e-15` / `-2.350e-18` | $\lesssim 10^{-3}$ / PSD |
| Integrator comparison (curved disk) | Crank-Nicolson (2nd, sub=2) | `1.276e-04` | — |
| Integrator comparison (curved disk) | Suzuki4 (4th implicit, sub=1) | `2.426e-07` | — |
| Integrator comparison (curved disk) | RK4 (4th explicit, sub=4) | `3.160e-08` | — |

- **Spectrum rank verification**: The positive eigenvalue spectrum of $\tilde{K}$ drops sharply to machine zero ($10^{-20}$) right at index $k = 832 = N_{\text{fem}}$, matching the theoretical upper bound $\operatorname{rank}(W^*W) \le \dim V_{\text{fem}}$.
- **Euclidean volume recovery**: Recovers exact disk area $\pi$ to `< 0.01%` for $\tau \ge 1.0$ and closely tracks $\pi\tau(2 - \tau)$ monotonically across $\tau \in [0.25, 1.15]$ for both direct and 2x coarse curved boundary spaces, with generated plots saved to:
  - `outputs/bcm_validation_diagnostics.png`
  - `outputs/bcm_disk_volume_recovery.png`
