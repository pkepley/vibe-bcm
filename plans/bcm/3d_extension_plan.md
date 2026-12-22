# 3D Extension Feasibility Analysis & Implementation Plan (`wave_solver` + `bcm` + 3D Wave Speed Reconstruction)

## Goal Description

Extend `vibe-bcm` from 2D to **3D** (focusing on **N-to-D / `bc_type="neumann"`**) for both the forward solver (`src/wave_solver/`) and the Boundary Control Method (`src/bcm/`), covering:
- **3D Wave Speed Reconstruction** (`src/bcm/inversion/`: Proposition 6 harmonic functionals + semi-geodesic coordinate transform $\Phi_{c,h}(y_i, s_j) \in \mathbb{R}^3$ + per-ray smoothing spline recovery $c(\Phi) = \|\partial_s \Phi\|_2$),
- **3D Boundary Distance Function (BDF) Reconstruction** (`src/bcm/bdf/`: oracle-free 3D first-arrival picking, 2D-surface distance lookup, slab-accelerated `BCVolumeEstimator`, and Lemma 9 half-volume BDF curves), and
- **3D Exact Redatuming** (`src/bcm/redatuming/`: 3D collar grid, hex/tet pullback, parallel local collar propagator).

This document provides:
1. **Measured hardware & scaling benchmarks** on this workstation (**AMD Ryzen 9 3950X — 16 physical cores / 32 threads, 62 GiB RAM [58 GiB available], NVIDIA RTX 2080 Ti 11 GB**; DOLFINx `0.11.0`, PETSc `float64`, Gmsh `4.15.2`).
2. **Two decisive 3D breakthroughs** discovered during benchmarking:
   - **Forward solver:** **3D Hexahedral Q2/Q3 GLL Spectral Elements (SEM)** give an **exact diagonal mass matrix (`0.0` off-diagonal)** at high order, running **~70×–90× faster** than 3D tetrahedral P2 implicit stepping at matched DOF count.
   - **Wave-cap inversion:** An **exact depth-slab Schur complement reduction** reduces $N_y \times N_s$ wave-cap Cholesky factorizations (thousands of solves in 3D!) to **only $N_s$ slab Cholesky factorizations** (~10–15 total), running **100×–200× faster** with `< 1e-12` machine-precision equivalence!
3. **Feasible 3D problem-size tables** showing exact RAM and wall-clock runtime ceilings for both **3D Wave Speed Reconstruction** and **3D Exact Redatuming**.
4. **File-by-file implementation design & verification plan.**

---

## 1. Feasibility Analysis: Curse of Dimensionality, RAM vs. Runtime

### 1.1 Breakthrough #1 — 3D Forward Solver Scaling (Measured on 1 Core)

Measured single-threaded (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) in DOLFINx 0.11 on $[0,1]^3$ with active boundary forcing:

| Discretization (3D Unit Cube) | Cells | DOFs $N_{\text{fem}}$ | Setup | Step Cost (1 core) | KSP Iters | Mass Matrix |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Tet `N=24` P1 lumped CD** | 82,944 | 15,625 | 0.06 s | **0.17 ms/step** | 0 | Diagonal (lumped) |
| **Tet `N=32` P1 lumped CD** | 196,608 | 35,937 | 0.13 s | **0.41 ms/step** | 0 | Diagonal (lumped) |
| **Tet `N=48` P1 lumped CD** | 663,552 | 117,649 | 0.47 s | **2.28 ms/step** | 0 | Diagonal (lumped) |
| **Hex `N=16` Q2 GLL SEM** | 4,096 | 35,937 | 0.22 s | **1.74 ms (CD) / 6.95 ms (RK4)** | 0 | **Exact diagonal (`0.0` off-diag)** |
| **Hex `N=20` Q2 GLL SEM** | 8,000 | 68,921 | 0.40 s | **3.61 ms (CD) / 14.4 ms (RK4)** | 0 | **Exact diagonal (`0.0` off-diag)** |
| **Hex `N=24` Q2 GLL SEM** | 13,824 | 117,649 | 0.71 s | **5.96 ms (CD) / 23.8 ms (RK4)** | 0 | **Exact diagonal (`0.0` off-diag)** |
| **Hex `N=32` Q2 GLL SEM** | 32,768 | 274,625 | 1.69 s | **15.1 ms (CD) / 60.5 ms (RK4)** | 0 | **Exact diagonal (`0.0` off-diag)** |
| **Hex `N=16` Q3 GLL SEM** | 4,096 | 117,649 | 1.88 s | **22.9 ms (CD) / 91.6 ms (RK4)** | 0 | **Exact diagonal (`0.0` off-diag)** |
| Tet `N=16` P2 exact CN (`cg`) | 24,576 | 35,937 | 0.45 s | 83.6 ms/step | 19 | Consistent (BoomerAMG) |
| Tet `N=16` P2 exact `suzuki4` (`cg`) | 24,576 | 35,937 | 0.63 s | 421.8 ms/step | 22 | Consistent (5× BoomerAMG) |
| Tet `N=24` P2 exact CN (`cg`) | 82,944 | 117,649 | 1.27 s | 438.1 ms/step | 12 | Consistent (BoomerAMG) |
| Tet `N=24` P2 exact RK4 (`cg_icc`) | 82,944 | 117,649 | 0.63 s | 701.7 ms/step | 21 | Consistent (4× CG-ICC) |

> [!IMPORTANT]
> **Why Hexahedral Q2/Q3 GLL SEM is essential for 3D runtime:**
> At 118k DOFs, `Tet P2 exact + cg` takes **438 ms/step (CN)** to **~2.2 s/step (`suzuki4`)**, which makes 400 boundary sources take **2–8 hours**. **Hex Q2 GLL SEM** (`CellType.hexahedron`, `LagrangeVariant.gll_warped`, `quadrature_rule="GLL"`, `quadrature_degree=2*p-1`) preserves exact symmetry and $O(h^3)$ spatial accuracy for both `divergence` and `non_divergence` ($dV = c^{-2}dx$ evaluated at GLL nodes remains strictly diagonal!), running **73×–90× faster** with zero linear solves.

---

### 1.2 Breakthrough #2 — Exact Depth-Slab Schur Complement for 3D Wave-Cap Solves (Measured)

In 3D wave speed reconstruction (`reconstruct_coordinate_transform`), we need $\psi_{i,j} = f_{\alpha,2} - f_{\alpha,1}$ across a **2D grid of rays** $y_i \in \Gamma$ ($N_y = n_{y1} \times n_{y2} \approx 81\text{–}361$) and depths $s_j$ ($N_s \approx 12\text{–}16$), i.e., **1,000 to 5,800 wave-cap solves**! Naively running Cholesky of size $m \sim 3{,}000\text{–}15{,}000$ per cap would take **10 minutes to 3+ hours**.

**Exact algebraic reduction (zero approximation, machine-precision identical):**
For any depth $s_j$, the slab active set $I_1 = I(s_j)$ is shared across **all $N_y$ rays**, and every cap satisfies $\tau_2(x) = \max(\tau_{y_i}^{s_j+h}(x), s_j) \ge s_j \implies I_1 \subseteq I_2(y_i, s_j) \subseteq I(s_j + h)$. Let $U_j = \bigcup_i (I_2(y_i, s_j) \setminus I_1)$ be the union of all added DOFs at depth $s_j$ (at most $\lceil h / \Delta t_s \rceil \approx 1\text{–}3$ time slices, so $|U_j| \ll |I_1|$).

Once per depth $s_j$:
1. Factor $A_{11} = L_{11} L_{11}^T$ (size $m = |I_1|$).
2. Solve $L_{11} Z_U = A_{I_1, U_j}$ (one BLAS3 `dtrsm`) and form the universal Schur complement $S_U = A_{U_j, U_j} - Z_U^T Z_U$.
3. Back-substitute $A_{11} Q_1 = Q_{I_1}$ for the $1 + d$ columns $[q_1, q_{x_1}, q_{x_2}, q_{x_3}]$ (column 0 is $f_1$), and form $\tilde{Q}_U = Q_{U_j} - A_{U_j, I_1} Q_1$ ($\tilde{b}_U = \tilde{Q}_{U, 0}$).
4. For **every ray $y_i$** with bump $\Delta_i = I_2(y_i, s_j) \setminus I_1 \subseteq U_j$ (size $k_i \sim 40\text{–}80$):
   - Solve the tiny $k_i \times k_i$ SPD system $S_U[\Delta_i, \Delta_i]\, f_{\Delta_i} = \tilde{b}_U[\Delta_i]$.
   - Evaluate $B(\psi_{i,j}, \phi) = \tilde{Q}_U[\Delta_i, \phi]^T f_{\Delta_i}$ directly!

**Measured timings on this Ryzen 9 3950X (verified relative error `3.9e-13` vs. full Cholesky):**

| Depth Slab Scale (1-thread worker) | `cho(m)` | `trsm` + `S_U` | All Rays at Depth $s_j$ | **Total / Depth** | Naive Per-Cap (14 cores) | **Slab-Schur (14 cores)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m = 3,000`, `|U| = 450`, `100` rays (`k=40`) | 0.28 s | 0.11 s | **0.022 s** | **0.41 s** | ~24 s (12 depths) | **~0.5 s** (~50× faster) |
| `m = 6,000`, `|U| = 800`, `169` rays (`k=60`) | 2.23 s | 0.66 s | **0.053 s** | **2.95 s** | ~6.5 min (14 depths) | **~3.5 s** (~110× faster) |
| `m = 10,000`, `|U| = 1,250`, `225` rays (`k=80`) | 5.42 s (4t) / ~10 s (1t) | 0.81 s | **~0.12 s** | **~12 s** | ~40 min (15 depths) | **~15 s** (~160× faster) |

*(Note: we also observed OpenBLAS multi-thread spin contention on Ryzen 9 3950X for `m <= 6,000`—1-thread `cho(3000)` is **0.28 s** vs. 3.39 s with 16 threads—so parallelizing across depths $s_j$ with 1-thread workers sharing `mmap` `K_tilde` is both faster per solve and scales linearly across cores!)*

---

### 1.3 Concrete Feasible Sizes: 3D Wave Speed Reconstruction (Proposition 6)

Consider the 3D analog of `demo_wavespeed_halfspace.py` (Eq. (26) half-space: $c(x_1, x_2, x_3) = 1 + 0.5(-x_3) - 0.5\exp(-4(x_1^2 + x_2^2 + (-x_3 - 0.375)^2))$, `pde_form="non_divergence"`, horizon $T = 1.0$, $2T = 2.0$, active source patch $\Gamma \subset \{x_3 = 0\}$, extended receiver patch $R \supset \Gamma$):

| Tier | 3D Forward Mesh (Hex Q2 GLL) | $N_{\text{fem}}$ | $\Gamma$ Basis ($N_{x,s}$) | Time Basis ($N_{t,s}$, $N_{t,r}$) | Full $N = N_{x,s} N_{t,s}$ | Trace $D$ / Dense $\tilde{K}$ | Peak RAM (Rec / Inv) | **Record $D$ (14 cores, CD / RK4)** | **3D Coord Transform (Slab-Schur)** |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **Tier 1 (CI / Smoke)** | `20×20×8` Q2 | ~28k | `9×9` (`81`) | `27`, `241` | `2,187` | 12 MB / 38 MB | ~3 GB / <0.5 GB | **~3 s / ~8 s** | **~0.2 s** (`7×7×10 = 490` caps) |
| **Tier 2 (Baseline 3D)** | `28×28×10` Q2 | ~69k | `13×13` (`169`) | `37`, `321` | `6,253` | 73 MB / 313 MB | ~6 GB / ~1.5 GB | **~16 s / ~45 s** | **~1.5 s** (`9×9×12 = 972` caps) |
| **Tier 3 (Production 3D)** | `36×36×12` Q2 | ~133k | `17×17` (`289`) | `37`, `321` | `10,693` | 214 MB / 915 MB | ~9 GB / ~3.5 GB | **~55 s / ~2.5 min** | **~6 s** (`13×13×14 = 2,366` caps) |
| **Tier 4 (High-Res 3D)** | `44×44×14` Q2 | ~229k | `21×21` (`441`) | `42`, `361` | `18,522` | 562 MB / 2.74 GB | ~14 GB / ~9 GB | **~2.8 min / ~8 min** | **~20 s** (`15×15×15 = 3,375` caps) |
| **Tier 5 (RAM Ceiling)** | `56×56×18` Q2 | ~464k | `27×27` (`729`) | `47`, `401` | `34,263` | 1.71 GB / 9.39 GB | ~25 GB / ~30 GB | **~10 min / ~28 min** | **~1.5 min** (`19×19×16 = 5,776` caps, 6w) |

#### Where the Hard Limits Sit (62 GiB RAM, 16 Cores)
- **RAM ceiling for 3D Wave Speed Reconstruction:** **~$N \approx 35{,}000\text{–}42{,}000$** (roughly a `27×27` to `30×30` boundary patch × `47` time splines, `~460k–550k` 3D Q2 DOFs):
  - Dense $\tilde{K}$ is `9.4–14 GB`, plus $W$ parallel depth-slab Cholesky copies (`~1.5–2 GB` each), reaching `~30–40 GB` peak RAM (out of 58 GiB available).
  - Beyond $N \approx 45{,}000$, dense $\tilde{K}$ exceeds ~16 GB and you must drop concurrency or switch to matrix-free `ConnectingLinearOperator` + PCG (which loses the direct slab-Schur factorization).
- **Runtime sweet spot:** **Tier 3–4** (`17×17` to `21×21` boundary patch, `133k–229k` Q2 DOFs, **2,366–3,375 3D wave-cap points**) completes **end-to-end in ~1–8.5 minutes** using only **9–14 GB RAM**!
- **Comparison with 3D Exact Redatuming (Collar Wavefield Reconstruction, $T=2.0, r=0.5$):**
  - Because collar controls only span $[T-r, T]$ ($N_{\text{act}} \approx 0.25\,N$), `assemble_collar_connecting_blocks` avoids full dense $\tilde{K}$ entirely, pushing the RAM ceiling slightly higher to **`32×32 = 1,024` boundary DOFs** ($N_{\text{act}} = 15{,}360$, `K_act = 1.9 GB`, `K_act_full = 7.2 GB`, ~24 GB peak RAM, ~22–55 min recording).
- **Connecting operator FFT speedup (for full-horizon matrix-free PCG):** Reordering `ConnectingLinearOperator._D_fft` to `(n_freq, N_xs, N_xs)` + batched `np.matmul` speeds up matrix-free matvecs by **4×–5×** (`241 ms → 61 ms` at $N_{x,s}=225$, `957 ms → 197 ms` at $N_{x,s}=400$).

---

## User Review Required

> [!IMPORTANT]
> **Two Core Speedups Included in This Plan:**
> 1. **3D Hexahedral Q2/Q3 GLL Spectral Elements** in `wave_solver` (exact diagonal mass for both `divergence` and `non_divergence` PDE forms, ~70×–90× faster than Tet P2 implicit in 3D).
> 2. **Exact Depth-Slab Schur Complement Solver** in `src/bcm/inversion/coord_transform.py` (reduces $N_y \times N_s$ wave-cap factorizations to $N_s$ slab factorizations, ~100×–200× faster in 3D and ~30× faster in 2D, exact to `< 1e-12`).

---

## Open Questions

Please confirm your preferences before I begin implementation:

1. **Primary 3D concrete milestone:**
   - **(Recommended)** Implement **3D Wave Speed Reconstruction** (3D forward Hex Q2/Q3 GLL SEM + 3D core BCM surface bases/acquisition + 3D Proposition 6 harmonic functionals + exact slab-Schur 3D coordinate transform + 3D ray wave speed recovery & 3D half-space demo), since that was your intended concrete example.
   - Should we **also** include **3D Exact Redatuming** (`src/bcm/redatuming/`) in this same milestone (it only adds ~3 small file updates on top of the shared 3D forward & surface-basis layer), or keep it as a separate follow-up?
2. **Initial 3D geometry & BC type:**
   - **(Recommended)** Start with **3D Box / Half-space** ($\Omega = [-L, L]^2 \times [-H, 0]$, active rectangular top patch $\Gamma \subset \{x_3 = 0\}$, extended receiver patch $R \supset \Gamma$) in **N-to-D (`bc_type="neumann"`)** mode first, supporting both **Hex Q2/Q3 GLL SEM** and **Tet P1/P2**.
   - Defer 3D D-to-N (`bc_type="dirichlet"`), curved 3D balls/spherical caps, and 3D `FEniCSxEikonalOracle` / BDF curves to Phase 2?
3. **Approval:** Reply with your choices (or any adjustments) to proceed to implementation.

---

## Proposed Changes

### Architecture Overview

```mermaid
flowchart TD
    subgraph C1["1. Forward Solver (src/wave_solver/)"]
        WS1["Hex Q2/Q3 GLL SEM exact diagonal mass (div & non-div)"]
        WS2["create_box_with_active_top_3d (Hex + Tet, active Gamma & extended R)"]
    end
    subgraph C2["2. Core 3D BCM (src/bcm/)"]
        BB["PlanarRectPatch + GeometricSurfaceBasis + DiscreteReceiverGrid2D"]
        SP["3D surface coupling C_src, receiver eval E_rec, 3-comp W_dnu"]
        CON["Batched-matmul ConnectingLinearOperator (4-5x faster)"]
        FA["3D first-arrival picking & 2D-surface BoundaryDistanceLookup"]
    end
    subgraph C3["3. 3D Wave Speed Reconstruction (src/bcm/inversion/)"]
        HF["3D HarmonicFunctionalVectors (q_1, q_x1, q_x2, q_x3)"]
        CT["3D CoordinateTransform + Exact Depth-Slab Schur Solver (100x faster)"]
        WSR["3D recover_wave_speed (3D rays, 3D Jacobian, 3D Cartesian interp)"]
    end
    subgraph C4["4. Optional: 3D Exact Redatuming (src/bcm/redatuming/)"]
        RED["3D CollarGrid, Hex/Tet pullback, parallel LocalCollarPropagator"]
    end
    C1 --> C2 --> C3
    C2 -.-> C4
```

---

### Component 1: Forward Solver — Hexahedral GLL SEM & 3D Box Patch Meshing (`src/wave_solver/`)

#### [MODIFY] [config.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/config.py)
- Add `quadrature_rule: str | None = None` to `SolverConfig` (default `None`; auto-selects `"GLL"` when `mass_lumping=True` on `quadrilateral`/`hexahedron` cells).

#### [MODIFY] [solver.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/solver.py)
- Enable **exact diagonal GLL Spectral Elements** on `quadrilateral` / `hexahedron` meshes for any `degree >= 1`:
  - When `cfg.mass_lumping=True` and `cell_name in {"quadrilateral", "hexahedron"}`:
    - Resolve `lagrange_variant="auto"` to `"gll_warped"` for `degree >= 2` (so DOF nodes match GLL quadrature nodes).
    - Use `quad_meta = {"quadrature_rule": "GLL", "quadrature_degree": 2 * cfg.degree - 1}` for both lumped mass `m_L` and stiffness `K` — works identically for `pde_form="divergence"` ($dV = dx$) and `pde_form="non_divergence"` ($dV = c^{-2} dx$), giving `0.0` off-diagonal mass and exact discrete symmetry.
  - Retain the simplicial guard forbidding `mass_lumping=True` for `degree > 1` on `triangle`/`tetrahedron`.
- Lazy-initialize `_M_ksp` for implicit schemes only when initial $r_0 \ne 0$ (saves redundant 3D factorization when $u_0 = 0, b(0) = 0$).

#### [MODIFY] [meshing.py](file:///home/publius/projects/vibe-bcm/src/wave_solver/meshing.py)
- Extend `create_uniform_mesh(..., cell_type: str = "simplex")` to support `"hex"` / `"quad"`.
- Extend `compute_cell_sizes` and `compute_cell_midpoints` to support `hexahedron` and `quadrilateral` cells.
- Wire `boundary_refinement: BoundaryRefinementSpec | None = None` into `create_adapted_box_3d` and `create_adapted_ball_3d`.
- Add `create_box_with_active_top_3d(x_bounds, y_bounds, z_bounds, gamma_x, gamma_y, *, receiver_x=None, receiver_y=None, cell_type="hex", n=(...), c_func=1.0, ...) -> MeshBundle`:
  - Tags top-face facets cleanly: `1: active_top (Gamma)`, `2: inactive_boundary`, `3: extended_receiver_top (R \ Gamma)` (matching `create_adapted_rectangle_with_active_top_2d`).
  - Supports both structured **hexahedral** grids (snapping grid planes to `gamma_x/y`, `receiver_x/y` for exact facet alignment!) and adaptive **Gmsh tetrahedral** meshes.

---

### Component 2: Core 3D BCM — Surface Boundary Bases, Acquisition, Fast FFT & 3D First Arrivals (`src/bcm/`)

#### [MODIFY] [boundary_basis.py](file:///home/publius/projects/vibe-bcm/src/bcm/boundary_basis.py)
- Add `PlanarRectPatch`: frozen dataclass for rectangular surface patches $\Gamma = [x_0, x_1] \times [y_0, y_1] \times \{z_0\}$ (or general orthonormal frame) with `eval_points(u, v)`, `eval_outward_normals(u, v) -> (M, 3)`, `project_points(pts) -> (u, v, dist)`, `area`, `to_dict`/`from_dict`.
- Add `GeometricSurfaceBasis`: tensor-product $Q_1$/$Q_2$ Lagrange basis on `PlanarRectPatch` implementing `SpatialBasisProtocol` (`G_x = G_u kron G_v`, `K_x = K_u kron G_v + G_u kron K_v`, `b_x = b_u kron b_v`, `dof_coords` `(N_xs, 3)`, `coordinate_rhs` returning `(b_x1, b_x2, b_x3)`, `outward_normal_rhs` returning `(3, N_xs)`, `eval_basis(u, v)`, `min_tau_on_supports`, `nodal_tau_values`, `zero_endpoints`, `to_dict`/`from_dict`).
- Add `DiscreteReceiverGrid2D`: tensor-product 2D receiver array (`trapezoidal`, `simpson`, `midpoint`, `gauss_panel`) with `coords`, `weights`, `outward_normals`, `projection_matrix(surface_basis)`, `to_dict`/`from_dict`.

#### [MODIFY] [spatial.py](file:///home/publius/projects/vibe-bcm/src/bcm/spatial.py)
- Add `_project_to_ref_cell(xi, cell_name)` supporting simplices (`interval`, `triangle`, `tetrahedron`) and tensor-product cells (`quadrilateral`, `hexahedron`).
- Generalize `_initial_linear_simplex_guess`, `_closest_point_on_curved_cell`, `_cell_sample_points` to handle `quadrilateral` boundary facets alongside `triangle` facets.
- Generalize `_assemble_native_harmonic_vectors` and `assemble_normal_flux_operator` from hardcoded `2` to `gdim = domain.geometry.dim` (`(gdim, N_xs)` / `(gdim, N_fem)`).
- Generalize `assemble_geometric_source_matrix` and `assemble_receiver_eval_matrix` to `tdim == 3` (`fdim == 2`, supporting both `GeometricSurfaceBasis` and `DiscreteReceiverGrid2D` on quad or triangle boundary facets).
- Update `GeometricAcquisitionSpace.build` to accept `GeometricBoundaryBasis | GeometricSurfaceBasis` and `DiscreteReceiverArray | DiscreteReceiverGrid2D`.

#### [MODIFY] [forward.py](file:///home/publius/projects/vibe-bcm/src/bcm/forward.py) & [noise.py](file:///home/publius/projects/vibe-bcm/src/bcm/noise.py)
- Generalize `W_dnu` and `S_normal` dimension checks from `2` to `gdim` (`2` or `3`) in `forward.py` (`record_source`, `_worker_record_chunk`, `record_response_tensor`) and `noise.py` (`inject_normal_trace_noise`).
- Update `TraceDataset.save`/`load` and `WaveSolverWorkerFactory` to serialize/accept 3D `GeometricSurfaceBasis` and `DiscreteReceiverGrid2D`.

#### [MODIFY] [connecting.py](file:///home/publius/projects/vibe-bcm/src/bcm/connecting.py)
- Optimize `ConnectingLinearOperator`: store `_D_fft` as `(n_freq, N_xs, N_xs)` contiguous `complex128` and use batched `np.matmul` (verified **4×–5× faster** with `< 1e-15` difference).

#### [MODIFY] [geometries.py](file:///home/publius/projects/vibe-bcm/src/bcm/geometries.py)
- Add `GaussianLensSpeed3D`, `AffineGaussianSpeed3D`, and `make_halfspace_paper_speed_3d()` (the exact 3D analog of Eq. (26): $c(x_1, x_2, x_3) = 1 + 0.5(-x_3) - 0.5\exp(-4(x_1^2 + x_2^2 + (-x_3 - 0.375)^2))$ with exact 3D `c_and_grad`).

#### [MODIFY] [first_arrival.py](file:///home/publius/projects/vibe-bcm/src/bcm/bdf/first_arrival.py) & [tau_profiles.py](file:///home/publius/projects/vibe-bcm/src/bcm/bdf/tau_profiles.py)
- Replace hardcoded `[:, :2]` slicing with `gdim`-aware coordinates (`gdim = 3` when `z` varies, else `2`).
- In `pick_boundary_distances_from_traces`: auto-detect 3D vs 2D (`self_peak_offset_dt_s = 0.0` in 3D due to Huygens' principle sharp arrival vs. `0.5 * p` in 2D).
- In `BoundaryDistanceLookup`: add 2D-surface distance interpolation (`_interp_2d_surface`, using local 3-nearest-neighbor barycentric / inverse-distance weighting on $\Gamma \subset \mathbb{R}^3$) alongside `_interp_1d_curve`.
- Generalize `make_tau_cone`, `make_tau_cap`, `make_tau_local_cap`, `make_tau_union_caps` to preserve full `gdim` anchor coordinates.

---

### Component 3: 3D Wave Speed Reconstruction (`src/bcm/inversion/` + `src/bcm/validation.py`)

#### [MODIFY] [harmonic_functional.py](file:///home/publius/projects/vibe-bcm/src/bcm/inversion/harmonic_functional.py)
- Generalize `HarmonicFunctionalVectors` to store `q_coords: np.ndarray` of shape `(gdim, N)` (and `b_coords`, `r_coords`) while keeping backwards-compatible attributes/properties `q_x1`, `q_x2`, `b_x1`, `r_x1`, `b_x2`, `r_x2`, plus `q_x3`, `b_x3`, `r_x3` and `gdim` property.
- Generalize `_resolve_coordinate_rhs`, `_resolve_receiver_normals`, `_resolve_projected_normal_coeffs`, `_resolve_outward_normal_rhs`, and `build_harmonic_functionals` to `gdim in (2, 3)`.

#### [MODIFY] [coord_transform.py](file:///home/publius/projects/vibe-bcm/src/bcm/inversion/coord_transform.py) & [_coord_worker.py](file:///home/publius/projects/vibe-bcm/src/bcm/inversion/_coord_worker.py)
- Generalize `CoordinateTransformResult` (`y_coords: (N_y, gdim)`, `coords: (N_y, N_s, gdim)`) and `reconstruct_coordinate_transform` to `gdim in (2, 3)`.
- Implement the **exact depth-slab Schur complement solver** (`use_slab_schur: bool = True` default when `solver == "direct"` and `K_tilde` is dense):
  - Groups wave-cap solves by depth $s_j$, verifies $I_1(s_j) \subseteq I_2(y_i, s_j)$, factors $A_{11}$ once per depth, forms universal Schur complement $S_U$ on $U_j = \bigcup_i (I_2 \setminus I_1)$, and solves all $N_y$ rays at depth $s_j$ via tiny $k_i \times k_i$ Cholesky solves.
  - Parallelizes across depths $s_j$ using single-threaded subprocess workers (`_coord_worker.py`) sharing `mmap` `K_tilde` in `/dev/shm`.
  - Falls back automatically to the existing per-mask solver for `solver == "cg"` or non-monotone custom profiles.

#### [MODIFY] [wavespeed.py](file:///home/publius/projects/vibe-bcm/src/bcm/inversion/wavespeed.py)
- Generalize `recover_wave_speed` to arbitrary `gdim in (2, 3)`:
  - Smooths all `gdim` coordinate curves along each ray $i$, computes `c_hat = np.linalg.norm(dphi_ds, axis=-1)`.
  - Supports optional `y_grid_shape: tuple[int, int] | None = None` for 3D Jacobian determinant fold masking $\det[\partial_{y_1} \Phi, \partial_{y_2} \Phi, \partial_s \Phi]$.
- Generalize `interpolate_to_cartesian` (accepting optional `x3_grid: np.ndarray | None = None`) using 3D `LinearNDInterpolator`.

#### [MODIFY] [validation.py](file:///home/publius/projects/vibe-bcm/src/bcm/validation.py)
- Generalize `check_harmonic_functional_identity` to validate all `gdim` harmonic coordinate functionals $(1, x_1, \dots, x_{\text{gdim}})$.

#### [NEW] [demo_wavespeed_halfspace_3d.py](file:///home/publius/projects/vibe-bcm/examples/bcm/demo_wavespeed_halfspace_3d.py)
- 3D analog of `demo_wavespeed_halfspace.py` with `--tier {smoke,baseline,production}` (Tiers 1–3), `--integrator {cd,rk4}`, `--workers 14`, `--h5-cache`, `--noise-level-rel`.
- Outputs orthogonal 2D slice comparisons (`xz` through lens core $y=0$, `yz` at $x=0$, `xy` horizontal slice at lens depth $z=0.375$), 3D ray profiles, and printed timing/RAM/RMSE diagnostics.

---

### Component 4: 3D Exact Redatuming (Step 1 Moving Receivers + Step 2 Moving Sources)

- [collar.py](file:///home/publius/projects/vibe-bcm/src/bcm/redatuming/collar.py): generalize `CollarGrid` to `gdim in (2, 3)`, add `z_coords` in `build_collar_grid`, `exact_linear_depth_distance_3d`, and `_project_to_ref_cell` in `build_point_eval_matrix`.
- [local_solver.py](file:///home/publius/projects/vibe-bcm/src/bcm/redatuming/local_solver.py): add `create_local_box_collar_mesh_3d`, optional `source_indices` subsetting on `LocalCollarPropagator.precompute`, and `LocalCollarPropagator.precompute_parallel(..., n_workers)` via `spawn` multiprocessing workers for 10×–14× faster 3D local collar precomputation.
- [moving_receivers.py](file:///home/publius/projects/vibe-bcm/src/bcm/redatuming/moving_receivers.py): support `GeometricSurfaceBasis` in `project_boundary_source` and optional `point_indices` restriction in `build_moving_receivers_operator`.
- [moving_sources.py](file:///home/publius/projects/vibe-bcm/src/bcm/redatuming/moving_sources.py) & [forward.py](file:///home/publius/projects/vibe-bcm/src/bcm/forward.py): verify dimension-agnostic Step 2 (`synthesize_boundary_trace`, `assemble_mixed_blagoveshchenskii_rhs`, `move_source_snapshot`, `solve_interior_source`) end-to-end in 3D.
- **3D Exact Redatuming Demo** (`examples/bcm/demo_redatuming_3d.py`):
  - Anti-inverse-crime 3D half-space box $M = [-L, L]^2 \times [-1, 0]$ with linear-depth speed $c(x_1, x_2, x_3) = 1 - x_3$ (and optional deep hidden 3D scatterer below the collar truncation $z_{\text{loc}}$), Hex Q2 GLL SEM on independent full and truncated local meshes.
  - **Step 1 (Moving Receivers $\mathcal{L}$):** reconstructs the interior 3D wavefield (including deep bottom-wall reflections absent from $\Omega_{\text{loc}}$) on orthogonal `xz` and `xy` collar slices.
  - **Step 2 (Moving Sources $\mathcal{L}_{\text{cal}}$):** verifies Eq. (40) synthesized boundary trace and reconstructs the 3D interior wavefield from a buried 3D Gaussian point source $F(t, x)$ purely from boundary traces.

---

### Component 5: 3D Wave Focusing & Domain-of-Influence Steering

- **3D Wave Focusing Demo** (`examples/bcm/demo_wave_focusing_3d.py`):
  - Demonstrates both fundamental BC focusing primitives in a 3D inhomogeneous medium (default: 3D Eq. (26) slow-lens half-space, reusing cached traces from `demo_wavespeed_and_bdf_3d.py` when present or recording standalone via `--tier {smoke,baseline}`):
    1. **3D Domain-of-Influence Steering:** solves $(K_s + \alpha G_s) f_{\text{slab}} = b_s$ and propagates $u^{f_{\text{slab}}}(t, x)$ forward in 3D so $u^{f_{\text{slab}}}(T, x) \approx 1_{M(\Gamma, s)}$ matches the warped 3D travel-time slab.
    2. **3D Localized Wave-Cap Focusing:** computes $f_{\text{cap}} = f_A - f_{\text{slab}}$ (where $f_A$ steers onto $M(\Gamma, s) \cup B(y_0, s + h)$ using oracle-free 3D first-arrival boundary distances) so the 3D wavefield focuses sharply into the localized 3D interior wave cap $W(y_0, s, h)$ centered at $\Phi_c(y_0, s + h/2)$ while canceling elsewhere at $t = T$.
  - Outputs:
    - Orthogonal `xz`, `yz`, and `xy` slices at $t = T$ + 1D lateral/depth focusing profiles and focal contrast metrics (`outputs/wave_focusing_3d_slices_<tier>.png`).
    - Multi-time evolution strip across $t \in (0, T]$ (`outputs/wave_focusing_3d_snapshots_<tier>.png`).
    - Fixed-palette animated GIF of the converging 3D wavefield (`outputs/wave_focusing_3d_<tier>.gif`).

---

### N-to-D 2D → 3D Demo Parity Matrix

| Capability | 2D N-to-D Demo(s) | 3D N-to-D Demo | Status |
| :--- | :--- | :--- | :--- |
| Wave Speed Reconstruction | `demo_wavespeed_halfspace.py`, `demo_wavespeed_two_lenses.py` | `examples/bcm/demo_wavespeed_and_bdf_3d.py` | Implemented & verified |
| Oracle-Free BDF Reconstruction | `demo_bdf_curves.py`, `demo_bdf_two_lenses.py` | `examples/bcm/demo_wavespeed_and_bdf_3d.py` | Implemented & verified |
| Exact Redatuming (Step 1 + Step 2) | `demo_redatuming_2d.py`, `demo_redatuming_disk_2d.py` | `examples/bcm/demo_redatuming_3d.py` | Implemented in this phase |
| Wave Focusing & Steering (+ GIF) | `demo_bcm_control_wave_gif.py`, `demo_bcm_two_lenses_gif.py` | `examples/bcm/demo_wave_focusing_3d.py` | Implemented in this phase |
| Standalone $\alpha$-Selection / Noise Sweep | `demo_bcm_validation_2d.py` | *(Optional follow-up; Stage 0/reciprocity/spectrum covered in 3D tests & demos)* | Optional |

---

## Verification Plan

### Automated Tests

1. **3D Hex GLL SEM & Meshing (`tests/test_hex_sem_3d.py`):**
   - Exact zero off-diagonal mass check for `Hex Q2` & `Q3` GLL (both `divergence` and `non_divergence` with variable $c(x, y, z)$).
   - 3D variable-$c$ MMS $O(h^3)$ $L^2$ convergence for `Hex Q2 GLL` + `rk4` and discrete energy conservation.
   - `create_box_with_active_top_3d` facet area & tag checks for both `hex` and `tet`.
   - Command: `pixi run pytest -v tests/test_hex_sem_3d.py`

2. **3D Stage 0, BDF, Wave Speed & Full Redatuming (`tests/test_3d_bcm_wavespeed_bdf.py`):**
   - Stage 0 3D checks: `GeometricSurfaceBasis` partition of unity & Gram symmetry; 3D discrete reciprocity; 3D Blagoveshchenskii identity; 3D `check_harmonic_functional_identity` across $(1, x_1, x_2, x_3)$; batched-matmul `ConnectingLinearOperator` `< 1e-13` vs. dense; exact depth-slab Schur equivalence on both `reconstruct_coordinate_transform` and `BCVolumeEstimator.prepare_slab`.
   - End-to-end 3D oracle-free first-arrival picking, 3D BDF curve, 3D Proposition 6 wave speed recovery, and 3D Cartesian interpolation.
   - End-to-end 3D Exact Redatuming: parallel `LocalCollarPropagator.precompute_parallel` exactness vs. serial, Step 1 Moving Receivers (capturing bottom-wall reflection), and Step 2 Moving Sources (Eq. (40) boundary trace synthesis + interior 3D source snapshot correlation).
   - Command: `pixi run test-3d`

3. **Full Regression Check (Existing 1D/2D Suites):**
   - Command: `pixi run pytest -q tests/test_dimensions.py tests/test_meshing_cfl.py tests/test_high_order.py tests/test_hex_sem_3d.py tests/test_bcm_temporal.py tests/test_bcm_spatial.py tests/test_bcm_geometric_acquisition.py tests/test_bcm_pipeline.py tests/test_bcm_noise_and_alpha.py tests/test_bdf_oracle_free.py tests/test_wavespeed_recovery.py tests/test_redatuming.py tests/test_3d_bcm_wavespeed_bdf.py`

### Manual Verification
- `pixi run demo-wavespeed-3d --tier baseline --workers 14` (3D Eq. (26) wave speed + oracle-free BDF)
- `pixi run demo-redatuming-3d --tier baseline --workers 14` (3D Step 1 Moving Receivers + Step 2 Moving Sources)
- `pixi run demo-focusing-3d --tier baseline` (3D slab steering + localized wave-cap focusing slices, snapshots, and GIF)
