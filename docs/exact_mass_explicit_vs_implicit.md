# Exact Mass Matrix: Explicit vs. Implicit Time Integration Benchmark

A quantitative accuracy and runtime comparison of the three second-order Newmark-$(\beta, \gamma = 1/2)$ time integrators implemented in [`src/wave_solver/solver.py`](../src/wave_solver/solver.py) when using the **consistent (exact) mass matrix** (`mass_lumping=False`):

| Integrator | Parameters | Effective Step System | Stability | Discrete Energy |
| :--- | :--- | :--- | :--- | :--- |
| **Explicit Central Difference** (`central_difference`) | $\beta = 0,\; \gamma = 1/2$ | $M a_{n+1} = b(t_{n+1}) - K \tilde{u}_{n+1}$ | Conditionally stable ($\Delta t < \Delta t_{\text{crit}}$) | Bounded oscillatory |
| **Implicit Crank-Nicolson / Avg. Accel.** (`average_acceleration`) | $\beta = 1/4,\; \gamma = 1/2$ | $(M + \tfrac{1}{4}\Delta t^2 K) a_{n+1} = b(t_{n+1}) - K \tilde{u}_{n+1}$ | Unconditionally stable | Exact conservation ($\sim 10^{-16}$ drift) |
| **Implicit Newmark-half** (`newmark_half`) | $\beta = 1/2,\; \gamma = 1/2$ | $(M + \tfrac{1}{2}\Delta t^2 K) a_{n+1} = b(t_{n+1}) - K \tilde{u}_{n+1}$ | Unconditionally stable | Bounded oscillatory |

All results below are reproducible via [`examples/forward/demo_explicit_vs_implicit_exact_mass.py`](../examples/forward/demo_explicit_vs_implicit_exact_mass.py):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run python examples/forward/demo_explicit_vs_implicit_exact_mass.py
```

*(Single-threaded BLAS/OpenMP avoids thread oversubscription noise in PETSc/MUMPS; assembly is warmed up once per configuration to separate steady-state numerical setup from one-time FFCx JIT compilation.)*

---

## Executive Summary

1. **No per-step speedup for explicit when using the exact mass matrix (`direct`)**:
   Unlike lumped-mass explicit (which uses a diagonal vector multiply), exact-mass explicit still solves a sparse linear system ($M a_{n+1} = r$) at every step. Because $M$ and $A = M + \beta \Delta t^2 K$ share the exact same sparsity pattern, pre-factorized Cholesky (`linear_solver="direct"`) has virtually identical per-step solve cost for explicit and implicit (`7.52 ms/step` each at 2D $N=128$, $16{,}641$ DOFs). At equal $\Delta t$, explicit only saves ~2× on setup because implicit currently factorizes both $M$ (once for $a_0$) and $A$.
2. **Pure temporal error scales strictly as $1 : 2 : 5$ ($|\beta - 1/12|$), but CN benefits from phase cancellation**:
   - On a spatially linear exact solution (zero spatial error, $\Delta t = 0.01$, $t_{\text{end}} = 0.8$), the temporal $L^2$ errors are `3.889e-04` ($\beta = 0$), `7.776e-04` ($\beta = 1/4$, **2.00×**), and `1.944e-03` ($\beta = 1/2$, **5.00×**).
   - On spatially resolved waves, consistent mass $M$ introduces a slight **spatial phase lead** while implicit stepping introduces a **temporal phase lag**. For **Implicit CN ($\beta = 1/4$)**, these partially cancel, allowing CN at `1.5x–2.5x dt_crit` to match or outperform explicit in total $L^2$ accuracy while running **1.5×–2.6× faster** with machine-precision energy conservation.
   - **Implicit CN ($\beta = 1/4$) strictly dominates Implicit Newmark ($\beta = 1/2$)** across every test: ~2.5× lower temporal error at the same $\Delta t$ and runtime, exact energy conservation, and substantially faster 3D `cg` solves.
3. **Solver choice depends on whether $\Delta t_{\text{crit}}$ is accuracy-limited or mesh-stiffness-limited**:
   - **CFL-adapted mesh where $\Delta t_{\text{crit}}$ matches wave resolution**: **Explicit ($\beta = 0$)** yields the lowest temporal error at matched step size (`1.86%` vs. `3.47%` for CN and `8.70%` for Newmark $\beta = 1/2$).
   - **Locally refined / stiff meshes or spatial-error-dominated problems**: **Implicit CN ($\beta = 1/4$)** wins decisively, stepping at `3x–6x dt_crit` for **3×–6× faster** wall-clock time at `< 1–3%` error.
4. **Iterative `cg` (HYPRE BoomerAMG) vs. `direct` (MUMPS Cholesky)**:
   - At larger 2D ($N = 128$) and 3D ($N = 24$) meshes, `linear_solver="cg"` is **1.9×–2.6× faster** than `direct` for both Explicit and Implicit CN ($\beta = 1/4$).
   - **3D caveat**: `cg` with Implicit Newmark ($\beta = 1/2$) at `3x dt_crit` degrades sharply in 3D (`40.9 ms/step` vs. `9.97 ms/step` for $\beta = 1/4$ at $N=24$) due to higher BoomerAMG operator complexity when stiffness dominates mass.

---

## Experiment 1: 2D Variable-Speed MMS Work-Precision Sweep

- **Setup**: Unit square $[0,1]^2$, uniform $64 \times 64$ CG1 triangles ($4{,}225$ DOFs), $t_{\text{end}} = 0.8$, `linear_solver="direct"`.
- **Manufactured solution**: $u(t,x,y) = \cos(6t + 0.3)\sin(2x + 0.5)\cos(1.5y - 0.2)$, variable speed $c(x,y) = 1 + 0.4\sin(\pi x)\cos(\pi y)$.
- **Exact-mass critical step**: $\Delta t_{\text{crit}} = 0.004454$.

![2D MMS Work-Precision](../outputs/exact_mass_work_precision_2d_mms.png)

| Scheme | $\Delta t / \Delta t_{\text{crit}}$ | Steps | $L^2$ Error | $H^1$ Semi-Error | Setup (s) | Solve (s) | Total (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Explicit ($\beta = 0.0$) | 0.25 | 718 | `1.060e-04` | `6.369e-03` | 0.041 | 29.300 | 29.341 |
| Explicit ($\beta = 0.0$) | 0.50 | 359 | `1.033e-04` | `6.370e-03` | 0.040 | 14.745 | 14.785 |
| Explicit ($\beta = 0.0$) | 0.75 | 239 | `1.037e-04` | `6.370e-03` | 0.039 | 10.073 | 10.112 |
| Explicit ($\beta = 0.0$) | 0.90 | 200 | `1.080e-04` | `6.371e-03` | 0.039 | 8.390 | 8.429 |
| Explicit ($\beta = 0.0$) | 0.95 | 189 | `1.106e-04` | `6.371e-03` | 0.039 | 7.881 | 7.920 |
| Implicit CN ($\beta = 0.25$) | 0.50 | 359 | `1.034e-04` | `6.368e-03` | 0.066 | 14.658 | 14.725 |
| Implicit CN ($\beta = 0.25$) | 0.90 | 200 | `9.935e-05` | `6.368e-03` | 0.063 | 8.325 | 8.389 |
| Implicit CN ($\beta = 0.25$) | 1.50 | 120 | `1.196e-04` | `6.377e-03` | 0.091 | 5.129 | 5.220 |
| Implicit CN ($\beta = 0.25$) | 2.49 | 72 | `2.754e-04` | `6.476e-03` | 0.065 | 3.193 | 3.258 |
| Implicit CN ($\beta = 0.25$) | 3.99 | 45 | `7.272e-04` | `7.144e-03` | 0.065 | 2.111 | 2.177 |
| Implicit CN ($\beta = 0.25$) | 5.99 | 30 | `1.673e-03` | `9.809e-03` | 0.065 | 1.505 | 1.570 |
| Implicit CN ($\beta = 0.25$) | 9.98 | 18 | `4.701e-03` | `2.187e-02` | 0.066 | 1.039 | 1.105 |
| Implicit CN ($\beta = 0.25$) | 16.33 | 11 | `1.257e-02` | `5.621e-02` | 0.065 | 0.751 | 0.816 |
| Implicit Newmark ($\beta = 0.5$) | 0.50 | 359 | `1.086e-04` | `6.368e-03` | 0.064 | 14.710 | 14.775 |
| Implicit Newmark ($\beta = 0.5$) | 0.90 | 200 | `1.398e-04` | `6.374e-03` | 0.065 | 8.305 | 8.371 |
| Implicit Newmark ($\beta = 0.5$) | 1.50 | 120 | `2.910e-04` | `6.453e-03` | 0.065 | 5.161 | 5.226 |
| Implicit Newmark ($\beta = 0.5$) | 2.49 | 72 | `7.791e-04` | `7.104e-03` | 0.065 | 3.221 | 3.287 |
| Implicit Newmark ($\beta = 0.5$) | 3.99 | 45 | `1.995e-03` | `1.043e-02` | 0.065 | 2.159 | 2.224 |
| Implicit Newmark ($\beta = 0.5$) | 5.99 | 30 | `4.490e-03` | `1.980e-02` | 0.067 | 1.547 | 1.614 |
| Implicit Newmark ($\beta = 0.5$) | 9.98 | 18 | `1.243e-02` | `5.245e-02` | 0.068 | 1.088 | 1.156 |
| Implicit Newmark ($\beta = 0.5$) | 16.33 | 11 | `3.285e-02` | `1.378e-01` | 0.067 | 0.753 | 0.820 |

**Observations**:
- Below $\Delta t_{\text{crit}}$, all schemes hit the CG1 spatial error floor ($\approx 1.0 \times 10^{-4}$ in $L^2$, $6.37 \times 10^{-3}$ in $H^1$).
- Implicit CN at `1.5x dt_crit` (`5.22s`) stays near the spatial floor (`1.20e-04`) while running **1.52× faster** than explicit's best stable step (`0.95x dt_crit`, `7.92s`).
- Because complex UFL volume forcing $F(t, x)$ dominates per-step assembly time (~41 ms/step at $N=64$), cutting the number of steps with implicit integration reduces runtime almost proportionally.

---

## Experiment 2: 2D Free Standing Wave DOF Scaling (`direct` vs. `cg`, Zero RHS Cost)

- **Setup**: Homogeneous Neumann standing wave $u(t,x,y) = \cos(2\sqrt{2}\pi t)\cos(2\pi x)\cos(2\pi y)$ with $c=1, F=0, f=0$ on $[0,1]^2$, $t_{\text{end}} = 1.0$, $N \in \{16, 32, 64, 128\}$. Zero RHS assembly isolates pure linear-solver and time-stepping cost.

![2D Scaling Direct vs CG](../outputs/exact_mass_2d_scaling_direct_vs_cg.png)

### Finest Mesh Results: $N = 128$ ($16{,}641$ DOFs, $\Delta t_{\text{crit}} = 0.002948$)

| Linear Solver | Scheme | Steps | KSP It | Setup (s) | Solve (s) | Total (s) | ms/step | $L^2$ Error | Energy Drift |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct` | Exp $\beta = 0.0$ (`0.85x`) | 399 | 1 | 0.088 | 3.000 | 3.088 | 7.52 | `6.157e-04` | `1.24e-04` |
| `direct` | Imp $\beta = 0.25$ (`0.85x`) | 399 | 1 | 0.166 | 3.002 | 3.168 | 7.52 | `4.913e-04` | `9.00e-16` |
| `direct` | Imp $\beta = 0.25$ (`2.5x`) | 136 | 1 | 0.164 | 1.049 | 1.212 | 7.71 | `3.932e-04` | `5.40e-16` |
| `direct` | Imp $\beta = 0.25$ (`5.0x`) | 68 | 1 | 0.163 | 0.524 | 0.687 | 7.70 | `2.758e-03` | `7.20e-16` |
| `direct` | Imp $\beta = 0.5$ (`2.5x`) | 136 | 1 | 0.163 | 1.043 | 1.206 | 7.67 | `1.540e-03` | `1.07e-03` |
| `direct` | Imp $\beta = 0.5$ (`5.0x`) | 68 | 1 | 0.164 | 0.532 | 0.695 | 7.82 | `7.739e-03` | `4.27e-03` |
| `cg` | Exp $\beta = 0.0$ (`0.85x`) | 399 | 10 | 0.026 | 1.610 | 1.636 | 4.04 | `6.157e-04` | `1.24e-04` |
| `cg` | Imp $\beta = 0.25$ (`0.85x`) | 399 | 8 | 0.040 | 1.313 | 1.353 | 3.29 | `4.913e-04` | `9.00e-16` |
| `cg` | Imp $\beta = 0.25$ (`2.5x`) | 136 | 3 | 0.043 | 0.581 | **0.624** | 4.27 | **`3.932e-04`** | **`5.40e-16`** |
| `cg` | Imp $\beta = 0.25$ (`5.0x`) | 68 | 4 | 0.046 | 0.492 | 0.538 | 7.24 | `2.758e-03` | `7.20e-16` |
| `cg` | Imp $\beta = 0.5$ (`2.5x`) | 136 | 3 | 0.046 | 0.853 | 0.899 | 6.27 | `1.540e-03` | `1.07e-03` |
| `cg` | Imp $\beta = 0.5$ (`5.0x`) | 68 | 5 | 0.047 | 0.621 | 0.668 | 9.14 | `7.739e-03` | `4.27e-03` |

**Observations**:
- At $N = 128$, **`cg` + Implicit CN (`2.5x dt_crit`)** achieves the best accuracy (`3.932e-04`, 36% *lower* error than explicit at `0.85x` due to spatial-lead/temporal-lag cancellation), exact energy conservation (`5.40e-16`), and fastest runtime among accurate configurations (**`0.624s`**, **2.6× faster** than `cg` explicit and **4.9× faster** than `direct` explicit).
- With `direct`, setup is ~2× higher for implicit (`0.164s` vs. `0.088s`), while per-step solve time is essentially identical (`7.5–7.8 ms/step`).
- With `cg`, BoomerAMG converges in 10 iterations on $M$ (cheap shallow V-cycles) and 3–5 iterations on $A$ (deeper V-cycles as $\beta \Delta t^2$ grows, raising per-step cost from `3.29 ms` to `9.14 ms`, though fewer steps still net a substantial win for $\beta = 1/4$).

---

## Experiment 3: 2D Acoustic-Lens Boundary-Source Propagation (Adapted vs. Locally Stiff Mesh)

- **Setup**: $[0,2] \times [0,1]$ domain with slow circular acoustic lens $c(x,y) \in [0.7, 2.0]$, 3 Hz Ricker Neumann boundary pulse on the left edge ($t_{\text{end}} = 1.25$, `linear_solver="direct"`). Temporal error is measured against a fine-$\Delta t$ Crank-Nicolson reference on the same mesh.

![2D Lens Adapted vs Stiff](../outputs/exact_mass_lens_adapted_vs_stiff.png)

### Case A: CFL-Adapted Mesh ($2{,}534$ triangles, $1{,}329$ DOFs, $\Delta t_{\text{crit}} = 0.008070$)

| Scheme | $\Delta t / \Delta t_{\text{crit}}$ | $\Delta t$ | Steps | Total (s) | Rel $L^2$ vs. Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Explicit ($\beta = 0.0$) | 0.85 | 0.00687 | 182 | 0.131 | **`1.861e-02`** |
| Implicit CN ($\beta = 0.25$) | 0.85 | 0.00687 | 182 | 0.136 | `3.466e-02` |
| Implicit CN ($\beta = 0.25$) | 2.01 | 0.01623 | 77 | 0.068 | `1.894e-01` |
| Implicit CN ($\beta = 0.25$) | 3.97 | 0.03205 | 39 | 0.043 | `5.903e-01` |
| Implicit Newmark ($\beta = 0.5$) | 0.85 | 0.00687 | 182 | 0.137 | `8.703e-02` |
| Implicit Newmark ($\beta = 0.5$) | 2.01 | 0.01623 | 77 | 0.068 | `4.276e-01` |

### Case B: Locally Refined / Stiff Mesh ($1{,}906$ triangles, $1{,}008$ DOFs, $\Delta t_{\text{crit}} = 0.001152$)

| Scheme | $\Delta t / \Delta t_{\text{crit}}$ | $\Delta t$ | Steps | Total (s) | Rel $L^2$ vs. Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Explicit ($\beta = 0.0$) | 0.85 | 0.00098 | 1276 | 0.655 | `5.768e-04` |
| Implicit CN ($\beta = 0.25$) | 0.85 | 0.00098 | 1276 | 0.640 | `4.462e-04` |
| Implicit CN ($\beta = 0.25$) | 3.00 | 0.00345 | 362 | **0.196** | **`8.232e-03`** |
| Implicit CN ($\beta = 0.25$) | 5.99 | 0.00691 | 181 | **0.105** | **`3.360e-02`** |
| Implicit CN ($\beta = 0.25$) | 10.04 | 0.01157 | 108 | 0.069 | `9.448e-02` |
| Implicit Newmark ($\beta = 0.5$) | 3.00 | 0.00345 | 362 | 0.188 | `2.093e-02` |
| Implicit Newmark ($\beta = 0.5$) | 5.99 | 0.00691 | 181 | 0.101 | `8.429e-02` |
| Implicit Newmark ($\beta = 0.5$) | 10.04 | 0.01157 | 108 | 0.068 | `2.330e-01` |

**Observations**:
- On the **CFL-adapted mesh**, $\Delta t_{\text{crit}} = 0.0081$ is already close to the temporal sampling limit of the 3 Hz Ricker wavelet, so stepping beyond `dt_crit` rapidly degrades waveform accuracy—making **Explicit ($\beta = 0$)** the best choice at matched cost.
- On the **locally stiff mesh**, a small refined patch shrinks $\Delta t_{\text{crit}}$ by 7×, forcing explicit to take 1,276 steps (`0.655s`). **Implicit CN ($\beta = 1/4$)** steps smoothly over the local CFL restriction to reach `< 1%` error in `0.196s` (**3.3× faster**) and `3.36%` error in `0.105s` (**6.2× faster**, visually indistinguishable along the centerline).

---

## Experiment 4: 3D Tetrahedral Scaling (`direct` vs. `cg`)

- **Setup**: Unit cube $[0,1]^3$, uniform CG1 tetrahedra $N \in \{8, 12, 16, 20, 24\}$ ($729$ to $15{,}625$ DOFs), standing wave $u(t,x,y,z) = \cos(\sqrt{3}\pi t)\cos(\pi x)\cos(\pi y)\cos(\pi z)$, $c=1, F=0, f=0$, $t_{\text{end}} = 0.5$.

![3D Tetrahedral Scaling](../outputs/exact_mass_3d_scaling_direct_vs_cg.png)

### Finest 3D Mesh Results: $N = 24$ ($15{,}625$ DOFs, $\Delta t_{\text{crit}} = 0.010787$)

| Linear Solver | Scheme | Steps | KSP It | Setup (s) | Solve (s) | Total (s) | ms/step | $L^2$ Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct` | Exp $\beta = 0.0$ (`0.85x`) | 55 | 1 | 0.253 | 0.510 | 0.763 | 9.28 | `1.606e-03` |
| `direct` | Imp $\beta = 0.25$ (`3.0x`) | 15 | 1 | 0.481 | 0.163 | 0.644 | 10.84 | `1.913e-03` |
| `direct` | Imp $\beta = 0.5$ (`3.0x`) | 15 | 1 | 0.504 | 0.162 | 0.666 | 10.79 | `3.103e-03` |
| `cg` | Exp $\beta = 0.0$ (`0.85x`) | 55 | 11 | 0.082 | 0.288 | 0.371 | 5.24 | `1.606e-03` |
| `cg` | Imp $\beta = 0.25$ (`3.0x`) | 15 | 4 | 0.143 | 0.150 | **0.292** | 9.97 | `1.913e-03` |
| `cg` | Imp $\beta = 0.5$ (`3.0x`) | 15 | 4 | 0.218 | 0.614 | 0.832 | 40.93 | `3.103e-03` |

**Observations**:
- In 3D, sparse Cholesky fill-in scales steeply, making `direct` setup (`0.48–0.50s` for implicit) dominate short runs and making `cg` **2.1×–2.2× faster** overall at $N = 24$.
- **`cg` + Implicit CN ($\beta = 1/4$, `3x dt_crit`)** is the fastest overall (`0.292s`) while keeping $L^2$ error within 19% of explicit (`1.913e-03` vs. `1.606e-03`).
- **`cg` + Implicit Newmark ($\beta = 1/2$, `3x dt_crit`)** is **2.85× slower** than CN (`0.832s` vs. `0.292s`) and **1.62× less accurate** (`3.103e-03`), because doubling $\beta$ increases HYPRE BoomerAMG's 3D coarsening complexity per iteration.

---

## Practical Selection Guide (Exact Mass Matrix)

| Scenario | Recommended Configuration | Why |
| :--- | :--- | :--- |
| **General default (2D or 3D, exact mass)** | `average_acceleration` ($\beta = 1/4$) + `linear_solver="cg"` (for $> 3{,}000$ DOFs) or `"direct"` (small 2D), $\Delta t \approx 1.5\text{--}3\times \Delta t_{\text{crit}}$ | Best work-precision ratio, exact energy conservation, avoids $\beta=1/2$'s 2.5× larger error and 3D AMG slowdown. |
| **Locally refined / geometrically stiff mesh** | `average_acceleration` ($\beta = 1/4$), $\Delta t$ chosen by physical wave frequency | Steps cleanly over local CFL bottlenecks for 3×–10× speedup over explicit. |
| **CFL-adapted mesh where $\Delta t_{\text{crit}}$ already matches pulse resolution** | `central_difference` ($\beta = 0$) at $0.8\text{--}0.9\times \Delta t_{\text{crit}}$ | Lowest temporal error constant ($1/12$ vs. $2/12$ for CN) and 2× smaller `direct` setup. |
| **Need maximum explicit speed (willing to trade exact mass dispersion)** | `central_difference` ($\beta = 0$) + `mass_lumping=True` (CG1 only) | Eliminates linear solves altogether (diagonal fast path) and enlarges $\Delta t_{\text{crit}}$ by ~1.7×–2×; see [`demo_mass_lumping_comparison.py`](../examples/forward/demo_mass_lumping_comparison.py). |

---

## Implementation Notes & Potential Optimizations in `WaveSolver`

Two minor implementation overheads in [`src/wave_solver/solver.py`](../src/wave_solver/solver.py) were surfaced during benchmarking:

1. **Redundant $M$ factorization for implicit runs** (`solver.py` lines 292–297, 382–391): `assemble()` currently creates and factorizes `_M_ksp` even when `beta > 0`, solely to solve $M a_0 = b(0) - K u_0$ once at $t = 0$. This roughly doubles `direct` setup time for implicit runs (and could be replaced by a one-off Jacobi-CG solve for $a_0$, or skipped when $u_0 = 0$ and $b(0) = 0$).
2. **FFCx JIT recompilation per `(beta, dt)`** (`solver.py` lines 370–390): `alpha = tc.beta * tc.dt * tc.dt` is embedded as a Python float literal inside `A_form` rather than a `fem.Constant`, incurring ~180–250 ms of FFCx C-code compilation the first time each distinct `(beta, dt)` is assembled. Wrapping `alpha` in a `fem.Constant` would eliminate repeat JIT overhead during timestep sweeps.
