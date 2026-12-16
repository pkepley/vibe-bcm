# Boundary Control (BC) Solver: Summary of Executed Examples

A quantitative summary of the Boundary Control (BC) validation benchmarks and wave-steering animations run with [`src/bcm/`](../src/bcm/) and [`src/wave_solver/`](../src/wave_solver/) on curved isoparametric 2D P2 domains.

All experiments were executed in `float64` precision on an **AMD Ryzen 9 3950X (16 physical cores / 32 threads, 62 GiB RAM)** using single-core subprocess workers (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) for trace recording and the 4th-order energy-conserving `suzuki4` time integrator (except where explicitly comparing integrators).

---

## Overview Table

| # | Example | Domain & Wave Speed $c(x)$ | Active Boundary $\Gamma$ | Basis ($N_{x,s} \times N_{t,s} = N$) | Solver & $\alpha$ | Key Result | Reproducible Command |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Validation suite & volume curve | Curved P2 disk ($c \equiv 1$) + quarter-annulus | Full circle (direct & 2× coarse) + outer arc | `45×33=1,485` (direct), `22×33=726` (coarse), `13×13=169` (annulus) | PCG (`gram_lu`), $\alpha \in [10^{-6}, 10^{-4}]$ | Reciprocity $\le 2.2\times 10^{-13}$, Blagoveshchenskii $6.0\times 10^{-8}$, $\lambda_{\min} \ge -1.5\times 10^{-16}$ | `pixi run demo-bcm` |
| **2** | Full-boundary control wave GIF | Curved P2 unit disk ($c \equiv 1$, `h=0.14`) | Full boundary $\partial\Omega$ | P1: `45×33 = 1,485` ($T=1.2$) | PCG (`gram_lu`), $\alpha = 10^{-5}$ | $u^f(T) \in [0.9993, 1.0008]$ (`0.013%` rel. $L^2$ err vs. $1$), $\hat{m}=3.1416$ (`0.0011%` err) | `pixi run demo-bcm-gif` |
| **3** | Quarter-arc control wave (Baseline) | Curved P2 unit disk ($c \equiv 1$, `h=0.12`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P1: `15×33 = 495` ($T=1.2$) | PCG (`gram_lu`), $\alpha = 10^{-5}$ | Sculpted partial $\mathbf{1}_{M(1.2)}$ with Q3 shadow; $\hat{m}=2.2591$ vs. `2.4095` (`6.24%` err) | `pixi run demo-bcm-gif-arc` |
| **4** | Quarter-arc control wave (Tier 3) | Curved P2 unit disk ($c \equiv 1$, `h=0.04`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P2: `81×117 = 9,477` ($T=1.2$) | Direct Cholesky, $\alpha = 10^{-6}$ | Razor-sharp $\partial M(1.2)$ cusp; $\hat{m}=2.3369$ vs. `2.4095` (`3.01%` err), `6m 22s` total | See Example 4 below |
| **5** | Two-lens inhomogeneous control wave | Variable-$c$ adapted P2 disk ($c \in [0.50, 1.75]$, `h=0.055`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P2: `59×102 = 6,018` ($T=1.05$) | Direct Cholesky, $\alpha = 10^{-6}$ | Warped $\partial M_c(1.05)$ bulges past fast lens & indents through slow lens; $\hat{m}=2.2359$ vs. `2.3174` (`3.52%` err) | `pixi run demo-bcm-gif-lenses` |

---

## Example 1: Curved-Domain Mandatory Validation Suite & Volume Recovery

- **Script**: [`examples/bcm/demo_bcm_validation_2d.py`](../examples/bcm/demo_bcm_validation_2d.py) (`pixi run demo-bcm`)
- **Purpose**: Execute all three mandatory validation checks from Section 7 of [boundary_control_solver_specification_fenicsx.md](../plans/bcm/boundary_control_solver_specification_fenicsx.md), verify independent coarser curved boundary mesh projection and matrix-free FFT equivalence, benchmark time integrators on the Blagoveshchenskii identity, and recover the Euclidean area curve $m(\tau) = \pi\tau(2 - \tau)$ on the unit disk.

### Validation Metrics

| Configuration | $N_{x,s} \times N_{t,s} = N$ | Discrete Reciprocity | Blagoveshchenskii Rel. Err | $\|M - M^T\|_F / \|M\|_F$ | $\lambda_{\min}(\tilde{K})$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Curved P2 Disk (direct, $h=0.14$, $N_{\text{fem}}=832$) | `45 × 33 = 1,485` | `7.564e-14` | `5.997e-08` | `1.876e-15` | `-1.500e-16` |
| Curved P2 Disk (2× coarse curved mesh, `max_proj_dist=5.9e-5`) | `22 × 33 = 726` | `2.358e-14` | `2.022e-07` | `1.650e-15` | `-8.306e-19` |
| Curved P2 Quarter-Annulus (outer arc $\Gamma$, $|\Gamma|=1.570796$) | `13 × 13 = 169` | `2.185e-13` | `3.943e-06` | `1.720e-15` | `-2.350e-18` |

### Integrator Benchmark (Blagoveshchenskii Identity on Curved Disk)

| Integrator | Substeps per $\Delta t_r$ | Max Relative Error |
| :--- | :---: | :--- |
| `average_acceleration` (2nd-order Crank-Nicolson) | 2 | `1.276e-04` |
| `suzuki4` (4th-order symmetric CN composition) | 1 | `2.426e-07` |
| `rk4` (4th-order explicit Runge-Kutta) | 4 | `3.160e-08` |

### Key Takeaways
- **Matrix-free FFT equivalence**: `ConnectingLinearOperator @ v` matched dense `K_tilde @ v` to `6.943e-16` relative error.
- **Discrete rank theorem**: The eigenvalue spectrum of $\tilde{K}$ drops sharply to $10^{-20}$ right at index $k = 832 = N_{\text{fem}}$, directly reflecting $\operatorname{rank}(W^*W) \le \dim V_{\text{fem}}$.
- **Coarse curved boundary projection**: Cutting $N_{x,s}$ in half via `coarsen_boundary_mesh_1d` + `from_coarse_boundary_mesh` ($C = P^T C_{\text{fine}}$, $G_x = P^T G_{x,\text{fine}} P$) preserved machine-precision reciprocity (`2.36e-14`) and produced a volume recovery curve virtually indistinguishable from the direct submesh trace.

---

## Example 2: Full-Boundary Control Wave Animation ($K f = b$ on Unit Disk)

- **Script**: [`examples/bcm/demo_bcm_control_wave_gif.py`](../examples/bcm/demo_bcm_control_wave_gif.py) (`pixi run demo-bcm-gif`)
- **Setup**: Reused `outputs/bcm_disk_traces.h5` (curved P2 unit disk, $c \equiv 1$, $h_{\text{scale}} = 0.14$, $T = 1.2$, $N_{x,s} = 45$, $N_{t,s} = 33$, $N = 1{,}485$, $\alpha = 10^{-5}$).
- **Results**:
  - PCG (`gram_lu`): `650` iterations, relative residual `8.89e-13`.
  - Volume recovery: $\hat{m} = 3.141558$ vs. exact $\pi = 3.141593$ (**`0.0011%`** relative error).
  - Final interior state at $t = T$: $u^{f_\alpha}(T, x) \in [0.9993, 1.0008]$ everywhere on the disk (**`0.013%`** relative $L^2$ error vs. the constant target $u \equiv 1$).
- **Physical behavior**: A radially symmetric inward-propagating wave launches from the entire circle $r = 1$, smoothly lifts the interior from $0$ toward $1$, and locks flat onto $u \equiv 1$ at $t = T$.

---

## Examples 3 & 4: Partial-Boundary Quarter-Circle Arc Control Wave (Baseline vs. Tier 3)

- **Script**: [`examples/bcm/demo_bcm_control_wave_gif.py`](../examples/bcm/demo_bcm_control_wave_gif.py)
  - Baseline: `pixi run demo-bcm-gif-arc`
  - Tier 3:
    ```bash
    pixi run python examples/bcm/demo_bcm_control_wave_gif.py \
      --gamma quarter-arc --h-scale 0.04 --control-degree 2 --n-ts 117 --substeps 6 \
      --alpha 1e-6 --solver direct --subdivide 2 --workers 14 \
      --h5 outputs/bcm_disk_quarter_arc_tier3_traces.h5 \
      --output-gif outputs/bcm_control_wave_disk_quarter_arc_tier3.gif \
      --output-strip outputs/bcm_control_wave_disk_quarter_arc_tier3_snapshots.png
    ```
- **Setup**: Curved P2 unit disk ($c \equiv 1$, $T = 1.2$) built with `create_adapted_disk_with_arc_2d` so the active boundary $\Gamma = \{(\cos\theta, \sin\theta) : \theta \in [0, \pi/2]\}$ has exact mesh vertices at $(1, 0)$ and $(0, 1)$, with homogeneous Neumann boundary condition $c^2 \partial_\nu u = 0$ on the remaining $3/4$ circle.
- **Target state**: Partial indicator $\mathbf{1}_{M(1.2)}$ covering the domain of influence $\{x \in \Omega : \operatorname{dist}(x, \Gamma) \le 1.2\}$ (exact Euclidean area `2.409495`), leaving a curved shadow region in Q3 bounded by two intersecting circular arcs of radius $1.2$ centered at $(1, 0)$ and $(0, 1)$ meeting at a sharp cusp on the diagonal $y = x$.

### Baseline vs. Tier 3 Comparison

| Metric | Example 3: Baseline | Example 4: Tier 3 |
| :--- | :--- | :--- |
| Mesh `h_scale` / $N_{\text{fem}}$ | `0.12` / `1,173` | `0.04` / `9,405` |
| Spatial control space ($N_{x,s}$) | P1 (`15`) | P2 (`81`) |
| Temporal splines ($N_{t,s}$, $\Delta t_s$) | `33` (`0.0333`) | `117` (`0.0100`) |
| Total control DOFs $N$ | `495` | `9,477` (`19.1×`) |
| Recording grid ($N_{t,r}$, $\Delta t_r$) | `577` (`4.17 ms`) | `1,441` (`1.67 ms`) |
| Trace tensor $D$ size | `1.04 MB` | `75.64 MB` |
| Recording wall time | `8.06 s` (4 workers) | `296.39 s` (14 workers) |
| Discrete reciprocity | — | `4.616e-14` |
| $\tilde{K}$ assembly & asymmetry | — | `10.80 s`, `5.455e-15` |
| Control solve ($\alpha$) | PCG, `529` iters ($\alpha = 10^{-5}$, `8.63e-13`) | Direct Cholesky, `9.91 s` ($\alpha = 10^{-6}$, `3.90e-15`) |
| Total wall time (incl. GIF) | `~57 s` | `6m 22s` |
| Recovered area $\hat{m}(1.20)$ (exact `2.4095`) | `2.2591` (`6.24%` err) | **`2.3369` (`3.01%` err)** |

### Key Takeaways
- **Endpoint pulse focusing**: Because points in the far lobes of $M(1.2)$ are only reachable from near the endpoints $(1, 0)$ and $(0, 1)$, the optimal control automatically fires strong early pulses at both arc endpoints accompanied by a canceling negative trough in the middle of the arc; at $t = T$, the interfering wavefronts snap cleanly onto $\mathbf{1}_{M(1.2)}$.
- **Refinement impact**: Refining $N$ by `19×` and reducing $\alpha$ to `1e-6` halved the volume error (`6.24%` $\to$ `3.01%`), eliminated interior ringing, and resolved the exact cusp in Q3 to a crisp step transition.

---

## Example 5: Inhomogeneous Two-Lens Medium with Opposite Velocity Contrasts

- **Script**: [`examples/bcm/demo_bcm_two_lenses_gif.py`](../examples/bcm/demo_bcm_two_lenses_gif.py) (`pixi run demo-bcm-gif-lenses`)
- **Wave speed field** (`GaussianLensSpeed` in [`src/bcm/geometries.py`](../src/bcm/geometries.py)):
  $$c(x, y) = 1.0 + 0.75 \exp\!\left(-\frac{(x + 0.25)^2 + (y - 0.35)^2}{2 \cdot 0.24^2}\right) - 0.50 \exp\!\left(-\frac{(x - 0.30)^2 + (y + 0.25)^2}{2 \cdot 0.16^2}\right)$$
  - **Wide high-velocity lens**: center $(-0.25, +0.35)$, $\sigma = 0.24$ ($\text{FWHM} \approx 0.57$), peak $c_{\max} \approx 1.75$.
  - **Narrow low-velocity lens**: center $(+0.30, -0.25)$, $\sigma = 0.16$ ($\text{FWHM} \approx 0.38$), min $c_{\min} \approx 0.50$ (`3.5×` total velocity contrast).
- **Discretization**: Variable-$c$ adapted curved P2 unit disk (`h_scale = 0.055`, $h \in [0.025, 0.095]$ refined automatically inside the slow lens; $N_{\text{fem}} = 5{,}006$), Q1 quarter-circle arc P2 control ($N_{x,s} = 59$), $T = 1.05$, $N_{t,s} = 102$ ($\Delta t_s = 0.01$, $N_{t,r} = 1{,}261$), $N = 6{,}018$, $\alpha = 10^{-6}$, direct Cholesky.
- **Reference geometry**: Exact geodesic travel time $d_c(x, \Gamma)$ solved via 2D Godunov Fast Sweeping ($301 \times 301$ grid) to plot the live expanding wavefront $d_c(x, \Gamma) = t$ and exact domain-of-influence boundary $\partial M_c(1.05)$.

### Results (Total wall time: `3m 3s`)
- **Recording (14 workers)**: `113.70 s` (`D` shape `(59, 59, 1261)`, `35.12 MB`).
- **Discrete reciprocity**: `1.854e-14` on the variable-$c$ adapted curved P2 mesh.
- **$\tilde{K}$ assembly (`6018 × 6018`)**: `3.76 s`, raw asymmetry `6.054e-15`.
- **Direct Cholesky solve**: `2.49 s`, relative residual `1.73e-15`.
- **Euclidean volume recovery**: $\hat{m}(1.05) = 2.2359$ vs. eikonal geodesic ball area $|M_c(1.05)| = 2.3174$ (**`3.52%`** relative error), recovered strictly from boundary data on $\Gamma$ without interior access.
- **Physical behavior**: The wave accelerates and bulges deeply into Q2/Q3 behind the wide fast lens while refracting with shorter wavelengths and indenting sharply through the narrow slow lens, matching the exact warped eikonal boundary $\partial M_c(1.05)$ and leaving the shadow region flat at zero.

---

## Generated Artifacts Reference (`outputs/`)

| File | Description | Source Example |
| :--- | :--- | :--- |
| `outputs/bcm_validation_diagnostics.png` | 3-panel plot: discrete reciprocity, integrator Blagoveshchenskii errors, $\tilde{K}$ spectrum | Example 1 (`demo-bcm`) |
| `outputs/bcm_disk_volume_recovery.png` | Recovered Euclidean area $\hat{m}(\tau)$ vs. exact $\pi\tau(2-\tau)$ (direct & 2× coarse) | Example 1 (`demo-bcm`) |
| `outputs/bcm_disk_traces.h5` | Archived full-circle curved P2 disk traces (`45×45×577`, `9.44 MB`) | Examples 1 & 2 |
| `outputs/bcm_control_wave_disk.gif` | Animated wave $u^{f_\alpha}(t, x)$ steering the full disk to $u \equiv 1$ (`115` frames) | Example 2 (`demo-bcm-gif`) |
| `outputs/bcm_control_wave_snapshots.png` | 6-frame static strip of the full-disk control wave | Example 2 (`demo-bcm-gif`) |
| `outputs/bcm_disk_quarter_arc_traces.h5` | Archived baseline quarter-arc traces (`15×15×577`) | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_control_wave_disk_quarter_arc.gif` | Baseline quarter-arc control wave animation (`117` frames) | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_control_wave_disk_quarter_arc_snapshots.png` | 6-frame static strip of the baseline quarter-arc control wave | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_disk_quarter_arc_tier3_traces.h5` | Archived Tier 3 quarter-arc traces (`81×81×1441`, `75.6 MB`) | Example 4 |
| `outputs/bcm_control_wave_disk_quarter_arc_tier3.gif` | Tier 3 high-resolution quarter-arc control wave animation (`111` frames) | Example 4 |
| `outputs/bcm_control_wave_disk_quarter_arc_tier3_snapshots.png` | 6-frame static strip of the Tier 3 quarter-arc control wave | Example 4 |
| `outputs/bcm_disk_two_lenses_traces.h5` | Archived two-lens variable-$c$ traces (`59×59×1261`, `35.1 MB`) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_control_wave_two_lenses.gif` | Two-lens control wave animation with live eikonal wavefront (`111` frames, 33 fixed levels) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_control_wave_two_lenses_snapshots.png` | 7-panel static strip ($c(x)$ map + 6 wave snapshots) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_two_lenses_mesh.png` | 3-panel adapted curved P2 mesh on $c(x)$, element size $h_K$, and local CFL diagnostics | Example 5 (`--mesh-only`) |
