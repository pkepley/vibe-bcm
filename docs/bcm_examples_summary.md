# Boundary Control (BC) Solver: Summary of Executed Examples

A quantitative summary of the Boundary Control (BC) validation benchmarks and wave-steering animations run with [`src/bcm/`](../src/bcm/) and [`src/wave_solver/`](../src/wave_solver/) on curved isoparametric 2D P2 domains.

> [!NOTE]
> **Inverse-crime remediation completed (2026-12-19).** The original tables below document the
> initial **exact-Galerkin, noise-free** baseline (now retained as an explicit
> `--acquisition-mode exact_galerkin` code-verification option). All demos now default to
> mesh-independent **discrete receiver acquisition** (`--acquisition-mode discrete_receivers`)
> with a $c$-independent `GeometricBoundaryBasis`, non-commensurate $\Delta t_{\text{fem}}$,
> configurable noise (`--noise-level-rel` / `--trace-noise-rel`, including `0.0` noise-free),
> oracle-free first-arrival BDF estimation, and independent finer meshes for wave replays and
> eikonal ceilings. See the side-by-side comparison below and
> [bcm_inverse_crime_deficiencies.md](bcm_inverse_crime_deficiencies.md).

> [!NOTE]
> **Dirichlet-to-Neumann (D-to-N) support added (2026-12-20).** All 7 BCM demos now accept
> `--bc-type {neumann,dirichlet}` (default `neumann`), writing `_dton`-suffixed archives, plots,
> and GIFs. For complete D-to-N benchmark tables, relative-$\alpha$ scaling, the $t = T$ Dirichlet
> boundary layer, and P2 optical-branch findings, see
> [dton_implementation_notes.md](dton_implementation_notes.md).

All experiments were executed in `float64` precision on an **AMD Ryzen 9 3950X (16 physical cores / 32 threads, 62 GiB RAM)** using single-core subprocess workers (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) for trace recording and the 4th-order energy-conserving `suzuki4` time integrator (except where explicitly comparing integrators).

---

## Overview Table

| # | Example | Domain & Wave Speed $c(x)$ | Active Boundary $\Gamma$ | Basis ($N_{x,s} \times N_{t,s} = N$) | Solver & $\alpha$ | Key Result | Reproducible Command |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Validation suite & volume curve | Curved P2 disk ($c \equiv 1$) + quarter-annulus | Full circle (direct & 2× coarse) + outer arc | `45×33=1,485` (direct), `22×33=726` (coarse), `13×13=169` (annulus) | PCG (`gram_lu`), $\alpha \in [10^{-6}, 10^{-4}]$ | Reciprocity $\le 2.2\times 10^{-13}$, Blagoveshchenskii $6.0\times 10^{-8}$, $\lambda_{\min} \ge -1.5\times 10^{-16}$ | `pixi run demo-bcm` |
| **2** | Full-boundary control wave GIF | Curved P2 unit disk ($c \equiv 1$, `h=0.14`) | Full boundary $\partial\Omega$ | P1: `45×33 = 1,485` ($T=1.2$) | PCG (`gram_lu`), $\alpha = 10^{-5}$ | $u^f(T) \in [0.9993, 1.0008]$ (`0.013%` rel. $L^2$ err vs. $1$), $\hat{m}=3.1416$ (`0.0011%` err) | `pixi run demo-bcm-gif` |
| **3** | Quarter-arc control wave (Baseline) | Curved P2 unit disk ($c \equiv 1$, `h=0.12`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P1: `15×33 = 495` ($T=1.2$) | PCG (`gram_lu`), $\alpha = 10^{-5}$ | Sculpted partial $\mathbf{1}_{M(1.2)}$ with Q3 shadow; $\hat{m}=2.2591$ vs. `2.4095` (`6.24%` err) | `pixi run demo-bcm-gif-arc` |
| **4** | Quarter-arc control wave (Tier 3) | Curved P2 unit disk ($c \equiv 1$, `h=0.04`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P2: `81×117 = 9,477` ($T=1.2$) | Direct Cholesky, $\alpha = 10^{-6}$ | Razor-sharp $\partial M(1.2)$ cusp; $\hat{m}=2.3369$ vs. `2.4095` (`3.01%` err), `6m 22s` total | See Example 4 below |
| **5** | Two-lens inhomogeneous control wave (Baseline) | Variable-$c$ adapted P2 disk ($c \in [0.50, 1.75]$, `h=0.055`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P2: `59×102 = 6,018` ($T=1.05$) | Direct Cholesky, $\alpha = 10^{-6}$ | Warped $\partial M_c(1.05)$ bulges past fast lens & indents through slow lens; $\hat{m}=2.2359$ vs. `2.3174` (`3.52%` err) | `pixi run demo-bcm-gif-lenses` |
| **6** | Two-lens inhomogeneous control wave (Tier 3) | Variable-$c$ adapted P2 disk ($c \in [0.50, 1.75]$, `h=0.04`) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | P2: `81×137 = 11,097` ($T=1.05$) | Direct Cholesky, $\alpha = 10^{-7}$ | Sharper plateau across fast/slow lenses & slow-lens cusp; $\hat{m}=2.2633$ vs. `2.3196` (`2.42%` err), `~7m 07s` cold / `1m 13s` cached | `pixi run demo-bcm-gif-lenses-tier3` |
| **7** | BDF specification suite (Tests 1–3) | Flat rectangle ($c\equiv 1$), curved P2 disk ($c\equiv 1$ & heterogeneous $c\in[0.75,1.60]$) | Top segment $[-1.5,1.5]\times\{0\}$ & arc $[-2\pi/3,2\pi/3]$ | P1: `95×77` (Test 1), `~150×57` (Tests 2–3) | Direct Cholesky, $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}\}$ | Check 2 $O(h)$ convergence `0.0319→0.0079`; Test 1 BC RMSE `0.0172` (total `0.0252`) | `pixi run demo-bdf` |
| **8** | Two-lens disk BDF (Baseline vs. Tier 3 + auto $\alpha$) | Variable-$c$ adapted P2 disk ($c \in [0.50, 1.75]$) | Q1 quarter-circle arc $\theta \in [0, \pi/2]$ | Baseline `59×102=6,018` vs. Tier 3 `81×137=11,097` ($T=1.05$) | Direct Cholesky, auto Morozov $\alpha^*$ | Tier 3 cuts pure BC RMSE by 46% at $s=0.30$ (`0.0160→0.0087`) & 23% at $s=0.50$ (`0.0171→0.0131`); Cartesian + polar plots | `pixi run demo-bdf-two-lenses` |

---

## Example 1: Curved-Domain Mandatory Validation Suite & Volume Recovery

- **Script**: [`examples/bcm/demo_bcm_validation_2d.py`](../examples/bcm/demo_bcm_validation_2d.py) (`pixi run demo-bcm`)
- **Purpose**: Execute all three mandatory validation checks from Section 7 of [boundary_control_solver_specification_fenicsx.md](../plans/bcm/boundary_control_solver_specification_fenicsx.md), verify independent coarser curved boundary mesh projection and matrix-free FFT equivalence, benchmark time integrators on the Blagoveshchenskii identity, and recover the Euclidean area curve $m(\tau) = \pi\tau(2 - \tau)$ on the unit disk.

### Validation Metrics (Code Verification Only — Exact Galerkin Mode)

> These checks verify the discrete forward recording and $\tilde K$ assembly (`--acquisition-mode exact_galerkin`); they are **code verification**, not validation of inversion accuracy on independent or noisy data.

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

## Examples 5 & 6: Inhomogeneous Two-Lens Medium with Opposite Velocity Contrasts (Baseline vs. Tier 3)

- **Script**: [`examples/bcm/demo_bcm_two_lenses_gif.py`](../examples/bcm/demo_bcm_two_lenses_gif.py)
  - Baseline: `pixi run demo-bcm-gif-lenses`
  - Tier 3: `pixi run demo-bcm-gif-lenses-tier3` (`--tier tier3`)
- **Wave speed field** (`GaussianLensSpeed` in [`src/bcm/geometries.py`](../src/bcm/geometries.py)):
  $$c(x, y) = 1.0 + 0.75 \exp\!\left(-\frac{(x + 0.25)^2 + (y - 0.35)^2}{2 \cdot 0.24^2}\right) - 0.50 \exp\!\left(-\frac{(x - 0.30)^2 + (y + 0.25)^2}{2 \cdot 0.16^2}\right)$$
  - **Wide high-velocity lens**: center $(-0.25, +0.35)$, $\sigma = 0.24$ ($\text{FWHM} \approx 0.57$), peak $c_{\max} \approx 1.75$.
  - **Narrow low-velocity lens**: center $(+0.30, -0.25)$, $\sigma = 0.16$ ($\text{FWHM} \approx 0.38$), min $c_{\min} \approx 0.50$ (`3.5×` total velocity contrast).
- **Reference geometry**: Exact geodesic travel time $d_c(x, \Gamma)$ solved via 2D Godunov Fast Sweeping ($301 \times 301$ grid for Baseline, $401 \times 401$ grid for Tier 3) to plot the live expanding wavefront $d_c(x, \Gamma) = t$ and exact domain-of-influence boundary $\partial M_c(1.05)$.

### Baseline vs. Tier 3 Comparison

| Metric | Example 5: Baseline | Example 6: Tier 3 |
| :--- | :--- | :--- |
| Mesh `h_scale` ($[h_{\min}, h_{\max}]$) | `0.055` (`[0.025, 0.095]`) | `0.040` (`[0.018, 0.075]`) |
| Mesh cells / $N_{\text{fem}}$ | `2,445` / `5,006` | `4,599` / `9,358` |
| Spatial control space ($N_{x,s}$) | P2 (`59`) | P2 (`81`) |
| Temporal splines ($N_{t,s}$, $\Delta t_s$) | `102` (`0.0100`) | `137` (`0.0075`) |
| Total control DOFs $N$ | `6,018` | `11,097` (`1.84×`) |
| Recording grid ($N_{t,r}$, $\Delta t_r$) | `1,261` (`1.67 ms`) | `1,681` (`1.25 ms`) |
| Trace tensor $D$ size | `35.12 MB` | `88.23 MB` |
| Recording wall time (14 workers) | `113.70 s` | `351.75 s` |
| Discrete reciprocity | `1.854e-14` | `2.151e-14` |
| $\tilde{K}$ assembly & asymmetry | `3.76 s`, `6.054e-15` | `16.02 s`, `8.081e-15` |
| Control solve (Direct Cholesky) | `2.49 s` ($\alpha = 10^{-6}$, `1.73e-15`) | `14.93 s` ($\alpha = 10^{-7}$, `5.57e-15`) |
| Total wall time (incl. GIF) | `3m 3s` | `~7m 07s` cold (`1m 13s` cached) |
| Recovered area $\hat{m}(1.05)$ | `2.2359` vs. `2.3174` (`3.52%` err) | **`2.2633` vs. `2.3196` (`2.42%` err)** |

### Key Takeaways
- **Physical behavior**: The wave accelerates and bulges deeply into Q2/Q3 behind the wide fast lens while refracting with shorter wavelengths and indenting sharply through the narrow slow lens, matching the exact warped eikonal boundary $\partial M_c(1.05)$ and leaving the shadow region flat at zero.
- **Tier 3 refinement & regularization**: Scaling $h_{\text{scale}}$ (`0.055` $\to$ `0.040`, $h_{\min}=0.018$, local CFL max/min `1.70×`) and $\Delta t_s$ (`0.0100` $\to$ `0.0075`) maintains machine-precision discrete reciprocity (`2.15e-14`) on the variable-$c$ adapted curved P2 mesh and allows reducing $\alpha$ to $10^{-7}$, tightening the recovered Euclidean area error from `3.52%` to `2.42%` (and `1.51%` at $\alpha = 10^{-8}$) while sharpening the interior plateau around the slow-lens cusp.

### Principled (Ground-Truth-Free) $\alpha$-Selection on Tier 3

[`select_regularization_parameter`](../src/bcm/control.py) provides three non-cheating parameter-selection rules operating purely on $(\tilde{K}_\tau, G_\tau, \mathbf{b}_\tau)$ (selectable in [`demo_bcm_two_lenses_gif.py`](../examples/bcm/demo_bcm_two_lenses_gif.py) via `--alpha-method {morozov,l_curve,quasi_optimality,fixed}`; defaults to `morozov`, or `fixed` if `--alpha` is explicitly provided):

| Method | CLI Flag | Selected $\alpha^*$ | Probes / Time | $\|f_{\alpha^*}\|_G$ | $\hat{m}(1.05)$ (exact `2.3196`) | $u^{f_{\alpha^*}}(T)$ range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Morozov discrepancy** | `--alpha-method morozov --noise-level-rel 1e-4` | `5.943e-07` | `12` / `167.7 s` | `136.0` | `2.2443` (`3.24%` err) | `[-0.67, 2.34]` |
| **L-curve (exact $\kappa$)** | `--alpha-method l_curve` | `1.449e-05` | `16` / `222.1 s` | `30.6` | `2.2072` (`4.84%` err) | `[-0.67, 2.38]` |
| **Quasi-optimality ($Q_{\mathrm{rel}}$)** | `--alpha-method quasi_optimality` | `6.971e-04` | `16` / `225.0 s` | `9.1` | `2.0962` (`9.63%` err) | `[-0.25, 1.83]` |

---

## Examples 7 & 8: Boundary Distance Function (BDF) Reconstruction & Two-Lens Tier Comparison

Full technical derivation and numerical design notes are documented in [bdf_curves_implementation_note.md](bdf_curves_implementation_note.md).

### Example 7: BDF Specification Benchmarks (Tests 1–3)
- **Script**: [`examples/bcm/demo_bdf_curves.py`](../examples/bcm/demo_bdf_curves.py) (`pixi run demo-bdf`, or `pixi run demo-bdf --tests 1 --quick`)
- **What it tests**: Runs Check 2 exact-volume $h$-convergence ($h \in \{0.05, 0.025, 0.0125\}$ on Test 1: max errors `0.0319 -> 0.0159 -> 0.0079`), Check 4 normalized overlap curves $\rho(r)$ with PAVA isotonic fits, and Check 5 end-to-end BDF curves across $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}\}$ (plus Test 2 arc-length regression).
- **Test 1 smoke run (`--tests 1 --quick`, $s=0.30, h=0.045, \alpha=10^{-4}$)**: Pure BC `RMSE = 0.0172` (`max = 0.0308`), total `RMSE = 0.0252`.

### Example 8: Two-Lens Curved Disk BDF — Auto Morozov $\alpha$ & Baseline vs. Tier 3
- **Script**: [`examples/bcm/demo_bdf_two_lenses.py`](../examples/bcm/demo_bdf_two_lenses.py) (`pixi run demo-bdf-two-lenses`, instant re-plot via `--plot-only`)
- **Setup**: Reuses the archived Baseline (`outputs/bcm_disk_two_lenses_traces.h5`, $N=6{,}018$, $\Delta t_s=0.0100$) and Tier 3 (`outputs/bcm_disk_two_lenses_tier3_traces.h5`, $N=11{,}097$, $\Delta t_s=0.0075$) trace datasets on the 3.5×-contrast two-lens disk ($c \in [0.50, 1.75]$, Q1 arc $\Gamma = [0, \pi/2]$, $T = 1.05$). Anchor $y = (\cos\frac{\pi}{4}, \sin\frac{\pi}{4})$ at $\theta_y = 45^\circ$, depths $s \in \{0.30, 0.50\}$, cap height $h = 0.04$, FWHM `"centered"` support masking, and shared Tier 3 `FEniCSxEikonalOracle` reference.
- **Auto $\alpha$-selection**: Uses `select_regularization_parameter(..., method="morozov", noise_level_rel=1e-4)` (also supports `l_curve` and `quasi_optimality`) once per `(tier, depth)` on the slab support mask $I_{\tau_{\text{slab}}}$, holding each tier's $\alpha^*$ fixed across all four Lemma 7 profiles so boundary-endpoint regularization bias cancels in $V_\cap = m_A + m_B - m_{A \cup B} - m_{\text{slab}}$.

| Depth $s$ | Tier | Auto $\alpha^*$ (Morozov) | Slab Area Err | Pure BC RMSE | Max Err | Total RMSE vs. True |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.30` | Baseline ($N=6{,}018$) | `1.44e-08` | `-0.04%` | `0.0160` | `0.0285` | `0.0272` |
| `0.30` | **Tier 3** ($N=11{,}097$) | `3.89e-08` | `-1.59%` | **`0.0087`** (−46%) | **`0.0182`** | **`0.0166`** (−39%) |
| `0.50` | Baseline ($N=6{,}018$) | `1.26e-07` | `-2.14%` | `0.0171` | `0.0314` | `0.0315` |
| `0.50` | **Tier 3** ($N=11{,}097$) | `1.79e-07` | `-3.27%` | **`0.0131`** (−23%) | **`0.0299`** | **`0.0222`** (−30%) |

- **What the Polar Coordinate BDF Plot (`outputs/bdf_two_lenses_polar.png`) Represents**:
  - Plots each depth $s \in \{0.30, 0.50\}$ on a Q1 polar sector ($\theta_z \in [0^\circ, 90^\circ]$) where **polar angle** is the receiver location $z(\theta_z) = (\cos\theta_z, \sin\theta_z) \in \Gamma$ ($0^\circ$: slow-lens end, $45^\circ$: normal-geodesic anchor $y$, $90^\circ$: fast-lens end) and **polar radius** is the Riemannian boundary distance $r = d(\theta_z) = d_g(x(y, s), z(\theta_z))$ (travel-time distance, not physical disk radius).
  - Minimum radius occurs along the $45^\circ$ anchor ray ($r = s$), expanding toward both endpoints. Relative to the symmetric dotted gray $c \equiv 1$ curve, the two-lens BDF pulls visibly inward toward the origin near $90^\circ$ due to acceleration through the wide fast lens ($c_{\max} \approx 1.75$), while staying extended near $0^\circ$ past the slow lens ($c_{\min} \approx 0.50$).

---

## Re-Validation: Idealized Upper Bounds vs. Discrete-Receiver, Noisy, Oracle-Free Pipeline

All demos were re-run under the new default pipeline (`--acquisition-mode discrete_receivers`, $c$-independent `GeometricBoundaryBasis`, $2\times$ uniform discrete receiver array with composite trapezoidal quadrature, irrational/non-commensurate $\Delta t_{\text{fem}} = 0.83\,\Delta t_r$ with causal cubic spline resampling, generalized $(\tilde K_\tau, G_\tau)$ diagnostics, operator-noise-aware $\alpha$-selection, oracle-free first-arrival BDF, and independent finer reference meshes for wave replays and eikonal ceilings). Every generated plot now displays the acquisition mode and noise level (`noise-free` or $\sigma_{\mathrm{rel}}$) in its title.

| Example | Old: Exact Galerkin, Noiseless, Oracle BDF | New: Discrete Receivers, Noise-Free / `1e-3` Noise, Oracle-Free BDF | Diagnostics (`asym`, `gen λ_min`, `δ_op`, `α*`) |
| :--- | :--- | :--- | :--- |
| **1** Disk volume curve & noise sweep | Exact Galerkin verification (`recip 7.56e-14`, `Blag 6.00e-8`) | Full-disk err **`0.07%`** (`0`, `1e-3` noise) / **`0.10%`** (`1e-2` noise); curve max err `28.7%–30.5%` | `asym 9.49e-4→1.97e-3`, `gen λ_min -1.50e-4→-5.67e-4`, `α = 5.60e-4→8.51e-4` |
| **2** Full-disk control wave | $\hat m=3.1416$ (`0.0011%`), $u(T)\in[0.999,1.001]$ (same mesh) | $\hat m=3.1398$ (**`0.057%`** err, `0` & `1e-3` noise); independent finer replay $u(T)\in[0.979,1.020]$ | `asym 9.64e-4`, `gen λ_min -1.46e-4`, `δ_op 4.67e-4`, `α = 5.60e-4` |
| **3** Quarter-arc Baseline | $\hat m=2.2591$ (`6.24%` err, $\alpha=10^{-5}$) | $\hat m=2.0958$ (`13.02%` err at `1e-3` noise; `13.03%` noise-free); independent replay $u(T)\in[-0.25,1.58]$ | `asym 4.35e-3`, `gen λ_min -1.40e-4`, `δ_op 1.71e-3`, `α = 2.05e-3` |
| **5** Two-lens Baseline (P2, `2x` trap.) | $\hat m=2.2359$ (`3.52%` err, $\alpha=10^{-6}$) | `operator_floor`: $\hat m=1.9998$ (`13.70%` at `1e-3` noise; `13.74%` at `1e-2`); floored L-curve (`0` noise): `16.49%`; independent finer replay ($N_{\text{fem}}=8{,}838$) $u(T)\in[-0.08,1.59]$ | `asym 6.39e-2`, `gen λ_min -2.00e-3`, `δ_op 5.54e-3`, `α* = 5.82e-3` |
| **6** Two-lens Tier 3 (P2, `2x` trap.) | $\hat m=2.2633$ (`2.42%` err, $\alpha=10^{-7}$) | `operator_floor` (`1e-3` noise): $\hat m=2.0800$ (**`10.33%`** err); independent finer replay ($N_{\text{fem}}=16{,}526$) $u(T)\in[-0.09,1.74]$ | `asym 6.52e-2`, `gen λ_min -2.11e-3`, `δ_op 4.51e-3`, `α* = 4.73e-3` |
| **7** BDF suite (Tests 1–3, P1, `2x` trap.) | Oracle-assisted Test 1: pure BC `0.0172`, total `0.0252` | **Oracle-free (`1e-3` noise)**: Test 1 `0.0170` / **`0.0271`**, Test 2 `0.0156` / **`0.0268`**, Test 3 `0.0178` / **`0.0281`** (nearly identical at `0` noise) | `asym 1.7–2.3e-3`, `gen λ_min -7.4e-5 to -1.4e-4`, `α = 1.1–2.0e-4` |
| **8** Two-lens BDF (P2, `2x` trap., `1e-3` noise) | Oracle-assisted (`α ~ 1e-8–2e-7`): Baseline `0.0160`/`0.0171`, Tier 3 `0.0087`/`0.0131` | **Oracle-free + independent finer eikonal (`h=0.028`)**: Baseline `0.0668`/`0.0953` (total `0.0783`/`0.1096`), Tier 3 `0.0698`/`0.1020` (total `0.0812`/`0.1161`) | P2 `2x`-trapezoidal quadrature floor `asym 6.4–6.5e-2`, `α* = 5.82e-3` / `4.73e-3` |

### Key Remediation Insights
- **P1 vs. P2 boundary quadrature floor:** On P1 geometric controls with $2\times$ uniform discrete receivers (Examples 1, 2, 7), boundary quadrature asymmetry stays at `~1–2e-3`, giving generalized SPD floors $\alpha \sim 1\text{–}5\times 10^{-4}$ and oracle-free BDF RMSEs (`0.027–0.028`) right alongside the original oracle-assisted ceiling. On P2 quadratic controls with $2\times$ unaligned trapezoidal receivers (Examples 5, 6, 8), trapezoidal error on the quadratic midpoint bubble creates a `~6.4%` asymmetry floor ($\alpha \sim 5\times 10^{-3}$), demonstrating directly why higher-order controls benefit from denser receiver arrays (`--receiver-oversampling 4.0`) or P1 controls when resolving thin ($h = 0.04$) wave caps.
- **Noise-free option preserved:** Every demo supports `--noise-level-rel 0.0` / `--trace-noise-rel 0.0` (noise-free discrete receivers) alongside arbitrary positive noise levels, and `--acquisition-mode exact_galerkin` remains available for code verification.

---

## Generated Artifacts Reference (`outputs/`)

| File | Description | Source Example |
| :--- | :--- | :--- |
| `outputs/bcm_validation_diagnostics.png` | 3-panel plot: discrete reciprocity, integrator Blagoveshchenskii errors, $\tilde{K}$ spectrum | Example 1 (`demo-bcm`) |
| `outputs/bcm_disk_volume_recovery.png` | Recovered Euclidean area $\hat{m}(\tau)$ vs. exact $\pi\tau(2-\tau)$ (exact Galerkin verification) | Example 1 (`demo-bcm`) |
| `outputs/bcm_disk_discrete_noise_sweep.png` | Discrete-receiver volume recovery & relative error across noise levels $\{0, 10^{-3}, 10^{-2}\}$ | Example 1 (`demo-bcm`) |
| `outputs/bcm_disk_traces.h5` | Archived full-circle curved P2 disk traces (`45×45×577`, `9.44 MB`) | Examples 1 & 2 |
| `outputs/bcm_control_wave_disk.gif` | Animated wave $u^{f_\alpha}(t, x)$ steering the full disk to $u \equiv 1$ (`115` frames) | Example 2 (`demo-bcm-gif`) |
| `outputs/bcm_control_wave_snapshots.png` | 6-frame static strip of the full-disk control wave | Example 2 (`demo-bcm-gif`) |
| `outputs/bcm_disk_quarter_arc_traces.h5` | Archived baseline quarter-arc traces (`15×15×577`) | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_control_wave_disk_quarter_arc.gif` | Baseline quarter-arc control wave animation (`117` frames) | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_control_wave_disk_quarter_arc_snapshots.png` | 6-frame static strip of the baseline quarter-arc control wave | Example 3 (`demo-bcm-gif-arc`) |
| `outputs/bcm_disk_quarter_arc_tier3_traces.h5` | Archived Tier 3 quarter-arc traces (`81×81×1441`, `75.6 MB`) | Example 4 |
| `outputs/bcm_control_wave_disk_quarter_arc_tier3.gif` | Tier 3 high-resolution quarter-arc control wave animation (`111` frames) | Example 4 |
| `outputs/bcm_control_wave_disk_quarter_arc_tier3_snapshots.png` | 6-frame static strip of the Tier 3 quarter-arc control wave | Example 4 |
| `outputs/bcm_disk_two_lenses_traces.h5` | Archived baseline two-lens variable-$c$ traces (`59×59×1261`, `35.1 MB`) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_control_wave_two_lenses.gif` | Baseline two-lens control wave animation with live eikonal wavefront (`111` frames, 33 fixed levels) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_control_wave_two_lenses_snapshots.png` | 7-panel static strip ($c(x)$ map + 6 wave snapshots, Baseline) | Example 5 (`demo-bcm-gif-lenses`) |
| `outputs/bcm_two_lenses_mesh.png` | 3-panel adapted curved P2 mesh on $c(x)$, element size $h_K$, and local CFL diagnostics (Baseline) | Example 5 (`--mesh-only`) |
| `outputs/bcm_disk_two_lenses_tier3_traces.h5` | Archived Tier 3 two-lens variable-$c$ traces (`81×81×1681`, `88.2 MB`) | Example 6 (`demo-bcm-gif-lenses-tier3`) |
| `outputs/bcm_control_wave_two_lenses_tier3.gif` | Tier 3 two-lens control wave animation with live eikonal wavefront (`115` frames, 33 fixed levels) | Example 6 (`demo-bcm-gif-lenses-tier3`) |
| `outputs/bcm_control_wave_two_lenses_tier3_snapshots.png` | 7-panel static strip ($c(x)$ map + 6 wave snapshots, Tier 3) | Example 6 (`demo-bcm-gif-lenses-tier3`) |
| `outputs/bcm_two_lenses_tier3_mesh.png` | 3-panel adapted curved P2 mesh on $c(x)$, element size $h_K$, and local CFL diagnostics (Tier 3) | Example 6 (`--tier tier3 --mesh-only`) |
| `outputs/bcm_two_lenses_tier3_alpha_{l_curve,morozov,quasi_optimality}.png` | 3-panel principled $\alpha$-selection diagnostics (L-curve, analytical $\kappa$ & $Q_{\mathrm{rel}}$, Morozov discrepancy) | Example 6 (`--alpha-method ...`) |
| `outputs/bdf_test1_h_convergence.png` | Check 2 exact-volume BDF $h$-convergence across $h \in \{0.05, 0.025, 0.0125\}$ | Example 7 (`demo-bdf`) |
| `outputs/bdf_overlap_diagnostics.png` | Check 4 normalized overlap curves $\rho(r)$ (BC vs. exact + isotonic fit) | Example 7 (`demo-bdf`) |
| `outputs/bdf_curves_test{1,2,3}.png` | Check 5 reconstructed BDF curves & errors across $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}\}$ | Example 7 (`demo-bdf`) |
| `outputs/bdf_two_lenses_geometry.png` | Two-lens wave speed $c(x)$, curved normal geodesic $x(y, t)$, wave caps, and warped FEniCSx eikonal contours | Example 8 (`demo-bdf-two-lenses`) |
| `outputs/bdf_two_lenses_alpha_selection.png` | Side-by-side Baseline vs. Tier 3 Morozov/L-curve auto-$\alpha$ diagnostics | Example 8 (`demo-bdf-two-lenses`) |
| `outputs/bdf_two_lenses_tier_comparison.png` | Cartesian Baseline vs. Tier 3 BDF curves, pure BC & total errors, and Check 4 overlap curves | Example 8 (`demo-bdf-two-lenses`) |
| `outputs/bdf_two_lenses_polar.png` | Polar-coordinate BDF plot over Q1 sector ($\theta_z \in [0^\circ, 90^\circ]$, radius $r = d(\theta_z)$) for Baseline vs. Tier 3 | Example 8 (`demo-bdf-two-lenses`) |
| `outputs/bdf_two_lenses_results.npz` | Cached two-lens BDF arrays enabling instant re-plotting via `--plot-only` | Example 8 (`demo-bdf-two-lenses`) |
