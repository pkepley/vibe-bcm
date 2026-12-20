# TODO: Remove Idealizations, Inverse Crime, and Data Leaks from the BC / BDF Pipeline

Remediation plan for [docs/bcm_inverse_crime_deficiencies.md](../../docs/bcm_inverse_crime_deficiencies.md)
(IDs IC-1 … IC-6 refer to that document), ordered by scientific impact.

**Goal:** Every reported reconstruction metric comes from noisy data acquired via a $c$-independent
boundary basis and discrete receiver array, processed without any access to the true wave speed $c$,
and verified against independent references. Because the BC inversion has **no interior mesh or PDE
solver**, we intentionally do **not** build a dual-interior-solver engine for volume/BDF inversion;
instead, we focus on realistic boundary acquisition, noise-aware regularization, oracle-free BDF
estimation, and independent evaluation meshes.

---

## Phase 1: Measurement Noise, Generalized Spectrum & Regularization (IC-2, IC-1 diagnostics)

- [x] **Add configurable, non-symmetrized noise injection for $D$:**
  - Seeded additive Gaussian noise (optionally correlated in time) at configurable relative levels
    (e.g. $\sigma_{\text{rel}} \in \{0, 10^{-4}, 10^{-3}, 10^{-2}\}$ relative to RMS $\|D\|_F / \sqrt{|D|}$),
    applied **independently** to $D_{k,j}$ and $D_{j,k}$ before assembling $\tilde K$ so reciprocity
    and $M$-asymmetry reflect actual measurement noise.
- [x] **Report generalized spectral and acquisition-error diagnostics:**
  - Report discrete reciprocity residual, pre-symmetrization asymmetry $\|M - M^T\|_F / \|M\|_F$
    (including an estimate for matrix-free `ConnectingLinearOperator`), and the **generalized**
    minimum eigenvalue $\lambda_{\min}(\tilde K_\tau, G_\tau) = \lambda_{\min}(G_\tau^{-1/2}\tilde K_\tau G_\tau^{-1/2})$
    (not raw Euclidean $\lambda_{\min}(\tilde K_\tau)$, which is off from $\alpha$ by $\sim \|G_\tau\|^{-1}$).
  - Compute the operator noise norm $\delta_{\text{op}} = \|G_\tau^{-1/2} \delta\tilde K_\tau G_\tau^{-1/2}\|_2$
    from injected noise variance, noise-only assembly of $\delta\tilde K_\tau$, or data-driven
    estimation from the antisymmetric part $\frac{1}{2}(D - D^T)$.
- [x] **Upgrade `select_regularization_parameter` for operator noise:**
  - Account for the fact that $b_\tau$ is exact while $\tilde K_\tau$ carries operator noise
    $\delta\tilde K_\tau$, and note that in normal-equation space
    $\|\tilde K_\tau^\delta f_\alpha - b_\tau\|_{G_\tau^{-1}} \equiv \alpha \|f_\alpha\|_{G_\tau}$,
    so pure operator-noise discrepancy collapses to the closed-form spectral-shift floor
    $\alpha_{\min} = \tau \delta_{\text{op}}$ (with $\tau > 1$).
  - Support: (a) the closed-form operator-noise floor $\alpha = \tau \delta_{\text{op}}$,
    (b) non-degenerate generalized discrepancy $(\alpha - \tau \delta_{\text{op}})\|f_\alpha\|_{G_\tau} = \tau \delta_b$
    when boundary-quadrature RHS error $\delta_b > 0$, and (c) L-curve / quasi-optimality constrained
    to $\alpha > \max(\tau \delta_{\text{op}}, -\lambda_{\min}(\tilde K_\tau, G_\tau))$.
  - Warn when a manually supplied $\alpha$ falls below the generalized noise/SPD floor, handle
    indefinite $\tilde K_\tau^\delta + \alpha G_\tau$ safely in `solver="cg"` as well as Cholesky,
    and ensure BDF $\alpha$-selection respects Cauchy interlacing across nested masks
    ($I_{\tau_{\text{slab}}} \subseteq I_{\tau_{A\cup B}}$, e.g. flooring $\alpha$ on the full/largest mask).
- [x] **Add a noise-sweep test and $\alpha$-selection comparison:**
  - Re-run Morozov / operator-floor / L-curve / quasi-optimality across $\sigma_{\text{rel}}$,
    verifying that $\alpha^*$ grows monotonically with noise and volume/BDF errors degrade gracefully.

---

## Phase 2: $c$-Independent Geometric Control Basis & Discrete Receiver Array (IC-6, IC-1, IC-4)

- [x] **Decouple the boundary control basis from the FEM submesh (IC-6, IC-4):**
  - Define a pure geometric, $c$-independent control basis $\varphi_j$ on exact 1D parameterized
    curves $\gamma(u)$ (supporting straight segments for Test 1, open circular arcs, and closed
    circles/loops), using uniform hats or B-splines in arc length / angle $\theta$.
  - Compute `G_x`, `b_x`, `dof_coords`, and support-masking metadata analytically or via fixed
    high-order quadrature—never from `_graded_size_speed` or a FEM boundary submesh.
  - Serialize the geometric basis inside `TraceDataset` and split metadata into `"data_provenance"`
    vs. `"inversion_discretization"`, so inversion scripts (`demo_bcm_two_lenses_gif.py`,
    `demo_bdf_two_lenses.py`) never rebuild a DOLFINx mesh or import `TWO_LENS_SPEED` on reload.
- [x] **Assemble data-mesh source loads independently:**
  - Assemble $C_{\text{src}}[j, p] = \int_\Gamma \varphi_j(x)\,\phi_p^{\text{data}}(x)\,dS$ on the
    forward FEM mesh via direct high-order 1D Gauss quadrature per curved boundary facet.
- [x] **Separate receiver sampling from source injection (IC-1):**
  - Replace exact $C u(t_n)$ receiver projection with point-sampled Dirichlet traces at a discrete
    receiver array $\{x_{r,k}\}_{k=1}^{N_{x,r}} \subset \Gamma$ (e.g. $N_{x,r} \approx 2 N_{x,s}$),
    precomputing the sparse point-evaluation matrix $E \in \mathbb{R}^{N_{x,r} \times N_{\text{fem}}}$
    and boundary quadrature projection $Q \in \mathbb{R}^{N_{x,s} \times N_{x,r}}$ so each recording
    step is a fast sparse matvec $C_{\text{rec}} u_n = (Q E) u_n$ with $C_{\text{rec}} \ne C_{\text{src}}$.
  - Optionally archive the raw point-sampled receiver traces $u_h(x_{r,k}, t_n)$ alongside $D$ for
    Phase 3 first-arrival picking.
- [x] **Drop exact integer time-substep requirement for data acquisition (IC-1):**
  - Allow `dt_fem` to be non-commensurate with `dt_r` and resample recorded traces onto `grid.times`
    via causal cubic spline interpolation (enforcing $D(\cdot, \cdot, 0) = 0$ and clamped $D'(0) = 0$
    to prevent pre-arrival ringing).
- [x] **Keep exact Galerkin mode strictly for code verification:**
  - Retain exact $C / C^T$ + integer-substep recording only as a fast unit-test / code-verification
    mode (machine-precision reciprocity and Blagoveshchenskii checks), clearly labeled as
    *verification*, not *inversion validation*.
- [x] **Add $c$-invariance unit test (IC-6):**
  - Verify that the inversion control basis (`G_x`, `b_x`, `dof_coords`, and support masks) is
    identical for two different $c(x)$ fields on the same geometry.

---

## Phase 3: Oracle-Free BDF Estimation & Independent References (IC-3, IC-5, IC-1 replay)

- [x] **Implement data-driven first-arrival picking for $\hat d|_{\Gamma \times \Gamma}$ (IC-3):**
  - Pick boundary-to-boundary travel times $\hat d(y, z)$ directly from recorded traces (preferring
    the Phase 2 point-sampled receiver traces, or compensating extended-basis $D_{k,j}$ picks for
    support width $2h_\Gamma / c$ to prevent systematic early bias).
  - Bias picks slightly conservative (late rather than early) to avoid triangle-inequality
    violations that corrupt $M(\tau)$, symmetrize $\hat D = \frac{1}{2}(\hat D + \hat D^T)$ with
    zero diagonal, and enforce metric consistency via shortest-path closure on $\Gamma$.
  - Construct `BoundaryDistanceLookup.from_provider(..., is_exact_metric=False)` for all BC-data
    cap and sweeping-cap profiles $\tau_z^{s+r_h}(w) = \max(s + r_h - \hat d(z, w), 0)$.
- [x] **Remove all ground-truth oracle leaks from the BC-data BDF path (IC-3):**
  - Remove `oracle=` from all BC-data calls to `compute_boundary_distance_curve` and
    `compute_overlap_curve` in `demo_bdf_two_lenses.py` and `demo_bdf_curves.py`.
  - Remove exact $d_{yz}$ from root-finding brackets in both `estimate_single_distance` and
    `compute_overlap_curve` (bracket using data-picked $\hat d_{yz}$ with a conservative margin, or
    $[0, T - s - \Delta t_s]$).
  - Remove `oracle.true_bdf` receiver horizon pre-filtering from `demo_bdf_curves.py:266`.
  - Optionally support metric-free target caps ($s\,\mathbf 1_\Gamma + h\,\mathbf 1_{B_\varepsilon(y)}$)
    for the small cap $\operatorname{cap}_\Gamma(y, s, h)$ while retaining $\hat d|_{\Gamma \times \Gamma}$
    for the sweeping cap $\operatorname{cap}_\Gamma(z, s, r_h)$.
- [x] **Add oracle-leak guard and update BDF test suite (IC-3):**
  - Add a guard/test that fails if a `TravelTimeOracle` reaches the BC-data estimation path.
  - Update `tests/test_bdf_validation.py` Checks 3–5 to validate data-driven BDF estimation (keeping
    oracle-based checks strictly in Check 2 exact-volume ceilings or explicitly marked ablations).
- [x] **Use independent finer meshes for reference ceilings and wave-steering replays (IC-5, IC-1):**
  - Compute the exact BDF reference ceiling in `demo_bdf_two_lenses.py` on an independent, finer
    mesh (not the Tier 3 data-generating mesh).
  - Replay the recovered control wave $u^{f_\alpha}(t, x)$ in Examples 2–6
    (`demo_bcm_control_wave_gif.py`, `demo_bcm_two_lenses_gif.py`) on an independent finer reference
    mesh using the Phase 2 geometric source coupling, so $u^{f_\alpha}(T)$ metrics are not evaluated
    on the data-generating solver.

---

## Phase 4: Re-Validation and Documentation

- [x] Re-run Examples 1–8 on noisy, independently acquired data and tabulate old ("idealized") vs.
      new metrics side by side.
- [x] Update [docs/bcm_examples_summary.md](../../docs/bcm_examples_summary.md) and
      [docs/bdf_curves_implementation_note.md](../../docs/bdf_curves_implementation_note.md),
      presenting reciprocity and Blagoveshchenskii checks as code verification only.
- [x] Close [docs/bcm_inverse_crime_deficiencies.md](../../docs/bcm_inverse_crime_deficiencies.md)
      once all items above are complete.
