# Deficiency Finding: Inverse Crime in the BC / BDF Synthetic Pipeline

**Status:** Open · **Raised:** 2026-12-19 · **Remediation plan:** [plans/bcm/inverse_crime_todo.md](../plans/bcm/inverse_crime_todo.md)

## Summary

The Boundary Control (BC) inversion in `src/bcm/` does not call a forward model of the unknown
wave speed $c$. The connecting operator $\tilde K$, Gram matrix $G$, and volume RHS $b$ are built only
from the response tensor $D$ and the boundary geometry. So the *textbook* inverse crime (the same
solver generates the data and is used inside the inversion) is not present in its direct form.

The synthetic-data pipeline and the BDF demo still commit inverse crime in several indirect ways.
As a result, the accuracies reported in [bcm_examples_summary.md](bcm_examples_summary.md) and
[bdf_curves_implementation_note.md](bdf_curves_implementation_note.md) are **optimistic**. They show
that the solver is self-consistent, not that it would work on independent or measured data.

| ID | Deficiency | Severity | Affected results |
| :--- | :--- | :--- | :--- |
| IC-1 | Data and inversion share one discretization (matched source/receiver/control operator) | High | All BC examples (1–6), BDF |
| IC-2 | Data has no noise; the Morozov δ is assumed, not real | High | α-selection study, Tier 3 results, BDF |
| IC-3 | BDF reconstruction uses ground-truth travel times from the true $c$ | **Critical** | All BDF curves (`demo_bdf_two_lenses.py`, `demo_bdf_curves.py`) |
| IC-4 | Data-generation mesh is adapted to the true $c$ (interior) | Low | Examples 5–6, two-lens BDF |
| IC-5 | Ground-truth references computed on the data-generating mesh | Low | Two-lens BDF "exact" ceiling |
| IC-6 | The inversion's control space ($\varphi_j$, `G_x`, `b_x`, `dof_coords`) is built on a boundary mesh sized by the true $c$ | High | Examples 5–6, two-lens BDF; potentially any run with `h_gamma > h_scale·min_Γ c` |

---

## IC-1 — Data and inversion share one discretization

**Evidence**

- The source loads are rows of the coupling matrix, `g_j = C_csr.getrow(j)`
  ([forward.py:551](../src/bcm/forward.py#L551), [forward.py:483](../src/bcm/forward.py#L483)).
- The receivers project with the *same* matrix, `trace[:, rec_idx] = C_csr @ u_owned`
  ([forward.py:131](../src/bcm/forward.py#L131)).
- `C`, `G_x`, and `b_x` all come from the FEM mesh's boundary submesh, and are stored in the
  dataset alongside `D` ([forward.py:557-558](../src/bcm/forward.py#L557-L558)). The control basis
  $\varphi_j$ *is* the FEM boundary Lagrange space.
- The coarse-control path (`from_coarse_boundary_mesh`) uses $C = P^T C_{\text{fine}}$, which is still
  tied exactly to the data mesh.
- The recording interval must be an exact integer multiple of `dt_fem`
  ([forward.py:69-79](../src/bcm/forward.py#L69-L79)). The time-shift invariance of
  $D_{k,j}(s - t_i)$ used in [connecting.py](../src/bcm/connecting.py) therefore holds exactly for the
  discrete system.

**Consequence**

$D$ is the exact response of one specific discrete system, $M_h\ddot u + K_h u = C^T f$. So $\tilde K$
is the exact Gram matrix of discrete FEM states, and it is positive semi-definite down to rounding
error. The documented "machine-precision discrete reciprocity (`2e-14`)", Blagoveshchenskii identity
errors near machine precision, and $\lambda_{\min}(\tilde K) \ge -1.5\times10^{-16}$ are signs of this.
They are not evidence that the method works on independent data.

With independently generated or measured data, reciprocity and the identity only hold to the size
of the modelling error. $\tilde K$ then picks up negative or noisy eigenvalues at that level. The
symmetrisation `K_tilde = 0.5 * (M + M^T)` ([connecting.py:85](../src/bcm/connecting.py#L85)) hides
the asymmetry instead of reporting it. This is why $\alpha$ can be pushed to $10^{-7}$–$10^{-8}$ with
the error still falling. With realistic data it couldn't go that low.

## IC-2 — The data has no noise

**Evidence**

- Nothing in `src/bcm/` or `examples/bcm/` adds noise to $D$.
- `select_regularization_parameter(..., method="morozov")`
  ([control.py](../src/bcm/control.py)) takes `noise_level_rel` as an *assumed* discrepancy.
  The two-lens demo defaults it to `1e-4`
  ([demo_bcm_two_lenses_gif.py:648](../examples/bcm/demo_bcm_two_lenses_gif.py#L648)), but the actual
  data error is about `1e-14`.

**Consequence**

The Morozov / L-curve / quasi-optimality comparison (the "principled, ground-truth-free" table in
the examples summary) does not test the parameter-selection rules on the problem they were designed
for. The selected $\alpha^*$ is set by a made-up δ, not by the actual data error.

## IC-3 — BDF reconstruction uses ground-truth travel times (critical)

**Evidence**

- In [demo_bdf_two_lenses.py:808-920](../examples/bcm/demo_bdf_two_lenses.py#L808-L920), a
  `FEniCSxEikonalOracle` is built from `TWO_LENS_SPEED`, i.e. the true $c$. That same `oracle` is
  then passed to the *BC-data* path: `compute_boundary_distance_curve(volume_fn=est.compute_domain_volume, ..., oracle=oracle)`
  and `compute_overlap_curve(...)`.
- The oracle provides, through `BoundaryDistanceLookup.from_oracle`:
  - `dist_from_y` and `dist_from_z`, which define the cap and union-cap support profiles $\tau$
    ([tau_profiles.py:227-293](../src/bcm/bdf/tau_profiles.py#L227-L293)).
  - `d_yz`, which sets the root-finding bracket
    `r_min = max(0, d_yz - 2s - h)`, `r_max = min(T - s - dt_s, d_yz + h)`
    ([distance_estimator.py:253-254](../src/bcm/bdf/distance_estimator.py#L253-L254)).
- `from_oracle` also marks the lookup `is_exact_metric=True`.

**Consequence**

The estimated boundary distance function is built with the true travel times $d_c(y,\cdot)$ on
$\Gamma$, and the search interval is centred on the true answer. Boundary-to-boundary travel times
*can* in principle be recovered from data (first arrivals in $D$, or recursively from BC volumes).
Here they come from the ground truth. The BDF curves therefore cannot be reported as data-driven
reconstructions.

## IC-4 — Data-generation mesh adapted to the true $c$

**Evidence**

The geometry generators size the mesh as $h(x) \sim h_{\text{scale}}\, c(x)$ using the true speed
([geometries.py:16-37](../src/bcm/geometries.py#L16-L37)).

**Consequence**

On its own, adapting the *data-generation* mesh to $c$ is legitimate: the data simulator is allowed
to know the truth. It only becomes a problem because, under IC-1, the same mesh also defines the
inversion's discretization (see IC-6).

## IC-6 — The inversion's control space depends on the true $c$

**Evidence**

- `_graded_size_speed` ([geometries.py:16-39](../src/bcm/geometries.py#L16-L39)):
  - If `h_gamma is None`, it returns `c_func` unchanged, so the mesh size *on* $\Gamma$ is
    $h_{\text{scale}}\,c(x)$.
  - If `h_gamma` is set, the size on $\Gamma$ is `min(h_gamma, h_scale * c(x))`
    ([geometries.py:36-37](../src/bcm/geometries.py#L36-L37)). This is independent of $c$ only if
    `h_gamma <= h_scale * min_Γ c`.
- The two-lens demos never set `h_gamma`:
  - `demo_bcm_two_lenses_gif.py`: lines 479 and 578, plus the `WaveSolverWorkerFactory` mesh
    factory used for trace recording.
  - `demo_bdf_two_lenses.py`: line 186 and the tier loader.
- `BoundaryControlSpace.from_domain` builds the control basis on the boundary submesh of this mesh.
  The inversion then uses `G_x`, `b_x`, `dof_coords` (for $\tau$ masks), and the dimension $N_{x,s}$
  directly.

**Consequence**

The number, placement, and width of the control basis functions $\varphi_j$ along $\Gamma$ encode
$c|_\Gamma$: more and narrower basis functions where $c$ is slow. This is prior information about
the unknown, injected into the *inversion* rather than only into the data simulator. It affects:

- the support masks `compute_support_mask` (through `min_tau_on_supports` / `nodal_tau_values`
  on $c$-dependent supports);
- the conditioning and regularisation of $\tilde K_\tau + \alpha G_\tau$;
- the boundary resolution available in regions that are harder to resolve.

The effect is probably small for the current two-lens setup if the lenses stay away from $\Gamma$.
But it isn't controlled for, and in a general inverse setting, where $c|_\Gamma$ is unknown or the
anomaly reaches the boundary, it is a direct leak. A $c$-blind run would have no way to choose this
mesh.

## IC-5 — Ground-truth references on the data mesh

**Evidence**

The "exact" BDF ceiling (`oracle.exact_domain_volume`, `res_ex`) is computed by an eikonal solve on
the same Tier 3 adapted mesh that generated the Tier 3 traces
([demo_bdf_two_lenses.py:792-800](../examples/bcm/demo_bdf_two_lenses.py#L792-L800)).

**Consequence**

Discretization errors in the reference and in the data are correlated, which may understate the
reported RMSE against the "exact" curve. (By contrast, the two-lens area reference from the
independent fast-sweeping grid eikonal, and the analytic disk reference $\pi\tau(2-\tau)$, are
independent and fine.)

---

## Not affected

- Constant-$\tau$ volume estimates $\hat m(\tau)$: no use of $c$ in the inversion (but still subject
  to IC-1 and IC-2).
- `check_discrete_reciprocity` and `check_blagoveshchenskii_identity`
  ([validation.py](../src/bcm/validation.py)) are valid as **code verification** of the forward
  recording and $\tilde K$ assembly. They should not be presented as validation of the inversion.
- Analytic and independent-grid reference values used for evaluation only.

## Required for credible results

Treat the existing results as a "same-discretization upper bound" until the following are done
(tracked in [plans/bcm/inverse_crime_todo.md](../plans/bcm/inverse_crime_todo.md)):

1. Data generated on an independent discretization (mesh, order, integrator, time step), with a
   geometrically defined control basis and time interpolation onto the inversion's recording grid.
2. Explicit noise injection, with δ in the discrepancy principle matched to the noise actually added.
3. Report the modelling-error floor: reciprocity residual, identity residual, and
   $\lambda_{\min}(\tilde K)$ for independent data.
4. BDF tau profiles and brackets built from data-derived (or metric-free) quantities only. The
   oracle is kept for evaluation only.
5. The inversion's control boundary mesh and basis are independent of $c$ (IC-6), e.g. a geometric
   basis on the exact $\Gamma$, or at least `h_gamma <= h_scale * min_Γ c` asserted at mesh creation.
6. Convergence and α studies re-run on the uncommitted data.
