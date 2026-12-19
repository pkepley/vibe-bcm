# TODO: Remove Inverse Crime from the BC / BDF Pipeline

Remediation plan for the deficiencies in
[docs/bcm_inverse_crime_deficiencies.md](../../docs/bcm_inverse_crime_deficiencies.md)
(IDs IC-1 … IC-6 refer to that document).

**Goal:** every reported reconstruction metric comes from data that was generated independently
of the inversion's discretization, contains realistic noise, and was processed without any access
to the true wave speed $c$.

## Shared data/inversion discretization (IC-1)

- [ ] Define the control basis $\varphi_j$ geometrically on the exact $\Gamma$ (e.g. B-splines or hats
      in arc angle $\theta$), independent of any FEM mesh. Compute `G_x` and `b_x` from the geometry
      (analytically or with high-order quadrature).
- [ ] Let the data generator assemble its own `C_data[j, p] = ∫_Γ φ_j ϕ_p^{data} dS` on its own mesh,
      for both source loads and receiver projection.
- [ ] Generate data on an independent discretization: a different or perturbed mesh (finer, not
      nested), a different FEM order, a different integrator, and a `dt_fem` that is not
      commensurate with `dt_r`.
- [ ] Interpolate the recorded traces in time (high-order) onto the inversion's recording grid, and
      drop the exact-integer-substep requirement for the data path.
- [ ] Split the `TraceDataset` metadata into "data provenance" and "inversion discretization" so the
      two can't be mixed up silently.

## Noise (IC-2)

- [ ] Add a noise-injection utility for `D` (relative Gaussian, optionally correlated in time; seeded).
- [ ] Set the Morozov δ to the noise norm actually injected, mapped to the $G_\tau^{-1}$-norm used by
      `select_regularization_parameter`. Document the mapping.
- [ ] Re-run the α-selection comparison (Morozov / L-curve / quasi-optimality) across several
      noise levels.

## Modelling-error diagnostics (IC-1)

- [ ] Report the reciprocity residual, Blagoveshchenskii identity residual, the asymmetry of `M`
      before symmetrisation, and $\lambda_{\min}(\tilde K_\tau)$ for independent data.
- [ ] Use these as the documented lower bound on α. Warn when the chosen α falls below it.

## Ground-truth leaks in BDF (IC-3)

- [ ] Remove `oracle=` from all BC-data calls to `compute_boundary_distance_curve` /
      `compute_overlap_curve`. Keep the oracle for evaluation only.
- [ ] Build `BoundaryDistanceLookup.from_provider(...)` from data-derived boundary travel times
      (first-arrival picking on `D`, or recursive BC-volume estimates), with `is_exact_metric=False`.
- [ ] Alternatively, add metric-free cap profiles ($s\,\mathbf 1_\Gamma + h\,\mathbf 1_{B_\varepsilon(y)}$).
- [ ] Choose root-finding brackets `[r_min, r_max]` without the true `d_yz` (e.g. `[0, T - s - dt_s]`
      or data-derived bounds).
- [ ] Add a guard or test that fails if a ground-truth oracle reaches the BC estimation path.

## Mesh dependence on $c$ (IC-4, IC-5, IC-6)

- [ ] (IC-6) Make the inversion's control space independent of $c$. Preferred: the geometric basis
      from the IC-1 section. Interim: set `h_gamma` in `demo_bcm_two_lenses_gif.py` (lines 479, 578,
      worker factory) and `demo_bdf_two_lenses.py` (line 186, tier loader).
- [ ] (IC-6) In `_graded_size_speed`, raise or warn when `h_gamma > h_scale * min_Γ c`, because then
      `min(h_gamma, h_scale*c)` lets $c$ reach the size on $\Gamma$. Alternatively, apply `h_gamma`
      exactly on $\Gamma$ instead of taking the min.
- [ ] (IC-6) Add a test that the control-space `dof_coords` / `G_x` are identical for two different
      $c$ fields on the same geometry.
- [ ] Compute ground-truth references (eikonal areas, exact BDF ceilings) on a discretization
      independent of the data mesh.

## Re-validation and docs

- [ ] Re-run Examples 1–6 and the BDF demos on the uncommitted data. Tabulate old ("same-discretization")
      vs. new metrics side by side.
- [ ] Update [bcm_examples_summary.md](../../docs/bcm_examples_summary.md) and
      [bdf_curves_implementation_note.md](../../docs/bdf_curves_implementation_note.md). Present
      reciprocity and identity checks as code verification only.
- [ ] Close the deficiency finding once all items above are done.
