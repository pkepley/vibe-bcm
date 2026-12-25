# D-to-N Surgical Hardening & Symmetric Nitsche — Consolidated Spec, Plan & Verification (`vibe-bcm`)

**Branch:** `feat/dton-hardening-nitsche`  
**Status:** Implemented and verified (`22cede3`, `7bb8569`, `e03ddb5`, `846dbe1`)  
**Scope:** Four targeted deltas against `src/wave_solver/` and `src/bcm/`. Existing D-to-N infrastructure (semi-discrete block lifting, RK4 stage-exact evaluation, higher-order simplicial mass-lumping guards, Gresho–Sani pointwise `consistent_flux`, $H_0^1(\Gamma)$ endpoint clamping, curved $P_3$ Gordon–Hall meshing, and $O(\Delta t^2)$ consistent-mass reciprocity tests) remains intact.

---

## 1. Original Specification (Four Deltas)

### Delta 1 — Fix `OBSTACLE_TAG = 99` Silent Clamping Footgun (`src/wave_solver/solver.py`)
- **Problem:** In `WaveSolver.assemble()`, when `bc_type == "dirichlet"` and `dirichlet_tags is None`, the solver falls back to `dmesh.exterior_facet_indices(mesh.topology)`. On perforated meshes from `create_perforated_rectangle_2d` or `create_perforated_disk_2d`, this includes interior obstacle facets tagged `OBSTACLE_TAG = 99`, silently turning a sound-hard obstacle ($\mathcal{N}u|_{\partial\Sigma} = 0$) into a sound-soft obstacle ($u|_{\partial\Sigma} = 0$).
- **Required changes:**
  1. Import `OBSTACLE_TAG` from `wave_solver.meshing`.
  2. When `dirichlet_tags is None` and `facet_tags` contains `OBSTACLE_TAG` facets, raise `ValueError` requiring explicit outer-boundary `dirichlet_tags`.
  3. When `dirichlet_tags` is specified and `OBSTACLE_TAG` is not included, verify that `np.intersect1d(B_dofs, obs_dofs).size == 0` (implemented as a `ValueError` check rather than `assert`, so it cannot be stripped under `python -O`).

### Delta 2 — Opt-In Symmetric Nitsche ($\theta = +1$) Backend (`src/wave_solver/`, `src/bcm/forward.py`)
- **Motivation:** Strong block lifting with `suzuki4` remains the default. Adding Symmetric Nitsche ($\theta = +1$) as an opt-in implicit backend provides:
  - No $\psi_0''(t)$ lifting source: drives the interior with $\psi_0(t)$ rather than piecewise-linear $\psi_0''(t)$.
  - Machine-precision (`< 1e-13`) consistent-mass reciprocity on 2nd-order `newmark_cn` for any $\Delta t$, without 5-stage `suzuki4` or mass lumping.
  - Support for rough ($C^0$/$C^1$) temporal pulses where $\psi_0''(t)$ does not exist classically.
- **Configuration (`src/wave_solver/config.py`):**
  - Add `VALID_DIRICHLET_METHODS = frozenset({"lifting", "nitsche"})`.
  - Add `dirichlet_method: str = "lifting"` and `nitsche_gamma_factor: float = 4.0` to `SolverConfig`, validated in `__post_init__` (`dirichlet_method in VALID_DIRICHLET_METHODS`, finite `nitsche_gamma_factor > 0.0`).
- **Assembly & Guardrails (`src/wave_solver/solver.py`):**
  1. **Ban explicit steppers:** Raise `ValueError` in `WaveSolver.__init__` whenever `dirichlet_method == "nitsche"` and `tc.is_explicit` (`rk4` or `newmark` with `beta == 0.0`).
  2. **Strictly symmetric ($\theta = +1$):** Do not expose skew-symmetric or penalty-free ($\theta = -1$) variants.
  3. **Outer boundary measure `ds_outer`:** Restrict strictly to `dirichlet_tags` (or all exterior facets only when `OBSTACLE_TAG` is absent, reusing Delta 1's guard). Never integrate Nitsche terms over `OBSTACLE_TAG`.
  4. **Bilinear form (`K_h`) & penalty calibration:** With $\gamma = \texttt{nitsche\_gamma\_factor} \cdot p(p + 1)$, cell diameter $h_K$, outward normal $\mathbf{n}$, and $\alpha = \texttt{stiff\_weight}$ ($c^2$ for `"divergence"`, $1$ for `"non_divergence"`):
     $$a_h(u, v) = \int_\Omega \alpha \nabla u \cdot \nabla v\,dx - \int_{\partial M} (\alpha \nabla u \cdot \mathbf{n})\,v\,dS - \int_{\partial M} u\,(\alpha \nabla v \cdot \mathbf{n})\,dS + \int_{\partial M} \frac{\gamma}{h_K}\alpha\,u\,v\,dS.$$
     Assemble `self._K`, `self._M` / `self._m_lumped`, and implicit `self._A` / `_stage_mats` on the **full** DOF space (no `bcs=[bc]` elimination).
  5. **Precomputed boundary operators (`NitscheBoundaryOperators`, exposed via `solver.nitsche_ops`):**
     - `L_B` `(n_owned, |B|)`: assembled from $-\int_{\partial M} u_B (\alpha \nabla v \cdot \mathbf{n})\,dS + \int_{\partial M} \frac{\gamma}{h_K}\alpha\,u_B\,v\,dS$, so $\mathbf{f}(t) = \psi_0(t)\,(L_B \mathbf{p}_j)$.
     - `F_nitsche` `(|B|, n_owned)`: exact algebraic transpose `(-L_B.T).tocsr()`.
     - `G_nitsche` `(|B|, |B|)`: symmetrized penalty Gram block from $\int_{\partial M} \frac{\gamma}{h_K}\alpha\,\varphi_q^{\text{fem}}\,\varphi_p^{\text{fem}}\,dS$.
     - Consistent Nitsche reaction vector (no acceleration $\ddot{\mathbf{u}}$ needed):
       $$\mathbf{r}_B^{\text{nitsche}}(t_n) = F_{\text{nitsche}}\,\mathbf{u}(t_n) + \psi_0(t_n)\,G_{\text{nitsche}}\,\mathbf{p}_j.$$
- **Adapter & Provenance (`src/bcm/forward.py`):**
  - Dispatch `record_dirichlet_source` and `run_control_to_T` on `dirichlet_method` (`"lifting"` untouched; `"nitsche"` uses `nitsche_ops` and `on_record` without acceleration).
  - Record `"dirichlet_method"` and `"nitsche_gamma_factor"` in `TraceDataset.metadata["data_provenance"]` for both `n_workers == 1` and `n_workers > 1` (`spatial_meta`), storing `None` when not applicable.

### Delta 3 — Partial-Boundary Extended Aperture $R$ Warning (`src/bcm/forward.py`)
- In `WaveSolverWorkerFactory.__call__`, when `bc_type == "dirichlet"`, `receiver_aperture_tags is None`, and `extended_receivers is None`:
  - Detect partial boundary via either an open `GeometricBoundaryBasis.curve` (`hasattr(..., "curve") and not curve.closed`) or outer boundary tags (from `dirichlet_tags`, or `facet_tags` restricted to `dmesh.exterior_facet_indices` minus `{OBSTACLE_TAG}`) strictly larger than `gamma_tags`.
  - Emit a `UserWarning` explaining that `S_one`/`S_x1`/`S_x2` will be truncated to $\Gamma$ rather than an extended causal aperture $R \supset \Gamma$.

### Delta 4 — `run_control_trajectory` for `bc_type="dirichlet"` (`src/bcm/forward.py`)
- Remove `NotImplementedError` in `WaveSolverForwardAdapter.run_control_trajectory` and support both `"lifting"` and `"nitsche"`:
  - Share `_make_dirichlet_control_rhs` with `run_control_to_T`.
  - Share a single `_append_snapshot` helper between `_on_record` and the post-loop final-frame append (so tail frames when `n_steps % record_every != 0` also get boundary reconstruction).
  - Under `"lifting"`, reconstruct physical `u_snap[B]` and `v_snap[B]` on active splines and zero them past the last spline's support (supporting continuous replay through `[0, T]` focusing and `(T, t_end]` free radiation). Under `"nitsche"`, record `u_owned` and `v_owned` directly.

---

## 2. Design Audit Revisions & Decisions (DOLFINx 0.11 / PETSc 3.25)

Empirical testing against DOLFINx 0.11.0 and PETSc 3.25.6 caught three spec defects and several edge cases that were resolved in the implementation:

1. **SPD Check via MUMPS Inertia (`F.getInertia()`):**
   - *Why the spec's Cholesky check failed:* PETSc `pc.setType("cholesky")` with MUMPS uses symmetric $LDL^T$ (`sym=2`) and factors indefinite matrices silently without raising `PETSc.Error`; `_create_direct_ksp` also catches `PETSc.Error` and falls back to LU; and `_create_direct_ksp` factors $A = M + \alpha K_h$ (where $M$ masks mild negative eigenvalues of $K_h$).
   - *Implemented fix:* `_check_nitsche_spd(self._K, ...)` factors `K_h` once with MUMPS (`F.setMumpsIcntl(24, 1)`) and checks `n_neg, n_zero, _ = F.getInertia()`, raising `ValueError` advising a larger `nitsche_gamma_factor` whenever `n_neg > 0 or n_zero > 0` (catching both indefinite and singular matrices; SciPy `eigsh` fallback if MUMPS is unavailable; temporary KSP destroyed in `finally:`).
2. **Curved-Geometry Cell Diameter (`mesh.h(tdim, cells)`):**
   - *Why `ufl.CellDiameter(mesh)` failed:* UFL does not lower `CellDiameter` on curved $P_2/P_3$ cells (`RuntimeError: Not handled: <class 'ufl.geometry.CellDiameter'>`). Note also `dolfinx.mesh.h` does not exist in DOLFINx 0.11.
   - *Implemented fix:* Populate a `DG0` `fem.Function` `h_K` via `mesh.h(tdim, np.arange(ncells, dtype=np.int32))` (verified on curved $P_1/P_2/P_3$ disks, $Q_1$ quads, and 3D tets/hexes).
3. **Inner Products & Zero-Waste Nitsche Setup (`dirichlet_boundary_dofs`):**
   - Leave `self._dirichlet_blocks = None` in Nitsche mode (avoiding unnecessary bulk $K_{IB}/M_{IB}$ assembly/CSR slicing) and expose `solver.dirichlet_boundary_dofs` for `WaveSolverWorkerFactory` and `WaveSolverForwardAdapter`.
   - Because `self._dirichlet_blocks is None` under Nitsche, `mass_inner_product` and `stiffness_inner_product` automatically skip lifting boundary fixups (preventing double-counting in `bcm.validation`).
   - `stiffness_inner_product` uses `self._K` ($K_h$) directly, preserving `energy_inner_product(u, v) == 2 * compute_energy()` and exact discrete energy conservation during free radiation ($g = 0$), documented as evaluating $a_h(u_1, u_2)$ under Nitsche.
4. **Additional Edge-Case Fixes:**
   - Made `psi_0_d2` optional (`Callable[[float], float] | None = None`) in `record_dirichlet_source` (required only for `"lifting"`) so rough $C^0$/$C^1$ pulses work cleanly under Nitsche.
   - Supported `direct_gradient` alongside `variational` and `consistent_flux` under Nitsche (`obs = E_dnu @ u_owned` without `p0 * e_g_B`).
   - Allowed `mass_lumping=True` with Nitsche (subject to existing implicit-stepper and $P_1$/tensor-SEM guards).
   - Updated `tests/test_obstacle_bcm.py::test_unit_perforated_meshes_and_dirichlet_guard` to expect `pytest.raises(ValueError, match="OBSTACLE_TAG")` when `dirichlet_tags=None`.
   - Reset `self._nitsche_ops = None` in `WaveSolver.destroy()`.

---

## 3. Verification & Benchmark Results

### Automated Tests & Lint
- [tests/test_dton_hardening.py](file:///home/publius/projects/vibe-bcm/tests/test_dton_hardening.py): **8/8 passed** (52.6s) covering all four deltas, MUMPS inertia rejection, `F == -L_B.T`, `consistent_flux`, rough pulses (`psi_0_d2=None`), `energy_inner_product == 2 * compute_energy()`, partial-boundary warnings (both open-arc and tag-based, plus closed/perforated negative controls), and `run_control_trajectory` (`right_unclamped in {0, 2}`, both lifting and Nitsche, non-dividing `record_every=7`, and `t_end = 2T`).
- Regression suite (`test_obstacle_bcm.py`, `test_dton_bcm.py`, `test_dton_discrete_receivers.py`, `test_unclamped_splines.py`, `test_focusing.py`): **60/60 passed**, 0 failed, 0 spurious aperture warnings.
- `ruff check src tests`: **All checks passed**.

### Stage 0 Calibration (Curved $P_2$ Two-Lens Disk, `h_scale=0.16`, `T=0.6`, `n_ts=5`)

| PDE form | Config | Reciprocity | Blagoveshchenskii | Volume / Harmonic | `rel_D` vs. lifting (`suzuki4`) | `rel_K` vs. lifting (`suzuki4`) |
|---|---|---:|---:|---:|---:|---:|
| `divergence` | `nitsche` CN `sub=4` | `2.60e-14` | `2.11e-04` | `2.17e-06` | `1.65e-01` (assert `< 0.35`) | `1.26e-02` (assert `< 0.03`) |
| `divergence` | `lifting` CN `sub=4` | `5.19e-05` | `2.31e-04` | `1.73e-06` | — | — |
| `divergence` | `lifting` `suzuki4` `sub=2` | `1.23e-08` | `2.21e-07` | `3.96e-07` | — | — |
| `non_divergence` | `nitsche` CN `sub=4` | `2.56e-14` | `1.98e-04` | `5.53e-05` | `1.63e-01` (assert `< 0.35`) | `1.28e-02` (assert `< 0.03`) |
| `non_divergence` | `lifting` CN `sub=4` | `5.14e-05` | `2.19e-04` | `4.56e-05` | — | — |
| `non_divergence` | `lifting` `suzuki4` `sub=2` | `1.22e-08` | `1.88e-07` | `6.59e-06` | — | — |

### Forward & Inverse BCM Performance Benchmark
Uncontended unit-disk benchmark ($R=1$, $h \approx 0.16$, $P_2$, $T=0.75$, $N_{ts}=21$, `dt_s=0.03125`, `non_divergence`, 4 workers):

| Config | `rec_s` (4w) | `1src_s` (1w) | Reciprocity | Blagoveshchenskii | `spd_alpha_floor` | BDF RMSE | $\Phi$ RMSE | $c$ RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lifting_suzuki4_sub1` | `9.97` | `1.108` | `3.40e-08` | `2.17e-06` | `2.18e-09` | `0.1078` | `0.0258` | `0.1218` |
| `lifting_cn_sub2` | `5.23` | `0.416` | `1.20e-04` | `1.57e-03` | `8.74e-06` | `0.1078` | `0.0258` | `0.1220` |
| `nitsche4_cn_sub2` | `5.15` | `0.376` | `4.85e-15` | `5.34e-03` | `1.13e-13` | `0.1253` | `0.0411` | `0.1459` |
| `nitsche4_cn_sub4` | `8.42` | `0.852` | `6.02e-15` | `1.33e-03` | `1.19e-13` | `0.1253` | `0.0411` | `0.1458` |
| `nitsche4_suzuki4_sub1` | `9.97` | `0.914` | `3.09e-13` | `2.43e-05` | `4.62e-09` | `0.1253` | `0.0411` | `0.1458` |

**Performance conclusion:**
- Strong lifting + `suzuki4` remains the better default for smooth cubic-spline BCM inversions (Nitsche at `gamma_factor=4.0` incurs slight $O(h/\gamma)$ weak-boundary compliance error in BDF/$\Phi$/$c$ RMSE, independent of the time stepper).
- Symmetric Nitsche is advantageous when you need **rough ($C^0$/$C^1$) pulses** without $\psi_0''(t)$, or **machine-precision reciprocity (`~5e-15`) and near-zero `spd_alpha_floor` (`~1e-13`)** on 2nd-order `newmark_cn` at ~2× faster recording time than 5-stage `suzuki4` lifting.
