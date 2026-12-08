# Spectral geometry optimization

Steklov eigenfunctions and Equation (18) reconstruction of free-boundary minimal
surfaces on circular domains with holes.

## Setup and verification

From the repository root, using your Python environment:

```powershell
python -m pip install -e ".[notebook,test]"
python -m pytest -q
```

Open [solver.ipynb](./solver.ipynb) in the same environment and run all cells.
Numerical functions live in [spectral_geometry](./spectral_geometry), with regression
tests in [tests](./tests). The notebook retains the original convergence, gradient,
annulus optimization, and plotting experiments, followed by independent validation.
For an undergraduate-oriented explanation of the mathematics, current solver,
and proposed IPOPT-plus-SDP workflow, see
[hybrid-steklov-optimization.md](./hybrid-steklov-optimization.md).

## Numerical methods

- The default Steklov solver uses boundary arclength quadrature, weighted QR
  mass whitening, and a symmetric Galerkin eigenproblem. It does not form a
  boundary normal equation. `method="collocation"` selects the original solver
  for comparison. `L` is a target boundary point count; each component receives
  at least `4*M+4` points (and enough points for the density modes).
- Extremal optimization uses full eigenspace derivative matrices and sequential
  semidefinite subproblems, rather than scalar gradients of sorted branches.
  Density splitting follows Lemma 2.8 of the paper. CVXPY solves the subproblems
  with Clarabel, with an explicitly reported SCS retry if necessary; a separate
  primal/dual gap check is required for either solver.
- Equation (18) uses linear least squares in `Q = A A.T`. Interior quadrature
  clips each radial interval exactly against the holes, with Gauss integration
  split at circle tangencies, rather than assigning whole cells by midpoint.
- An optional `psd_fallback=True` solves the convex PSD-constrained problem by
  projected quadratic minimization. It reports a certified upper bound on the
  objective gap, constraint activity, and map rank. `psd_floor` can require a
  positive metric. Rank-deficient maps are not accepted by the surface validator
  or surface plotting helper.
- `validate_surface` reports independent-grid sphere/conformality errors,
  analytic mean curvature, free-boundary conormal angles, immersion quality,
  harmonic residuals, and Steklov residuals. `validate_resolution` compares
  eigenvalues, weighted subspaces, and original boundary residuals at different
  resolutions and angular offsets. `compare_equation18_quadrature` holds the
  eigenspace fixed while refining only the fit.
- Surface plots include samples on every domain boundary in the triangulation
  and reuse the mapped mesh edges for the boundary curves, avoiding gaps around
  holes. This changes only visualization; boundary values are not projected onto
  the unit sphere, so genuine reconstruction errors remain visible.

For example:

```python
from spectral_geometry.examples import critical_catenoid_domain
from spectral_geometry.reconstruction_optimization import (
    reconstruct_free_boundary_surface,
)
from spectral_geometry.surface_validation import validate_surface

domain = critical_catenoid_domain()
surface = reconstruct_free_boundary_surface(domain)
report = validate_surface(domain, surface)
assert report["passed"], report["failures"]
```

To generate a symmetric initial domain without running an optimization:

```python
from spectral_geometry.examples import initial_example_domain

initial_domain = initial_example_domain(b=3)
```

The high-level reconstruction entry point can generate that initial domain,
run the hybrid extremal Steklov optimizer, and choose the Equation (18)
quadrature resolution from `L` and `M`. The hybrid optimizer is the default: it
uses CyIpopt with analytic objective and constraint Jacobians, then performs
staged multiplicity-aware SDP polishing and validation.

Optimization and reconstruction are also available as separate typed APIs:

```python
from spectral_geometry import (
    ExtremalOptimizationOptions,
    ReconstructionOptions,
    optimize_free_boundary_domain,
    reconstruct_free_boundary_surface_with_options,
)

optimization = optimize_free_boundary_domain(
    3,
    initial_omega=near_extremal_b3_domain(),
    options=ExtremalOptimizationOptions(L=1600, M=32),
)
surface = reconstruct_free_boundary_surface_with_options(
    optimization.omega,
    ReconstructionOptions(L=1600, M=32),
)
```

`reconstruct_free_boundary_surface` remains the compatibility entry point that
supports both reconstruction-only domains and integer-`b` optimize-and-rebuild
calls.

```python
from spectral_geometry.reconstruction_optimization import (
    reconstruct_free_boundary_surface,
)
from spectral_geometry.examples import near_extremal_b3_domain

surface = reconstruct_free_boundary_surface(
    b=3,
    L=1600,
    M=32,
    initial_omega=near_extremal_b3_domain(),
    checkpoint_dir=".spectral-checkpoints-b3",
)
optimized_domain = surface.omega
```

The supplied b=3 seed preserves its linear-Fourier density representation and
starts in the known near-extremal basin. Without `initial_omega`, the automatic
path retains the symmetric log-Fourier initializer. For `b >= 3`, either path
uses eight reproducible starts and begins with at least nine density
coefficients. The hybrid path enriches that density space by two Fourier modes
per resolution stage (9, 13, and 17 coefficients by default), uses CyIpopt in
bounded batches until the active eigenvalue cluster is near multiplicity, and
then applies SDP continuation budgets of 300, 1,000, and 5,000 iterations. All
controls are configurable:

```python
surface = reconstruct_free_boundary_surface(
    b=3,
    L=1600,
    M=32,
    num_starts=16,
    random_seed=42,
    num_density_coeffs=9,
    parallel_workers=4,
    presolver_maxiter=5000,
    presolver_batch_size=100,
    sdp_maxiter=(300, 1000, 5000),
    density_coefficient_schedule=(9, 13, 17),
    density_samples=256,
    checkpoint_dir=".spectral-checkpoints",
)
```

The supplied or generated domain is always start zero. Other starts are feasible
seeded perturbations of its centers, radii, and density coefficients. Starts run
in separate worker processes by default, with at most four workers. Completed
presolve and resolution stages are checkpointed when `checkpoint_dir` is set;
rerunning with `resume=True` continues from the latest usable checkpoint.
If the final SDP stage does not converge, `final_stage_restarts=N`
warm-restarts that stage up to `N` times within the same run, so a single job
can reach convergence without manual checkpoint resumes. Set
`final_stage_restarts=None` to continue without a restart-count limit, stopping
when the run converges or a restart makes no meaningful objective improvement.
Failures, rejected steps and validation failures still do not count as
convergence.
Checkpoint metadata includes a schema version and a signature of the seed and
solver configuration, so incompatible checkpoints are not resumed. An aborted
start also writes `start-NNN-failure.json` with its stage, exception type, and
message. The
highest normalized eigenvalue among runs that verify stationarity, multiplicity,
and independent resolution is reconstructed. The aggregate optimizer result is
available as `surface.extremal_optimization`; it includes `best_start_index`,
`num_successful_starts`, `start_results`, and explicit `start_failures`.

CyIpopt and a working IPOPT runtime are required for the hybrid presolver. To
preserve the previous sequential SDP-only behavior, pass `optimizer="sdp"` and
`parallel_workers=1`.

This automatic path still fails explicitly unless at least one run reports
verified stationarity, the requested multiplicity, and independent resolution.
Passing an existing `Omega` continues to perform only Equation (18)
reconstruction, without rerunning the extremal optimizer.

## Cold-start discovery

The notebook's b=2, b=3, b=4, and b=5 reconstruction cells all run discovery without
using previously optimized domains. Each cell calls `solver_run_options(b)` at
its start to clear all screening, stage, and failure checkpoints in its own
checkpoint directory by default. This happens only once, before optimization;
new checkpoints and stage resume remain enabled throughout the run.
Run the shared reconstruction-import/setup cell before any reconstruction cell;
b=4 and b=5 do not require running earlier reconstruction cells first.
The final validation cell uses all four reconstructed surfaces and reports
independent surface checks plus resolution and quadrature refinement for b=3, 4, 5.
The b=3 cell uses unlimited final-stage restarts while the objective keeps
improving, and discovery tries further distinct basins if a wave yields no
certified convergence. Convergence is not guaranteed: stalled or failed starts,
exhausted candidates, and external job time limits can still prevent it.

After each reconstruction, the cell writes a new `solutions/r{N}-b{b}.json` with
`save_solution` from `spectral_geometry.solution_records`. The record holds only
the quantities used by Equation (18): the optimized domain (hole centers, radii,
density coefficients), the eigenvalue cluster `sigmas`, the weighted boundary
length and length-normalized eigenvalues, the orthonormalized eigenfunction
coefficients with their harmonic-basis column labels
(`phi_j = sum_k coefficients[k][j] * basis_k`), the matrix `A`, `Q = A A^T`,
`J(A)` and its components, and the reconstruction resolution. The run index
`N` (also stored as `run_index`) counts up independently for each `b`: it is one
more than the largest existing `r{N}-b{b}.json`, so earlier logs are never
overwritten. The record also stores `elapsed_seconds`
(optimization, reconstruction, and total wall time of that run) and
`optimization.iterations`: the iteration count of the selected start only — its
discovery screening run, presolve, and every SDP stage including final-stage
restarts — with a per-stage breakdown. Stages completed before a checkpoint
resume are not re-counted (see `optimization.resumed_from`).

To keep checkpoints and resume a previous cell run, use
`solver_run_options(b, cold_start=False)`, or set `SPECTRAL_COLD_START=0` before
running the cell. For batch jobs, use
`SPECTRAL_COLD_START=0 sbatch run_solver.sh` (`FRESH_START=0` is a compatibility
alias). `SPECTRAL_RESUME` independently controls checkpoint loading and defaults
to enabled; setting it to `0` does not delete checkpoints. `SPECTRAL_WORKERS`
controls parallel worker count (unset or `0` uses the library default; the batch
script defaults to eight).

The b=2, b=3, b=4, and b=5 notebook cells group repeated solver retry and accuracy
warnings, including warnings from parallel workers, into one counted summary
per cell. Other warnings and errors are still reported normally.

Hazel batch runs stream each notebook cell's labeled progress, printed output,
and text representations to `solver.<jobid>.out`. Cell warnings and plain-text
tracebacks go to `solver.<jobid>.err`; rich outputs remain in the notebook.
The executed notebook is saved on success. On failure the job exits nonzero and
the existing notebook is left unchanged; checkpoints remain available for
resuming with `SPECTRAL_COLD_START=0`.

Warm starts and seeded perturbations only explore the basin of the supplied
domain. `optimizer="discovery"` instead performs a cold start intended for
finding extremal surfaces that are not already known, so it rejects
`initial_omega`:

```python
surface = reconstruct_free_boundary_surface(
    b=3,
    L=1600,
    M=32,
    optimizer="discovery",
    checkpoint_dir=".spectral-checkpoints-b3-discovery",
)
```

Discovery proceeds in three phases. First, `num_candidates` (default 32)
feasible starts are generated from structured families — a single ring of
holes and a centered hole surrounded by a ring — with low-discrepancy (Sobol)
ring radii and hole sizes plus Gaussian symmetry-breaking noise
(`structural_asymmetry`). The structural families matter because the known
extremal configurations for larger `b` are not single rings, and local
perturbations of a ring cannot move a hole to the origin. Second, every
candidate is screened with a cheap coarse-resolution epigraph presolve
(`screening_L=400`, `screening_M=12`, `screening_maxiter=60`); a one-line
summary is printed when screening completes. All discovery presolve stages
enforce `presolve_feasibility_margin` (default 0.05) of clearance between
holes and the outer boundary: coarse models inflate eigenvalues of pinched
domains, so an unconstrained presolve drifts holes onto the outer circle and
hands off geometries the finer resolutions cannot resolve. If a presolve
handoff still fails the validation-resolution solve, the stage falls back to
its entry geometry rather than aborting. Third, screened candidates are
deduplicated by basin using rotation- and reflection-invariant geometry
fingerprints and promoted in waves of `top_k` (default 3) to the full staged
hybrid pipeline described above. Before promotion, each basin is checked to be
quadrature-resolvable at the first stage's optimization and validation
resolutions; unresolvable basins (for example holes too close to the outer
boundary for the staged `L` and `M`) are skipped and reported in
`unresolvable_candidate_indices`. If no start in a promoted wave converges, the
next-best distinct basins are promoted. Screening results
are checkpointed as `screen-NNN` files alongside the promoted `start-NNN`
stages. The aggregate result adds `screening_results`,
`promoted_candidate_indices`, `promoted_families`, and
`unresolvable_candidate_indices` to the usual hybrid fields. Discovery
certifies stationarity of the best promoted run, not global optimality;
compare the converged normalized eigenvalue against published values (for
example, 12.0120 for `b=3` and 13.6676 for `b=4`) for external validation.

## Positive boundary densities

`Omega(..., density_parameterization="log_fourier")` interprets each coefficient
row as a Fourier series for **log density**, so density is positive at every
angle, not just at samples. `Disk.density_jacobian` includes the exponential
chain rule. `fix_log_density_gauge` subtracts the outer mean log density from
all component means, removing the redundant uniform scale.

The optimizer also accepts `density_parameterization="log_fourier"`
and **initial log coefficients**, fixes the outer mean to zero, and returns the
correctly parameterized domain as `result.omega`. Its default remains the
original direct Fourier representation for backwards compatibility. Direct
Fourier coefficients and log coefficients are not interchangeable.

Direct-Fourier optimization subtracts a curvature-based interpolation error
bound from each sampled density constraint. Passing these conservative
constraints guarantees the feasibility margin between samples as well; the
extra margin decreases quadratically with `density_samples`. The constraint
Jacobians include this correction. IPOPT receives invalid-density and numerical
eigensolve failures as rejected trial evaluations rather than aborted starts;
unrelated errors are still reported.

The scalar simple-eigenvalue derivatives used by notebook gradient checks live
in `spectral_geometry.reference_gradients`. They remain re-exported from
`spectral_geometry.multiplicity_aware_optimization` for compatibility, along with
the notebook helpers `_periodic_theta_derivative`, `_eigenpair_boundary_data`,
and `_rho_basis`, but are not the active multiplicity-aware optimization method.

## Branch-aware extremal optimization

`optimize_extremal_steklov` retains the projected normalized operator `B` and
the symmetric parameter derivatives `G[p]`. At a multiple eigenvalue, density
derivatives use the full Lemma 2.8 bilinear form
`-sigma * integral(u[i] * u[j] * delta_rho * ds)`, with the boundary-length
product rule and, for log densities, the exponential chain rule. Geometry
derivatives use polarized shape formulas; Lemma 2.8 itself concerns density,
not moving boundaries.

Each update maximizes the minimum eigenvalue of `B + sum(d[p] * G[p])`,
minus `||d||^2 / 2`, simultaneously at the optimization and independent
validation resolutions. Retaining `B` preserves nonzero branch gaps rather
than treating a split cluster as exactly multiple. Orthogonal basis rotations
conjugate the entire matrix model and do not change this strictly concave
parameter-space problem.

Trial steps must preserve feasibility and improve recomputed eigenvalues.
The SDP objective, spectral blocks, and feasibility rows are numerically
equilibrated for small-step accuracy. Dual multipliers are converted back to
the original units before checking the unchanged primal/dual gap threshold;
alternative valid bounds that zero inactive or all inequality multipliers can
eliminate accumulated dual noise. Solver status alone never certifies a step.
If Clarabel misses the certificate threshold, an equivalent parameter-wise
step scaling is retried before falling back to SCS; every retry must satisfy
the same original-unit certificate. A candidate that misses this certificate
(by any gap) may be used only as an **uncertified progress proposal**. It must
remain feasible and improve recomputed eigenvalues at both resolutions, and it
can never satisfy the stationarity stopping test. If every conic solver fails
without a primal solution, the stage stops with an unsuccessful result instead
of aborting the start. A later original-radius SDP
solve must meet the strict certificate before `result.success` can be true.
Weighted subspace principal angles, overlap singular values, cluster separation,
and projected boundary residuals are recorded in `result.history`. An unresolved
cluster cutoff is rejected instead of silently truncating a multiple eigenvalue.

For domains with at least two holes, a nearly multiple cluster can stall when
linear spectral steps split the eigenvalues and repeatedly require tiny
backtracking steps. The optimizer then uses curvature estimated from the
analytic derivative matrices in an aligned eigenspace, takes a
multiplicity-tangent Newton step, and restores the cluster nonlinearly. Bounds,
density feasibility, and ascent at both resolutions are checked before accepting
it. Accepted accelerated steps are recorded as `step_method="cluster_newton"`
in `result.history`; unavailable acceleration is reported explicitly and falls
back to safeguarded spectral ascent.

`result.optimality` is `sqrt(2 * U)`, where `U` is a dual upper bound on the
regularized spectral model's possible gain. This certificate always uses the
original step radius, not a shrunken acceptance radius. It is a local,
finite-parameter model certificate, **not** a proof of global or continuum
optimality. `result.success` additionally requires relative cluster spread
below `cluster_tolerance` (default `1e-6`) and independent eigenvalue, subspace,
and boundary-residual validation. Iteration limits or tiny rejected steps do
not count as convergence.
Acceleration changes only the proposed steps: the stationarity certificate
still uses the original regularized SDP model and step radius.

## Known limitations

The catenoid passes the geometric checks to numerical precision. The existing
near-extremal b=3 fixture is stable under increased eigenproblem and quadrature
resolution, but is **not** a paper-accuracy surface: its independent sphere error
is about 0.091, mean curvature about 0.169, and boundary angle error about
3.20 degrees. The validator reports these failures rather than treating a low
sampled fitting objective as proof of validity.

The branch-awareness defect is fixed and covered by rotation, directional
splitting, and split-cluster convergence tests. Seeded multistart, warm starts,
configurable staged budgets, adaptive input schedules, and density-mode scaling
are implemented. Curvature acceleration has also verified local b=3
stationarity and reconstruction from the stalled warm start at `L=1600, M=32`,
but a paper-accuracy b=3 optimized surface is still outstanding.
The existing approximate b=3 fixture is not replaced by the optimizer regression
tests. See the completion table and remaining acceptance criteria in
[remaining-project-fixes.md](./remaining-project-fixes.md).
