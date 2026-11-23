# Remaining Project Fixes

## Purpose

This document is the current implementation status and roadmap. Completed
historical requirements have been condensed so that descriptions of the active
code do not read like unimplemented proposals.

The central unresolved result is still the paper-quality $b=3$ surface. The
optimizer, continuation, reconstruction, and validation infrastructure are
implemented, but no current run has simultaneously reproduced the paper's
spectral value and geometric error bounds.

## Current module structure

| Module | Responsibility |
| --- | --- |
| [domain.py](./spectral_geometry/domain.py) | Circular domains, Fourier/log-Fourier densities, quadrature, and parameter packing |
| [steklov.py](./spectral_geometry/steklov.py) | Galerkin and legacy collocation Steklov eigensolvers |
| [eigenspace_model.py](./spectral_geometry/eigenspace_model.py) | Active-cluster operator, analytic derivative matrices, separation, and residual diagnostics |
| [multiplicity_aware_optimization.py](./spectral_geometry/multiplicity_aware_optimization.py) | Sequential semidefinite spectral ascent, constraints, stationarity certificates, and SDP-only multistart |
| [eigenvalue_optimization.py](./spectral_geometry/eigenvalue_optimization.py) | CyIpopt presolve, staged SDP continuation, process-level multistart, checkpoints, and result selection |
| [reconstruction_optimization.py](./spectral_geometry/reconstruction_optimization.py) | High-level optimize/reconstruct APIs and Equation (18) fitting |
| [resolution.py](./spectral_geometry/resolution.py) | Independent eigenvalue, eigenspace, and boundary-residual validation |
| [surface_validation.py](./spectral_geometry/surface_validation.py) | Independent geometric validation of reconstructed surfaces |
| [reference_gradients.py](./spectral_geometry/reference_gradients.py) | Simple-eigenvalue reference derivatives used by tests and notebook checks |

Shared weighted trace orthonormalization and Steklov residual conventions live
in [spectral_utils.py](./spectral_geometry/spectral_utils.py).

## Current high-level workflow

The integer-$b$ reconstruction path defaults to `optimizer="hybrid"`:

1. Construct or accept an initial domain.
2. Generate reproducible feasible multistart candidates.
3. Run starts sequentially or in local worker processes.
4. Compute the initial active-cluster relative spread.
5. Skip CyIpopt when the start is already near multiplicity; otherwise run the
   analytic-Jacobian epigraph presolver.
6. Always pass the resulting feasible candidate to multiplicity-aware SDP
   continuation.
7. Run every configured resolution level, with independent validation at each
   level.
8. Select the successful start with the highest normalized eigenvalue.
9. Reconstruct the surface through Equation (18).

`optimizer="sdp"` bypasses CyIpopt and runs the multiplicity-aware multistart
path directly.

### Exact IPOPT-to-SDP handoff

The handoff is staged, not a dynamic switch inside an IPOPT iteration:

- If a compatible SDP checkpoint is available, resume it.
- Otherwise, if the initial relative cluster spread is at or below
  `handoff_cluster_tolerance` (default $10^{-3}$), skip IPOPT.
- Otherwise, run CyIpopt until it terminates or exhausts its budget.
- After either a skipped or completed presolve, always run SDP continuation.

The presolver's `handoff_ready` field is diagnostic. It does not gate the SDP
stage.

### Analytic derivative use

CyIpopt solves the epigraph problem

$$
\begin{aligned}
\underset{p,t}{\operatorname{maximize}}\quad&t\\
\text{subject to}\quad
&\Lambda_i(p)-t\geq0,\qquad i=1,\ldots,m,\\
&g(p)\geq0.
\end{aligned}
$$

It receives:

- The exact objective gradient $[0,\ldots,0,-1]$.
- Analytic branch derivatives
  $\partial\Lambda_i/\partial p_j=v_i^\mathsf{T}G_jv_i$.
- The analytic geometry-constraint Jacobian.

No explicit Hessian is supplied. CyIpopt therefore uses IPOPT's limited-memory
Hessian approximation. The presolve is an analytic-Jacobian,
approximate-Hessian solve.

The multiplicity-aware stage retains each complete derivative matrix $G_j$
rather than reducing it to scalar branch derivatives. Its local model is

$$
B(d)=B+\sum_jd_jG_j,
$$

and the SDP maximizes a regularized lower bound on
$\lambda_{\min}(B(d))$. This is what makes the final stationarity calculation
invariant under rotations of a multiple eigenspace.

## Implemented safeguards

### Multiplicity-aware optimization

- Full symmetric eigenspace derivative matrices for geometry and density.
- Rotation-covariant derivative and update tests.
- Two-resolution spectral models in each SDP iteration.
- Analytic nonlinear-constraint Jacobians.
- Dimensionless scaling of nonconstant density modes.
- Nonlinear acceptance checks and trust-radius backtracking.
- Curvature-based, multiplicity-tangent Newton acceleration when backtracking
  stalls on a nearly multiple cluster, followed by nonlinear cluster restoration.
  Accelerated steps still require feasibility and two-resolution ascent, and
  stationarity still uses the original regularized spectral-model certificate.
- Clarabel with an explicit SCS retry.
- Independent primal-dual gap checks.
- Stationarity is never inferred solely from a small step or solver status.

### Resolution continuation

The default schedule is built from:

```text
(600, 18)
(1000, 24)
(requested L, requested M)
```

Levels are clamped to the requested final resolution and duplicates are
removed. Each level uses a larger independent validation resolution. Completed
stages can be checkpointed.

Checkpoint metadata includes:

- A schema version.
- The start index and stage.
- A signature of the initial candidate.
- A signature of the resolution and optimizer configuration.

Incompatible checkpoints are ignored instead of being silently resumed.

### Structure-preserving eigensolver

- Weighted boundary quadrature.
- Weighted QR mass whitening.
- Symmetric Galerkin projected operator.
- Explicit rank and Green-symmetry checks.
- Legacy collocation retained for regression comparison.

### Density parameterization

- Log-Fourier densities are positive for every angle.
- The outer mean log density is fixed as a scale gauge.
- Density derivatives include the exponential chain rule.
- Direct Fourier densities remain supported for the existing near-extremal
  $b=3$ seed and reference calculations.

### Equation (18)

- Solved as linear least squares in the symmetric metric $Q=AA^\mathsf{T}$.
- Rank-deficient designs fail explicitly.
- Optional PSD-constrained fallback with an objective-gap certificate.
- Rank-deficient maps are not presented as immersed three-dimensional surfaces.
- Interior quadrature clips integration intervals exactly against holes.

### Validation

Spectral optimizer success requires:

- Certified local model stationarity.
- Requested cluster tightness.
- Separation from the next eigenvalue.
- Independent-resolution validation.

[surface_validation.py](./spectral_geometry/surface_validation.py) separately
checks:

- Boundary sphere error.
- Conformal scale and angle errors.
- Mean curvature.
- Free-boundary angle.
- Immersion quality.
- Harmonic and Steklov residuals.

Geometric validation is not automatically called by
`optimize_and_reconstruct_free_boundary_surface`. A successful optimizer result
is a spectral certificate; callers must run `validate_surface` before claiming
a geometrically accurate surface.

## Current verification baseline

The current test suite reports:

```text
93 passed
```

The warnings are explicit Clarabel accuracy/failure notices followed by the
implemented SCS retry. Python compilation, notebook JSON parsing, and
`git diff --check` also pass.

The most recent $b=2$ end-to-end smoke test at $(L,M)=(300,10)$ produced:

```text
CyIpopt presolve backend:            ipopt
optimizer success:                   true
normalized eigenvalues:              [10.47478066, 10.47478066, 10.47478066]
relative cluster spread:             2.28e-13
model optimality:                    1.85e-6
independent resolution validation:   passed
Equation (18) objective:             3.28e-15
boundary sphere error:               1.45e-7
```

No new full $b=3$ or higher optimization was run during the latest refactor.

The frozen near-extremal $b=3$ fixture remains useful as a reconstruction and
validation regression, but it does not meet the paper's geometric targets:

```text
relative eigenvalue spread:            approximately 1.65e-4
Equation (18) objective:                approximately 6.95e-2
independent boundary sphere error:      approximately 9.1e-2
independent maximum mean curvature:     approximately 1.7e-1
independent boundary angle error:       approximately 3.2 degrees
```

## Remaining work

### P0: Produce and verify a paper-quality $b=3$ optimum

This is the primary unresolved goal.

Required evidence:

- Independently validated normalized value consistent with approximately
  $12.0120$.
- First-three relative spread near $10^{-6}$ or better.
- Separation from the fourth eigenvalue.
- Small multiplicity-aware stationarity certificate.
- Stability under at least one higher resolution and independent angular
  offset.
- Equation (18) boundary sphere error at most $10^{-3}$.
- Mean curvature at most $10^{-2}$.
- Free-boundary angle error below one degree.
- No immersion degeneration or rank collapse.

The existing near-extremal Fourier domain should remain start zero for the next
long run. The symmetric log-Fourier initializer remains useful for basin
comparison but starts much farther from the known $b=3$ candidate.

### P0: Add geometry-dependent adaptive continuation

The configured staged schedule and independent validation are implemented.
What remains is automatic refinement or explicit rejection based on:

- Smallest hole radius.
- Minimum hole-to-hole gap.
- Minimum hole-to-outer-boundary gap.
- Highest density mode.
- Density dynamic range.
- Boundary residual behavior under refinement.

The current optimizer can detect validation failure, but it does not
automatically insert extra resolution levels or derive the required basis size
from the geometry.

### P1: Integrate optional geometric validation into the composed API

The geometric validator exists and is tested, but the composed
optimize-and-reconstruct function does not run it. A future option could:

1. Reconstruct the surface.
2. Run independent geometric validation.
3. Attach the report to the result.
4. Optionally require the report to pass.

This behavior should be opt-in unless the additional runtime is acceptable for
all callers.

### P1: Long-running and cluster execution

For expensive $b\geq3$ runs:

- Benchmark process counts and BLAS thread limits.
- Add scheduler-specific job-array support only if required by the target
  environment.
- Confirm checkpoint portability across machines and environments.
- Record per-stage runtime and solver diagnostics.

### P2: Tune budgets from long-run evidence

The current high-level defaults are:

```text
b = 2:
    starts:             1
    IPOPT iterations:   100
    SDP budgets:        50, 100, 300

b >= 3:
    starts:             8
    IPOPT iterations:   5000
    SDP budgets:        300, 1000, 5000
```

These are conservative engineering defaults. They should be tuned only after
collecting complete $b=3$ stage histories, not from partial runs.

## Commands

From the repository root in the CyIpopt-enabled environment:

```powershell
python -m pytest -q
python -m compileall -q spectral_geometry
```

The notebook imports the same package modules and should use the
`steklov-cyipopt` kernel when running the hybrid path.

## Interpretation limits

Even a successful validated computation does not prove:

- Global optimality over all admissible domains and densities.
- Exact solution of the continuum problem.
- Stability under arbitrarily many density modes.
- Superiority over every other topology.

The implemented certificates provide strong numerical evidence for a
stationary, resolution-stable candidate within the selected finite-dimensional
family. The current code supports that claim for the $b=2$ regression. The
paper-quality $b=3$ claim remains outstanding.
