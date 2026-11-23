# Hybrid Steklov optimization: mathematics and implementation guide

## Purpose and status

This document explains the mathematics and software design for finding
free-boundary minimal surfaces through extremal Steklov eigenvalue problems. It
is written for a reader who has seen functional analysis and introductory
spectral geometry but may not yet know nonlinear programming, semidefinite
programming, or numerical eigenspace optimization.

The implemented default design is a **hybrid optimizer**:

1. Generate several feasible initial domains.
2. Run those starts in parallel.
3. Measure the initial active-cluster spread and skip IPOPT when the start is
   already near multiplicity.
4. Otherwise, use IPOPT at moderate resolution as a smooth analytic-Jacobian
   presolver.
5. After the optional presolve, always run the multiplicity-aware
   semidefinite method.
6. Increase the numerical resolution in stages.
7. Reconstruct the surface using Equation (18).
8. Gate optimizer success on independent spectral validation. Independent
   geometric surface validation is available as a separate post-reconstruction
   operation.

The core workflow is implemented. CyIpopt and a working IPOPT runtime are
required for the analytic presolve; the nonsmooth certification stage continues
to use the semidefinite optimizer.

| Capability | Status |
| --- | --- |
| Circular-domain and boundary-density parameterization | Implemented |
| Galerkin Steklov eigensolver | Implemented |
| Lemma 2.8 eigenspace derivative matrices | Implemented |
| Sequential semidefinite spectral ascent | Implemented |
| Seeded multistart | Implemented with sequential or local-process execution |
| Equation (18) reconstruction | Implemented |
| Independent spectral and surface validation | Implemented |
| Parallel execution of starts | Implemented with local worker processes |
| CyIpopt coarse presolver | Implemented with analytic Jacobians |
| Multi-level resolution continuation | Implemented |
| Checkpoint and resume across stages | Implemented |

Relevant existing files include:

- [domain.py](./spectral_geometry/domain.py)
- [harmonic_basis.py](./spectral_geometry/harmonic_basis.py)
- [steklov.py](./spectral_geometry/steklov.py)
- [eigenspace_model.py](./spectral_geometry/eigenspace_model.py)
- [spectral_utils.py](./spectral_geometry/spectral_utils.py)
- [multiplicity_aware_optimization.py](./spectral_geometry/multiplicity_aware_optimization.py)
- [eigenvalue_optimization.py](./spectral_geometry/eigenvalue_optimization.py)
- [reference_gradients.py](./spectral_geometry/reference_gradients.py)
- [reconstruction_optimization.py](./spectral_geometry/reconstruction_optimization.py)
- [resolution.py](./spectral_geometry/resolution.py)
- [surface_validation.py](./spectral_geometry/surface_validation.py)
- [the source paper](./steklov_paper.md)

## 1. The geometric objective

### 1.1 The weighted Steklov eigenproblem

Let $\Omega\subset\mathbb{R}^2$ be a planar domain with boundary
$\partial\Omega$. The weighted Steklov eigenproblem is

$$
\begin{aligned}
\Delta u &= 0
&&\text{in }\Omega,\\
\partial_\nu u &= \sigma\rho u
&&\text{on }\partial\Omega.
\end{aligned}
$$

Here:

- $u$ is a harmonic eigenfunction.
- $\nu$ is the outward unit normal to the boundary.
- $\partial_\nu u=\nabla u\cdot\nu$ is the normal derivative.
- $\rho>0$ is a boundary density.
- $\sigma$ is a Steklov eigenvalue.

Unlike a Dirichlet eigenproblem, the spectral parameter appears in the boundary
condition rather than in the interior differential equation.

The weak formulation is

$$
\int_\Omega \nabla u\cdot\nabla v\,dx
=
\sigma\int_{\partial\Omega}\rho uv\,ds
$$

for every suitable test function $v$. This is a generalized eigenvalue problem:
the Dirichlet energy on the left is compared with a weighted boundary inner
product on the right.

The spectrum has the form

$$
0=\sigma_0<\sigma_1\leq\sigma_2\leq\cdots.
$$

The eigenfunction for $\sigma_0=0$ is constant.

### 1.2 Why normalize by boundary length?

If the boundary density is multiplied by a constant, the Steklov eigenvalues
scale inversely. A scale-invariant objective is therefore

$$
\Lambda_j(\Omega,\rho)
=
\sigma_j(\Omega,\rho)L_\rho,
$$

where

$$
L_\rho
=
\int_{\partial\Omega}\rho\,ds.
$$

The optimization problem of interest is

$$
\underset{\Omega,\rho}{\operatorname{maximize}}
\quad
\Lambda_1(\Omega,\rho).
$$

At an extremal metric, the first nonzero eigenvalue is expected to have
multiplicity three. Three corresponding eigenfunctions can then supply the
three coordinate functions of a map into $\mathbb{R}^3$.

### 1.3 Connection to a free-boundary minimal surface

Very roughly, if the extremal eigenfunctions are $u_1,u_2,u_3$, one seeks a
linear transformation of them,

$$
F=(F_1,F_2,F_3),
$$

such that:

1. Each $F_i$ is harmonic, so the resulting surface is minimal when the map is
   conformal.
2. $|F|=1$ on the boundary, so the boundary lies on the unit sphere.
3. The Steklov boundary condition gives the free-boundary orthogonality
   condition.

The optimizer first finds the extremal spectral data. Equation (18) then finds
the linear transformation that makes the eigenfunction map as close as possible
to the required spherical and conformal geometry.

## 2. Parameterizing the domain and density

### 2.1 Circular domains

For $b$ boundary components, the planar domain is represented as the unit disk
with $b-1$ circular holes:

$$
\Omega
=
D(0,1)\setminus
\bigcup_{i=1}^{b-1}\overline{D(c_i,r_i)}.
$$

The geometry variables are:

- Hole centers $c_i=(x_i,y_i)$.
- Hole radii $r_i>0$.

Feasibility requires every hole to remain inside the outer disk:

$$
\lVert c_i\rVert+r_i<1,
$$

and every pair of holes to remain disjoint:

$$
\lVert c_i-c_j\rVert>r_i+r_j.
$$

### 2.2 Log-Fourier boundary densities

Each boundary component has a periodic density. Instead of representing
$\rho(\theta)$ directly, the implementation represents its logarithm:

$$
\log\rho_i(\theta)
=
a_{i,0}
+
\sum_{k=1}^{K}
\left(
a_{i,k}\cos(k\theta)
+
b_{i,k}\sin(k\theta)
\right).
$$

The density is then

$$
\rho_i(\theta)=\exp(\log\rho_i(\theta)).
$$

This is useful because exponentials are always positive. The paper enforced
positivity at finitely many sample points; the log-Fourier representation
enforces positivity at every angle.

Uniformly multiplying all densities does not change the normalized objective.
The implementation removes this redundant degree of freedom by fixing the mean
log-density on the outer boundary:

$$
a_{\mathrm{outer},0}=0.
$$

This is called a **gauge condition**. A gauge condition fixes a non-unique
representation without changing the underlying mathematical object.

## 2.3 Software API boundaries

The implementation separates three operations:

- `optimize_free_boundary_domain` performs only the extremal Steklov search.
- `reconstruct_free_boundary_surface_with_options` performs only Equation (18)
  reconstruction for a supplied domain.
- `optimize_and_reconstruct_free_boundary_surface` composes those operations.

Immutable `ExtremalOptimizationOptions` and `ReconstructionOptions` objects
group their respective controls. The original
`reconstruct_free_boundary_surface` function remains as a compatibility
adapter for notebooks and existing callers.

Hybrid worker processes receive immutable stage options and return typed start
records internally. Public aggregate results retain SciPy `OptimizeResult` and
dictionary-shaped `start_failures` for compatibility.

### 2.4 Number of optimization parameters

With $b-1$ holes and $q$ Fourier coefficients per boundary component, the
unconstrained parameter vector contains:

$$
\begin{aligned}
2(b-1) &\quad\text{center coordinates},\\
b-1 &\quad\text{radii},\\
bq &\quad\text{density coefficients}.
\end{aligned}
$$

The total is

$$
n_{\mathrm{parameters}}
=
3(b-1)+bq.
$$

For the current default $q=9$,

$$
n_{\mathrm{parameters}}=12b-3.
$$

One parameter is fixed by the density gauge.

## 3. Discretizing the Steklov eigenproblem

### 3.1 Harmonic trial functions

Because every eigenfunction is harmonic in the interior, the solver uses a
basis of functions that already satisfy $\Delta u=0$. The basis contains:

- A constant.
- Real and imaginary parts of $z^k$.
- Real and imaginary parts of negative powers around each hole.
- Logarithmic terms around the holes.

Schematically, for a hole with center $c_i$ and radius $r_i$, the basis includes

$$
\operatorname{Re}\left(\frac{r_i}{z-c_i}\right)^k,
\qquad
\operatorname{Im}\left(\frac{r_i}{z-c_i}\right)^k,
$$

as well as $\log|z-c_i|$.

If there are $h=b-1$ holes and the harmonic order is $M$, the basis size is

$$
N
=
2M-1+h(2M+1).
$$

At fixed $M$, the basis size grows linearly with $b$.

### 3.2 Boundary quadrature

The weak eigenproblem requires boundary integrals. These are approximated by a
weighted sum over points on every boundary component:

$$
\int_{\partial\Omega}f\,ds
\approx
\sum_{\ell=1}^{L}w_\ell f(p_\ell).
$$

Small holes still need enough points to resolve Fourier modes, so the
implementation imposes a minimum number of points per component. Consequently,
the effective number of points can exceed the requested target $L$ when $b$ is
large.

### 3.3 Galerkin matrices and mass whitening

Let $\phi_1,\ldots,\phi_N$ be the harmonic basis. Define the boundary mass
matrix

$$
H_{ij}
=
\int_{\partial\Omega}\rho\phi_i\phi_j\,ds
$$

and the Dirichlet-energy matrix

$$
K_{ij}
=
\int_\Omega\nabla\phi_i\cdot\nabla\phi_j\,dx.
$$

Green's identity permits the energy matrix to be evaluated on the boundary:

$$
K_{ij}
=
\int_{\partial\Omega}\phi_i\partial_\nu\phi_j\,ds.
$$

The discrete eigenproblem is

$$
Kc=\sigma Hc.
$$

The implementation avoids directly forming an unstable normal equation. A
weighted QR factorization transforms the problem into a symmetric standard
eigenproblem. This is called **mass whitening** because the transformed boundary
mass matrix becomes the identity.

### 3.4 Coarse and validation resolutions

One numerical discretization can produce a false optimum. For example, an
optimizer may create a small hole that the basis cannot resolve. The coarse
discretization may then report an artificially large eigenvalue.

The current optimizer therefore evaluates every candidate at two resolutions:

- An optimization resolution $(L,M)$.
- A larger validation resolution $(L_{\mathrm{val}},M_{\mathrm{val}})$ with an
  independent angular offset.

The continuation design retains independent validation but avoids
using the most expensive final resolution during every early iteration.

## 4. Why eigenvalue multiplicity is difficult

### 4.1 Simple eigenvalues

If an eigenvalue is simple, it usually changes differentiably under a small
parameter perturbation:

$$
\sigma(x+d)
\approx
\sigma(x)+\nabla\sigma(x)\cdot d.
$$

A standard smooth optimizer such as IPOPT can use this gradient.

### 4.2 Crossing eigenvalue branches

Suppose two smooth branches cross:

$$
f(x)=\min\{f_1(x),f_2(x)\}.
$$

Even when $f_1$ and $f_2$ are smooth, their minimum has a corner where they
are equal. There is no unique gradient at that point.

The same phenomenon occurs when several Steklov eigenvalues become equal. The
desired optimum is precisely such a point: the first nonzero eigenvalue should
have multiplicity three.

Optimizing only the currently smallest sorted eigenvalue can therefore:

- Switch branches abruptly.
- Depend on arbitrary eigenvector choices.
- Stop at a split cluster.
- Report a misleading gradient.

### 4.3 Eigenspaces rather than individual eigenvectors

At a multiple eigenvalue, individual eigenvectors are not unique. If
$u_1,u_2,u_3$ span an eigenspace, then any orthogonal rotation of this basis
spans the same eigenspace.

A correct algorithm must therefore be **basis invariant**: rotating the
eigenvectors must not change the proposed parameter update.

## 5. Lemma 2.8 and derivative matrices

### 5.1 The density derivative quadratic form

For a multiple eigenvalue $\sigma$ with eigenspace $E$, Lemma 2.8 states that
a density perturbation $\delta\rho$ defines a quadratic form

$$
q_{\delta\rho}(u,v)
=
-\sigma
\int_{\partial\Omega}uv\,\delta\rho\,ds.
$$

Choose an orthonormal basis $u_1,\ldots,u_m$ of $E$. The quadratic form becomes
an $m\times m$ symmetric matrix:

$$
(G_{\delta\rho})_{ij}
=
-\sigma
\int_{\partial\Omega}
u_i u_j\,\delta\rho\,ds.
$$

The directional derivatives of the splitting eigenvalue branches are the
eigenvalues of $G_{\delta\rho}$.

### 5.2 One matrix for each parameter

For every optimization parameter $x_p$, construct a symmetric derivative
matrix $G_p$. For a parameter-space direction $d$,

$$
G(d)=\sum_p d_pG_p.
$$

The first-order splitting of the multiple eigenvalue is determined by

$$
\lambda_1(G(d)),\ldots,\lambda_m(G(d)).
$$

The current implementation includes:

- Lemma 2.8 density derivative matrices.
- The product rule for the normalized eigenvalue $\sigma L_\rho$.
- The exponential chain rule for log-Fourier densities.
- Polarized shape-derivative matrices for centers and radii.

Lemma 2.8 provides the derivative information. It does not by itself choose
the best direction $d$. That is the purpose of the semidefinite subproblem.

## 6. What is a semidefinite program?

### 6.1 Positive-semidefinite matrices

A symmetric matrix $A$ is **positive semidefinite**, written

$$
A\succeq0,
$$

if

$$
v^\mathsf{T}Av\geq0
$$

for every vector $v$. Equivalently, every eigenvalue of $A$ is nonnegative.

A positive-semidefinite matrix may have zero eigenvalues. A
positive-**definite** matrix has strictly positive eigenvalues.

### 6.2 Linear matrix inequalities

A constraint such as

$$
A_0+d_1A_1+\cdots+d_nA_n\succeq0
$$

is a **linear matrix inequality**, or LMI. The matrix depends linearly on the
variables, even though the constraint represents infinitely many scalar
inequalities:

$$
v^\mathsf{T}
\left(A_0+\sum_p d_pA_p\right)v
\geq0
\quad\text{for every }v.
$$

### 6.3 Semidefinite programming

A **semidefinite program**, or SDP, is a convex optimization problem with one
or more linear matrix inequalities. It generalizes linear programming:

- A linear program constrains scalar linear expressions to be nonnegative.
- An SDP constrains symmetric matrix-valued linear expressions to be positive
  semidefinite.

The word "convex" means that the feasible set has no inward dents: the line
segment between two feasible points is also feasible. Convex optimization is
valuable because a locally optimal solution is also globally optimal for the
finite-dimensional convex subproblem.

This does **not** make the complete Steklov geometry problem globally convex.
Only the local model solved during one outer iteration is convex.

### 6.4 Turning a minimum eigenvalue into an SDP constraint

For a symmetric matrix $A$, the statement

$$
t\leq\lambda_{\min}(A)
$$

is equivalent to

$$
A-tI\succeq0.
$$

This equivalence is the central reason an SDP is useful here.

At the current geometry, let $B$ be the projected normalized Steklov operator
on the active eigenspace. Its local model is

$$
B(d)
=
B+\sum_p d_pG_p.
$$

To improve the lowest branch, one wants to maximize

$$
\lambda_{\min}(B(d)).
$$

Introduce $t$ and impose

$$
B+\sum_p d_pG_p-tI\succeq0.
$$

Then maximizing $t$ maximizes the local model's minimum eigenvalue without
selecting an arbitrary eigenvector branch.

### 6.5 The regularized spectral subproblem

The implemented local problem is

$$
\begin{aligned}
\underset{d,t}{\operatorname{maximize}}
\quad&
t-\frac12\lVert d\rVert^2\\
\text{subject to}
\quad&
B_a+\sum_p d_pG_{a,p}-tI\succeq0
\quad\text{for each resolution }a,\\
&\ell\leq d\leq u,\\
&c(x)+J_c(x)d\geq0.
\end{aligned}
$$

The index $a$ covers both the optimization and validation resolutions.

The terms have the following meanings:

- $d$: proposed change in centers, radii, and density coefficients.
- $t$: guaranteed lower bound on the predicted active eigenvalues.
- $B_a$: current projected normalized Steklov operator.
- $G_{a,p}$: derivative matrix for parameter $p$.
- $\ell,u$: trust-region and parameter bounds.
- $c(x)$: current geometry feasibility margins.
- $J_c(x)$: Jacobian of those feasibility margins.
- $\frac12\lVert d\rVert^2$: a quadratic regularizer that discourages
  unnecessarily large steps.

The regularizer makes the local objective strongly concave in parameter space,
which gives a unique proposed step even if several eigenspace bases would
describe the same spectral data.

### 6.6 Clarabel, SCS, and CVXPY

CVXPY is a modeling system, not the numerical algorithm itself. The Python code
describes the objective and constraints in CVXPY. CVXPY converts them into a
standard conic form and calls a solver.

The current solver order is:

1. **Clarabel**, a primal-dual interior-point conic solver.
2. **SCS**, a first-order operator-splitting solver used as a fallback.

An interior-point method follows a path through the interior of the feasible
set and solves Newton-like linear systems. It is not gradient descent.

The implementation independently checks the primal-dual gap. A solver status
alone is not accepted as proof that the SDP was solved accurately enough.

## 7. The current outer spectral-ascent loop

The SDP is only a local approximation. The complete geometry problem remains
nonlinear, so each proposed step must be tested against a newly solved Steklov
problem.

One outer iteration is:

1. Solve the coarse and validation Steklov eigenproblems.
2. Build the projected operators $B_a$.
3. Build all derivative matrices $G_{a,p}$.
4. Solve the local SDP for a step $d$.
5. Form the trial parameters $x_{\mathrm{trial}}=x+d$.
6. Check exact nonlinear geometry feasibility.
7. Recompute the coarse and validation eigenspaces at $x_{\mathrm{trial}}$.
8. Compare actual improvement with predicted improvement.
9. Accept the step, or shrink the step radius and try again.

This is a form of **sequential convex programming**: repeatedly solve a convex
local model of a nonconvex problem.

It also resembles a trust-region method. A **trust region** restricts the step
to a neighborhood in which the local model is expected to be informative.

The optimizer declares success only when:

- The SDP optimality certificate is sufficiently small.
- The requested eigenvalue cluster is sufficiently tight.
- The cluster is separated from the next eigenvalue.
- Independent resolution validation passes.

## 8. Why add IPOPT?

### 8.1 The paper-style epigraph problem

The paper introduces an auxiliary scalar $t$ and solves a nonlinear program of
the form

$$
\begin{aligned}
\underset{x,t}{\operatorname{maximize}}
\quad&t\\
\text{subject to}\quad
&t\leq\Lambda_1(x),\\
&t\leq\Lambda_2(x),\\
&t\leq\Lambda_3(x),\\
&\text{geometry constraints}.
\end{aligned}
$$

At a triple optimum, the first three constraints should become active:

$$
t=\Lambda_1=\Lambda_2=\Lambda_3,
$$

while the fourth eigenvalue should remain separated.

IPOPT is an open-source nonlinear interior-point optimizer. It is a reasonable
replacement for the commercial KNITRO package used by the paper.

The implementation supplies exact first derivatives:

- The objective gradient is $[0,\ldots,0,-1]$ for the minimized objective
  $-t$.
- The spectral constraint Jacobian contains the analytic branch derivatives
  $v_i^\mathsf{T}G_pv_i$ and a $-1$ column for $t$.
- The geometry constraints use an analytic Jacobian.

No explicit Hessian is supplied. CyIpopt therefore configures IPOPT's
limited-memory Hessian approximation. The presolve is consequently an
analytic-Jacobian, approximate-Hessian solve.

### 8.2 Why IPOPT should be a presolver, not the final authority

IPOPT assumes smooth scalar objectives and constraints. Sorted eigenvalue
functions are not smooth when they cross. Numerical eigenvalues are usually
slightly split, so IPOPT may still make rapid progress, but behavior near the
desired triple eigenvalue can depend on branch ordering and arbitrary
eigenvector choices.

Therefore, the recommended role of IPOPT is:

- Move rapidly through the region where eigenvalues are clearly separated.
- Produce a promising geometry and density.
- Hand off unconditionally to the eigenspace-based SDP for polishing and
  certification.

An IPOPT success status must not by itself certify a valid extremal surface.

## 9. Implemented hybrid algorithm

### 9.1 High-level flow

```mermaid
flowchart TD
    A[Generate feasible seeded starts] --> B[Run starts in parallel]
    B --> C{Initial cluster spread at or below handoff tolerance?}
    C -- Yes --> E[Skip IPOPT]
    C -- No --> D[Run moderate-resolution IPOPT presolve]
    D --> F[Multiplicity-aware SDP polish]
    E --> F
    F --> G[Independent resolution check]
    G -- Continue schedule --> H[Increase L and M]
    H --> F
    G -- Final level --> I[Final spectral verification]
    I -- Failed --> J[Reject or resume optimization]
    I -- Passed --> K[Equation 18 reconstruction]
    K --> L[Optional independent geometric validation]
```

### 9.2 Stage A: generate starts

The unperturbed symmetric domain is start zero. Additional starts perturb:

- Hole centers.
- Hole radii.
- Log-density coefficients.

Every candidate must satisfy the exact geometry and parameter bounds before an
expensive eigensolve begins.

The generator is finite. It does not search every possible domain. If
`num_starts=8`, it produces at most eight optimization runs.

### 9.3 Stage B: execute starts in parallel

Every start is independent until final result selection. This is an
**embarrassingly parallel** problem: almost no communication is required between
workers.

Each worker receives:

- Start index.
- Its already-generated initial candidate.
- Resolution schedule.
- Optimizer settings.
- Output checkpoint path.

Each worker returns a structured record even if it fails. Failures are not
silently converted into successful-looking values.

### 9.4 Stage C: IPOPT presolve

A typical coarse presolve level is:

```text
L = 600
M = 18
```

The implemented presolver constrains the three active normalized eigenvalue
branches. Every branch-model evaluation also computes the fourth eigenvalue and
rejects an active subspace that is not separated from it.

The presolver retains:

- Log-Fourier positivity.
- Exact nonlinear geometry constraints.
- Analytic simple-eigenvalue gradients.
- Explicit infeasible-evaluation handling.

The default iteration budget is 100 for $b=2$ and 5,000 for $b\geq3$. These
are upper bounds, not expected iteration counts.

### 9.5 Handoff from IPOPT to SDP

The handoff is staged rather than dynamically triggered inside an IPOPT run:

1. Before presolve, compute the first-cluster relative spread.
2. If the spread is at or below `handoff_cluster_tolerance` (default
   $10^{-3}$), skip IPOPT.
3. Otherwise, run IPOPT until it terminates or reaches its iteration budget.
4. Use the best usable feasible candidate returned by the presolve.
5. Always start multiplicity-aware SDP continuation afterward.

The presolve result records `handoff_ready`, but that field is diagnostic; it
does not gate the SDP stage. The threshold is not a correctness tolerance.
Final correctness comes from multiplicity-aware stationarity and independent
resolution validation.

### 9.6 Stage D: SDP polish

Starting from the IPOPT result:

1. Recompute the complete active eigenspace.
2. Construct $B_a$ and every $G_{a,p}$.
3. Solve the regularized spectral SDP.
4. Use nonlinear acceptance and backtracking.
5. Continue until the nonsmooth optimality certificate is small.

This stage is covered by basis-rotation tests and independent primal-dual
certificate checks.

### 9.7 Stage E: resolution continuation

The default unclamped schedule for a final $(L,M)=(1600,32)$ run is:

| Stage | Optimization $(L,M)$ | Validation $(L_{\mathrm{val}},M_{\mathrm{val}})$ |
| --- | --- | --- |
| Coarse | $(600,18)$ | $(1201,24)$ |
| Medium | $(1000,24)$ | $(2001,30)$ |
| Final | $(1600,32)$ | $(3201,38)$ |

These are configured engineering choices, not universal mathematical
constants. The current implementation clamps these levels to the requested
final $(L,M)$, removes duplicates, and runs all resulting levels. It does not
yet adapt the schedule automatically when the geometry contains:

- Very small holes.
- Narrow gaps.
- Holes near the outer boundary.
- High-frequency density modes.
- Large density dynamic range.

At each implemented level:

1. Recompute all active eigenvalues.
2. Compare coarse and fine values.
3. Compare active eigenspaces through principal angles.
4. Compare boundary residuals.
5. Pass the resulting candidate to the next configured level.

Automatic insertion of extra levels from hole sizes, gaps, or density dynamic
range remains future work.

### 9.8 Stage F: select the best start

Do not stop merely because one start reports local success unless a trusted
target value is already known.

For a research computation, run all configured starts. If one or more starts
passes stationarity, multiplicity, and independent resolution validation, the
implementation selects the successful start with the highest normalized
eigenvalue. If none succeeds, it returns the best diagnostic candidate by
stationarity, validation, cluster spread, and objective value, with
`success=False`.

The current implementation does not early-stop remaining starts after reaching
a target value.

## 10. Implemented software structure

The SDP-only implementation remains available as `optimizer="sdp"`. The
integer-`b` reconstruction path now defaults to `optimizer="hybrid"`.

### 10.1 Candidate generation

```python
generate_multistart_candidates(
    initial_centers,
    initial_radii,
    initial_rho_coeffs,
    num_starts=8,
    random_seed=0,
)
```

The seed and ordered candidate list make each start reproducible.

### 10.2 IPOPT backend

```python
optimize_extremal_steklov_epigraph(
    initial_centers,
    initial_radii,
    initial_rho_coeffs,
    L=600,
    M=18,
    maxiter=100,
)
```

The presolver requires CyIpopt and a working IPOPT runtime. The result records
the backend, cluster spread, feasibility margin, and whether it is ready for
SDP handoff. The handoff-ready flag is diagnostic because the SDP stage always
follows a completed or skipped presolve.

### 10.3 SDP polishing backend

The existing optimizer remains the polishing and certification backend:

```python
optimize_extremal_steklov(...)
```

### 10.4 Resolution continuation

Resolution continuation is coordinated inside
`optimize_extremal_steklov_hybrid`. Each completed stage can write compressed
parameter arrays and JSON metadata. Metadata includes a schema version and a
signature of the initial candidate and optimizer configuration. A later run
resumes only a compatible checkpoint and re-runs the final level before
accepting it.

### 10.5 Hybrid coordinator

```python
optimize_extremal_steklov_hybrid(
    initial_centers,
    initial_radii,
    initial_rho_coeffs,
    num_starts=8,
    random_seed=0,
    center_perturbation=.08,
    radius_perturbation=.15,
    density_perturbation=.15,
    parallel_workers=None,
    resolution_schedule=None,
    presolver_maxiter=100,
    sdp_maxiter=(50, 100, 300),
    checkpoint_dir=None,
    resume=True,
)
```

This coordinator:

1. Generates candidates.
2. Dispatches independent workers.
3. Runs optional IPOPT and mandatory SDP stages.
4. Collects failures explicitly.
5. Prefers successfully validated candidates.
6. Returns all per-start records with the best result.

## 11. Equation (18) reconstruction

After spectral optimization, let $U$ denote the vector of active eigenfunctions.
The surface map is sought in the form

$$
F=UA,
$$

where $A$ is a matrix that mixes and scales the eigenfunctions.

It is convenient to solve first for

$$
Q=AA^\mathsf{T}.
$$

The boundary sphere condition is

$$
|F|^2=1
\quad\text{on }\partial\Omega.
$$

Conformality requires the two coordinate derivatives of $F$ to have equal
length and be orthogonal:

$$
|F_r|^2-|F_\theta|^2=0,
$$

$$
F_r\cdot F_\theta=0.
$$

These conditions are linear in the entries of $Q$, so Equation (18) becomes a
linear least-squares problem. After solving for $Q$, factor it to recover $A$.

A positive-semidefinite fallback is available because a valid matrix of the
form $AA^\mathsf{T}$ must satisfy

$$
Q\succeq0.
$$

This reconstruction SDP is separate from the spectral-ascent SDP. They use the
same positive-semidefinite concept for different purposes:

- Spectral ascent constrains the local minimum eigenvalue.
- Equation (18) constrains a metric matrix to be realizable as $AA^\mathsf{T}$.

## 12. Validation and acceptance

### 12.1 Spectral validation

A candidate should pass:

- Small relative spread of the first three normalized eigenvalues.
- Clear separation between the third and fourth eigenvalues.
- Small primal-dual SDP gap.
- Small nonsmooth optimality certificate.
- Stable eigenvalues under increased $L$ and $M$.
- Small principal angles between coarse and fine eigenspaces.
- Small projected boundary residuals.

### 12.2 Geometric validation

The reconstructed surface should pass independent checks for:

- Boundary points lying on the unit sphere.
- Conformal scale equality.
- Conformal angle orthogonality.
- Small mean curvature.
- Free-boundary angle.
- Positive immersion Jacobian.
- Harmonic residual.
- Steklov boundary residual.

Validation points must differ from fitting points. Otherwise the validation may
only show that the algorithm fit its own discretization.

`validate_surface` implements these checks, but
`optimize_and_reconstruct_free_boundary_surface` does not call it
automatically. Optimizer success certifies the spectral optimization criteria;
geometric validation remains an explicit post-reconstruction step.

### 12.3 What success does not prove

Even after all checks pass, the computation does not prove:

- That the result is the global maximum over all domains.
- That the continuum problem has been solved exactly.
- That no higher Fourier mode improves the density.
- That no different topology gives a better value.

The result is strong numerical evidence for a stationary, resolution-stable
candidate in the chosen finite-dimensional family.

## 13. Performance and scaling

At fixed harmonic order $M$, the basis size grows approximately linearly with
$b$. Dense QR work is roughly

$$
O(LN^2),
$$

and the reduced dense eigensolve is roughly

$$
O(N^3).
$$

When the minimum number of boundary points per component forces $L$ to grow
with $b$, the QR cost also approaches cubic scaling in $b$.

The geometry has $O(b^2)$ pairwise non-overlap constraints. The local SDP
parameter dimension is approximately $12b-3$ with nine density coefficients.
Convergence may also worsen because more holes create more narrow gaps and
nearly degenerate configurations.

Parallelizing starts does not reduce total CPU work, but it can reduce wall
time almost linearly when enough workers are available.

For cluster jobs:

- Use one process per start.
- Allocate a small number of BLAS threads per process.
- Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and
  `OPENBLAS_NUM_THREADS` to avoid oversubscribing a node.
- Save a checkpoint after IPOPT and after every completed continuation level.
- Prefer CPU nodes; the current NumPy, SciPy, CVXPY, and IPOPT workflow does not
  automatically benefit from a GPU.

## 14. Pseudocode for one hybrid start

```text
function optimize_one_start(start, schedule):
    candidate = start

    coarse_level = schedule[0]
    spread = evaluate_active_cluster_spread(candidate, coarse_level)

    if a compatible checkpoint exists:
        candidate, first_level = load_checkpoint()
    else if spread <= handoff_tolerance:
        record skipped presolve
        first_level = 0
    else:
        ipopt_result = run_ipopt_epigraph(candidate, coarse_level)
        candidate = ipopt_result.feasible_handoff_candidate
        first_level = 0

    for level in schedule[first_level:]:
        sdp_result = run_multiplicity_aware_sdp(candidate, level)

        if sdp_result produced no usable candidate:
            return explicit failure with previous checkpoints

        candidate = sdp_result.candidate
        save completed level checkpoint

    final_spectral_report = strict_final_spectral_validation(candidate)

    if final_spectral_report failed:
        return explicit failure

    surface = reconstruct_with_equation_18(candidate)
    return spectrally verified result with all checkpoints and surface
```

## 15. Glossary

**Active constraint:** A constraint that holds with equality at the current
solution. In the epigraph formulation, several eigenvalue constraints should be
active at a multiple optimum.

**ADMM:** Alternating Direction Method of Multipliers, a first-order
operator-splitting method related to the ideas used by SCS.

**Basis invariant:** Unchanged when the basis vectors of an eigenspace are
rotated by an orthogonal matrix.

**Branch:** One locally smooth eigenvalue function obtained as parameters vary.
Sorted branches can exchange order at a crossing.

**Conic optimization:** Optimization over standard convex cones, such as the
nonnegative orthant, second-order cone, or positive-semidefinite cone.

**Convex optimization:** Optimization in which the objective and feasible set
have a structure that prevents non-global local optima for the finite convex
problem.

**Density gauge:** A condition fixing the redundant overall density scale.

**Dual variable:** A variable associated with a constraint. Dual variables
measure sensitivity and are used to construct optimality certificates.

**Eigenspace:** The vector space of eigenfunctions corresponding to one
eigenvalue.

**Epigraph formulation:** Replacing a max-min objective by an auxiliary
variable $t$ and inequalities requiring $t$ to lie below every competing
function.

**First-order optimality:** A condition saying no sufficiently small feasible
direction produces a first-order improvement.

**Galerkin method:** A projection method that enforces the weak problem on a
finite-dimensional trial space.

**Generalized gradient:** A set-valued replacement for the ordinary gradient at
a nonsmooth point.

**Interior-point method:** An optimization method that approaches a constrained
solution through the interior of the feasible region, usually using
Newton-type linear systems.

**IPOPT:** An open-source interior-point optimizer for smooth nonlinear
programs.

**KKT conditions:** Karush-Kuhn-Tucker conditions, the standard first-order
stationarity conditions for constrained optimization.

**LMI:** Linear matrix inequality, a constraint that a symmetric affine matrix
expression be positive semidefinite.

**Mass matrix:** The matrix representing an inner product after discretization.

**Mass whitening:** Transforming a generalized eigenproblem so its mass matrix
becomes the identity.

**Multiplicity:** The dimension of an eigenvalue's eigenspace.

**Nonsmooth:** Lacking a unique derivative at some point, often because smooth
branches meet.

**Operator splitting:** A family of first-order algorithms that divide a
problem into simpler pieces and coordinate their solutions.

**Positive definite:** A symmetric matrix $A$ satisfying
$v^\mathsf{T}Av>0$ for every nonzero $v$.

**Positive semidefinite:** A symmetric matrix $A$ satisfying
$v^\mathsf{T}Av\geq0$ for every $v$.

**Primal-dual gap:** The difference between primal and dual objective bounds. A
small gap is evidence that a convex subproblem has been solved accurately.

**Principal angles:** Angles measuring the difference between two subspaces.
They compare eigenspaces without matching individual eigenvectors.

**Quadrature:** Numerical approximation of an integral by a weighted sum.

**Resolution continuation:** Solving first at lower resolution, then increasing
resolution and resuming from the previous result.

**SDP:** Semidefinite program, a convex optimization problem containing linear
matrix inequalities.

**Sequential convex programming:** Solving a nonlinear problem through a
sequence of convex local approximations.

**Steklov eigenproblem:** A harmonic eigenproblem in which the spectral
parameter appears in the boundary condition.

**Trust region:** A bound on an optimization step intended to keep a local model
within the neighborhood where it is reliable.

**Weak formulation:** A formulation obtained by integrating against test
functions, reducing differentiability requirements and enabling Galerkin
discretization.

## 16. Implementation status and remaining benchmarks

Implemented:

1. The multiplicity-aware SDP optimizer remains selectable with
   `optimizer="sdp"`.
2. Start generation is separate from execution.
3. Compatible per-start checkpoints and resume are available.
4. Starts run in parallel local processes.
5. CyIpopt is required for the analytic presolver.
6. Near-multiple inputs skip the smooth presolver and hand off directly.
7. Every hybrid start proceeds to multiplicity-aware SDP polishing.
8. SDP polishing uses staged resolution continuation and independent
   validation.
9. The hybrid workflow is the integer-`b` default.
10. Equation (18) reconstruction and geometric surface validation are separate
    from spectral optimizer success.

Remaining empirical work:

1. Complete full-resolution `b=3` comparisons between SDP-only and
   CyIpopt-hybrid runs.
2. Produce a `b=3` result that reaches the paper's spectral and geometric
   benchmarks.
3. Add geometry-dependent adaptive continuation levels or explicit resolution
   rejection criteria.
4. Add scheduler-specific job-array launchers if cluster execution is needed.
5. Tune stage iteration budgets and handoff tolerances from long-running
   benchmarks.

The central design principle is:

> Use IPOPT for speed while eigenvalues are separated, use the SDP for
> correctness near multiplicity, use independent spectral validation before
> claiming optimizer success, and run independent geometric validation before
> claiming a high-quality surface.
