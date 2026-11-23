# Equation (18): From Nonlinear Optimization to Linear Least Squares

## Purpose

Equation (18) selects a linear combination of Steklov eigenfunctions that gives a spherical, isothermal map. The original implementation optimized a full matrix $A$ with nonlinear least squares. The revised implementation observes that every term in Equation (18) depends on $A$ only through the symmetric matrix

$$
Q = AA^T.
$$

Optimizing $Q$ turns the reconstruction into a six-variable linear least-squares problem. This document derives that reformulation term by term and explains the conditions under which it is equivalent to the original problem.

The implementation is in [spectral_geometry/reconstruction_optimization.py](./spectral_geometry/reconstruction_optimization.py),
with experiments in [solver.ipynb](./solver.ipynb). The source form of Equation (18)
appears in [steklov_paper.md](./steklov_paper.md).

## Equation (18)

Let $v_1,\ldots,v_n$ be a basis for an $n$-dimensional multiple Steklov eigenspace. Define

$$
v(x) =
\begin{bmatrix}
v_1(x) & \cdots & v_n(x)
\end{bmatrix}.
$$

For $A\in\mathbb R^{n\times n}$, the candidate map is

$$
u_A(x) = v(x)A.
$$

For the surfaces considered in the notebook, $n=3$. Equation (18) minimizes

$$
\begin{aligned}
J(A)
={}&
\int_{\partial\Omega}
W\bigl(u_A(x)\bigr)\,ds \\
&+
\int_{\Omega}
\left(
\left(
\lvert\partial_r u_A\rvert^2
-
r^{-2}\lvert\partial_\theta u_A\rvert^2
\right)^2
+
\left(
\partial_r u_A\cdot r^{-1}\partial_\theta u_A
\right)^2
\right)\,dx,
\end{aligned}
$$

where

$$
W(u) = \frac14\left(\lvert u\rvert^2-1\right)^2.
$$

The three contributions have distinct geometric meanings:

1. The boundary term forces $u_A(\partial\Omega)$ onto the unit sphere.
2. The conformal-scale term forces the two coordinate directions to have equal length.
3. The conformal-angle term forces the two coordinate directions to be orthogonal.

Together, the two interior terms are the isothermal-coordinate conditions.

## The old formulation

The original code treated all nine entries of a $3\times3$ matrix $A$ as independent optimization variables. It passed a vector of discretized residuals to `scipy.optimize.least_squares`.

Calling the routine "least squares" did not make this a linear problem. The residuals themselves were nonlinear functions of $A$.

### Boundary sphere term

At a boundary point, write the eigenfunction values as the row vector $v$. Because $u_A=vA$,

$$
\lvert u_A\rvert^2
=
(vA)(vA)^T
=
vAA^Tv^T.
$$

Written directly in the entries of $A$, this contains products such as $A_{11}A_{21}$, $A_{12}A_{32}$, and $A_{23}^2$. Therefore the residual

$$
r_{\mathrm{sphere}}(A)
=
\frac12\left(\lvert vA\rvert^2-1\right)
$$

is quadratic in $A$.

After quadrature, the code uses

$$
r_{\mathrm{sphere},i}(A)
=
\frac12\sqrt{w_i}
\left(
\lvert v_iA\rvert^2-1
\right),
$$

where $w_i$ is the boundary arclength weight. Squaring and summing these residuals approximates the first integral in Equation (18).

### Conformal-scale term

Define

$$
p = \partial_r v
$$

and

$$
q = r^{-1}\partial_\theta v.
$$

Then

$$
\partial_r u_A=pA
$$

and

$$
r^{-1}\partial_\theta u_A=qA.
$$

The conformal-scale residual is

$$
r_{\mathrm{scale}}(A)
=
\lvert pA\rvert^2-\lvert qA\rvert^2.
$$

Both squared norms are quadratic in $A$, so this residual is also quadratic in $A$.

After quadrature, the code uses

$$
r_{\mathrm{scale},i}(A)
=
\sqrt{a_i}
\left(
\lvert p_iA\rvert^2-\lvert q_iA\rvert^2
\right),
$$

where $a_i$ is an interior area weight.

### Conformal-angle term

The orthogonality residual is

$$
r_{\mathrm{angle}}(A)
=
(pA)\cdot(qA).
$$

Equivalently,

$$
r_{\mathrm{angle}}(A)
=
pAA^Tq^T.
$$

This is again quadratic in the entries of $A$. The discretized residual is

$$
r_{\mathrm{angle},i}(A)
=
\sqrt{a_i}\,(p_iA)\cdot(q_iA).
$$

### Why the old objective was nonlinear and nonconvex

The old solver minimized

$$
J(A)
=
\sum_i r_{\mathrm{sphere},i}(A)^2
+
\sum_i r_{\mathrm{scale},i}(A)^2
+
\sum_i r_{\mathrm{angle},i}(A)^2.
$$

Each residual is quadratic in $A$, so the summed-squares objective is generally quartic in $A$. SciPy therefore had to solve an iterative nonlinear least-squares problem.

The parameterization also has redundant directions. If $R$ is orthogonal, then

$$
(AR)(AR)^T
=
ARR^TA^T
=
AA^T.
$$

Consequently, $A$ and $AR$ have exactly the same Equation (18) objective. They produce maps related by

$$
u_{AR}=u_AR,
$$

which is only a rotation or reflection of the target $\mathbb R^3$. The old nine-variable formulation represented this entire family of geometrically equivalent maps as different optimization points. These flat rotational directions made the nonlinear Jacobian less well-conditioned.

The nonlinear parameterization also contains unhelpful stationary behavior. At $A=0$, the map is collapsed and the sphere residual is nonzero, but the first derivative of every quadratic residual with respect to $A$ is zero. Thus $A=0$ is stationary for the summed-squares objective despite being an invalid map.

## The new variable $Q=AA^T$

Every term in Equation (18) depends on $A$ only through

$$
Q=AA^T.
$$

The three geometric quantities become

$$
\lvert vA\rvert^2=vQv^T,
$$

$$
\lvert pA\rvert^2-\lvert qA\rvert^2
=
pQp^T-qQq^T,
$$

and

$$
(pA)\cdot(qA)
=
pQq^T.
$$

For $n=3$, $Q$ is symmetric and has the form

$$
Q=
\begin{bmatrix}
q_{11} & q_{12} & q_{13}\\
q_{12} & q_{22} & q_{23}\\
q_{13} & q_{23} & q_{33}
\end{bmatrix}.
$$

It has six independent entries rather than nine.

This reduction does not discard geometrically relevant information. The three removed degrees of freedom are the three degrees of freedom in an orthogonal transformation of $\mathbb R^3$. Equation (18) is invariant under those target rotations and reflections.

Define the vector of independent entries

$$
\mathbf q=
\begin{bmatrix}
q_{11} &
q_{22} &
q_{33} &
q_{12} &
q_{13} &
q_{23}
\end{bmatrix}^T.
$$

## Term-by-term linearization of Equation (18)

### Quadratic-form row

For a row vector $z=[z_1,z_2,z_3]$, define

$$
s(z)=
\begin{bmatrix}
z_1^2 &
z_2^2 &
z_3^2 &
2z_1z_2 &
2z_1z_3 &
2z_2z_3
\end{bmatrix}.
$$

Then

$$
zQz^T=s(z)\mathbf q.
$$

Although $s(z)$ contains products of the known components of $z$, the expression is linear in the unknown vector $\mathbf q$.

### Boundary sphere rows

For boundary sample $i$,

$$
\lvert v_iA\rvert^2=v_iQv_i^T=s(v_i)\mathbf q.
$$

The weighted residual becomes

$$
r_{\mathrm{sphere},i}(Q)
=
\frac12\sqrt{w_i}
\left(
s(v_i)\mathbf q-1
\right).
$$

Therefore the corresponding design-matrix row and target are

$$
D_{\mathrm{sphere},i}
=
\frac12\sqrt{w_i}\,s(v_i)
$$

and

$$
y_{\mathrm{sphere},i}
=
\frac12\sqrt{w_i}.
$$

This is the discrete form of the $W(u_A)$ term in Equation (18).

### Conformal-scale rows

At interior sample $i$,

$$
\lvert p_iA\rvert^2-\lvert q_iA\rvert^2
=
\left(
s(p_i)-s(q_i)
\right)\mathbf q.
$$

The design row is

$$
D_{\mathrm{scale},i}
=
\sqrt{a_i}
\left(
s(p_i)-s(q_i)
\right),
$$

with target zero.

This is the discrete form of

$$
\left(
\lvert\partial_r u_A\rvert^2
-
r^{-2}\lvert\partial_\theta u_A\rvert^2
\right)^2.
$$

### Conformal-angle rows

For two row vectors $p$ and $q$, define

$$
c(p,q)=
\begin{bmatrix}
p_1q_1 &
p_2q_2 &
p_3q_3 &
p_1q_2+p_2q_1 &
p_1q_3+p_3q_1 &
p_2q_3+p_3q_2
\end{bmatrix}.
$$

Because $Q$ is symmetric,

$$
pQq^T=c(p,q)\mathbf q.
$$

The design row is

$$
D_{\mathrm{angle},i}
=
\sqrt{a_i}\,c(p_i,q_i),
$$

again with target zero.

This is the discrete form of

$$
\left(
\partial_r u_A\cdot r^{-1}\partial_\theta u_A
\right)^2.
$$

## The resulting linear least-squares problem

Stacking all three groups of rows gives

$$
D=
\begin{bmatrix}
D_{\mathrm{sphere}}\\
D_{\mathrm{scale}}\\
D_{\mathrm{angle}}
\end{bmatrix}
$$

and

$$
y=
\begin{bmatrix}
y_{\mathrm{sphere}}\\
0\\
0
\end{bmatrix}.
$$

The complete discretized Equation (18) problem becomes

$$
\min_{\mathbf q}
\left\lVert D\mathbf q-y\right\rVert_2^2.
$$

This is an ordinary linear least-squares problem. The notebook solves it using an SVD-based LAPACK routine, which also provides the numerical rank and singular values of $D$.

## Why the new objective is convex

Define

$$
f(\mathbf q)=\left\lVert D\mathbf q-y\right\rVert_2^2.
$$

Its Hessian is

$$
\nabla^2f=2D^TD.
$$

For every vector $z$,

$$
z^TD^TDz
=
\lVert Dz\rVert_2^2
\geq0.
$$

Thus $D^TD$ is positive semidefinite and $f$ is convex. If $D$ has all six independent columns, then $D^TD$ is positive definite and the minimizer is unique.

The implementation checks the rank before accepting a reconstruction. As a result, the new solve:

- Has no nonglobal local minima in $\mathbf q$.
- Does not require an initial guess.
- Does not have rotationally redundant variables.
- Does not require iterative trust-region steps.
- Produces a global least-squares minimizer.

## Recovering $A$ and the positive-semidefinite condition

For a real factor $A$ to satisfy $Q=AA^T$, $Q$ must be positive semidefinite:

$$
Q\succeq0.
$$

The positive-semidefinite cone is convex. Therefore the exact equivalent formulation

$$
\min_Q J(Q)
\quad\text{subject to}\quad
Q\succeq0
$$

is still a convex problem.

The current implementation first solves the unconstrained linear least-squares problem and then checks the eigenvalues of $Q$. If the unconstrained minimizer is positive definite, it is already feasible and must also be the global minimizer over the smaller positive-semidefinite feasible set.

For the current $b=3$ reconstruction, the eigenvalues are

```text
[2.67019048, 7.29093049, 7.46679027]
```

All are positive. The notebook therefore forms the canonical symmetric factor

$$
A=Q^{1/2}.
$$

Any other factor can be written as

$$
A=Q^{1/2}R
$$

for an orthogonal matrix $R$, and produces only a rotated or reflected copy of the same surface.

By default the implementation requires positive definiteness. A zero eigenvalue
would collapse the image into a plane or line, whereas the intended $b=3$ map
should have three independent target coordinates.

An optional `psd_fallback=True` now solves the convex constrained problem if the
unconstrained minimizer violates `Q >= psd_floor * I`. The default floor is zero.
This is not a one-time eigenvalue clipping of the unconstrained solution.
Projected quadratic minimization uses orthonormal symmetric coordinates (diagonal
entries and $\sqrt{2}$ times the off-diagonal entries) so projection onto the PSD
cone is a true Frobenius projection.

For $f(x)=\frac12\|Dx-y\|^2$, the iteration uses the largest eigenvalue of the
quadratic Hessian as its Lipschitz constant. At each projected iterate it
constructs a normal-cone element and a KKT residual $r$. Full column rank gives
strong convexity $\mu>0$, hence the Equation (18) objective gap is at most
$\|r\|^2/\mu$. The solver stops only when this bound is below the requested
tolerance, and raises an explicit error on nonconvergence or an uncertifiable
ill-conditioned design.

Results report `psd_fallback_used`, `psd_constraint_active`, `map_rank`,
`full_dimensional`, and `convex_objective_gap_bound`. Rank-deficient outputs can
be inspected as constrained fits, but the surface validation and plotting helpers
reject them as immersed three-dimensional surfaces.

The new interior quadrature in [quadrature.py](./spectral_geometry/quadrature.py)
clips radial integration intervals exactly against circular holes and splits
angular integration at tangencies. Historical midpoint-grid objective values in
this document are not the updated quadrature regression values; see
[remaining-project-fixes.md](./remaining-project-fixes.md).

## Relationship to the eigenspace

The linear reformulation assumes that the supplied functions actually belong to one multiple Steklov eigenspace. It cannot repair unrelated eigenfunctions.

Before solving Equation (18), the notebook now:

1. Checks the relative eigenvalue spread.
2. Rejects eigenvalues that do not form the requested cluster.
3. Orthonormalizes the cluster using the weighted Steklov boundary inner product

   $$
   \int_{\partial\Omega}\rho\,u_i u_j\,ds.
   $$

These steps remove arbitrary eigensolver scaling and prevent Equation (18) from producing a misleading surface from unrelated modes.

## Numerical results

The revised formulation preserves the known $b=2$ critical-catenoid reconstruction:

```text
first eigenvalue cluster:       [0.83355652 0.83355658 0.83355658]
J(A):                           4.215e-26
maximum boundary sphere error:  1.181e-13
```

For the current near-extremal $b=3$ input:

```text
first eigenvalue cluster:       [0.65354306 0.65355478 0.65365058]
relative eigenvalue spread:     1.645e-04
J(A):                           6.901e-02
maximum boundary sphere error:  9.071e-02
Q eigenvalues:                  [2.67019048 7.29093049 7.46679027]
```

The objective components are:

```text
sphere:             0.003754
conformal scale:    0.052659
conformal angle:    0.012598
```

The old arbitrary constant-density $b=3$ input had a boundary sphere error near $0.998$. The remaining error is now dominated by the conformal-scale term and primarily reflects the quality of the upstream approximate extremal eigenspace rather than a local-minimum problem in Equation (18).

## What this fix does not solve

This reformulation makes the final Equation (18) selection problem linear and convex. It does not make the upstream extremal Steklov problem convex.

The difficult remaining stage is finding the geometry and boundary density for which:

- The target Steklov eigenvalue is genuinely multiple.
- The normalized eigenvalue is extremal.
- The eigenspace is stable under increased numerical resolution.
- Equation (18) produces the paper-level sphere, conformality, curvature, and free-boundary errors.

Those remaining tasks are described in [remaining-project-fixes.md](./remaining-project-fixes.md).
