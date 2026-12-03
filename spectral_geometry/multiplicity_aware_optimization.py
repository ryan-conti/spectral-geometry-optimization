import warnings

import numpy as np
import cvxpy as cp
import scipy.optimize as opt
from .domain import BoundaryDensityError, Omega, pack_params, unpack_params
from .steklov import solve_eigenproblem
from .domain import boundary_quadrature, fourier_basis, fix_log_density_gauge
from .harmonic_basis import evaluate_harmonic_eigenspace, harmonic_basis_parameters
from .eigenspace_model import UnseparatedClusterError, eigenspace_spectral_model
from .optimization_records import StartFailure
from .reference_gradients import (
    _periodic_theta_derivative,
    _eigenpair_boundary_data,
    _rho_basis,
    eigenvalue_objective_parts,
    grad_sigma_centers,
    grad_sigma_radii,
    grad_sigma_rho,
    normalized_eigenvalue_gradient,
    objective,
    objective_grad,
)
from .resolution import subspace_angles, validate_resolution


class SpectralSubproblemError(RuntimeError):
    def __init__(self, message, best_result=None, tolerance=None):
        super().__init__(message)
        self.best_result = best_result
        self.tolerance = tolerance

    def progress_result(self, gap_factor=10.0):
        if (
            self.best_result is None
            or self.tolerance is None
            or self.best_result.gap > gap_factor * self.tolerance
        ):
            return None
        return self.best_result


def _fourier_density_interpolation_error(rho_coeffs, density_samples):
    """Bound the between-node linear interpolation error by h**2 * ||rho''|| / 8."""
    if not isinstance(density_samples, (int, np.integer)) or density_samples < 1:
        raise ValueError("density_samples must be a positive integer.")
    rho_coeffs = np.asarray(rho_coeffs, float)
    pairs = rho_coeffs[:, 1:].reshape(len(rho_coeffs), -1, 2)
    amplitudes = np.linalg.norm(pairs, axis=2)
    weights = .5 * (np.pi / density_samples)**2 * np.arange(1, pairs.shape[1] + 1)**2
    gradient = np.zeros_like(rho_coeffs)
    gradient[:, 1:] = (
        np.divide(
            pairs, amplitudes[:, :, None],
            out=np.zeros_like(pairs), where=amplitudes[:, :, None] > 0,
        ) * weights[None, :, None]
    ).reshape(len(rho_coeffs), -1)
    return amplitudes @ weights, gradient


def domain_constraint_values(
    params, num_holes, num_rho_coeffs, density_samples=128, feasibility_margin=1e-6,
    density_parameterization="fourier",
):
    centers, radii, rho_coeffs = unpack_params(params, num_holes, num_rho_coeffs)
    inside = 1 - radii - np.linalg.norm(centers, axis=1) - feasibility_margin
    nonoverlap = np.array([
        np.sum((centers[i] - centers[j])**2) - (radii[i] + radii[j])**2 - feasibility_margin
        for i in range(num_holes) for j in range(i + 1, num_holes)
    ])
    if density_parameterization == "log_fourier":
        density = np.empty(0)
    elif density_parameterization == "fourier":
        error, _ = _fourier_density_interpolation_error(rho_coeffs, density_samples)
        theta = 2 * np.pi * np.arange(density_samples) / density_samples
        density = (
            (fourier_basis(theta, num_rho_coeffs) @ rho_coeffs.T).T
            - error[:, None] - feasibility_margin
        ).ravel()
    else:
        raise ValueError("Unknown density parameterization.")
    return np.concatenate((radii - feasibility_margin, inside, nonoverlap, density))


def normalized_eigenvalue_cluster(
    params, num_holes, num_rho_coeffs, cluster_size, L, M, density_parameterization="fourier",
):
    centers, radii, rho_coeffs = unpack_params(params, num_holes, num_rho_coeffs)
    omega = Omega(centers, radii, rho_coeffs, density_parameterization)
    sigmas, _ = solve_eigenproblem(omega, L, M, cluster_size)
    _, _, rho, ds, _ = boundary_quadrature(
        omega, L, minimum_per_component=max(4 * M + 4, 4 * num_rho_coeffs)
    )
    return sigmas * np.sum(rho * ds)


def normalized_eigenvalue_branches_and_jacobian(
    params, num_holes, num_rho_coeffs, cluster_size, L, M,
    density_parameterization="fourier",
):
    """Return local normalized branches and their selected simple gradients."""
    centers, radii, rho_coeffs = unpack_params(
        params, num_holes, num_rho_coeffs
    )
    omega = Omega(
        centers, radii, rho_coeffs, density_parameterization
    )
    model = eigenspace_spectral_model(
        omega, L, M, cluster_size
    )
    values, vectors = np.linalg.eigh(model["operator"])
    jacobian = np.vstack([
        np.einsum("i,pij,j->p", vectors[:, index], model["matrices"], vectors[:, index])
        for index in range(cluster_size)
    ])
    return values, jacobian


def spectral_ascent_step(
    operators, derivative_matrices, lower, upper, constraint_values=None,
    constraint_jacobian=None, parameter_scales=None, tolerance=1e-7,
    maxiter=100000, progress_optimality_tolerance=None,
    progress_only=False,
):
    """Solve a scaled regularized max-min spectral model.

    The semidefinite dual supplies an independently checked upper bound, so
    convergence is not inferred from the conic solver's status alone. Strong
    concavity makes the parameter step unique even at a multiple eigenvalue.
    ``parameter_scales`` defines the dimensionless regularization norm.
    Conic blocks and the objective are equilibrated together; certificates
    are evaluated in the original objective units.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    operators = [np.asarray(b, float) for b in operators]
    derivative_matrices = [np.asarray(g, float) for g in derivative_matrices]
    n = len(lower)
    parameter_scales = (
        np.ones(n)
        if parameter_scales is None
        else np.asarray(parameter_scales, float)
    )
    if (not operators or len(operators) != len(derivative_matrices)
            or lower.shape != (n,) or upper.shape != (n,)
            or parameter_scales.shape != (n,)
            or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper))
            or not np.all(np.isfinite(parameter_scales))
            or np.any(parameter_scales <= 0)
            or np.any(lower > 0) or np.any(upper < 0)
            or not np.isfinite(tolerance) or tolerance <= 0
            or not isinstance(maxiter, (int, np.integer)) or maxiter < 1):
        raise ValueError("The spectral step requires finite bounds containing zero and positive tolerances.")
    for b, g in zip(operators, derivative_matrices):
        if (b.ndim != 2 or b.shape[0] != b.shape[1] or g.shape != (n, *b.shape)
                or not np.all(np.isfinite(b)) or not np.all(np.isfinite(g))
                or not np.allclose(b, b.T, atol=1e-12, rtol=0)
                or not np.allclose(g, g.transpose(0, 2, 1), atol=1e-12, rtol=0)):
            raise ValueError("Spectral operators and derivative matrices must be finite and symmetric.")
    c, a = np.empty(0), np.empty((0, n))
    if constraint_values is not None:
        c, a = np.asarray(constraint_values, float), np.asarray(constraint_jacobian, float)
        if (c.ndim != 1 or a.shape != (len(c), n) or np.any(c < 0)
                or not np.all(np.isfinite(c)) or not np.all(np.isfinite(a))):
            raise ValueError("Linearized feasibility must contain the zero step.")
    elif constraint_jacobian is not None:
        raise ValueError("Provide both feasibility values and their Jacobian.")
    baseline = min(np.linalg.eigvalsh(b)[0] for b in operators)
    # Subtract the baseline to avoid cancellation in small optimality gaps.
    operators = [b - baseline * np.eye(len(b)) for b in operators]
    free = np.flatnonzero(lower < upper)
    if not len(free):
        return opt.OptimizeResult(
            step=np.zeros(n), predicted_value=baseline, gain=0., upper_gain=0.,
            gap=0., optimality=0., nit=0, solver_status="fixed_parameters", dual_matrices=[],
        )
    free_parameter_scales = parameter_scales[free]
    scaled_lower = lower[free] / free_parameter_scales
    scaled_upper = upper[free] / free_parameter_scales
    scaled_bound = np.maximum(np.abs(scaled_lower), np.abs(scaled_upper))
    # A common step scale keeps the quadratic Hessian well-conditioned for nearly fixed parameters.
    bound_scale = np.max(scaled_bound)
    physical_bound = free_parameter_scales * scaled_bound
    model_scale = max(
        .5 * np.dot(scaled_bound, scaled_bound),
        max(np.max(np.abs(b)) for b in operators),
        max(
            np.max(np.einsum("p,pij->ij", physical_bound, np.abs(g[free])))
            for g in derivative_matrices
        ),
    )
    if model_scale == 0:
        model_scale = 1.
    if len(c):
        feasibility_scales = np.maximum(np.abs(c), np.abs(a[:, free]) @ physical_bound)
        feasibility_scales[feasibility_scales == 0] = 1.
    accuracy = min(1e-11, tolerance * .01)
    failures = []
    best_result = None
    retry_scaling = False
    attempts = (
        (cp.CLARABEL, np.full(len(free), bound_scale)),
        (cp.CLARABEL, scaled_bound),
        (cp.SCS, np.full(len(free), bound_scale)),
    )
    for attempt, (solver, variable_scale) in enumerate(attempts):
        if attempt == 1 and not retry_scaling:
            continue
        scaled_direction, level = cp.Variable(len(free)), cp.Variable()
        dimensionless_direction = cp.multiply(variable_scale, scaled_direction)
        direction = cp.multiply(free_parameter_scales, dimensionless_direction)
        spectral_constraints = [
            b / model_scale
            + sum(direction[i] * (g[p] / model_scale) for i, p in enumerate(free))
            - level * np.eye(len(b)) >> 0
            for b, g in zip(operators, derivative_matrices)
        ]
        constraints = [
            scaled_direction >= scaled_lower / variable_scale,
            scaled_direction <= scaled_upper / variable_scale,
            *spectral_constraints,
        ]
        if len(c):
            feasibility_constraint = (
                c / feasibility_scales
                + (a[:, free] / feasibility_scales[:, None]) @ direction >= 0
            )
            constraints.append(feasibility_constraint)
        problem = cp.Problem(
            cp.Maximize(level - .5 * cp.sum_squares(dimensionless_direction / np.sqrt(model_scale))),
            constraints,
        )
        options = (
            dict(max_iter=min(maxiter, 200), tol_gap_abs=accuracy, tol_gap_rel=accuracy, tol_feas=accuracy)
            if solver == cp.CLARABEL else dict(max_iters=maxiter, eps_abs=accuracy, eps_rel=accuracy)
        )
        try:
            problem.solve(solver=solver, **options)
        except cp.error.SolverError as error:
            failure = f"{solver}: {error}"
        else:
            if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                failure = f"{solver}: {problem.status}"
            else:
                step = np.zeros(n)
                step[free] = np.clip(np.asarray(direction.value).ravel(), lower[free], upper[free])
                if len(c):
                    change = -a @ step
                    violated = change > c
                    if np.any(violated):
                        step *= max(0., float(np.min(c[violated] / change[violated])))
                duals = []
                for constraint in spectral_constraints:
                    matrix = constraint.dual_value
                    eigenvalues, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
                    duals.append((vectors * np.maximum(eigenvalues, 0)) @ vectors.T)
                total = sum(np.trace(z) for z in duals)
                if not np.isfinite(total) or total <= 0:
                    raise RuntimeError("The spectral subproblem returned invalid dual weights.")
                duals = [z / total for z in duals]
                multipliers = (
                    np.maximum(0., feasibility_constraint.dual_value)
                    * model_scale / (feasibility_scales * total)
                    if len(c) else np.empty(0)
                )
                spectral_gradient = sum(
                    np.einsum("pij,ij->p", g, z)
                    for g, z in zip(derivative_matrices, duals)
                )
                inactive = (
                    c + a @ step > np.sqrt(np.finfo(float).eps) * feasibility_scales
                    if len(c) else np.empty(0, dtype=bool)
                )
                # Pruned nonnegative weights remain dual-feasible; only a better certified bound is used.
                pruned_multipliers = np.where(inactive, 0., multipliers)
                upper_gains = []
                for weights in (multipliers, pruned_multipliers, np.zeros_like(multipliers)):
                    scaled_dual_gradient = parameter_scales * (spectral_gradient + a.T @ weights)
                    dual_step = np.clip(
                        scaled_dual_gradient,
                        lower / parameter_scales,
                        upper / parameter_scales,
                    )
                    upper_gains.append(float(
                        sum(np.sum(b * z) for b, z in zip(operators, duals)) + c @ weights
                        + scaled_dual_gradient @ dual_step
                        - .5 * np.dot(dual_step, dual_step)
                    ))
                upper_gain = min(upper_gains)
                minimum = min(np.linalg.eigvalsh(b + np.einsum("p,pij->ij", step, g))[0]
                              for b, g in zip(operators, derivative_matrices))
                scaled_step = step / parameter_scales
                gain = float(minimum - .5 * np.dot(scaled_step, scaled_step))
                if not np.all(np.isfinite([gain, upper_gain])):
                    raise RuntimeError("The spectral subproblem returned a nonfinite primal/dual certificate.")
                if gain < 0:
                    step, minimum, gain = np.zeros(n), 0., 0.
                gap = max(0., upper_gain - gain)
                candidate = opt.OptimizeResult(
                    step=step, predicted_value=baseline + minimum,
                    gain=gain, upper_gain=upper_gain, gap=gap,
                    optimality=np.sqrt(2 * max(0., upper_gain)),
                    nit=problem.solver_stats.num_iters,
                    solver=solver, solver_status=problem.status,
                    dual_matrices=duals, certificate_verified=False,
                )
                if best_result is None or candidate.gap < best_result.gap:
                    best_result = candidate
                if np.isfinite(gap) and gap <= tolerance:
                    candidate.certificate_verified = True
                    return candidate
                failure = f"{solver}: primal/dual gap {gap:.3e} exceeds {tolerance:.3e}"
                if attempt == 0:
                    retry_scaling = True
        failures.append(failure)
        close_progress_result = (
            attempt == 1
            and best_result is not None
            and best_result.gap <= 10 * tolerance
            and (
                progress_only
                or (
                    progress_optimality_tolerance is not None
                    and best_result.optimality
                    > progress_optimality_tolerance
                )
            )
        )
        if close_progress_result:
            warnings.warn(
                f"Spectral subproblem {failure}; using a narrowly "
                "uncertified progress step without an SCS retry.",
                RuntimeWarning,
                stacklevel=2,
            )
            raise SpectralSubproblemError(
                "The spectral subproblem narrowly missed certification: "
                + "; ".join(failures),
                best_result=best_result,
                tolerance=tolerance,
            )
        if solver == cp.CLARABEL:
            retry = "parameter-wise step scaling" if attempt == 0 and retry_scaling else "SCS"
            warnings.warn(
                f"Spectral subproblem {failure}; retrying with {retry}.",
                RuntimeWarning, stacklevel=2,
            )
    raise SpectralSubproblemError(
        "The spectral subproblem failed: " + "; ".join(failures),
        best_result=best_result,
        tolerance=tolerance,
    )


def domain_constraint_jacobian(
    params, num_holes, num_rho_coeffs, density_samples=128,
    density_parameterization="fourier",
):
    centers, radii, rho_coeffs = unpack_params(params, num_holes, num_rho_coeffs)
    rows = []
    for h in range(num_holes):
        row = np.zeros(len(params))
        row[2 * num_holes + h] = 1
        rows.append(row)
    for h in range(num_holes):
        row = np.zeros(len(params))
        norm = np.linalg.norm(centers[h])
        if norm > 0:
            row[2*h:2*h + 2] = -centers[h] / norm
        row[2 * num_holes + h] = -1
        rows.append(row)
    for i in range(num_holes):
        for j in range(i + 1, num_holes):
            row = np.zeros(len(params))
            row[2*i:2*i + 2] = 2 * (centers[i] - centers[j])
            row[2*j:2*j + 2] = -row[2*i:2*i + 2]
            row[2 * num_holes + i] = row[2 * num_holes + j] = -2 * (radii[i] + radii[j])
            rows.append(row)
    if density_parameterization == "fourier":
        _, error_gradient = _fourier_density_interpolation_error(rho_coeffs, density_samples)
        basis = fourier_basis(2 * np.pi * np.arange(density_samples) / density_samples, num_rho_coeffs)
        for component in range(num_holes + 1):
            block = np.zeros((density_samples, len(params)))
            start = 3 * num_holes + component * num_rho_coeffs
            block[:, start:start + num_rho_coeffs] = basis - error_gradient[component]
            rows.extend(block)
    return np.asarray(rows).reshape(-1, len(params))


def _boundary_eigenspace_values(reference, domain, counts, angular_offset=0.):
    points = np.vstack([
        disk.boundary_points(count, angular_offset)
        for disk, count in zip(domain.boundary_components, counts)
    ])
    centers, radii = harmonic_basis_parameters(reference["omega"])
    values, _ = evaluate_harmonic_eigenspace(
        points[:, 0] + 1j * points[:, 1], centers, radii,
        reference["M"], reference["coefficients"],
    )
    return values


def _tracked_subspace(previous, current):
    old = _boundary_eigenspace_values(previous, previous["omega"], current["counts"])
    return subspace_angles(old, current["values"], current["weights"])


class _ClusterAccelerationUnavailable(RuntimeError):
    pass


def _aligned_eigenspace_rotation(reference, current):
    old = _boundary_eigenspace_values(
        reference, current["omega"], current["counts"], current["angular_offset"],
    )
    left, singular, right = np.linalg.svd(
        old.T @ (current["weights"][:, None] * current["values"])
    )
    if np.min(singular) <= np.sqrt(np.finfo(float).eps):
        raise _ClusterAccelerationUnavailable("The reference eigenspace overlap is rank deficient.")
    return right.T @ left.T


def _cluster_traceless_model(model):
    operator, derivatives = model["operator"], model["matrices"]
    size = len(operator)
    rows, columns = np.triu_indices(size)
    weights = np.where(rows == columns, 1., np.sqrt(2))
    residual = operator - np.trace(operator) / size * np.eye(size)
    traceless = (
        derivatives
        - np.trace(derivatives, axis1=1, axis2=2)[:, None, None] / size * np.eye(size)
    )
    return residual[rows, columns] * weights, (traceless[:, rows, columns] * weights).T


def _cluster_curvature(params, reference, dual, scales, free, bounds, evaluate, feasibility):
    """Estimate frozen-dual curvature in a continuously aligned eigenspace."""
    base_gradient = np.einsum("ij,pij->p", dual, reference["matrices"])
    hessian = np.zeros((len(params), len(params)))
    for index in np.flatnonzero(free):
        probes = []
        for sign, limit in ((1., bounds[index, 1]), (-1., bounds[index, 0])):
            spacing = min(1e-5 * scales[index], sign * (limit - params[index]))
            if spacing <= 0:
                continue
            for _ in range(12):
                point = params.copy()
                point[index] += sign * spacing
                if np.all(feasibility(point) >= 0):
                    model = evaluate(point)
                    rotation = _aligned_eigenspace_rotation(reference, model)
                    matrices = np.einsum("ai,pab,bj->pij", rotation, model["matrices"], rotation)
                    probes.append((sign * spacing, np.einsum("ij,pij->p", dual, matrices)))
                    break
                spacing *= .5
        if len(probes) == 2:
            hessian[:, index] = (
                (probes[0][1] - probes[1][1]) / (probes[0][0] - probes[1][0])
            )
        elif len(probes) == 1:
            hessian[:, index] = (probes[0][1] - base_gradient) / probes[0][0]
        else:
            raise _ClusterAccelerationUnavailable(
                f"No feasible curvature difference is available for parameter {index}."
            )
    return -(hessian + hessian.T) / 2


def _cluster_tangent_step(
    models, curvature, scales, free, lower, upper, constraints, jacobian,
):
    _, cluster_jacobian = _cluster_traceless_model(models[-1])
    scaled_jacobian = cluster_jacobian[:, free] * scales[free]
    _, singular, right = np.linalg.svd(scaled_jacobian, full_matrices=True)
    rank = np.count_nonzero(
        singular > np.sqrt(np.finfo(float).eps) * np.max(singular, initial=0.)
    )
    tangent = right[rank:].T
    if not tangent.shape[1]:
        raise _ClusterAccelerationUnavailable("The cluster has no free multiplicity-tangent directions.")
    scaled_curvature = scales[free, None] * curvature[np.ix_(free, free)] * scales[None, free]
    values, vectors = np.linalg.eigh(tangent.T @ scaled_curvature @ tangent)
    transform = np.zeros((len(scales), tangent.shape[1]))
    transform[free] = scales[free, None] * (
        tangent @ (vectors / np.sqrt(np.maximum(values, 1e-4)))
    )
    transformed_bound = np.abs(np.linalg.pinv(transform)) @ np.maximum(np.abs(lower), np.abs(upper))
    try:
        step = spectral_ascent_step(
            [model["operator"] for model in models],
            [np.einsum("pq,pij->qij", transform, model["matrices"]) for model in models],
            -transformed_bound, transformed_bound,
            np.concatenate((constraints, upper, -lower)),
            np.vstack((jacobian, -np.eye(len(scales)), np.eye(len(scales)))) @ transform,
        )
    except RuntimeError as error:
        raise _ClusterAccelerationUnavailable(f"The curvature-step solve failed: {error}") from error
    return transform @ step.step, step.predicted_value


def _restore_cluster(params, bounds, free, evaluate, feasibility, parameter_scales, tolerance):
    params = params.copy()
    for _ in range(6):
        if (np.any(params < bounds[:, 0]) or np.any(params > bounds[:, 1])
                or np.any(feasibility(params) < 0)):
            raise _ClusterAccelerationUnavailable("Cluster restoration left the feasible step bounds.")
        model = evaluate(params)
        residual, jacobian = _cluster_traceless_model(model)
        if np.linalg.norm(residual) <= tolerance:
            return params, model
        scales = parameter_scales(params)
        correction = np.linalg.lstsq(
            jacobian[:, free] * scales[free], -residual,
            rcond=np.sqrt(np.finfo(float).eps),
        )[0]
        params[free] += scales[free] * correction
    raise _ClusterAccelerationUnavailable("Nonlinear cluster restoration did not converge.")


def optimizer_bounds(num_holes, num_rho_coeffs, density_parameterization):
    density_bounds = []
    for component in range(num_holes + 1):
        if density_parameterization == "log_fourier":
            density_bounds.append((0., 0.) if component == 0 else (-5., 5.))
            density_bounds.extend([(-3., 3.)] * (num_rho_coeffs - 1))
        else:
            density_bounds.append((.999999, 1.000001) if component == 0 else (.05, 20.))
            density_bounds.extend([(-10., 10.)] * (num_rho_coeffs - 1))
    return np.array(
        [(-.9, .9)] * (2 * num_holes)
        + [(.02, .45)] * num_holes
        + density_bounds
    )


def optimizer_parameter_scales(params, num_holes, num_rho_coeffs):
    """Scale nonconstant density modes by their component's mean magnitude."""
    _, _, rho_coeffs = unpack_params(params, num_holes, num_rho_coeffs)
    scales = np.ones(len(params))
    density_offset = 3 * num_holes
    for component, coefficients in enumerate(rho_coeffs):
        start = density_offset + component * num_rho_coeffs
        scales[start + 1:start + num_rho_coeffs] = max(
            1.0, abs(float(coefficients[0]))
        )
    return scales


def optimize_extremal_steklov(
    initial_centers, initial_radii, initial_rho_coeffs, cluster_size=3,
    L=600, M=18, validation_L=None, validation_M=None,
    density_samples=128, maxiter=300, density_parameterization="fourier",
    optimality_tolerance=1e-5, cluster_tolerance=1e-6, step_radius=.05,
    eigenspace_rotation=None,
):
    """Basis-invariant sequential spectral ascent of the first Steklov cluster.

    Log-Fourier inputs give analytic density positivity. Success additionally
    requires the requested multiplicity, separation and independent resolution
    validation. Small steps and iteration limits never certify optimality.
    """
    if (not isinstance(maxiter, (int, np.integer)) or maxiter < 1
            or not isinstance(cluster_size, (int, np.integer)) or cluster_size < 1
            or not np.all(np.isfinite([optimality_tolerance, cluster_tolerance, step_radius]))
            or optimality_tolerance <= 0 or cluster_tolerance <= 0 or step_radius <= 0):
        raise ValueError("Iteration limits, tolerances and step radius must be positive.")
    num_holes = len(initial_radii)
    initial_rho_coeffs = np.asarray(initial_rho_coeffs, float)
    num_rho_coeffs = initial_rho_coeffs.shape[1]
    validation_L = 2 * L + 1 if validation_L is None else validation_L
    validation_M = M + 6 if validation_M is None else validation_M
    if validation_L <= L or validation_M <= M:
        raise ValueError("Independent validation must increase both L and M.")
    if density_parameterization == "log_fourier":
        initial_rho_coeffs = fix_log_density_gauge(initial_rho_coeffs)
    params = pack_params(np.asarray(initial_centers, float), np.asarray(initial_radii, float), initial_rho_coeffs)
    bounds = optimizer_bounds(
        num_holes, num_rho_coeffs, density_parameterization
    )

    def feasibility(p):
        return domain_constraint_values(
            p, num_holes, num_rho_coeffs, density_samples,
            density_parameterization=density_parameterization,
        )

    def spectral_model(p, fine=False):
        centers, radii, coefficients = unpack_params(p, num_holes, num_rho_coeffs)
        omega = Omega(centers, radii, coefficients, density_parameterization)
        return eigenspace_spectral_model(
            omega, validation_L if fine else L, validation_M if fine else M,
            cluster_size, eigenspace_rotation, angular_offset=.413 if fine else 0.,
        )

    def models(p):
        return [spectral_model(p), spectral_model(p, True)]

    def scales_at(p):
        return optimizer_parameter_scales(p, num_holes, num_rho_coeffs)

    if np.any(params < bounds[:, 0]) or np.any(params > bounds[:, 1]) or np.any(feasibility(params) < 0):
        raise ValueError("The initial geometry and density must satisfy the optimizer bounds and feasibility margins.")
    current = models(params)
    history = []
    radius = step_radius
    optimality = np.inf
    stationary = False
    acceleration_enabled = num_holes >= 2 and cluster_size > 1
    accelerated = False
    curvature = None
    curvature_iteration = -5
    free = bounds[:, 0] < bounds[:, 1]
    free[3 * num_holes] = False
    message = "Maximum spectral iterations reached; nonsmooth optimality is not verified."
    for iteration in range(maxiter + 1):
        value = min(m["normalized_value"] for m in current)
        record = {
            "normalized_value": value,
            "cluster_separation": min(m["cluster_separation"] for m in current),
            "projected_residuals": current[0]["residuals"],
        }
        if history:
            angles, singular = _tracked_subspace(previous, current[0])
            record.update(principal_angles_radians=angles, overlap_singular_values=singular)
        history.append(record)
        # Always certify on the original radius; shrinking it must not fake stationarity.
        constraints = feasibility(params)
        jacobian = domain_constraint_jacobian(
            params, num_holes, num_rho_coeffs, density_samples,
            density_parameterization,
        )
        parameter_scales = optimizer_parameter_scales(
            params, num_holes, num_rho_coeffs
        )
        operators = [m["operator"] for m in current]
        derivatives = [m["matrices"] for m in current]
        certified_step = True
        try:
            step = spectral_ascent_step(
                operators, derivatives,
                np.maximum(bounds[:, 0] - params, -step_radius),
                np.minimum(bounds[:, 1] - params, step_radius),
                constraints, jacobian,
                parameter_scales=parameter_scales,
                progress_optimality_tolerance=optimality_tolerance,
            )
        except SpectralSubproblemError as error:
            # Steps are only accepted after a verified eigenvalue increase, so
            # any primal solution can still be tried; it just cannot certify.
            step = error.best_result
            record["uncertified_progress_step"] = str(error)
            if step is None:
                record.update(optimality=np.inf, spectral_model_gap=np.inf)
                message = (
                    f"{error} Nonsmooth optimality is not verified."
                )
                break
            certified_step = False
        optimality = step.optimality if certified_step else np.inf
        record.update(optimality=optimality, spectral_model_gap=step.gap)
        if certified_step and optimality <= optimality_tolerance:
            stationary = True
            message = "Certified first-order stationarity of the constrained spectral model."
            break
        if iteration == maxiter:
            break
        accepted = False
        near_multiplicity = (
            np.ptp(current[1]["normalized_sigmas"])
            <= np.sqrt(cluster_tolerance) * np.mean(current[1]["normalized_sigmas"])
        )
        if (
            certified_step
            and acceleration_enabled
            and near_multiplicity
            and (accelerated or radius < step_radius / 16)
        ):
            try:
                if curvature is None or iteration - curvature_iteration >= 5:
                    rotation = _aligned_eigenspace_rotation(current[1], current[0])
                    dual = step.dual_matrices[1] + rotation.T @ step.dual_matrices[0] @ rotation
                    curvature = _cluster_curvature(
                        params, current[1], dual, parameter_scales, free, bounds,
                        lambda point: spectral_model(point, True), feasibility,
                    )
                    curvature_iteration = iteration
                lower = np.maximum(bounds[:, 0] - params, -step_radius)
                upper = np.minimum(bounds[:, 1] - params, step_radius)
                direction, predicted_value = _cluster_tangent_step(
                    current, curvature, parameter_scales, free,
                    lower, upper, constraints, jacobian,
                )
                predicted = predicted_value - value
                if predicted <= 0:
                    raise _ClusterAccelerationUnavailable("The curvature model predicts no ascent.")
                trial_bounds = np.column_stack((params + lower, params + upper))
                restoration_tolerance = min(
                    cluster_tolerance * np.mean(current[1]["normalized_sigmas"]),
                    .1 * optimality_tolerance**2,
                )
                rejection = "No curvature trial passed the ascent test."
                for backtrack in range(25):
                    fraction = .5**backtrack
                    try:
                        trial, fine_model = _restore_cluster(
                            params + fraction * direction, trial_bounds, free,
                            lambda point: spectral_model(point, True),
                            feasibility, scales_at, restoration_tolerance,
                        )
                        candidate = [spectral_model(trial), fine_model]
                    except (
                        _ClusterAccelerationUnavailable, BoundaryDensityError,
                        UnseparatedClusterError,
                    ) as error:
                        rejection = str(error)
                        continue
                    actual = min(model["normalized_value"] for model in candidate) - value
                    if actual > 0 and actual >= .1 * fraction * predicted:
                        previous = current[0]
                        params, current = trial, candidate
                        radius = step_radius
                        accelerated = accepted = True
                        record["step_method"] = "cluster_newton"
                        break
                if not accepted:
                    raise _ClusterAccelerationUnavailable(rejection)
            except (
                _ClusterAccelerationUnavailable, BoundaryDensityError,
                UnseparatedClusterError, np.linalg.LinAlgError,
            ) as error:
                acceleration_enabled = False
                record["acceleration_failure"] = str(error)
                warnings.warn(
                    f"Cluster curvature acceleration unavailable: {error}; "
                    "continuing safeguarded spectral ascent.",
                    RuntimeWarning, stacklevel=2,
                )
            if accepted:
                continue
        trial_radius = min(radius, step_radius)
        progress_step = step
        if trial_radius < step_radius:
            try:
                progress_step = spectral_ascent_step(
                    operators, derivatives,
                    np.maximum(
                        bounds[:, 0] - params, -trial_radius
                    ),
                    np.minimum(
                        bounds[:, 1] - params, trial_radius
                    ),
                    constraints, jacobian,
                    parameter_scales=parameter_scales,
                    progress_only=True,
                )
            except SpectralSubproblemError as error:
                progress_step = (
                    error.best_result if error.best_result is not None else step
                )
                record["uncertified_progress_step"] = str(error)
        fraction = 1.0
        for _ in range(25):
            trial_step = fraction * progress_step.step
            trial = params + trial_step
            if np.all(feasibility(trial) >= 0):
                try:
                    candidate = models(trial)
                except UnseparatedClusterError as error:
                    record["rejected_cluster"] = str(error)
                except BoundaryDensityError as error:
                    record["rejected_density"] = str(error)
                else:
                    actual = min(m["normalized_value"] for m in candidate) - value
                    predicted = min(
                        np.linalg.eigvalsh(
                            operator
                            + np.einsum(
                                "p,pij->ij", trial_step, derivative
                            )
                        )[0]
                        for operator, derivative in zip(
                            operators, derivatives
                        )
                    ) - value
                    if predicted > 0 and actual >= .1 * predicted:
                        previous = current[0]
                        params, current = trial, candidate
                        radius = min(
                            step_radius,
                            2 * fraction * trial_radius,
                        )
                        accepted = True
                        break
            fraction *= .5
        if not accepted:
            radius = fraction * trial_radius
        if not accepted:
            message = "Spectral step rejected or too small; nonsmooth optimality is not verified."
            break

    centers, radii, coefficients = unpack_params(params, num_holes, num_rho_coeffs)
    omega = Omega(centers, radii, coefficients, density_parameterization)
    validation = validate_resolution(
        omega, L, M, validation_L, validation_M, cluster_size,
    )
    fine, coarse = current[1]["normalized_sigmas"], current[0]["normalized_sigmas"]
    spread = float(np.ptp(fine) / np.mean(fine))
    success = stationary and spread <= cluster_tolerance and validation["passed"]
    if stationary and not success:
        message += " Requested multiplicity or independent resolution validation failed."
    value = min(fine[0], coarse[0])
    return opt.OptimizeResult(
        x=np.concatenate((params, [value])), fun=-value, success=success,
        status=0 if success else 1, message=message, nit=len(history) - 1,
        centers=centers, radii=radii, rho_coeffs=coefficients, omega=omega,
        normalized_sigmas=fine, coarse_normalized_sigmas=coarse,
        minimum_constraint=float(np.min(feasibility(params))),
        resolution_error=float(np.max(np.abs(fine - coarse))),
        density_parameterization=density_parameterization,
        multiplicity_aware=True, nonsmooth_optimality_verified=stationary,
        optimality=optimality, cluster_relative_spread=spread,
        spectral_model_gap=history[-1]["spectral_model_gap"],
        cluster_separation=min(m["cluster_separation"] for m in current),
        resolution_validation=validation, history=history,
    )


def _candidate_feasible(
    centers, radii, rho_coeffs, bounds, density_samples,
    density_parameterization, feasibility_margin=1e-6,
):
    params = pack_params(centers, radii, rho_coeffs)
    constraints = domain_constraint_values(
        params,
        len(radii),
        rho_coeffs.shape[1],
        density_samples=density_samples,
        feasibility_margin=feasibility_margin,
        density_parameterization=density_parameterization,
    )
    return (
        np.all(params >= bounds[:, 0])
        and np.all(params <= bounds[:, 1])
        and np.all(constraints >= 0)
    )


def _structured_family_geometry(family, num_holes, sample):
    ring_sample, fill_sample, center_sample = sample
    ring_distance = .25 + .4 * ring_sample
    fill = .25 + .5 * fill_sample
    ring_count = num_holes - 1 if family == "center_ring" else num_holes
    if ring_count > 0:
        angles = 2 * np.pi * np.arange(ring_count) / ring_count
        ring_centers = ring_distance * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        # Cap hole edges inside radius .85: holes closer to the outer circle
        # need more quadrature resolution than the staged schedules provide.
        limits = [.45, .85 - ring_distance]
        if ring_count > 1:
            limits.append(.8 * ring_distance * np.sin(np.pi / ring_count))
        ring_radius = fill * min(limits)
    else:
        ring_centers = np.empty((0, 2))
        ring_radius = fill * .45
    if family == "center_ring":
        center_radius = (.5 + center_sample) * ring_radius
        if ring_count > 0:
            available = .8 * ring_distance
            total = center_radius + ring_radius
            if total > available:
                scale = available / total
                center_radius *= scale
                ring_radius *= scale
        centers = np.vstack((np.zeros((1, 2)), ring_centers))
        radii = np.concatenate(([center_radius], np.full(ring_count, ring_radius)))
    else:
        centers = ring_centers
        radii = np.full(ring_count, ring_radius)
    return centers, np.clip(radii, .025, .42)


def generate_structured_candidates(
    num_holes, num_candidates=32, random_seed=0, num_density_coeffs=9,
    density_samples=128, density_parameterization="log_fourier",
    asymmetry=.03, feasibility_margin=1e-6,
):
    """Sample feasible cold-start configurations from structured families.

    Candidates alternate between a single ring of holes and a centered hole
    surrounded by a ring, with low-discrepancy (Sobol) ring radii and hole
    sizes plus Gaussian symmetry-breaking noise on the geometry and density.
    Densities start from the ``log(1/r)`` component means used by the
    symmetric example domains. Returns the candidate list and the matching
    family label per candidate.
    """
    if (not isinstance(num_holes, (int, np.integer))
            or isinstance(num_holes, bool) or num_holes < 1):
        raise ValueError("num_holes must be a positive integer.")
    if (not isinstance(num_candidates, (int, np.integer))
            or isinstance(num_candidates, bool) or num_candidates < 1):
        raise ValueError("num_candidates must be a positive integer.")
    if (not isinstance(num_density_coeffs, (int, np.integer))
            or isinstance(num_density_coeffs, bool) or num_density_coeffs < 1
            or num_density_coeffs % 2 != 1):
        raise ValueError("num_density_coeffs must be a positive odd integer.")
    if not np.isfinite(asymmetry) or asymmetry < 0:
        raise ValueError("asymmetry must be finite and nonnegative.")
    if not np.isfinite(feasibility_margin) or feasibility_margin < 0:
        raise ValueError("feasibility_margin must be finite and nonnegative.")
    if density_parameterization not in ("fourier", "log_fourier"):
        raise ValueError("Unknown density parameterization.")

    from scipy.stats import qmc

    families = ("ring", "center_ring") if num_holes > 1 else ("ring",)
    bounds = optimizer_bounds(
        num_holes, num_density_coeffs, density_parameterization
    )
    sobol = qmc.Sobol(d=3, scramble=True, seed=random_seed)
    random = np.random.default_rng(random_seed)
    candidates = []
    candidate_families = []
    attempts = 0
    maximum_attempts = max(100, 50 * num_candidates)
    while len(candidates) < num_candidates and attempts < maximum_attempts:
        sample = sobol.random(1)[0]
        for family in families:
            if len(candidates) >= num_candidates:
                break
            attempts += 1
            centers, radii = _structured_family_geometry(
                family, num_holes, sample
            )
            centers = centers + random.normal(
                scale=asymmetry, size=centers.shape
            )
            radii = radii * np.exp(
                random.normal(scale=asymmetry, size=radii.shape)
            )
            rho_coeffs = np.zeros((num_holes + 1, num_density_coeffs))
            rho_coeffs += random.normal(scale=asymmetry, size=rho_coeffs.shape)
            if density_parameterization == "log_fourier":
                rho_coeffs[1:, 0] += np.log(1 / radii)
                rho_coeffs = fix_log_density_gauge(rho_coeffs)
            else:
                rho_coeffs[0, 0] = 1.
                rho_coeffs[1:, 0] = np.clip(1 / radii, .05, 20.)
            if _candidate_feasible(
                centers, radii, rho_coeffs, bounds,
                density_samples, density_parameterization,
                feasibility_margin=feasibility_margin,
            ):
                candidates.append((centers, radii, rho_coeffs))
                candidate_families.append(family)
    if len(candidates) < num_candidates:
        raise RuntimeError(
            f"Generated only {len(candidates)} of {num_candidates} feasible "
            f"structured candidates after {attempts} attempts."
        )
    return candidates, candidate_families


def generate_multistart_candidates(
    initial_centers, initial_radii, initial_rho_coeffs, num_starts=8,
    random_seed=0, center_perturbation=.08, radius_perturbation=.15,
    density_perturbation=.15, density_samples=128,
    density_parameterization="fourier",
):
    """Generate reproducible feasible geometry and density perturbations."""
    if (not isinstance(num_starts, (int, np.integer)) or isinstance(num_starts, bool)
            or num_starts < 1):
        raise ValueError("num_starts must be a positive integer.")
    perturbations = np.asarray(
        [center_perturbation, radius_perturbation, density_perturbation], float
    )
    if not np.all(np.isfinite(perturbations)) or np.any(perturbations < 0):
        raise ValueError("Multistart perturbation scales must be finite and nonnegative.")

    centers = np.asarray(initial_centers, float)
    radii = np.asarray(initial_radii, float)
    rho_coeffs = np.asarray(initial_rho_coeffs, float)
    num_holes = len(radii)
    if centers.shape != (num_holes, 2) or rho_coeffs.ndim != 2:
        raise ValueError("Initial centers, radii and density coefficients have incompatible shapes.")
    if rho_coeffs.shape[0] != num_holes + 1:
        raise ValueError("Provide one density coefficient row per boundary component.")

    if density_parameterization not in ("fourier", "log_fourier"):
        raise ValueError("Unknown density parameterization.")
    if density_parameterization == "log_fourier":
        rho_coeffs = fix_log_density_gauge(rho_coeffs)
    bounds = optimizer_bounds(
        num_holes, rho_coeffs.shape[1], density_parameterization
    )

    def feasible(candidate_centers, candidate_radii, candidate_rho):
        return _candidate_feasible(
            candidate_centers,
            candidate_radii,
            candidate_rho,
            bounds,
            density_samples,
            density_parameterization,
        )

    if not feasible(centers, radii, rho_coeffs):
        raise ValueError(
            "The initial geometry and density must satisfy the optimizer bounds and feasibility margins."
        )

    candidates = [(centers.copy(), radii.copy(), rho_coeffs.copy())]
    random = np.random.default_rng(random_seed)
    attempts = 0
    maximum_attempts = max(100, 100 * (num_starts - 1))
    while len(candidates) < num_starts and attempts < maximum_attempts:
        attempts += 1
        candidate_centers = centers + random.normal(
            scale=center_perturbation, size=centers.shape
        )
        candidate_radii = radii * np.exp(
            random.normal(scale=radius_perturbation, size=radii.shape)
        )
        candidate_rho = rho_coeffs.copy()
        if density_parameterization == "log_fourier":
            candidate_rho += random.normal(
                scale=density_perturbation, size=rho_coeffs.shape
            )
            candidate_rho = fix_log_density_gauge(candidate_rho)
        else:
            component_scales = np.maximum(np.abs(rho_coeffs[:, :1]), 1.)
            candidate_rho += random.normal(
                scale=density_perturbation * component_scales,
                size=rho_coeffs.shape,
            )
            candidate_rho[0, 0] = rho_coeffs[0, 0]
        if feasible(candidate_centers, candidate_radii, candidate_rho):
            candidates.append(
                (candidate_centers, candidate_radii, candidate_rho)
            )
    if len(candidates) < num_starts:
        raise RuntimeError(
            f"Generated only {len(candidates)} of {num_starts} feasible multistart candidates "
            f"after {attempts} attempts."
        )
    return candidates


def optimize_extremal_steklov_multistart(
    initial_centers, initial_radii, initial_rho_coeffs, num_starts=8,
    random_seed=0, center_perturbation=.08, radius_perturbation=.15,
    density_perturbation=.15, **optimizer_options,
):
    """Run feasible seeded starts and return the best verified optimum.

    The unperturbed input is always start zero. Remaining starts perturb hole
    geometry and density coefficients, rejecting candidates outside the same
    bounds and feasibility margins used by :func:`optimize_extremal_steklov`.
    """
    candidates = generate_multistart_candidates(
        initial_centers,
        initial_radii,
        initial_rho_coeffs,
        num_starts=num_starts,
        random_seed=random_seed,
        center_perturbation=center_perturbation,
        radius_perturbation=radius_perturbation,
        density_perturbation=density_perturbation,
        density_samples=optimizer_options.get("density_samples", 128),
        density_parameterization=optimizer_options.get(
            "density_parameterization", "fourier"
        ),
    )

    indexed_results = []
    failures = []
    for start_index, (start_centers, start_radii, start_rho) in enumerate(candidates):
        try:
            result = optimize_extremal_steklov(
                start_centers,
                start_radii,
                start_rho,
                **optimizer_options,
            )
        except (UnseparatedClusterError, RuntimeError) as error:
            failures.append(StartFailure.from_error(start_index, error))
        else:
            indexed_results.append((start_index, result))

    if not indexed_results:
        details = "; ".join(
            f"start {failure.start_index}: {failure.message}"
            for failure in failures
        )
        raise RuntimeError(f"Every multistart optimization failed before returning a result. {details}")

    successful = [
        item for item in indexed_results if bool(item[1].success)
    ]
    if successful:
        best_index, best = min(successful, key=lambda item: float(item[1].fun))
    else:
        def failed_rank(item):
            result = item[1]
            validation = getattr(result, "resolution_validation", {})
            return (
                not bool(getattr(result, "nonsmooth_optimality_verified", False)),
                not bool(validation.get("passed", False)),
                float(getattr(result, "cluster_relative_spread", np.inf)),
                float(result.fun),
            )

        best_index, best = min(indexed_results, key=failed_rank)

    aggregate = opt.OptimizeResult(best)
    aggregate.best_start_index = best_index
    aggregate.num_starts = num_starts
    aggregate.num_successful_starts = len(successful)
    aggregate.start_results = [result for _, result in indexed_results]
    aggregate.start_failures = [
        failure.as_dict() for failure in failures
    ]
    if not successful:
        aggregate.message = (
            f"No multistart run converged ({len(successful)}/{num_starts}). "
            f"Best run {best_index}: {best.message}"
        )
    return aggregate
