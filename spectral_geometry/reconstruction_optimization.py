from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import time

import numpy as np
import scipy.linalg as la
import scipy.optimize as opt

from .steklov import solve_eigenproblem
from .domain import Omega, boundary_quadrature
from . import examples
from . import multiplicity_aware_optimization
from . import eigenvalue_optimization
from .harmonic_basis import harmonic_basis_parameters, evaluate_harmonic_eigenspace
from .quadrature import interior_quadrature
from .spectral_utils import weighted_trace_orthonormalizer


@dataclass(frozen=True)
class ReconstructionOptions:
    L: int = 1200
    M: int = 24
    dimension: int = 3
    boundary_points: int = 480
    radial_points: int = 50
    angular_points: int = 120
    cluster_tolerance: float = 1e-3
    eigensolver: str = "galerkin"
    psd_fallback: bool = False
    psd_floor: float = 0.0
    angular_offset: float = 0.0


@dataclass(frozen=True)
class ExtremalOptimizationOptions:
    L: int = 1200
    M: int = 24
    cluster_size: int = 3
    num_starts: int | None = None
    random_seed: int = 0
    num_density_coeffs: int | None = None
    optimizer: str = "hybrid"
    parallel_workers: int | None = None
    checkpoint_dir: str | Path | None = None
    resume: bool = True
    progress: bool = True
    resolution_schedule: tuple | list | None = None
    presolver_maxiter: int | None = None
    presolver_tolerance: float = 1e-5
    handoff_cluster_tolerance: float = 1e-3
    presolver_batch_size: int = 100
    sdp_maxiter: tuple[int, ...] | list[int] | None = None
    density_coefficient_schedule: tuple[int, ...] | list[int] | None = None
    density_samples: int = 128
    center_perturbation: float = 0.08
    radius_perturbation: float = 0.15
    density_perturbation: float = 0.15
    num_candidates: int = 32
    top_k: int = 3
    screening_L: int = 400
    screening_M: int = 12
    screening_maxiter: int = 60
    screening_tolerance: float = 1e-4
    structural_asymmetry: float = 0.03
    basin_tolerance: float = 0.02
    presolve_feasibility_margin: float = 0.05
    final_stage_restarts: int | None = 0

def sample_equation_18_boundary(
    omega, coefficients, M, num_points, return_density=False, angular_offset=0.0,
):
    points, _, density, weights, _ = boundary_quadrature(
        omega, num_points, angular_offset, minimum_per_component=4 * M + 4
    )
    centers, hole_radii = harmonic_basis_parameters(omega)
    z = points[:, 0] + 1j * points[:, 1]
    values, _ = evaluate_harmonic_eigenspace(z, centers, hole_radii, M, coefficients)
    if return_density:
        return values, weights, density
    return values, weights


def sample_equation_18_interior(
    omega, coefficients, M, num_radial, num_angular, angular_offset=0.0,
):
    z, area_weights = interior_quadrature(omega, num_radial, num_angular, angular_offset)
    angles = np.angle(z)
    centers, hole_radii = harmonic_basis_parameters(omega)
    _, gradients = evaluate_harmonic_eigenspace(z, centers, hole_radii, M, coefficients)
    radial_directions = np.column_stack((np.cos(angles), np.sin(angles)))
    tangential_directions = np.column_stack((-np.sin(angles), np.cos(angles)))
    radial_derivatives = np.einsum("pnd,pd->pn", gradients, radial_directions)
    tangential_derivatives = np.einsum("pnd,pd->pn", gradients, tangential_directions)
    return radial_derivatives, tangential_derivatives, area_weights


def equation_18_residuals(
    matrix_entries, boundary_values, radial_derivatives, tangential_derivatives, boundary_weights, area_weights
):
    dimension = boundary_values.shape[1]
    matrix = matrix_entries.reshape(dimension, dimension)
    boundary_map = boundary_values @ matrix
    radial_map = radial_derivatives @ matrix
    tangential_map = tangential_derivatives @ matrix

    sphere_residual = 0.5 * np.sqrt(boundary_weights) * (np.sum(boundary_map**2, axis=1) - 1)
    conformal_scale_residual = np.sqrt(area_weights) * (
        np.sum(radial_map**2, axis=1) - np.sum(tangential_map**2, axis=1)
    )
    conformal_angle_residual = np.sqrt(area_weights) * np.sum(
        radial_map * tangential_map, axis=1
    )
    return np.concatenate((sphere_residual, conformal_scale_residual, conformal_angle_residual))


def symmetric_product_rows(left, right=None):
    right = left if right is None else right
    dimension = left.shape[1]
    columns = [left[:, index] * right[:, index] for index in range(dimension)]
    columns.extend(
        left[:, first] * right[:, second] + left[:, second] * right[:, first]
        for first in range(dimension)
        for second in range(first + 1, dimension)
    )
    return np.column_stack(columns)


def symmetric_matrix_from_entries(entries, dimension):
    matrix = np.diag(entries[:dimension])
    offset = dimension
    for first in range(dimension):
        for second in range(first + 1, dimension):
            matrix[first, second] = matrix[second, first] = entries[offset]
            offset += 1
    return matrix


def optimize_equation_18(
    boundary_values, radial_derivatives, tangential_derivatives, boundary_weights, area_weights,
    psd_fallback=False, psd_floor=0.0, psd_tolerance=1e-10, psd_maxiter=20000,
):
    if (not np.isfinite(psd_floor) or not np.isfinite(psd_tolerance)
            or psd_floor < 0 or psd_tolerance <= 0 or psd_maxiter < 1):
        raise ValueError("PSD floor must be nonnegative; tolerance and iteration limit must be positive.")
    boundary_scale = 0.5 * np.sqrt(boundary_weights)
    area_scale = np.sqrt(area_weights)
    design = np.vstack((
        boundary_scale[:, None] * symmetric_product_rows(boundary_values),
        area_scale[:, None] * (
            symmetric_product_rows(radial_derivatives)
            - symmetric_product_rows(tangential_derivatives)
        ),
        area_scale[:, None] * symmetric_product_rows(
            radial_derivatives, tangential_derivatives
        ),
    ))
    target = np.concatenate((
        boundary_scale,
        np.zeros(2 * len(area_weights)),
    ))
    entries, _, rank, singular_values = la.lstsq(
        design, target, cond=None, lapack_driver="gelsd"
    )
    if rank < design.shape[1]:
        raise la.LinAlgError(
            f"Equation (18) is rank deficient ({rank}/{design.shape[1]}); "
            "the selected eigenfunctions do not determine a full spherical map."
        )

    dimension = boundary_values.shape[1]
    metric = symmetric_matrix_from_entries(entries, dimension)
    metric_eigenvalues, metric_eigenvectors = la.eigh(metric)
    positive_tolerance = (
        np.finfo(float).eps * dimension * np.max(np.abs(metric_eigenvalues))
    )
    fallback_used = False
    certificate = 0.0
    iterations = 1
    if metric_eigenvalues[0] < psd_floor or (
        not psd_fallback and metric_eigenvalues[0] <= positive_tolerance
    ):
        if not psd_fallback:
            raise la.LinAlgError(
                "Equation (18) did not produce a positive-definite coordinate metric; "
                "verify the multiple eigenspace or explicitly enable psd_fallback."
            )
        metric, certificate, iterations = solve_psd_least_squares(
            design, target, dimension, psd_floor, psd_tolerance, psd_maxiter
        )
        entries = symmetric_entries(metric)
        metric_eigenvalues, metric_eigenvectors = la.eigh(metric)
        fallback_used = True

    matrix = (
        metric_eigenvectors
        @ np.diag(np.sqrt(np.maximum(metric_eigenvalues, 0)))
        @ metric_eigenvectors.T
    )
    residuals = equation_18_residuals(
        matrix.ravel(), boundary_values, radial_derivatives, tangential_derivatives,
        boundary_weights, area_weights,
    )
    result = opt.OptimizeResult(
        x=matrix.ravel(),
        fun=residuals,
        cost=0.5 * np.sum(residuals**2),
        optimality=np.max(np.abs(design.T @ (design @ entries - target))),
        nfev=iterations,
        success=True,
        status=1,
        message="Solved the linear least-squares problem for Q = A A^T.",
    )
    result.matrix = matrix
    result.metric = metric
    result.metric_entries = entries
    result.metric_eigenvalues = metric_eigenvalues
    result.design_rank = rank
    result.design_condition = singular_values[0] / singular_values[-1]
    result.J = np.sum(residuals**2)
    result.psd_fallback_used = fallback_used
    result.psd_constraint_active = bool(metric_eigenvalues[0] <= psd_floor + positive_tolerance + psd_tolerance)
    rank_tolerance = max(positive_tolerance, 1e-12 * np.max(np.abs(metric_eigenvalues)))
    result.map_rank = int(np.sum(metric_eigenvalues > rank_tolerance))
    result.full_dimensional = result.map_rank == dimension
    result.convex_objective_gap_bound = certificate
    if fallback_used:
        result.optimality = certificate
        result.message = "Solved PSD-constrained convex least squares with a certified objective gap."
    return result


def symmetric_entries(matrix):
    dimension = len(matrix)
    return np.array([
        *np.diag(matrix),
        *(matrix[i, j] for i in range(dimension) for j in range(i + 1, dimension)),
    ])


def solve_psd_least_squares(design, target, dimension, floor=0.0, tolerance=1e-10, maxiter=20000):
    """Projected convex quadratic solve; certify the objective gap by strong convexity."""
    if (not np.isfinite(floor) or not np.isfinite(tolerance)
            or floor < 0 or tolerance <= 0 or maxiter < 1):
        raise ValueError("PSD floor must be nonnegative; tolerance and iteration limit must be positive.")
    if (design.ndim != 2 or design.shape[1] != dimension * (dimension + 1) // 2
            or target.shape != (len(design),)):
        raise ValueError("The PSD least-squares design and target have incompatible shapes.")
    # svec uses sqrt(2) on off-diagonals, making Euclidean and Frobenius norms equal.
    scale = np.concatenate((np.ones(dimension), np.full(design.shape[1] - dimension, np.sqrt(2))))
    operator = design / scale
    singular = la.svdvals(operator)
    lipschitz, strong_convexity = singular[0]**2, singular[-1]**2
    if strong_convexity <= np.finfo(float).eps * lipschitz:
        raise la.LinAlgError("PSD solve cannot certify this ill-conditioned design.")
    hessian = operator.T @ operator
    linear = operator.T @ target
    vector = np.zeros(operator.shape[1])
    for iteration in range(1, maxiter + 1):
        gradient = hessian @ vector - linear
        trial = symmetric_matrix_from_entries((vector - gradient / lipschitz) / scale, dimension)
        values, vectors = la.eigh(trial)
        projected = (vectors * np.maximum(values, floor)) @ vectors.T
        new_vector = symmetric_entries(projected) * scale
        # A normal-cone element at the projected iterate gives a KKT residual.
        residual = hessian @ (new_vector - vector) + lipschitz * (vector - new_vector)
        gap_bound = np.dot(residual, residual) / strong_convexity
        if gap_bound <= tolerance:
            return projected, gap_bound, iteration
        vector = new_vector
    raise RuntimeError(f"PSD solve did not achieve objective-gap tolerance {tolerance}; gap bound {gap_bound:.3e}.")


def reconstruct_free_boundary_surface_from_domain(
    omega, L=1200, M=24, dimension=3, boundary_points=480, radial_points=50,
    angular_points=120, cluster_tolerance=1e-3, eigensolver="galerkin",
    psd_fallback=False, psd_floor=0.0, angular_offset=0.0,
):
    sigmas, _, coefficients = solve_eigenproblem(
        omega, L, M, num_eigs=dimension, return_coefficients=True, method=eigensolver
)
    relative_spread = np.ptp(sigmas) / np.mean(sigmas)
    if relative_spread > cluster_tolerance:
        raise ValueError(
            f"The selected eigenvalues do not form a multiple eigenspace: "
            f"relative spread {relative_spread:.3e} exceeds {cluster_tolerance:.3e}. "
            "Optimize the Steklov geometry and boundary density before applying Equation (18)."
        )
    boundary_values, boundary_weights, boundary_density = sample_equation_18_boundary(
        omega, coefficients, M, boundary_points, return_density=True, angular_offset=angular_offset
    )
    orthonormalizer = weighted_trace_orthonormalizer(
        boundary_values, boundary_weights * boundary_density
    )
    coefficients = coefficients @ orthonormalizer
    boundary_values = boundary_values @ orthonormalizer
    radial_derivatives, tangential_derivatives, area_weights = sample_equation_18_interior(
        omega, coefficients, M, radial_points, angular_points, angular_offset=angular_offset
)
    result = optimize_equation_18(
        boundary_values, radial_derivatives, tangential_derivatives, boundary_weights, area_weights,
        psd_fallback=psd_fallback, psd_floor=psd_floor,
)
    result.sigmas = sigmas
    result.relative_eigenvalue_spread = relative_spread
    result.coefficients = coefficients
    result.centers, result.radii = harmonic_basis_parameters(omega)
    result.L = L
    result.M = M
    result.eigensolver = eigensolver
    boundary_map = boundary_values @ result.matrix
    result.boundary_sphere_error = np.max(np.abs(np.sum(boundary_map**2, axis=1) - 1))
    boundary_count = len(boundary_weights)
    interior_count = len(area_weights)
    result.objective_components = {
        "sphere": np.sum(result.fun[:boundary_count]**2),
        "conformal_scale": np.sum(
            result.fun[boundary_count:boundary_count + interior_count]**2
        ),
        "conformal_angle": np.sum(result.fun[-interior_count:]**2),
    }
    return result


def _automatic_reconstruction_resolution(L, M):
    boundary_points = max(480, int(np.ceil(0.6 * L)))
    radial_points = max(50, 10 * int(np.ceil(2 * M / 10)))
    angular_points = max(120, 10 * int(np.ceil(max(L / 10, 5 * M) / 10)))
    return boundary_points, radial_points, angular_points


def _initial_optimization_domain(b, initial_omega):
    if not isinstance(b, Integral) or isinstance(b, bool) or b < 2:
        raise ValueError("b must be an integer of at least 2 boundary components.")
    if initial_omega is None:
        initial_omega = examples.initial_example_domain(b)
    elif not isinstance(initial_omega, Omega):
        raise TypeError("initial_omega must be an Omega instance.")
    if len(initial_omega.holes) + 1 != b:
        raise ValueError(
            "initial_omega must have exactly b boundary components."
        )
    return initial_omega


def optimize_free_boundary_domain(
    b, *, initial_omega=None, options=None,
):
    """Optimize the Steklov domain without performing Equation (18)."""
    options = (
        ExtremalOptimizationOptions() if options is None else options
    )
    if not isinstance(options, ExtremalOptimizationOptions):
        raise TypeError("options must be an ExtremalOptimizationOptions instance.")
    if options.optimizer == "discovery":
        return _discover_free_boundary_domain(b, initial_omega, options)
    initial_omega = _initial_optimization_domain(b, initial_omega)
    initial_centers, initial_radii, initial_rho_coeffs = (
        initial_omega.optimization_parameters()
    )
    num_starts = (
        1 if b == 2 else 8
    ) if options.num_starts is None else options.num_starts
    num_density_coeffs = (
        max(initial_rho_coeffs.shape[1], 1 if b == 2 else 9)
        if options.num_density_coeffs is None
        else options.num_density_coeffs
    )
    presolver_maxiter = (
        100 if b == 2 else 5000
    ) if options.presolver_maxiter is None else options.presolver_maxiter
    sdp_maxiter = (
        (50, 100, 300) if b == 2 else (300, 1000, 5000)
    ) if options.sdp_maxiter is None else options.sdp_maxiter
    schedule_length = len(
        eigenvalue_optimization.default_resolution_schedule(options.L, options.M)
        if options.resolution_schedule is None
        else options.resolution_schedule
    )
    if (
        not isinstance(num_density_coeffs, Integral)
        or isinstance(num_density_coeffs, bool)
        or num_density_coeffs < 1
    ):
        raise ValueError("num_density_coeffs must be a positive integer.")
    if num_density_coeffs < initial_rho_coeffs.shape[1]:
        raise ValueError(
            "num_density_coeffs cannot discard coefficients from the initial domain."
        )
    initial_rho_coeffs = np.pad(
        initial_rho_coeffs,
        ((0, 0), (0, num_density_coeffs - initial_rho_coeffs.shape[1])),
    )
    density_coefficient_schedule = options.density_coefficient_schedule
    if density_coefficient_schedule is None:
        density_coefficient_schedule = (
            (num_density_coeffs,)
            if b == 2
            else tuple(
                num_density_coeffs + 4 * level
                for level in range(schedule_length)
            )
        )
    if options.optimizer == "hybrid":
        return eigenvalue_optimization.optimize_extremal_steklov_hybrid(
            initial_centers,
            initial_radii,
            initial_rho_coeffs,
            num_starts=num_starts,
            random_seed=options.random_seed,
            center_perturbation=options.center_perturbation,
            radius_perturbation=options.radius_perturbation,
            density_perturbation=options.density_perturbation,
            parallel_workers=options.parallel_workers,
            resolution_schedule=options.resolution_schedule,
            presolver_maxiter=presolver_maxiter,
            presolver_tolerance=options.presolver_tolerance,
            handoff_cluster_tolerance=options.handoff_cluster_tolerance,
            presolver_batch_size=options.presolver_batch_size,
            sdp_maxiter=sdp_maxiter,
            density_coefficient_schedule=density_coefficient_schedule,
            density_samples=options.density_samples,
            checkpoint_dir=options.checkpoint_dir,
            resume=options.resume,
            progress=options.progress,
            final_stage_restarts=options.final_stage_restarts,
            cluster_size=options.cluster_size,
            L=options.L,
            M=options.M,
            density_parameterization=(
                initial_omega.density_parameterization
            ),
        )
    if options.optimizer == "sdp":
        return multiplicity_aware_optimization.optimize_extremal_steklov_multistart(
            initial_centers,
            initial_radii,
            initial_rho_coeffs,
            num_starts=num_starts,
            random_seed=options.random_seed,
            cluster_size=options.cluster_size,
            L=options.L,
            M=options.M,
            maxiter=sdp_maxiter[-1],
            density_samples=options.density_samples,
            density_parameterization=(
                initial_omega.density_parameterization
            ),
        )
    raise ValueError("optimizer must be 'hybrid', 'sdp' or 'discovery'.")


def _discover_free_boundary_domain(b, initial_omega, options):
    if initial_omega is not None:
        raise ValueError(
            "optimizer='discovery' performs a cold start and does not "
            "accept initial_omega."
        )
    if not isinstance(b, Integral) or isinstance(b, bool) or b < 2:
        raise ValueError("b must be an integer of at least 2 boundary components.")
    num_density_coeffs = (
        1 if b == 2 else 9
    ) if options.num_density_coeffs is None else options.num_density_coeffs
    presolver_maxiter = (
        100 if b == 2 else 5000
    ) if options.presolver_maxiter is None else options.presolver_maxiter
    sdp_maxiter = (
        (50, 100, 300) if b == 2 else (300, 1000, 5000)
    ) if options.sdp_maxiter is None else options.sdp_maxiter
    schedule_length = len(
        eigenvalue_optimization.default_resolution_schedule(options.L, options.M)
        if options.resolution_schedule is None
        else options.resolution_schedule
    )
    density_coefficient_schedule = options.density_coefficient_schedule
    if density_coefficient_schedule is None:
        density_coefficient_schedule = (
            (num_density_coeffs,)
            if b == 2
            else tuple(
                num_density_coeffs + 4 * level
                for level in range(schedule_length)
            )
        )
    return eigenvalue_optimization.discover_extremal_steklov_hybrid(
        b - 1,
        cluster_size=options.cluster_size,
        L=options.L,
        M=options.M,
        num_candidates=options.num_candidates,
        top_k=options.top_k,
        random_seed=options.random_seed,
        structural_asymmetry=options.structural_asymmetry,
        num_density_coeffs=num_density_coeffs,
        screening_L=options.screening_L,
        screening_M=options.screening_M,
        screening_maxiter=options.screening_maxiter,
        screening_tolerance=options.screening_tolerance,
        basin_tolerance=options.basin_tolerance,
        presolve_feasibility_margin=options.presolve_feasibility_margin,
        parallel_workers=options.parallel_workers,
        resolution_schedule=options.resolution_schedule,
        presolver_maxiter=presolver_maxiter,
        presolver_tolerance=options.presolver_tolerance,
        handoff_cluster_tolerance=options.handoff_cluster_tolerance,
        presolver_batch_size=options.presolver_batch_size,
        sdp_maxiter=sdp_maxiter,
        density_coefficient_schedule=density_coefficient_schedule,
        density_samples=options.density_samples,
        density_parameterization="log_fourier",
        checkpoint_dir=options.checkpoint_dir,
        resume=options.resume,
        progress=options.progress,
        final_stage_restarts=options.final_stage_restarts,
    )


def reconstruct_free_boundary_surface_with_options(omega, options=None):
    """Reconstruct a supplied domain using typed Equation (18) options."""
    options = ReconstructionOptions() if options is None else options
    if not isinstance(options, ReconstructionOptions):
        raise TypeError("options must be a ReconstructionOptions instance.")
    return reconstruct_free_boundary_surface_from_domain(
        omega,
        L=options.L,
        M=options.M,
        dimension=options.dimension,
        boundary_points=options.boundary_points,
        radial_points=options.radial_points,
        angular_points=options.angular_points,
        cluster_tolerance=options.cluster_tolerance,
        eigensolver=options.eigensolver,
        psd_fallback=options.psd_fallback,
        psd_floor=options.psd_floor,
        angular_offset=options.angular_offset,
    )


def optimize_and_reconstruct_free_boundary_surface(
    b,
    *,
    initial_omega=None,
    optimization_options=None,
    reconstruction_options=None,
):
    """Optimize a domain, then reconstruct its free-boundary surface."""
    optimization_options = (
        ExtremalOptimizationOptions()
        if optimization_options is None
        else optimization_options
    )
    if optimization_options.optimizer == "discovery":
        if initial_omega is not None:
            raise ValueError(
                "optimizer='discovery' performs a cold start and does not "
                "accept initial_omega."
            )
    else:
        initial_omega = _initial_optimization_domain(b, initial_omega)
    started = time.perf_counter()
    extremal_result = optimize_free_boundary_domain(
        b,
        initial_omega=initial_omega,
        options=optimization_options,
    )
    optimized = time.perf_counter()
    if not extremal_result.success:
        raise RuntimeError(
            "Extremal Steklov optimization did not converge: "
            f"{extremal_result.message}"
        )
    if reconstruction_options is None:
        boundary, radial, angular = _automatic_reconstruction_resolution(
            optimization_options.L, optimization_options.M
        )
        reconstruction_options = ReconstructionOptions(
            L=optimization_options.L,
            M=optimization_options.M,
            dimension=optimization_options.cluster_size,
            boundary_points=boundary,
            radial_points=radial,
            angular_points=angular,
        )
    reconstruction = reconstruct_free_boundary_surface_with_options(
        extremal_result.omega, reconstruction_options
    )
    finished = time.perf_counter()
    reconstruction.elapsed_seconds = {
        "optimization": optimized - started,
        "reconstruction": finished - optimized,
        "total": finished - started,
    }
    reconstruction.initial_omega = initial_omega
    reconstruction.omega = extremal_result.omega
    reconstruction.extremal_optimization = extremal_result
    reconstruction.reconstruction_resolution = {
        "boundary_points": reconstruction_options.boundary_points,
        "radial_points": reconstruction_options.radial_points,
        "angular_points": reconstruction_options.angular_points,
    }
    return reconstruction


def reconstruct_free_boundary_surface(
    b, L=1200, M=24, dimension=3, boundary_points=None, radial_points=None,
    angular_points=None, cluster_tolerance=1e-3, eigensolver="galerkin",
    psd_fallback=False, psd_floor=0.0, angular_offset=0.0, num_starts=None,
    random_seed=0, num_density_coeffs=None, optimizer="hybrid",
    parallel_workers=None, checkpoint_dir=None, resume=True, progress=True,
    initial_omega=None, resolution_schedule=None, presolver_maxiter=None,
    presolver_tolerance=1e-5, handoff_cluster_tolerance=1e-3,
    presolver_batch_size=100, sdp_maxiter=None,
    density_coefficient_schedule=None, density_samples=128, center_perturbation=.08,
    radius_perturbation=.15, density_perturbation=.15, num_candidates=32,
    top_k=3, screening_L=400, screening_M=12, screening_maxiter=60,
    screening_tolerance=1e-4, structural_asymmetry=.03, basin_tolerance=.02,
    presolve_feasibility_margin=.05, final_stage_restarts=0,
):
    """Optimize and reconstruct an example, or reconstruct a supplied domain.

    Passing an integer ``b`` creates a symmetric initial domain with ``b - 1``
    holes, runs seeded multistart optimization, and reconstructs the best
    verified surface. The default ``optimizer="hybrid"`` uses a nonlinear
    epigraph presolve and staged SDP polishing; ``optimizer="sdp"`` preserves
    the previous SDP-only path. By default, ``b=2`` uses one start and one
    density coefficient; larger ``b`` uses eight starts and nine coefficients.
    ``initial_omega`` can warm-start integer-``b`` optimization from an existing
    domain. ``optimizer="discovery"`` performs a cold start instead: structured
    ring and center-plus-ring candidates are screened at coarse resolution and
    the best distinct basins are promoted to the full pipeline, so
    ``initial_omega`` must be omitted. Passing a domain as ``b`` preserves the
    reconstruction-only workflow. ``final_stage_restarts`` warm-restarts the
    final SDP stage up to that many times, or without a count limit if set to
    ``None``. Restarts stop when the objective no longer improves meaningfully;
    convergence still requires the usual certificates and validation.
    """
    if not isinstance(b, Integral) or isinstance(b, bool):
        if initial_omega is not None:
            raise ValueError(
                "initial_omega is only valid when b is an integer."
            )
        return reconstruct_free_boundary_surface_from_domain(
            b,
            L=L,
            M=M,
            dimension=dimension,
            boundary_points=480 if boundary_points is None else boundary_points,
            radial_points=50 if radial_points is None else radial_points,
            angular_points=120 if angular_points is None else angular_points,
            cluster_tolerance=cluster_tolerance,
            eigensolver=eigensolver,
            psd_fallback=psd_fallback,
            psd_floor=psd_floor,
            angular_offset=angular_offset,
        )

    automatic_boundary, automatic_radial, automatic_angular = (
        _automatic_reconstruction_resolution(L, M)
    )
    optimization_options = ExtremalOptimizationOptions(
        L=L,
        M=M,
        cluster_size=dimension,
        num_starts=num_starts,
        random_seed=random_seed,
        num_density_coeffs=num_density_coeffs,
        optimizer=optimizer,
        parallel_workers=parallel_workers,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        progress=progress,
        resolution_schedule=resolution_schedule,
        presolver_maxiter=presolver_maxiter,
        presolver_tolerance=presolver_tolerance,
        handoff_cluster_tolerance=handoff_cluster_tolerance,
        presolver_batch_size=presolver_batch_size,
        sdp_maxiter=sdp_maxiter,
        density_coefficient_schedule=density_coefficient_schedule,
        density_samples=density_samples,
        center_perturbation=center_perturbation,
        radius_perturbation=radius_perturbation,
        density_perturbation=density_perturbation,
        num_candidates=num_candidates,
        top_k=top_k,
        screening_L=screening_L,
        screening_M=screening_M,
        screening_maxiter=screening_maxiter,
        screening_tolerance=screening_tolerance,
        structural_asymmetry=structural_asymmetry,
        basin_tolerance=basin_tolerance,
        presolve_feasibility_margin=presolve_feasibility_margin,
        final_stage_restarts=final_stage_restarts,
    )
    reconstruction_options = ReconstructionOptions(
        L=L,
        M=M,
        dimension=dimension,
        boundary_points=(
            automatic_boundary if boundary_points is None else boundary_points
        ),
        radial_points=(
            automatic_radial if radial_points is None else radial_points
        ),
        angular_points=(
            automatic_angular if angular_points is None else angular_points
        ),
        cluster_tolerance=cluster_tolerance,
        eigensolver=eigensolver,
        psd_fallback=psd_fallback,
        psd_floor=psd_floor,
        angular_offset=angular_offset,
    )
    return optimize_and_reconstruct_free_boundary_surface(
        b,
        initial_omega=initial_omega,
        optimization_options=optimization_options,
        reconstruction_options=reconstruction_options,
    )


def evaluate_free_boundary_map(z, reconstruction):
    values, _ = evaluate_harmonic_eigenspace(
        z, reconstruction.centers, reconstruction.radii, reconstruction.M, reconstruction.coefficients
)
    return values @ reconstruction.matrix
