import numpy as np
import scipy.linalg as la

from .domain import boundary_quadrature
from .harmonic_basis import evaluate_harmonic_eigenspace, harmonic_basis_parameters
from .spectral_utils import orthonormalize_trace, steklov_boundary_residuals
from .steklov import solve_eigenproblem

def subspace_angles(first, second, weights):
    old = orthonormalize_trace(first, weights)
    new = orthonormalize_trace(second, weights)
    singular = la.svdvals(old.T @ (weights[:, None] * new))
    return np.arccos(np.clip(singular, 0, 1)), singular


def validate_resolution(
    omega, L=1200, M=24, validation_L=None, validation_M=None, cluster_size=3,
    eigenvalue_tolerance=1e-5, angle_tolerance=1e-2, residual_tolerance=1e-3,
):
    validation_L = 2 * L + 1 if validation_L is None else validation_L
    validation_M = M + 8 if validation_M is None else validation_M
    if validation_L <= L or validation_M <= M:
        raise ValueError("Independent validation must increase both L and M.")
    coarse, _, c = solve_eigenproblem(omega, L, M, cluster_size + 1, True)
    fine, _, f = solve_eigenproblem(
        omega, validation_L, validation_M, cluster_size + 1, True, angular_offset=0.413
    )
    points, normals, rho, ds, counts = boundary_quadrature(
        omega, 2 * validation_L + 1, 0.719, 8 * validation_M + 8
    )
    z = points[:, 0] + 1j * points[:, 1]
    centers, radii = harmonic_basis_parameters(omega)
    old, old_gradient = evaluate_harmonic_eigenspace(z, centers, radii, M, c[:, :cluster_size])
    new, new_gradient = evaluate_harmonic_eigenspace(
        z, centers, radii, validation_M, f[:, :cluster_size]
    )
    angles, singular = subspace_angles(old, new, rho * ds)

    coarse_residual = steklov_boundary_residuals(
        old, old_gradient, normals, rho, ds, coarse[:cluster_size]
    )
    fine_residual = steklov_boundary_residuals(
        new, new_gradient, normals, rho, ds, fine[:cluster_size]
    )
    drift = np.max(np.abs(coarse[:cluster_size] - fine[:cluster_size]) / fine[:cluster_size])
    gaps = [1 - abs(c0) - r for c0, r in zip(centers, radii)]
    gaps.extend(abs(centers[i] - centers[j]) - radii[i] - radii[j]
                for i in range(len(radii)) for j in range(i))
    failures = []
    if drift > eigenvalue_tolerance:
        failures.append("eigenvalue drift")
    if np.max(angles) > angle_tolerance:
        failures.append("active-subspace drift")
    if np.max(fine_residual) > residual_tolerance:
        failures.append("independent rectangular residual")
    if np.max(fine_residual) > np.max(coarse_residual) * 1.05 + 1e-10:
        failures.append("residual increased with resolution")
    if fine[cluster_size] - fine[cluster_size - 1] <= eigenvalue_tolerance * fine[0]:
        failures.append("cluster not separated from next eigenvalue")
    return {
        "passed": not failures, "failures": failures,
        "relative_eigenvalue_drift": float(drift),
        "principal_angles_radians": angles, "overlap_singular_values": singular,
        "coarse_residuals": coarse_residual, "fine_residuals": fine_residual,
        "coarse_sigmas": coarse, "fine_sigmas": fine,
        "normalized_sigmas": fine * np.sum(rho * ds),
        "cluster_separation": float(fine[cluster_size] - fine[cluster_size - 1]),
        "minimum_hole_radius": float(np.min(radii)) if len(radii) else None,
        "minimum_boundary_gap": float(min(gaps)) if gaps else None,
        "density_dynamic_range": float(np.max(rho) / np.min(rho)),
        "boundary_counts": counts,
    }
