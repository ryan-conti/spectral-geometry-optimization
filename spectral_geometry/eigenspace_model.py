import numpy as np

from .domain import boundary_quadrature
from .harmonic_basis import evaluate_harmonic_eigenspace, harmonic_basis_parameters
from .spectral_utils import (
    steklov_boundary_residuals,
    weighted_trace_orthonormalizer,
)
from .steklov import solve_eigenproblem


class UnseparatedClusterError(ValueError):
    """The selected spectral subspace cuts through an unresolved eigenvalue."""


def eigenspace_derivative_matrices(omega, L=1200, M=24, cluster_size=3, rotation=None, tolerance=1e-3):
    """Bilinear normalized shape/density derivatives at a multiple eigenvalue."""
    model = eigenspace_spectral_model(omega, L, M, cluster_size, rotation)
    sigmas = model["sigmas"]
    if np.ptp(sigmas[:cluster_size]) / np.mean(sigmas[:cluster_size]) > tolerance:
        raise ValueError("Derivative matrices require a resolved, nearly multiple eigenvalue.")
    if sigmas[cluster_size] - sigmas[cluster_size - 1] <= tolerance * sigmas[0]:
        raise ValueError("The active cluster is not separated from the next eigenvalue.")
    return model


def eigenspace_spectral_model(
    omega, L=1200, M=24, cluster_size=3, rotation=None, angular_offset=0.0,
    separation_tolerance=1e-8,
):
    """Projected normalized spectrum and bilinear first variations.

    Lemma 2.8 gives -sigma * integral u_i u_j delta-rho at a crossing.
    Away from a crossing, symmetric mass whitening uses (S H' + H' S)/2.
    Keeping S, rather than replacing it by its mean, retains the branch gaps.
    Shape terms are the polarized Hadamard formulas, not part of Lemma 2.8.
    """
    sigmas, _, coefficients = solve_eigenproblem(
        omega, L, M, cluster_size + 1, True, angular_offset=angular_offset,
    )
    if sigmas[cluster_size] - sigmas[cluster_size - 1] <= separation_tolerance * sigmas[0]:
        raise UnseparatedClusterError(
            "The active cluster is not separated from the next eigenvalue; increase cluster_size."
        )
    points, normals, rho, ds, counts = boundary_quadrature(
        omega, L, angular_offset,
        minimum_per_component=max(4 * M + 4, 4 * len(omega.outer.rho_coeffs)),
    )
    z = points[:, 0] + 1j * points[:, 1]
    centers, radii = harmonic_basis_parameters(omega)
    values, gradients = evaluate_harmonic_eigenspace(z, centers, radii, M, coefficients[:, :cluster_size])
    transform = weighted_trace_orthonormalizer(values, rho * ds)
    if rotation is not None:
        rotation = np.asarray(rotation)
        if rotation.shape != (cluster_size, cluster_size) or not np.allclose(
            rotation.T @ rotation, np.eye(cluster_size), atol=1e-12, rtol=0
        ):
            raise ValueError("The eigenspace rotation must be orthogonal.")
        transform = transform @ rotation
    values = values @ transform
    gradients = np.einsum("pnd,nk->pkd", gradients, transform)
    sigma = transform.T @ np.diag(sigmas[:cluster_size]) @ transform
    length = np.sum(rho * ds)
    center_derivatives = np.zeros((len(radii), 2, cluster_size, cluster_size))
    radius_derivatives = np.zeros((len(radii), cluster_size, cluster_size))
    density_derivatives = []
    offset = 0
    for component, (disk, count) in enumerate(zip([omega.outer] + omega.holes, counts)):
        section = slice(offset, offset + count)
        theta = 2 * np.pi * (np.arange(count) + angular_offset) / count
        u, density, weights = values[section], rho[section], ds[section]
        products = u[:, :, None] * u[:, None, :]
        sigma_products = (products @ sigma + sigma @ products) / 2
        density_jacobian = disk.density_jacobian(theta)
        mass_derivatives = np.einsum("pk,pij,p->kij", density_jacobian, products, weights)
        density_derivatives.append(
            -length * (sigma @ mass_derivatives + mass_derivatives @ sigma) / 2
            + np.einsum("pk,p->k", density_jacobian, weights)[:, None, None] * sigma
        )
        if component:
            tangent = np.column_stack((-np.sin(theta), np.cos(theta)))
            ut = np.einsum("pnd,pd->pn", gradients[section], tangent)
            density_t = _density_tangent(disk, theta)
            un = density[:, None] * (u @ sigma)
            shape = (ut[:, :, None] * ut[:, None, :] - un[:, :, None] * un[:, None, :]
                     + (density / disk.radius)[:, None, None] * sigma_products)
            h = component - 1
            radius_derivatives[h] = -length * np.einsum("pij,p->ij", shape, weights)
            radius_derivatives[h] += sigma * np.sum(density * weights) / disk.radius
            center_derivatives[h, 0] = -length * np.einsum(
                "pij,p->ij",
                shape * np.cos(theta)[:, None, None]
                + (density_t * np.sin(theta))[:, None, None] * sigma_products, weights,
            )
            center_derivatives[h, 1] = -length * np.einsum(
                "pij,p->ij",
                shape * np.sin(theta)[:, None, None]
                - (density_t * np.cos(theta))[:, None, None] * sigma_products, weights,
            )
        offset += count
    matrices = np.concatenate((
        center_derivatives.reshape(-1, cluster_size, cluster_size), radius_derivatives,
        np.concatenate(density_derivatives),
    ))
    residuals = steklov_boundary_residuals(
        values, gradients, normals, rho, ds, sigma
    )
    return {
        "matrices": (matrices + matrices.transpose(0, 2, 1)) / 2,
        "operator": length * sigma, "sigmas": sigmas,
        "normalized_sigmas": sigmas[:cluster_size] * length,
        "coefficients": coefficients[:, :cluster_size] @ transform,
        "normalized_value": float(sigmas[0] * length),
        "cluster_separation": float(sigmas[cluster_size] - sigmas[cluster_size - 1]),
        "omega": omega, "M": M, "counts": counts, "values": values,
        "weights": rho * ds, "residuals": residuals,
        "angular_offset": angular_offset,
    }


def _density_tangent(disk, theta):
    derivative = np.zeros_like(theta)
    for k in range(1, (len(disk.rho_coeffs) + 1) // 2):
        derivative += k * (-disk.rho_coeffs[2*k - 1] * np.sin(k * theta)
                           + disk.rho_coeffs[2*k] * np.cos(k * theta))
    if disk.density_parameterization == "log_fourier":
        derivative *= disk.density(theta)
    return derivative / disk.radius
