import numpy as np
import scipy.linalg as la
from .domain import Omega, boundary_quadrature
from .harmonic_basis import evaluate_harmonic_eigenspace

def steklov_solver_matrices(z: np.ndarray, normals: np.ndarray, centers: np.ndarray, radii: np.ndarray, rho_vals: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Umat, gradients = evaluate_harmonic_eigenspace(z, centers, radii, M)
    Bmat = rho_vals[:, None] * Umat
    Amat = np.einsum("pbd,pd->pb", gradients, normals)
    return Bmat, Amat, Umat

def validate_eigenproblem_inputs(omega: Omega, rho_vals: np.ndarray, L: int, M: int):
    omega.validate_geometry()
    radii = np.array([hole.radius for hole in omega.holes])
    if np.any(rho_vals <= 0):
        raise ValueError("Boundary density must be strictly positive at every sample point.")
    basis_size = 2 * M - 1 + len(radii) * (2 * M + 1)
    if L <= basis_size:
        raise ValueError(f"L={L} must exceed the harmonic basis size {basis_size}.")


def solve_eigenproblem(
    omega: Omega, L: int, M: int, num_eigs: int = 6,
    return_coefficients: bool = False, method="galerkin", angular_offset=0.0,
):
    if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (L, M, num_eigs)):
        raise ValueError("L, M and the number of eigenvalues must be positive integers.")
    if method not in ("galerkin", "collocation"):
        raise ValueError("Choose 'galerkin' or the legacy 'collocation' method.")
    disks = [omega.outer] + omega.holes
    minimum = max(4 * M + 4, 4 * max(len(d.rho_coeffs) for d in disks))
    points, normals, rho_vals, weights, _ = boundary_quadrature(
        omega, L, angular_offset, minimum if method == "galerkin" else 3
    )
    validate_eigenproblem_inputs(omega, rho_vals, L, M)
    z = points[:, 0] + 1j * points[:, 1]
    centers = np.array([h.x + 1j * h.y for h in omega.holes])
    radii = np.array([h.radius for h in omega.holes])

    Bmat, Amat, Umat = steklov_solver_matrices(z, normals, centers, radii, rho_vals, M)
    if method == "collocation":
        sigmas, vecs = la.eig(Bmat.T @ Amat, Bmat.T @ Bmat, right=True)
    else:
        # Green's identity: K_ij = integral u_i d_n u_j ds, H_ij = integral rho u_i u_j ds.
        # QR whitens H without forming a normal equation or a mass-matrix inverse.
        mass_scale = np.sqrt(weights * rho_vals)
        q, r = la.qr(mass_scale[:, None] * Umat, mode="economic")
        singular_values = la.svdvals(r)
        if singular_values[-1] <= np.finfo(float).eps * max(Umat.shape) * singular_values[0]:
            raise la.LinAlgError("The weighted harmonic trace basis is numerically rank deficient.")
        normal_basis = la.solve_triangular(r.T, Amat.T, lower=True).T
        projected = q.T @ (np.sqrt(weights / rho_vals)[:, None] * normal_basis)
        asymmetry = la.norm(projected - projected.T) / la.norm(projected)
        if asymmetry > 1e-5:
            raise la.LinAlgError(
                f"Boundary quadrature is unresolved (Green symmetry defect {asymmetry:.3e}); increase L."
            )
        projected = 0.5 * (projected + projected.T)
        # The first QR vector is the constant; enforce its exact zero energy.
        projected[0, :] = projected[:, 0] = 0.0
        # Remove only the known constant, never discard small physical eigenvalues
        # using an absolute cutoff (which would break density-scale invariance).
        sigmas, nonconstant_vectors = la.eigh(projected[1:, 1:])
        if sigmas[0] <= 0:
            raise la.LinAlgError("The discrete Dirichlet energy is not positive; increase resolution.")
        reduced_vectors = np.vstack((np.zeros(len(sigmas)), nonconstant_vectors))
        vecs = la.solve_triangular(r, reduced_vectors)

    cutoff = 1e-6 if method == "collocation" else 0.0
    valid = (np.abs(np.imag(sigmas)) < 1e-6) & np.isfinite(sigmas) & (np.real(sigmas) > cutoff)
    sigmas = np.real(sigmas[valid])
    vecs = np.real(vecs[:, valid])
    order = np.argsort(sigmas)
    sigmas = sigmas[order][:num_eigs]
    vecs = vecs[:, order][:, :num_eigs]
    if len(sigmas) < num_eigs:
        raise la.LinAlgError(f"Only {len(sigmas)} valid eigenpairs were found; requested {num_eigs}.")

    boundary_eigenfunctions = Umat @ vecs
    if return_coefficients:
        return sigmas, boundary_eigenfunctions, vecs
    return sigmas, boundary_eigenfunctions


def annulus_exact_sigmas(s: float, rho_s: float, rho_1: float, num_eigs: int) -> np.ndarray:
    # k=0 case: the log(r) eigenfunction (multiplicity 1)
    sigmas = [((rho_1 + s*rho_s)/(rho_1*rho_s*s))/-np.log(s)]

    # each (k, sign) eigenvalue has multiplicity 2 (cos and sin eigenfunctions)
    for k in range(1, num_eigs + 1):
        sigmas.extend([annulus_exact_sigma_k(s, rho_s, rho_1, k, 1)] * 2)
        sigmas.extend([annulus_exact_sigma_k(s, rho_s, rho_1, k, -1)] * 2)

    return np.sort(sigmas)[:num_eigs]


def annulus_exact_sigma_k(s: float, rho_s: float, rho_1: float, k: int, sign: int) -> float:
    sigma = (rho_1 + s*rho_s)**2 
    sigma = sigma - 4*rho_1*s*rho_s*(np.tanh(-1*k*np.log(s)))**2
    sigma = np.sqrt(sigma)
    sigma = rho_1 + s*rho_s + sign*sigma
    sigma = sigma / np.tanh(-1*k*np.log(s))
    sigma = k/(2*rho_1*s*rho_s)*sigma

    return sigma
