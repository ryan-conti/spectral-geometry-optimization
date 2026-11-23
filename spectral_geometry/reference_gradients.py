"""Reference simple-eigenvalue derivatives used for checks and examples."""

import numpy as np

from .domain import Omega, boundary_quadrature, fourier_basis, pack_params, unpack_params
from .steklov import solve_eigenproblem


def weighted_boundary_length(radii, rho_coeffs):
    outer_length = 2 * np.pi * rho_coeffs[0, 0]
    hole_lengths = 2 * np.pi * np.sum(radii * rho_coeffs[1:, 0])
    return outer_length + hole_lengths


def grad_weighted_boundary_length_rho(radii, rho_coeffs):
    gradient = np.zeros_like(rho_coeffs)
    gradient[0, 0] = 2 * np.pi
    gradient[1:, 0] = 2 * np.pi * radii
    return gradient


def grad_weighted_boundary_length_radii(rho_coeffs):
    return 2 * np.pi * rho_coeffs[1:, 0]


def eigenvalue_objective_parts(
    params, num_holes, num_rho_coeffs, eig_index, L, M,
):
    centers, radii, rho_coeffs = unpack_params(
        params, num_holes, num_rho_coeffs
    )
    omega = Omega(centers, radii, rho_coeffs)
    sigmas, _ = solve_eigenproblem(omega, L, M, eig_index + 1)
    return (
        sigmas[eig_index],
        weighted_boundary_length(radii, rho_coeffs),
        centers,
        radii,
        rho_coeffs,
    )


def _periodic_theta_derivative(values):
    modes = np.fft.fftfreq(len(values), d=1 / len(values))
    return np.real(np.fft.ifft(1j * modes * np.fft.fft(values)))


def _eigenpair_boundary_data(
    params,
    num_holes,
    num_rho_coeffs,
    eig_index,
    L,
    M,
    density_parameterization="fourier",
):
    centers, radii, rho_coeffs = unpack_params(
        params, num_holes, num_rho_coeffs
    )
    omega = Omega(centers, radii, rho_coeffs, density_parameterization)
    sigmas, eigenfunctions = solve_eigenproblem(
        omega, L, M, eig_index + 1
    )
    sigma = sigmas[eig_index]
    u = eigenfunctions[:, eig_index]

    component_radii = np.concatenate(([1.0], radii))
    minimum = max(4 * M + 4, 4 * num_rho_coeffs)
    _, _, rho, ds, counts = boundary_quadrature(
        omega, L, minimum_per_component=minimum
    )
    u /= np.sqrt(np.sum(rho * u**2 * ds))

    components = []
    start = 0
    for radius, count in zip(component_radii, counts):
        stop = start + count
        theta = np.linspace(0, 2 * np.pi, count, endpoint=False)
        u_component = u[start:stop]
        rho_component = rho[start:stop]
        components.append(
            (
                theta,
                u_component,
                rho_component,
                _periodic_theta_derivative(u_component) / radius,
                _periodic_theta_derivative(rho_component) / radius,
                ds[start:stop],
            )
        )
        start = stop
    return sigma, components


def _rho_basis(theta, num_rho_coeffs):
    return fourier_basis(theta, num_rho_coeffs).T


def grad_sigma_rho(
    params, num_holes, num_rho_coeffs, eig_index, L, M,
):
    sigma, components = _eigenpair_boundary_data(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    gradient = np.zeros((num_holes + 1, num_rho_coeffs))
    for component_index, (theta, u, _, _, _, ds) in enumerate(components):
        gradient[component_index] = -sigma * (
            _rho_basis(theta, num_rho_coeffs) @ (u**2 * ds)
        )
    return gradient


def grad_sigma_centers(
    params, num_holes, num_rho_coeffs, eig_index, L, M,
):
    _, radii, _ = unpack_params(params, num_holes, num_rho_coeffs)
    sigma, components = _eigenpair_boundary_data(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    gradient = np.zeros((num_holes, 2))
    for hole_index, (theta, u, rho, u_t, rho_t, ds) in enumerate(
        components[1:]
    ):
        radius = radii[hole_index]
        shape_term = (
            u_t**2
            - (rho * sigma * u) ** 2
            + (sigma / radius) * rho * u**2
        )
        gradient[hole_index, 0] = -np.sum(
            (
                shape_term * np.cos(theta)
                + sigma * rho_t * u**2 * np.sin(theta)
            )
            * ds
        )
        gradient[hole_index, 1] = -np.sum(
            (
                shape_term * np.sin(theta)
                - sigma * rho_t * u**2 * np.cos(theta)
            )
            * ds
        )
    return gradient


def grad_sigma_radii(
    params, num_holes, num_rho_coeffs, eig_index, L, M,
):
    _, radii, _ = unpack_params(params, num_holes, num_rho_coeffs)
    sigma, components = _eigenpair_boundary_data(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    gradient = np.zeros(num_holes)
    for hole_index, (_, u, rho, u_t, _, ds) in enumerate(components[1:]):
        radius = radii[hole_index]
        shape_term = (
            u_t**2
            - (rho * sigma * u) ** 2
            + (sigma / radius) * rho * u**2
        )
        gradient[hole_index] = -np.sum(shape_term * ds)
    return gradient


def objective(params, num_holes, num_rho_coeffs, eig_index, L, M):
    sigma, boundary_length, *_ = eigenvalue_objective_parts(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    return -(sigma * boundary_length)


def objective_grad(params, num_holes, num_rho_coeffs, eig_index, L, M):
    sigma, boundary_length, centers, radii, rho_coeffs = (
        eigenvalue_objective_parts(
            params, num_holes, num_rho_coeffs, eig_index, L, M
        )
    )
    d_sigma_dc = grad_sigma_centers(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    d_sigma_dr = grad_sigma_radii(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    d_sigma_drho = grad_sigma_rho(
        params, num_holes, num_rho_coeffs, eig_index, L, M
    )
    d_length_dr = grad_weighted_boundary_length_radii(rho_coeffs)
    d_length_drho = grad_weighted_boundary_length_rho(
        radii, rho_coeffs
    )
    return pack_params(
        -boundary_length * d_sigma_dc,
        -(boundary_length * d_sigma_dr + sigma * d_length_dr),
        -(boundary_length * d_sigma_drho + sigma * d_length_drho),
    )


def normalized_eigenvalue_gradient(
    params,
    num_holes,
    num_rho_coeffs,
    eig_index,
    L,
    M,
    density_parameterization="fourier",
):
    centers, radii, rho_coeffs = unpack_params(
        params, num_holes, num_rho_coeffs
    )
    sigma, components = _eigenpair_boundary_data(
        params,
        num_holes,
        num_rho_coeffs,
        eig_index,
        L,
        M,
        density_parameterization,
    )
    d_sigma_dc = np.zeros_like(centers)
    d_sigma_dr = np.zeros_like(radii)
    d_sigma_drho = np.zeros_like(rho_coeffs)
    d_length_drho = np.zeros_like(rho_coeffs)
    d_length_dr = np.zeros_like(radii)
    boundary_length = 0.0

    for component_index, (theta, u, rho, u_t, rho_t, ds) in enumerate(
        components
    ):
        density_basis = _rho_basis(theta, num_rho_coeffs)
        if density_parameterization == "log_fourier":
            density_basis = density_basis * rho[None, :]
        d_sigma_drho[component_index] = -sigma * (
            density_basis @ (u**2 * ds)
        )
        d_length_drho[component_index] = density_basis @ ds
        boundary_length += np.sum(rho * ds)
        if component_index == 0:
            continue
        hole_index = component_index - 1
        radius = radii[hole_index]
        d_length_dr[hole_index] = np.sum(rho * ds) / radius
        shape_term = (
            u_t**2
            - (rho * sigma * u) ** 2
            + (sigma / radius) * rho * u**2
        )
        d_sigma_dr[hole_index] = -np.sum(shape_term * ds)
        d_sigma_dc[hole_index, 0] = -np.sum(
            (
                shape_term * np.cos(theta)
                + sigma * rho_t * u**2 * np.sin(theta)
            )
            * ds
        )
        d_sigma_dc[hole_index, 1] = -np.sum(
            (
                shape_term * np.sin(theta)
                - sigma * rho_t * u**2 * np.cos(theta)
            )
            * ds
        )

    return pack_params(
        boundary_length * d_sigma_dc,
        boundary_length * d_sigma_dr + sigma * d_length_dr,
        boundary_length * d_sigma_drho + sigma * d_length_drho,
    )
