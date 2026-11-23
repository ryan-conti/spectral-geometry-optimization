import numpy as np
import pytest
import scipy.linalg as la

from spectral_geometry.domain import Omega, boundary_quadrature
from spectral_geometry.harmonic_basis import evaluate_harmonic_eigenspace
from spectral_geometry.resolution import validate_resolution
from spectral_geometry.steklov import annulus_exact_sigmas, solve_eigenproblem


def test_raw_harmonic_basis_matches_identity_coefficient_transform():
    z = np.array([.1 + .2j, -.3 + .4j, .7 - .1j])
    centers = np.array([.2 + .1j, -.25 - .15j])
    radii = np.array([.08, .11])
    M = 5
    size = 2 * M - 1 + len(radii) * (2 * M + 1)

    raw_values, raw_gradients = evaluate_harmonic_eigenspace(
        z, centers, radii, M
    )
    transformed_values, transformed_gradients = evaluate_harmonic_eigenspace(
        z, centers, radii, M, np.eye(size)
    )

    np.testing.assert_array_equal(raw_values, transformed_values)
    np.testing.assert_array_equal(raw_gradients, transformed_gradients)


@pytest.mark.parametrize("radius,inner_density", [(0.2, 1.0), (0.09, 11.0), (0.4, 2.0)])
@pytest.mark.parametrize("M", [8, 16, 24])
def test_annulus_exact_spectrum(radius, inner_density, M):
    domain = Omega([[0, 0]], [radius], [[1], [inner_density]])
    values, _ = solve_eigenproblem(domain, 600, M, 10)
    np.testing.assert_allclose(values, annulus_exact_sigmas(radius, inner_density, 1, 10),
                               rtol=1e-10, atol=1e-10)


def test_weighted_orthogonality_and_legacy_agreement(b3_domain):
    values, functions = solve_eigenproblem(b3_domain, 1600, 32, 4)
    _, _, rho, weights, _ = boundary_quadrature(b3_domain, 1600, minimum_per_component=132)
    np.testing.assert_allclose(functions.T @ ((rho * weights)[:, None] * functions),
                               np.eye(4), atol=1e-11)
    legacy, _ = solve_eigenproblem(b3_domain, 1600, 32, 4, method="collocation")
    np.testing.assert_allclose(values, legacy, rtol=1e-9)


def test_catenoid_cluster(catenoid_domain, catenoid):
    assert catenoid.relative_eigenvalue_spread < 1e-11
    assert abs(np.mean(catenoid.sigmas) * 4 * np.pi - 10.47478) < 1e-5
    report = validate_resolution(catenoid_domain, L=800, M=24, validation_L=1601, validation_M=32)
    assert report["passed"], report["failures"]
    assert max(report["fine_residuals"]) < 1e-10


def test_b3_independent_resolution(b3_domain):
    report = validate_resolution(b3_domain, L=1600, M=32, validation_L=2401, validation_M=40)
    assert report["passed"], report["failures"]
    assert report["relative_eigenvalue_drift"] < 1e-10
    assert max(report["principal_angles_radians"]) < 1e-6
    assert report["cluster_separation"] > 0.05
    assert max(report["fine_residuals"]) < 1e-10


def test_reject_undersized_basis_sampling(catenoid_domain):
    with pytest.raises(ValueError, match="basis size"):
        solve_eigenproblem(catenoid_domain, 40, 24)


def test_density_rescaling_preserves_low_physical_eigenvalues(catenoid_domain):
    radius = catenoid_domain.holes[0].radius
    scaled = Omega([[0, 0]], [radius], [[1e9], [1e9 / radius]])
    base, _ = solve_eigenproblem(catenoid_domain, 800, 24, 4)
    values, _ = solve_eigenproblem(scaled, 800, 24, 4)
    np.testing.assert_allclose(values * 1e9, base, rtol=1e-11)


def test_unresolved_near_boundary_hole_is_rejected():
    domain = Omega([[.96, 0]], [.02], [[1], [10]])
    with pytest.raises(la.LinAlgError, match="unresolved"):
        validate_resolution(domain, L=120, M=4, validation_L=241, validation_M=8)
