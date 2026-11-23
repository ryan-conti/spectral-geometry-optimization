import numpy as np
import pytest
from scipy.optimize import check_grad

from spectral_geometry.domain import (
    BoundaryDensityError, Disk, Omega, fix_log_density_gauge, pack_params,
)
from spectral_geometry.examples import initial_example_domain
from spectral_geometry.multiplicity_aware_optimization import (
    domain_constraint_jacobian, domain_constraint_values,
    normalized_eigenvalue_cluster, normalized_eigenvalue_gradient,
    optimize_extremal_steklov,
)
from spectral_geometry.quadrature import interior_quadrature


@pytest.mark.parametrize("b", [2, 3, 7])
def test_initial_example_domain_is_symmetric_and_disjoint(b):
    domain = initial_example_domain(b)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])

    assert len(domain.holes) == b - 1
    assert domain.density_parameterization == "log_fourier"
    np.testing.assert_allclose(radii, radii[0])
    if b == 2:
        np.testing.assert_allclose(centers, 0)
    else:
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 0.45)
        angles = np.unwrap(np.angle(centers[:, 0] + 1j * centers[:, 1]))
        np.testing.assert_allclose(np.diff(angles), 2 * np.pi / (b - 1))
    for index, center in enumerate(centers):
        assert np.linalg.norm(center) + radii[index] < 1
        for other in range(index):
            assert np.linalg.norm(center - centers[other]) > radii[index] + radii[other]


@pytest.mark.parametrize("b", [True, 1, 2.5])
def test_initial_example_domain_rejects_invalid_boundary_count(b):
    with pytest.raises(ValueError, match="integer of at least 2"):
        initial_example_domain(b)


@pytest.mark.parametrize("offset", [0.0, 0.137, 1.0])
def test_exact_hole_clipping_area_and_nodes(b3_domain, offset):
    z, weights = interior_quadrature(b3_domain, 50, 160, offset)
    expected = np.pi * (1 - sum(h.radius**2 for h in b3_domain.holes))
    assert abs(np.sum(weights) - expected) < 1e-8
    assert np.all(weights > 0)
    assert np.all(np.abs(z) < 1)
    for h in b3_domain.holes:
        assert np.all(np.abs(z - complex(h.x, h.y)) > h.radius)


def test_log_density_positive_between_coarse_samples():
    coefficients = np.array([0.0, 0.0, 0.0, 0.0, 1.1])
    disk = Disk(0, 0, 1, coefficients, False, "log_fourier")
    values = disk.density(np.linspace(0, 2 * np.pi, 10001))
    assert np.min(values) >= np.exp(-1.1) - 1e-14
    assert np.max(values) <= np.exp(1.1) + 1e-14
    direct = Disk(0, 0, 1, coefficients + [1, 0, 0, 0, 0], False)
    assert np.min(direct.boundary_rho(4)) > 0
    with pytest.raises(ValueError, match="positive"):
        direct.boundary_rho(10001)


@pytest.mark.parametrize("samples", [8, 128])
def test_fourier_constraints_reject_density_negative_between_samples(samples):
    phase = np.pi / samples
    amplitude = (1 - 2e-6) / np.cos(phase)
    coefficients = np.array([
        [1., -amplitude * np.cos(phase), -amplitude * np.sin(phase)],
        [5., 0., 0.],
    ])
    disk = Disk(0, 0, 1, coefficients[0], False)
    assert np.min(disk.boundary_rho(samples)) > 1e-6
    with pytest.raises(BoundaryDensityError):
        disk.density(np.array([phase]))

    params = pack_params(np.array([[.03, -.02]]), np.array([.2]), coefficients)
    assert np.min(domain_constraint_values(params, 1, 3, samples)) < 0


def test_fourier_density_feasibility_jacobian_matches_finite_differences():
    coefficients = np.array([
        [1., .12, -.15, .02, .01],
        [5., .3, .2, -.12, .14],
    ])
    params = pack_params(np.array([[.03, -.02]]), np.array([.2]), coefficients)
    step = 1e-7
    expected = np.column_stack([
        (domain_constraint_values(params + direction, 1, 5, 16)
         - domain_constraint_values(params - direction, 1, 5, 16)) / (2 * step)
        for direction in step * np.eye(len(params))
    ])
    np.testing.assert_allclose(
        domain_constraint_jacobian(params, 1, 5, 16), expected,
        rtol=2e-7, atol=1e-8,
    )


@pytest.mark.parametrize("mean", [-1000., 1000.])
def test_unrepresentable_log_density_raises_density_error(mean):
    disk = Disk(0, 0, 1, np.array([mean]), False, "log_fourier")
    with pytest.raises(BoundaryDensityError, match="finite and strictly positive"):
        disk.density(np.array([0.]))


def test_log_density_chain_rule_and_gauge():
    coefficients = np.array([0.3, -0.2, 0.1, 0.03, -0.04])
    theta = np.linspace(0, 2 * np.pi, 57, endpoint=False)
    disk = Disk(0, 0, 1, coefficients, False, "log_fourier")
    analytic = disk.density_jacobian(theta)
    for i in range(len(coefficients)):
        step = np.eye(len(coefficients))[i] * 1e-6
        plus = Disk(0, 0, 1, coefficients + step, False, "log_fourier").density(theta)
        minus = Disk(0, 0, 1, coefficients - step, False, "log_fourier").density(theta)
        np.testing.assert_allclose(analytic[:, i], (plus - minus) / 2e-6, rtol=1e-8, atol=1e-9)
    coeff = np.vstack((coefficients, coefficients + [2, 0, 0, 0, 0]))
    gauged = fix_log_density_gauge(coeff)
    assert gauged[0, 0] == 0
    domain = Omega([[0, 0]], [0.2], coeff, "log_fourier")
    normalized = Omega([[0, 0]], [0.2], gauged, "log_fourier")
    a = pack_params(np.array([[0., 0.]]), np.array([.2]), coeff)
    b = pack_params(np.array([[0., 0.]]), np.array([.2]), gauged)
    np.testing.assert_allclose(
        normalized_eigenvalue_cluster(a, 1, 5, 4, 600, 20, "log_fourier"),
        normalized_eigenvalue_cluster(b, 1, 5, 4, 600, 20, "log_fourier"), rtol=1e-10,
    )
    np.testing.assert_allclose(domain.outer.density(theta) / normalized.outer.density(theta),
                               np.exp(coeff[0, 0]))


def test_domain_optimization_parameters_and_normal_alias_round_trip():
    domain = initial_example_domain(3)
    centers, radii, coefficients = domain.optimization_parameters()
    rebuilt = Omega(
        centers,
        radii,
        coefficients,
        domain.density_parameterization,
    )
    rebuilt_centers, rebuilt_radii, rebuilt_coefficients = (
        rebuilt.optimization_parameters()
    )

    np.testing.assert_array_equal(rebuilt_centers, centers)
    np.testing.assert_array_equal(rebuilt_radii, radii)
    np.testing.assert_array_equal(rebuilt_coefficients, coefficients)
    np.testing.assert_array_equal(
        rebuilt.holes[0].boundry_normals(17, 0.2),
        rebuilt.holes[0].boundary_normals(17, 0.2),
    )


@pytest.mark.parametrize("parameterization", ["fourier", "log_fourier"])
def test_normalized_eigenvalue_gradient(parameterization):
    centers = np.array([[-.32, .05], [.28, -.08]])
    radii = np.array([.13, .11])
    coeffs = np.array([[1., 0., 0.], [5., .1, -.05], [5., -.1, .05]])
    if parameterization == "log_fourier":
        coeffs = np.array([[0., .02, -.01], [np.log(5), .02, -.01], [np.log(5), -.02, .01]])
    params = pack_params(centers, radii, coeffs)
    error = check_grad(
        lambda p: normalized_eigenvalue_cluster(p, 2, 3, 1, 600, 18, parameterization)[0],
        lambda p: normalized_eigenvalue_gradient(p, 2, 3, 0, 600, 18, parameterization),
        params,
    )
    assert error < 1e-4


def test_positive_optimizer_wiring_smoke():
    # One iteration checks the gauge, constraints and derivative wiring, not convergence.
    result = optimize_extremal_steklov(
        np.array([[.02, .01]]), np.array([.2]), np.array([[0.], [np.log(2)]]),
        cluster_size=1, L=200, M=8, validation_L=300, validation_M=10,
        density_parameterization="log_fourier", maxiter=1,
    )
    assert result.density_parameterization == "log_fourier"
    assert abs(result.rho_coeffs[0, 0]) < 1e-12
    assert not result.nonsmooth_optimality_verified
    domain = Omega(result.centers, result.radii, result.rho_coeffs, "log_fourier")
    assert min(domain.outer.boundary_rho(1000)) > 0


@pytest.mark.parametrize("centers,radii", [
    ([[0, 0]], [0]), ([[0.9, 0]], [0.2]), ([[0, 0], [0.1, 0]], [.2, .2]),
])
def test_invalid_geometry_rejected(centers, radii):
    with pytest.raises(ValueError):
        Omega(centers, radii, np.ones((len(radii) + 1, 1)))
    params = pack_params(np.array(centers, float), np.array(radii, float), np.ones((len(radii) + 1, 1)))
    assert np.min(domain_constraint_values(params, len(radii), 1)) <= 0
