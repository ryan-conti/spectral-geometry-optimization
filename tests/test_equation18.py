import numpy as np
import pytest
from scipy.linalg import qr
import scipy.linalg as la
from types import SimpleNamespace

from spectral_geometry.domain import Omega
from spectral_geometry.examples import near_extremal_b3_domain
from spectral_geometry.reconstruction_optimization import (
    ExtremalOptimizationOptions, ReconstructionOptions,
    equation_18_residuals, optimize_equation_18,
    optimize_free_boundary_domain, reconstruct_free_boundary_surface,
    reconstruct_free_boundary_surface_with_options,
    sample_equation_18_boundary, sample_equation_18_interior, solve_psd_least_squares,
    symmetric_entries, symmetric_product_rows,
)
from spectral_geometry.surface_validation import compare_equation18_quadrature
from spectral_geometry.surface_validation import validate_surface
from spectral_geometry.plotting import plot_free_boundary_surface


def test_catenoid_reconstruction(catenoid):
    assert catenoid.J < 1e-20
    assert catenoid.boundary_sphere_error < 1e-10
    assert catenoid.full_dimensional
    assert not catenoid.psd_fallback_used


def test_automatic_example_reconstruction_wiring(monkeypatch):
    calls = {}

    def fake_optimize(centers, radii, rho_coeffs, **options):
        calls["optimizer"] = (centers, radii, rho_coeffs, options)
        return SimpleNamespace(
            omega=Omega(
                centers,
                radii,
                rho_coeffs,
                options["density_parameterization"],
            ),
            success=True,
        )

    def fake_reconstruct(omega, **options):
        calls["reconstruction"] = (omega, options)
        return SimpleNamespace()

    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.eigenvalue_optimization.optimize_extremal_steklov_hybrid",
        fake_optimize,
    )
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.reconstruct_free_boundary_surface_from_domain",
        fake_reconstruct,
    )

    result = reconstruct_free_boundary_surface(
        b=3, L=1600, M=32, num_starts=12, random_seed=27
    )

    assert calls["optimizer"][2].shape == (3, 9)
    assert calls["optimizer"][3] == {
        "num_starts": 12,
        "random_seed": 27,
        "center_perturbation": .08,
        "radius_perturbation": .15,
        "density_perturbation": .15,
        "parallel_workers": None,
        "resolution_schedule": None,
        "presolver_maxiter": 5000,
        "presolver_tolerance": 1e-5,
        "handoff_cluster_tolerance": 1e-3,
        "presolver_batch_size": 100,
        "sdp_maxiter": (300, 1000, 5000),
        "density_coefficient_schedule": (9, 13, 17),
        "density_samples": 128,
        "checkpoint_dir": None,
        "resume": True,
        "progress": True,
        "final_stage_restarts": 0,
        "cluster_size": 3,
        "L": 1600,
        "M": 32,
        "density_parameterization": "log_fourier",
    }
    assert calls["reconstruction"][1]["boundary_points"] == 960
    assert calls["reconstruction"][1]["radial_points"] == 70
    assert calls["reconstruction"][1]["angular_points"] == 160
    assert result.initial_omega is not result.omega
    assert result.extremal_optimization.omega is result.omega
    assert result.reconstruction_resolution == {
        "boundary_points": 960,
        "radial_points": 70,
        "angular_points": 160,
    }


def test_typed_optimization_and_reconstruction_apis(monkeypatch):
    domain = near_extremal_b3_domain()
    optimization_calls = {}
    reconstruction_calls = {}

    def fake_optimize(centers, radii, rho_coeffs, **options):
        optimization_calls["options"] = options
        return SimpleNamespace(omega=domain, success=True)

    def fake_reconstruct(omega, **options):
        reconstruction_calls["omega"] = omega
        reconstruction_calls["options"] = options
        return SimpleNamespace()

    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.eigenvalue_optimization.optimize_extremal_steklov_hybrid",
        fake_optimize,
    )
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.reconstruct_free_boundary_surface_from_domain",
        fake_reconstruct,
    )

    result = optimize_free_boundary_domain(
        3,
        initial_omega=domain,
        options=ExtremalOptimizationOptions(
            L=300,
            M=10,
            num_starts=1,
            presolver_maxiter=7,
            presolver_batch_size=5,
            sdp_maxiter=(9,),
            density_coefficient_schedule=(9,),
            progress=False,
        ),
    )
    reconstruction = reconstruct_free_boundary_surface_with_options(
        result.omega,
        ReconstructionOptions(
            L=300,
            M=10,
            boundary_points=240,
            radial_points=30,
            angular_points=80,
        ),
    )

    assert result.success
    assert optimization_calls["options"]["presolver_maxiter"] == 7
    assert optimization_calls["options"]["presolver_batch_size"] == 5
    assert optimization_calls["options"]["sdp_maxiter"] == (9,)
    assert optimization_calls["options"]["density_coefficient_schedule"] == (9,)
    assert reconstruction_calls["omega"] is domain
    assert reconstruction_calls["options"]["boundary_points"] == 240
    assert reconstruction is not None


def test_automatic_reconstruction_accepts_warm_start_and_controls(monkeypatch):
    seed = near_extremal_b3_domain()
    calls = {}

    def fake_optimize(centers, radii, rho_coeffs, **options):
        calls["inputs"] = centers, radii, rho_coeffs
        calls["options"] = options
        return SimpleNamespace(omega=seed, success=True)

    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.eigenvalue_optimization.optimize_extremal_steklov_hybrid",
        fake_optimize,
    )
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.reconstruct_free_boundary_surface_from_domain",
        lambda omega, **options: SimpleNamespace(),
    )

    result = reconstruct_free_boundary_surface(
        b=3,
        L=200,
        M=8,
        initial_omega=seed,
        resolution_schedule=[(200, 8, 401, 14)],
        presolver_maxiter=700,
        presolver_tolerance=2e-6,
        handoff_cluster_tolerance=5e-4,
        presolver_batch_size=50,
        sdp_maxiter=(1000,),
        density_coefficient_schedule=(9,),
        density_samples=256,
        center_perturbation=.03,
        radius_perturbation=.04,
        density_perturbation=.05,
        num_starts=2,
    )

    centers, radii, rho_coeffs = calls["inputs"]
    np.testing.assert_allclose(
        centers, [[hole.x, hole.y] for hole in seed.holes]
    )
    np.testing.assert_allclose(radii, [hole.radius for hole in seed.holes])
    np.testing.assert_allclose(
        rho_coeffs,
        np.vstack(
            [seed.outer.rho_coeffs]
            + [hole.rho_coeffs for hole in seed.holes]
        ),
    )
    assert calls["options"]["density_parameterization"] == "fourier"
    assert calls["options"]["resolution_schedule"] == [(200, 8, 401, 14)]
    assert calls["options"]["presolver_maxiter"] == 700
    assert calls["options"]["presolver_tolerance"] == 2e-6
    assert calls["options"]["handoff_cluster_tolerance"] == 5e-4
    assert calls["options"]["presolver_batch_size"] == 50
    assert calls["options"]["sdp_maxiter"] == (1000,)
    assert calls["options"]["density_coefficient_schedule"] == (9,)
    assert calls["options"]["density_samples"] == 256
    assert calls["options"]["center_perturbation"] == .03
    assert calls["options"]["radius_perturbation"] == .04
    assert calls["options"]["density_perturbation"] == .05
    assert result.initial_omega is seed


def test_automatic_reconstruction_rejects_mismatched_warm_start():
    with pytest.raises(ValueError, match="exactly b boundary components"):
        reconstruct_free_boundary_surface(
            b=4, initial_omega=near_extremal_b3_domain()
        )


def test_automatic_reconstruction_rejects_unverified_optimizer(monkeypatch):
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.eigenvalue_optimization.optimize_extremal_steklov_hybrid",
        lambda *args, **kwargs: SimpleNamespace(success=False, message="Step too small"),
    )
    with pytest.raises(RuntimeError, match="did not converge: Step too small"):
        reconstruct_free_boundary_surface(b=3)


def test_automatic_reconstruction_validates_density_coefficient_count():
    with pytest.raises(ValueError, match="num_density_coeffs must be a positive integer"):
        reconstruct_free_boundary_surface(b=3, num_density_coeffs=0)


def test_automatic_reconstruction_can_select_sdp_only_backend(monkeypatch):
    calls = {}

    def fake_optimize(centers, radii, rho_coeffs, **options):
        calls["options"] = options
        return SimpleNamespace(
            omega=Omega(centers, radii, rho_coeffs, "log_fourier"),
            success=True,
        )

    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.multiplicity_aware_optimization.optimize_extremal_steklov_multistart",
        fake_optimize,
    )
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.reconstruct_free_boundary_surface_from_domain",
        lambda omega, **options: SimpleNamespace(),
    )

    result = reconstruct_free_boundary_surface(
        b=3, L=200, M=8, optimizer="sdp", num_starts=2
    )

    assert calls["options"]["num_starts"] == 2
    assert calls["options"]["maxiter"] == 5000
    assert result.extremal_optimization.success


def test_automatic_reconstruction_rejects_unknown_optimizer():
    with pytest.raises(ValueError, match="optimizer must be"):
        reconstruct_free_boundary_surface(
            b=3, optimizer="unknown", num_starts=1
        )


def test_automatic_reconstruction_can_select_discovery_backend(monkeypatch):
    calls = {}

    def fake_discover(num_holes, **options):
        calls["num_holes"] = num_holes
        calls["options"] = options
        return SimpleNamespace(
            omega=Omega(
                np.array([[-.3, 0.], [.3, 0.]]),
                np.array([.1, .1]),
                np.array([[0.], [2.3], [2.3]]),
                "log_fourier",
            ),
            success=True,
        )

    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.eigenvalue_optimization.discover_extremal_steklov_hybrid",
        fake_discover,
    )
    monkeypatch.setattr(
        "spectral_geometry.reconstruction_optimization.reconstruct_free_boundary_surface_from_domain",
        lambda omega, **options: SimpleNamespace(),
    )

    result = reconstruct_free_boundary_surface(
        b=3, L=200, M=8, optimizer="discovery", num_candidates=6, top_k=2
    )

    assert calls["num_holes"] == 2
    assert calls["options"]["num_candidates"] == 6
    assert calls["options"]["top_k"] == 2
    assert calls["options"]["num_density_coeffs"] == 9
    assert calls["options"]["presolver_maxiter"] == 5000
    assert calls["options"]["sdp_maxiter"] == (300, 1000, 5000)
    assert calls["options"]["density_coefficient_schedule"] == (9,)
    assert calls["options"]["density_parameterization"] == "log_fourier"
    assert result.extremal_optimization.success


def test_discovery_optimizer_rejects_initial_omega():
    with pytest.raises(ValueError, match="does not accept initial_omega"):
        reconstruct_free_boundary_surface(
            b=3,
            optimizer="discovery",
            initial_omega=near_extremal_b3_domain(),
        )


def test_surface_plot_uses_unit_axis_limits(catenoid_domain, catenoid, monkeypatch):
    monkeypatch.setattr("spectral_geometry.plotting.plt.show", lambda: None)
    figure, axis = plot_free_boundary_surface(
        catenoid_domain, catenoid, "Critical catenoid", num_radial=10, num_angular=20
    )

    assert axis.get_xlim() == pytest.approx((-1, 1))
    assert axis.get_ylim() == pytest.approx((-1, 1))
    assert axis.get_zlim() == pytest.approx((-1, 1))
    figure.clear()


def test_b3_frozen_regression(b3):
    np.testing.assert_allclose(b3.sigmas, [0.6535430633129528, 0.6535547801342781, 0.6536505754056224],
                               rtol=1e-10)
    assert b3.relative_eigenvalue_spread < 1.7e-4
    # Exact hole clipping corrects the old midpoint-grid objective (~0.06901186).
    assert abs(b3.J - 0.069515614) < 5e-7
    assert 0.08 < b3.boundary_sphere_error < 0.092
    assert min(b3.metric_eigenvalues) > 2.6
    assert max(b3.metric_eigenvalues) < 7.5


def test_basis_rotation_and_nonlinear_objective(b3_domain, b3):
    v, weights = sample_equation_18_boundary(b3_domain, b3.coefficients, b3.M, 960)
    dr, dt, area = sample_equation_18_interior(b3_domain, b3.coefficients, b3.M, 70, 160)
    rotation, _ = qr(np.random.default_rng(7).normal(size=(3, 3)))
    rotated = optimize_equation_18(v @ rotation, dr @ rotation, dt @ rotation, weights, area)
    np.testing.assert_allclose(rotated.metric, rotation.T @ b3.metric @ rotation, atol=1e-10)
    assert abs(rotated.J - b3.J) < 1e-11
    residuals = equation_18_residuals(b3.matrix.ravel(), v, dr, dt, weights, area)
    assert abs(residuals @ residuals - b3.J) < 1e-13
    matrix = np.random.default_rng(11).normal(size=(3, 3))
    metric = matrix @ matrix.T
    boundary_scale = .5 * np.sqrt(weights)
    design = np.vstack((
        boundary_scale[:, None] * symmetric_product_rows(v),
        np.sqrt(area)[:, None] * (symmetric_product_rows(dr) - symmetric_product_rows(dt)),
        np.sqrt(area)[:, None] * symmetric_product_rows(dr, dt),
    ))
    target = np.concatenate((boundary_scale, np.zeros(2 * len(area))))
    linear = design @ symmetric_entries(metric) - target
    nonlinear = equation_18_residuals(matrix.ravel(), v, dr, dt, weights, area)
    np.testing.assert_allclose(linear, nonlinear, rtol=1e-10, atol=1e-12)


def test_invalid_constant_density_b3_is_rejected():
    domain = Omega([[-0.34, 0.08], [0.31, -0.12]], [0.17, 0.14], np.ones((3, 1)))
    with pytest.raises(ValueError, match="multiple eigenspace"):
        reconstruct_free_boundary_surface(domain, L=800, M=20)


def test_quadrature_refinement(b3_domain, b3):
    report = compare_equation18_quadrature(b3_domain, b3)
    assert report["relative_metric_change"] < 1e-6
    assert report["objective_change"] < 5e-7


def test_rotating_quadrature_does_not_change_fit(b3_domain, b3):
    boundary, weights = sample_equation_18_boundary(
        b3_domain, b3.coefficients, b3.M, 960, angular_offset=.31
    )
    dr, dt, area = sample_equation_18_interior(
        b3_domain, b3.coefficients, b3.M, 70, 160, angular_offset=.4
    )
    rotated = optimize_equation_18(boundary, dr, dt, weights, area)
    assert np.linalg.norm(rotated.metric - b3.metric) / np.linalg.norm(b3.metric) < 1e-6
    assert abs(rotated.J - b3.J) < 1e-6


def test_psd_solve_has_convex_certificate_not_eigenvalue_clipping():
    design = np.diag([1.0, 3.0, 1.0])
    target = design @ np.array([-1.0, 1.0, 1.0])
    metric, gap, _ = solve_psd_least_squares(design, target, 2, tolerance=1e-12)
    assert gap <= 1e-12
    assert np.linalg.eigvalsh(metric)[0] > -1e-12
    unconstrained = np.array([[-1.0, 1.0], [1.0, 1.0]])
    values, vectors = np.linalg.eigh(unconstrained)
    clipped = (vectors * np.maximum(values, 0)) @ vectors.T
    entries = lambda q: np.array([q[0, 0], q[1, 1], q[0, 1]])
    objective = lambda q: np.linalg.norm(design @ entries(q) - target)**2
    assert objective(metric) < objective(clipped) - 0.01


def test_psd_fallback_reports_rank_and_activation():
    values = np.ones((3, 1))
    dr = np.ones((2, 1))
    dt = np.zeros((2, 1))
    # A feasible least-squares solution must not invoke the fallback.
    result = optimize_equation_18(values, dr, dt, np.ones(3), np.ones(2), psd_fallback=True)
    assert not result.psd_fallback_used
    # A positive floor can exclude the unconstrained minimizer.
    result = optimize_equation_18(values, dr, dt, np.ones(3), np.ones(2),
                                  psd_fallback=True, psd_floor=2)
    assert result.psd_fallback_used
    assert result.psd_constraint_active
    assert result.metric[0, 0] >= 2 - 1e-12
    assert result.convex_objective_gap_bound <= 1e-10


def test_indefinite_metric_uses_fallback_and_is_not_presented_as_surface(catenoid_domain):
    rng = np.random.default_rng(0)
    boundary, dr, dt = rng.normal(size=(5, 3)), rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    with pytest.raises(la.LinAlgError, match="positive-definite"):
        optimize_equation_18(boundary, dr, dt, np.ones(5), np.ones(4))
    result = optimize_equation_18(boundary, dr, dt, np.ones(5), np.ones(4), psd_fallback=True)
    assert result.psd_fallback_used
    assert result.psd_constraint_active
    assert result.map_rank == 2
    assert not result.full_dimensional
    assert result.convex_objective_gap_bound <= 1e-10
    with pytest.raises(ValueError, match="rank-deficient"):
        validate_surface(catenoid_domain, result)
    with pytest.raises(ValueError, match="rank-deficient"):
        plot_free_boundary_surface(catenoid_domain, result, "Must not be plotted")


def test_psd_failure_is_explicit():
    with pytest.raises(RuntimeError, match="objective-gap"):
        solve_psd_least_squares(np.diag([1., 3., 1.]), np.array([-1., 3., 1.]),
                               2, tolerance=1e-30, maxiter=1)


def test_psd_certificate_against_known_exact_solution():
    design = np.diag([1., 1., np.sqrt(2)])
    target = design @ np.array([-1., 1., 1.])
    q, bound, _ = solve_psd_least_squares(design, target, 2, tolerance=1e-12)
    original = np.array([[-1., 1.], [1., 1.]])
    values, vectors = np.linalg.eigh(original)
    exact = (vectors * np.maximum(values, 0)) @ vectors.T
    np.testing.assert_allclose(q, exact, atol=1e-12)
    assert bound <= 1e-12


@pytest.mark.parametrize("floor,tolerance", [(-1., 1e-10), (np.nan, 1e-10), (0., 0.)])
def test_invalid_psd_options_rejected(floor, tolerance):
    with pytest.raises(ValueError, match="PSD floor"):
        solve_psd_least_squares(np.eye(3), np.ones(3), 2, floor=floor, tolerance=tolerance)
