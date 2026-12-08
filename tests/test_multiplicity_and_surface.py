import numpy as np
import pytest
import cvxpy as cp
from scipy.linalg import qr
from scipy.optimize import OptimizeResult

from spectral_geometry import multiplicity_aware_optimization
from spectral_geometry.domain import BoundaryDensityError, Omega, pack_params
from spectral_geometry.multiplicity_aware_optimization import (
    domain_constraint_values, normalized_eigenvalue_cluster, optimize_extremal_steklov,
    optimize_extremal_steklov_multistart, spectral_ascent_step,
)
from spectral_geometry.harmonic_basis import evaluate_harmonic_eigenspace, harmonic_basis_parameters
from spectral_geometry.eigenspace_model import (
    UnseparatedClusterError, eigenspace_derivative_matrices, eigenspace_spectral_model,
)
from spectral_geometry.resolution import subspace_angles
from spectral_geometry.spectral_utils import weighted_trace_orthonormalizer
from spectral_geometry.surface_validation import validate_surface


def test_notebook_reference_gradient_imports():
    from spectral_geometry import reference_gradients
    from spectral_geometry.multiplicity_aware_optimization import (
        _periodic_theta_derivative,
        _eigenpair_boundary_data,
        _rho_basis,
        grad_sigma_rho,
        grad_sigma_centers,
        grad_sigma_radii,
    )

    for function in (
        _periodic_theta_derivative, _eigenpair_boundary_data, _rho_basis,
        grad_sigma_rho, grad_sigma_centers, grad_sigma_radii,
    ):
        assert function is getattr(reference_gradients, function.__name__)


def test_cluster_bilinear_derivatives_are_rotation_covariant(catenoid_domain):
    base = eigenspace_derivative_matrices(catenoid_domain, L=800, M=24)
    rotation, _ = qr(np.random.default_rng(19).normal(size=(3, 3)))
    rotated = eigenspace_derivative_matrices(catenoid_domain, L=800, M=24, rotation=rotation)
    expected = np.einsum("ai,pab,bj->pij", rotation, base["matrices"], rotation)
    np.testing.assert_allclose(rotated["matrices"], expected, atol=1e-9)
    direction = np.random.default_rng(31).normal(size=len(base["matrices"]))
    np.testing.assert_allclose(
        np.linalg.eigvalsh(np.einsum("p,pij->ij", direction, base["matrices"])),
        np.linalg.eigvalsh(np.einsum("p,pij->ij", direction, rotated["matrices"])), atol=1e-9,
    )


def test_directional_splittings_include_off_diagonal_terms(catenoid_domain):
    s = catenoid_domain.holes[0].radius
    coeffs = np.array([[0., 0., 0., 0., 0.], [np.log(1 / s), 0., 0., 0., 0.]])
    domain = Omega([[0, 0]], [s], coeffs, "log_fourier")
    derivative = eigenspace_derivative_matrices(domain, L=800, M=24)
    params = pack_params(np.array([[0., 0.]]), np.array([s]), coeffs)
    direction = np.zeros_like(params)
    # Translation and first density modes couple the radial and angular eigenfunctions.
    direction[0] = .1
    direction[4] = .2
    direction[5] = -.3
    direction[9] = -.1
    predicted = np.linalg.eigvalsh(np.einsum("p,pij->ij", direction, derivative["matrices"]))
    step = 1e-6
    shifted = normalized_eigenvalue_cluster(params + step * direction, 1, 5, 3, 1200, 28, "log_fourier")
    observed = (shifted - derivative["normalized_value"]) / step
    np.testing.assert_allclose(observed, predicted, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("parameterization", ["fourier", "log_fourier"])
def test_lemma28_density_splitting_in_both_directions(catenoid_domain, parameterization):
    s = catenoid_domain.holes[0].radius
    means = [1., 1 / s] if parameterization == "fourier" else [0., np.log(1 / s)]
    coeffs = np.zeros((2, 5))
    coeffs[:, 0] = means
    domain = Omega([[0, 0]], [s], coeffs, parameterization)
    model = eigenspace_spectral_model(domain, L=400, M=12)
    params = pack_params(np.zeros((1, 2)), np.array([s]), coeffs)
    direction = np.zeros_like(params)
    direction[[4, 5, 6, 9]] = [.3, -.2, .4, .1]
    splitting = np.einsum("p,pij->ij", direction, model["matrices"])
    assert np.linalg.norm(splitting - np.diag(np.diag(splitting))) > .1
    for sign in (-1, 1):
        observed = normalized_eigenvalue_cluster(
            params + sign * 1e-6 * direction, 1, 5, 3, 500, 14, parameterization,
        )
        predicted = np.linalg.eigvalsh(model["operator"] + sign * 1e-6 * splitting)
        np.testing.assert_allclose(observed, predicted, atol=2e-10, rtol=0)


def test_split_cluster_model_preserves_spectrum_and_simple_derivatives():
    centers = np.array([[-.32, .05], [.28, -.08]])
    radii = np.array([.13, .11])
    coeffs = np.array([[0., .02, -.01], [np.log(5), .02, -.01], [np.log(5), -.02, .01]])
    domain = Omega(centers, radii, coeffs, "log_fourier")
    model = eigenspace_spectral_model(domain, L=600, M=18)
    params = pack_params(centers, radii, coeffs)
    np.testing.assert_allclose(np.linalg.eigvalsh(model["operator"]), model["normalized_sigmas"])
    direction = np.random.default_rng(42).normal(size=len(params))
    step = 1e-6
    plus = normalized_eigenvalue_cluster(params + step * direction, 2, 3, 3, 600, 18, "log_fourier")
    minus = normalized_eigenvalue_cluster(params - step * direction, 2, 3, 3, 600, 18, "log_fourier")
    predicted = np.einsum("p,pii->i", direction, model["matrices"])
    np.testing.assert_allclose((plus - minus) / (2 * step), predicted, rtol=2e-5, atol=2e-5)
    rotation, _ = qr(np.random.default_rng(4).normal(size=(3, 3)))
    rotated = eigenspace_spectral_model(domain, L=600, M=18, rotation=rotation)
    np.testing.assert_allclose(rotated["operator"], rotation.T @ model["operator"] @ rotation, atol=1e-10)
    np.testing.assert_allclose(
        rotated["matrices"], np.einsum("ai,pab,bj->pij", rotation, model["matrices"], rotation),
        atol=1e-9,
    )


def test_spectral_step_cannot_miss_off_diagonal_descent():
    # Diagonals suggest slope +1, but the true minimum has slope -1 for d > 0.
    matrices = np.array([[[1., 2.], [2., 1.]]])
    result = spectral_ascent_step(
        [np.zeros((2, 2))], [matrices], np.array([-.2]), np.array([.2]),
    )
    np.testing.assert_allclose(result.step, 0, atol=1e-8)
    assert result.optimality < 1e-5
    assert result.gap < 1e-9


def test_spectral_step_keeps_split_gaps_and_is_rotation_invariant():
    operator = np.diag([0., .1, 2.])
    matrices = np.array([np.diag([1., -1., 0.]), [[0, 1, 0], [1, 0, 0], [0, 0, 0]]])
    rotation, _ = qr(np.random.default_rng(8).normal(size=(3, 3)))
    first = spectral_ascent_step([operator], [matrices], [-.2, -.2], [.2, .2])
    second = spectral_ascent_step(
        [rotation.T @ operator @ rotation],
        [np.einsum("ai,pab,bj->pij", rotation, matrices, rotation)], [-.2, -.2], [.2, .2],
    )
    np.testing.assert_allclose(first.step, [.05, 0], atol=2e-6)
    np.testing.assert_allclose(first.step, second.step, atol=2e-6)
    assert first.gap < 1e-9
    assert first.optimality > .1


def test_spectral_step_respects_all_resolutions_and_feasibility():
    result = spectral_ascent_step(
        [np.array([[0.]]), np.array([[.1]])],
        [np.array([[[1.]]]), np.array([[[-1.]]])],
        [-.2], [.2], constraint_values=np.array([.02]), constraint_jacobian=np.array([[-1.]]),
    )
    np.testing.assert_allclose(result.step, [.02], atol=1e-8)
    assert result.gap < 1e-9


def test_spectral_step_uses_dimensionless_parameter_scales():
    result = spectral_ascent_step(
        [np.array([[0.]])],
        [np.array([[[1.]]])],
        [-.2],
        [.2],
        parameter_scales=[.1],
    )

    np.testing.assert_allclose(result.step, [.01], atol=1e-8)
    assert result.gap < 1e-9


def test_spectral_step_certifies_small_gain_without_relaxing_tolerance():
    scale = 1e-8
    result = spectral_ascent_step(
        [scale * np.diag([0., .1, 2.])],
        [np.array([np.diag([1., -1., 0.]), [[0, 1, 0], [1, 0, 0], [0, 0, 0]]])],
        np.full(2, -.2 * scale), np.full(2, .2 * scale),
        tolerance=1e-10, maxiter=200,
    )
    np.testing.assert_allclose(result.step, [.05 * scale, 0.], atol=1e-14, rtol=0)
    assert result.gap <= 1e-10
    np.testing.assert_allclose(result.predicted_value, .05 * scale, atol=1e-14)


@pytest.mark.parametrize("units", [1e-8, 1e8])
def test_spectral_step_certificate_is_independent_of_constraint_units(units):
    result = spectral_ascent_step(
        [np.array([[0.]])], [np.array([[[1.]]])], [-.2], [.2],
        constraint_values=units * np.array([.02]),
        constraint_jacobian=units * np.array([[-1.]]),
        tolerance=1e-10, maxiter=200,
    )
    np.testing.assert_allclose(result.step, [.02], atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.upper_gain, .02 - .5 * .02**2, atol=1e-10)
    assert result.gap <= 1e-10


def test_incomplete_spectral_subproblem_fails_explicitly():
    with pytest.raises(
        multiplicity_aware_optimization.SpectralSubproblemError,
        match="spectral subproblem",
    ):
        spectral_ascent_step(
            [np.zeros((2, 2))], [np.array([[[1., 2.], [2., 1.]]])],
            [-.2], [.2], maxiter=1,
        )


@pytest.mark.parametrize("gap", [2e-7, 4e-6])
def test_optimizer_can_progress_from_uncertified_subproblem(
    monkeypatch, gap,
):
    from spectral_geometry import multiplicity_aware_optimization as optimizer

    solve = optimizer.spectral_ascent_step
    calls = 0

    def fail_first_certificate(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = solve(*args, **kwargs)
        if calls == 1:
            result.gap = gap
            raise optimizer.SpectralSubproblemError(
                "narrow certificate miss",
                best_result=result,
                tolerance=1e-7,
            )
        return result

    monkeypatch.setattr(optimizer, "spectral_ascent_step", fail_first_certificate)
    result = optimize_extremal_steklov(
        np.array([[.02, .01]]),
        np.array([.2]),
        np.array([[0.], [np.log(2)]]),
        cluster_size=1,
        L=120,
        M=5,
        validation_L=241,
        validation_M=8,
        density_parameterization="log_fourier",
        maxiter=2,
    )

    assert "uncertified_progress_step" in result.history[0]
    assert result.history[0]["optimality"] == np.inf
    assert result.history[-1]["normalized_value"] >= result.history[0]["normalized_value"]


def test_optimizer_stops_cleanly_when_subproblem_has_no_solution(monkeypatch):
    from spectral_geometry import multiplicity_aware_optimization as optimizer

    def fail(*args, **kwargs):
        raise optimizer.SpectralSubproblemError("all conic solvers failed")

    monkeypatch.setattr(optimizer, "spectral_ascent_step", fail)
    result = optimize_extremal_steklov(
        np.array([[.02, .01]]),
        np.array([.2]),
        np.array([[0.], [np.log(2)]]),
        cluster_size=1,
        L=120,
        M=5,
        validation_L=241,
        validation_M=8,
        density_parameterization="log_fourier",
        maxiter=2,
    )

    assert not result.success
    assert "all conic solvers failed" in result.message
    assert result.spectral_model_gap == np.inf


@pytest.mark.parametrize("active_constraint", [False, True])
def test_spectral_step_certificate_tolerates_inactive_inequality_dual_noise(
    monkeypatch, active_constraint,
):
    solve = cp.Problem.solve

    def noisy_inactive_multiplier(problem, **options):
        value = solve(problem, **options)
        constraint = problem.constraints[-1]
        weights = constraint.dual_value.copy()
        weights[-1] = 1e-5
        constraint.save_dual_value(weights)
        return value

    monkeypatch.setattr(cp.Problem, "solve", noisy_inactive_multiplier)
    values = np.array([.02, 1.] if active_constraint else [1.])
    result = spectral_ascent_step(
        [np.array([[0.]])], [np.array([[[1.]]])], [-.2], [.2],
        constraint_values=values, constraint_jacobian=-np.ones((len(values), 1)),
    )
    expected_step = .02 if active_constraint else .2
    np.testing.assert_allclose(result.step, [expected_step], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        result.upper_gain, expected_step - .5 * expected_step**2, atol=1e-10,
    )
    assert result.gap <= 1e-7


def test_spectral_solver_failure_is_reported_before_retry(monkeypatch):
    solve = cp.Problem.solve

    def fail_clarabel(problem, **options):
        if options["solver"] == cp.CLARABEL:
            raise cp.error.SolverError("deliberate test failure")
        return solve(problem, **options)

    monkeypatch.setattr(cp.Problem, "solve", fail_clarabel)
    with pytest.warns(RuntimeWarning, match="deliberate test failure; retrying with SCS"):
        result = spectral_ascent_step([np.zeros((1, 1))], [np.ones((1, 1, 1))], [-.2], [.2])
    assert result.solver == cp.SCS
    np.testing.assert_allclose(result.step, [.2], atol=1e-8)
    assert result.gap < 1e-8


def test_spectral_certificate_failure_retries_equivalent_step_scaling(monkeypatch):
    solve = cp.Problem.solve
    solvers = []

    def inaccurate_first_dual(problem, **options):
        solvers.append(options["solver"])
        value = solve(problem, **options)
        if len(solvers) == 1:
            problem.constraints[2].save_dual_value(.5 * np.eye(2))
        return value

    monkeypatch.setattr(cp.Problem, "solve", inaccurate_first_dual)
    with pytest.warns(RuntimeWarning, match="retrying with parameter-wise step scaling"):
        result = spectral_ascent_step(
            [np.diag([0., 1.])], [np.array([np.diag([1., 0.])])],
            [-.2], [.2],
        )
    assert solvers == [cp.CLARABEL, cp.CLARABEL]
    np.testing.assert_allclose(result.step, [.2], atol=1e-9, rtol=0)
    assert result.gap <= 1e-7


def test_narrow_progress_step_skips_expensive_scs_away_from_stationarity(
    monkeypatch,
):
    solve = cp.Problem.solve
    solvers = []

    def inaccurate_clarabel_dual(problem, **options):
        solvers.append(options["solver"])
        value = solve(problem, **options)
        if options["solver"] == cp.CLARABEL:
            problem.constraints[2].save_dual_value(
                np.diag([1 - 5e-7, 5e-7])
            )
        return value

    monkeypatch.setattr(cp.Problem, "solve", inaccurate_clarabel_dual)
    with (
        pytest.warns(RuntimeWarning, match="without an SCS retry"),
        pytest.raises(
            multiplicity_aware_optimization.SpectralSubproblemError
        ) as raised,
    ):
        spectral_ascent_step(
            [np.diag([0., 1.])],
            [np.array([np.diag([1., 0.])])],
            [-.2],
            [.2],
            progress_optimality_tolerance=1e-5,
        )

    assert solvers == [cp.CLARABEL, cp.CLARABEL]
    assert raised.value.progress_result() is not None


def test_cluster_must_not_truncate_a_multiple_eigenvalue(catenoid_domain):
    with pytest.raises(UnseparatedClusterError, match="increase cluster_size"):
        eigenspace_spectral_model(catenoid_domain, L=300, M=10, cluster_size=2)


def test_optimizer_certifies_exact_cluster_and_ignores_starting_basis(catenoid_domain):
    s = catenoid_domain.holes[0].radius
    kwargs = dict(
        initial_centers=np.zeros((1, 2)), initial_radii=np.array([s]),
        initial_rho_coeffs=np.array([[0.], [np.log(1 / s)]]),
        L=400, M=12, validation_L=601, validation_M=16,
        density_parameterization="log_fourier", maxiter=3,
    )
    first = optimize_extremal_steklov(**kwargs)
    rotation, _ = qr(np.random.default_rng(27).normal(size=(3, 3)))
    second = optimize_extremal_steklov(**kwargs, eigenspace_rotation=rotation)
    assert first.success, first.message
    assert first.multiplicity_aware and first.nonsmooth_optimality_verified
    assert first.optimality < 1e-5
    assert first.resolution_validation["passed"]
    assert first.cluster_relative_spread < 1e-6
    np.testing.assert_allclose(first.x, second.x, atol=1e-7)
    np.testing.assert_allclose(first.normalized_sigmas, 4 * np.pi / 1.199678640257734, atol=1e-8)


def test_optimizer_improves_split_cluster_and_tracks_subspace(catenoid_domain):
    s = catenoid_domain.holes[0].radius
    kwargs = dict(
        initial_centers=np.array([[.001, -.001]]), initial_radii=np.array([s * 1.002]),
        initial_rho_coeffs=np.array([[0.], [np.log(1 / s)]]),
        L=300, M=10, validation_L=401, validation_M=12,
        density_parameterization="log_fourier", maxiter=2,
    )
    first = optimize_extremal_steklov(**kwargs)
    rotation, _ = qr(np.random.default_rng(13).normal(size=(3, 3)))
    second = optimize_extremal_steklov(**kwargs, eigenspace_rotation=rotation)
    assert first.multiplicity_aware
    assert first.history[-1]["normalized_value"] > first.history[0]["normalized_value"]
    assert "principal_angles_radians" in first.history[-1]
    assert max(first.history[-1]["principal_angles_radians"]) < .1
    np.testing.assert_allclose(first.x, second.x, atol=5e-6)
    assert not first.success
    assert not first.nonsmooth_optimality_verified


def test_split_cluster_converges_with_independent_validation(catenoid_domain):
    s = catenoid_domain.holes[0].radius
    result = optimize_extremal_steklov(
        np.array([[.001, -.001]]), np.array([s * 1.002]), np.array([[0.], [np.log(1 / s)]]),
        L=500, M=14, validation_L=701, validation_M=18, maxiter=30,
        density_parameterization="log_fourier",
    )
    assert result.success, result.message
    assert result.nonsmooth_optimality_verified
    assert result.optimality < 1e-5
    assert result.cluster_relative_spread < 1e-6
    assert result.resolution_validation["passed"]
    np.testing.assert_allclose(result.normalized_sigmas, 4 * np.pi / 1.199678640257734, atol=1e-7)
    values = [entry["normalized_value"] for entry in result.history]
    assert np.min(np.diff(values)) >= -1e-12


def test_spectral_optimizer_backtracks_on_invalid_density(monkeypatch):
    from spectral_geometry import multiplicity_aware_optimization

    original = multiplicity_aware_optimization.eigenspace_spectral_model
    original_step = multiplicity_aware_optimization.spectral_ascent_step
    evaluations = 0
    step_solves = 0

    def reject_first_trial(*args, **kwargs):
        nonlocal evaluations
        evaluations += 1
        if evaluations == 3:
            raise BoundaryDensityError("invalid trial density")
        return original(*args, **kwargs)

    monkeypatch.setattr(
        multiplicity_aware_optimization, "eigenspace_spectral_model",
        reject_first_trial,
    )

    def count_step_solves(*args, **kwargs):
        nonlocal step_solves
        step_solves += 1
        return original_step(*args, **kwargs)

    monkeypatch.setattr(
        multiplicity_aware_optimization,
        "spectral_ascent_step",
        count_step_solves,
    )
    result = optimize_extremal_steklov(
        np.array([[.02, .01]]), np.array([.2]), np.array([[0.], [np.log(2)]]),
        cluster_size=1, L=100, M=5, validation_L=201, validation_M=8,
        density_parameterization="log_fourier", maxiter=1,
    )
    assert result.history[0]["rejected_density"] == "invalid trial density"
    assert step_solves == 2
    assert result.minimum_constraint >= 0


def test_small_steps_do_not_certify_optimality(monkeypatch):
    def stalled_step(operators, derivatives, lower, upper, *args, **kwargs):
        baseline = min(np.linalg.eigvalsh(operator)[0] for operator in operators)
        return OptimizeResult(
            step=np.zeros(len(lower)), predicted_value=baseline + 1,
            optimality=1., gap=0.,
        )

    monkeypatch.setattr(
        "spectral_geometry.multiplicity_aware_optimization.spectral_ascent_step",
        stalled_step,
    )
    result = optimize_extremal_steklov(
        np.array([[.02, .01]]), np.array([.2]), np.array([[0.], [np.log(2)]]),
        cluster_size=1, L=200, M=8, validation_L=301, validation_M=10,
        density_parameterization="log_fourier", maxiter=1,
    )
    assert not result.success and not result.nonsmooth_optimality_verified
    assert result.optimality == 1
    assert "rejected or too small" in result.message


@pytest.mark.parametrize("num_holes", [3, 4, 5])
def test_structured_candidates_are_feasible_reproducible_and_cover_families(num_holes):
    candidates, families = (
        multiplicity_aware_optimization.generate_structured_candidates(
            num_holes, num_candidates=10, random_seed=1
        )
    )

    assert len(candidates) == 10 and len(families) == 10
    assert set(families) == {"ring", "center_ring"}
    for (centers, radii, rho), family in zip(candidates, families):
        assert centers.shape == (num_holes, 2)
        assert radii.shape == (num_holes,)
        assert rho.shape == (num_holes + 1, 9)
        params = pack_params(centers, radii, rho)
        assert np.min(
            domain_constraint_values(
                params, num_holes, 9, density_parameterization="log_fourier"
            )
        ) >= 0
        assert rho[0, 0] == pytest.approx(0)
        if family == "center_ring":
            assert np.min(np.linalg.norm(centers, axis=1)) < .15

    repeat, _ = multiplicity_aware_optimization.generate_structured_candidates(
        num_holes, num_candidates=10, random_seed=1
    )
    for first, second in zip(candidates, repeat):
        for original, repeated in zip(first, second):
            np.testing.assert_array_equal(original, repeated)


def test_structured_candidates_validate_inputs():
    with pytest.raises(ValueError, match="num_holes"):
        multiplicity_aware_optimization.generate_structured_candidates(0)
    with pytest.raises(ValueError, match="odd"):
        multiplicity_aware_optimization.generate_structured_candidates(
            2, num_density_coeffs=4
        )


def test_structured_candidates_respect_feasibility_margin():
    candidates, _ = multiplicity_aware_optimization.generate_structured_candidates(
        2, num_candidates=6, random_seed=3, feasibility_margin=.05
    )
    for centers, radii, rho in candidates:
        params = pack_params(centers, radii, rho)
        assert np.min(
            domain_constraint_values(
                params, 2, 9, feasibility_margin=.05,
                density_parameterization="log_fourier",
            )
        ) >= 0


def test_multistart_generates_feasible_starts_and_selects_best_success(monkeypatch):
    calls = []

    def fake_optimize(centers, radii, rho_coeffs, **options):
        index = len(calls)
        calls.append((centers.copy(), radii.copy(), rho_coeffs.copy()))
        success = index in (1, 3)
        return OptimizeResult(
            fun=-float(index),
            success=success,
            message=f"run {index}",
            nonsmooth_optimality_verified=success,
            cluster_relative_spread=.01 / (index + 1),
            resolution_validation={"passed": success},
        )

    monkeypatch.setattr(
        "spectral_geometry.multiplicity_aware_optimization.optimize_extremal_steklov",
        fake_optimize,
    )
    centers = np.array([[-.3, 0.], [.3, 0.]])
    radii = np.array([.12, .12])
    rho = np.zeros((3, 5))
    rho[1:, 0] = np.log(1 / radii)

    result = optimize_extremal_steklov_multistart(
        centers,
        radii,
        rho,
        num_starts=4,
        random_seed=19,
        density_parameterization="log_fourier",
    )

    assert len(calls) == 4
    np.testing.assert_array_equal(calls[0][0], centers)
    np.testing.assert_array_equal(calls[0][1], radii)
    np.testing.assert_array_equal(calls[0][2], rho)
    for candidate_centers, candidate_radii, candidate_rho in calls:
        params = pack_params(candidate_centers, candidate_radii, candidate_rho)
        assert np.min(
            domain_constraint_values(
                params, 2, 5, density_parameterization="log_fourier"
            )
        ) >= 0
        assert candidate_rho[0, 0] == pytest.approx(0)
    assert result.success
    assert result.best_start_index == 3
    assert result.num_starts == 4
    assert result.num_successful_starts == 2
    assert len(result.start_results) == 4
    assert result.start_failures == []


def test_multistart_records_failed_runs_and_returns_best_available(monkeypatch):
    calls = 0

    def fake_optimize(*args, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if index == 1:
            raise RuntimeError("subproblem failed")
        return OptimizeResult(
            fun=-float(index),
            success=False,
            message=f"run {index}",
            nonsmooth_optimality_verified=index == 2,
            cluster_relative_spread=.1,
            resolution_validation={"passed": False},
        )

    monkeypatch.setattr(
        "spectral_geometry.multiplicity_aware_optimization.optimize_extremal_steklov",
        fake_optimize,
    )
    result = optimize_extremal_steklov_multistart(
        np.array([[0., 0.]]),
        np.array([.2]),
        np.array([[0.], [np.log(5)]]),
        num_starts=3,
        random_seed=4,
        density_parameterization="log_fourier",
    )

    assert not result.success
    assert result.best_start_index == 2
    assert result.num_successful_starts == 0
    assert len(result.start_results) == 2
    assert result.start_failures == [
        {
            "start_index": 1,
            "error_type": "RuntimeError",
            "message": "subproblem failed",
        }
    ]
    assert "No multistart run converged (0/3)" in result.message


def test_b3_spectral_updates_improve_without_claiming_convergence(b3_domain):
    result = optimize_extremal_steklov(
        np.array([[h.x, h.y] for h in b3_domain.holes]),
        np.array([h.radius for h in b3_domain.holes]),
        np.vstack([b3_domain.outer.rho_coeffs] + [h.rho_coeffs for h in b3_domain.holes]),
        L=500, M=14, validation_L=701, validation_M=18, maxiter=5,
    )
    assert result.x[-1] > result.history[0]["normalized_value"] + 1e-4
    assert result.cluster_relative_spread < 1e-5
    assert result.resolution_validation["passed"]
    assert not result.success and not result.nonsmooth_optimality_verified


@pytest.mark.parametrize("rotation_angle, unavailable", [(0., False), (.41, False), (0., True)])
def test_curved_multiple_cluster_preserves_certificate_and_fallback(
    monkeypatch, rotation_angle, unavailable,
):
    from spectral_geometry import multiplicity_aware_optimization as optimizer

    rotation = np.array([
        [np.cos(rotation_angle), -np.sin(rotation_angle)],
        [np.sin(rotation_angle), np.cos(rotation_angle)],
    ])

    def curved_model(domain, L, M, cluster_size, eigenspace_rotation, angular_offset):
        centers, _, _ = domain.optimization_parameters()
        x, y = centers[0] + [.3, 0.]
        value = 2. - (y - .02)**2
        split = 1000. * (x - 10. * y**2)
        operator = np.diag([value + split, value - split])
        derivatives = np.zeros((9, 2, 2))
        derivatives[0] = 1000. * np.diag([1., -1.])
        derivatives[1] = -2. * (y - .02) * np.eye(2) - 20000. * y * np.diag([1., -1.])
        eigenvalues = np.linalg.eigvalsh(operator)
        return {
            "operator": rotation.T @ operator @ rotation,
            "matrices": np.einsum("ai,pab,bj->pij", rotation, derivatives, rotation),
            "normalized_value": eigenvalues[0],
            "normalized_sigmas": eigenvalues,
            "cluster_separation": 1.,
            "residuals": np.zeros(2),
            "omega": domain, "M": M, "counts": [2],
            "angular_offset": angular_offset,
            "values": rotation, "weights": np.ones(2),
        }

    monkeypatch.setattr(optimizer, "eigenspace_spectral_model", curved_model)
    monkeypatch.setattr(
        optimizer, "_boundary_eigenspace_values",
        lambda reference, *args: reference["values"],
    )
    monkeypatch.setattr(optimizer, "validate_resolution", lambda *args: {"passed": True})

    def run():
        return optimize_extremal_steklov(
            np.array([[-.29999, .001], [.4, 0.]]), np.array([.1, .1]),
            np.ones((3, 1)), cluster_size=2,
            L=100, M=5, validation_L=201, validation_M=8, maxiter=10,
        )

    if unavailable:
        def fail_curvature(*args):
            raise optimizer._ClusterAccelerationUnavailable("unavailable curvature")

        monkeypatch.setattr(optimizer, "_cluster_curvature", fail_curvature)
        with pytest.warns(RuntimeWarning, match="continuing safeguarded spectral ascent"):
            result = run()
        assert not result.success and not result.nonsmooth_optimality_verified
        assert any(
            entry.get("acceleration_failure") == "unavailable curvature"
            for entry in result.history
        )
        assert result.optimality > 1e-5
        return

    result = run()
    assert result.success, result.message
    assert result.optimality <= 1e-5 and result.cluster_relative_spread <= 1e-6
    assert any(entry.get("step_method") == "cluster_newton" for entry in result.history)
    np.testing.assert_allclose(result.centers[0], [-.296, .02], atol=2e-5)
    assert np.min(np.diff([entry["normalized_value"] for entry in result.history])) >= 0
    assert result.minimum_constraint >= 0


def test_cluster_restoration_rejects_out_of_bounds_corrections():
    from spectral_geometry import multiplicity_aware_optimization as optimizer

    def model(params):
        return {
            "operator": np.diag([params[0], -params[0]]),
            "matrices": np.array([np.diag([1., -1.])]),
        }

    with pytest.raises(optimizer._ClusterAccelerationUnavailable, match="step bounds"):
        optimizer._restore_cluster(
            np.array([.2]), np.array([[.1, .3]]), np.array([True]),
            model, lambda params: np.ones(1), lambda params: np.ones(1), 1e-12,
        )


def test_weighted_subspace_tracking_ignores_rotation():
    random = np.random.default_rng(8)
    values = random.normal(size=(121, 3))
    weights = random.uniform(.2, 2, size=121)
    rotation, _ = qr(random.normal(size=(3, 3)))
    angles, singular = subspace_angles(values, values @ rotation, weights)
    assert max(angles) < 1e-7
    np.testing.assert_allclose(singular, 1, atol=1e-12)


def test_weighted_trace_orthonormalizer_returns_shared_transform():
    random = np.random.default_rng(16)
    values = random.normal(size=(80, 3))
    weights = random.uniform(0.2, 1.5, size=80)
    transform = weighted_trace_orthonormalizer(values, weights)
    orthonormal = values @ transform

    np.testing.assert_allclose(
        orthonormal.T @ (weights[:, None] * orthonormal),
        np.eye(3),
        atol=1e-12,
    )


def test_analytic_hessians_match_gradient_differences(b3_domain):
    centers, radii = harmonic_basis_parameters(b3_domain)
    M = 8
    size = 2 * M - 1 + len(radii) * (2 * M + 1)
    coefficients = np.random.default_rng(3).normal(size=(size, 3))
    z = np.array([.5 + .2j, -.5 - .3j, .01 + .8j])
    _, _, hessians = evaluate_harmonic_eigenspace(z, centers, radii, M, coefficients, True)
    for axis, shift in enumerate([1e-6, 1e-6j]):
        _, plus = evaluate_harmonic_eigenspace(z + shift, centers, radii, M, coefficients)
        _, minus = evaluate_harmonic_eigenspace(z - shift, centers, radii, M, coefficients)
        np.testing.assert_allclose(hessians[:, :, :, axis], (plus - minus) / 2e-6, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(hessians[:, :, 0, 0] + hessians[:, :, 1, 1], 0, atol=1e-12)


def test_catenoid_independent_geometry(catenoid_domain, catenoid):
    report = validate_surface(catenoid_domain, catenoid, radial_points=50, angular_points=160)
    assert report["passed"], report["failures"]
    assert report["boundary_sphere_error"] < 1e-10
    assert report["mean_curvature_max"] < 1e-9
    assert report["free_boundary_angle_max_degrees"] < 1e-4
    assert report["immersion_jacobian_min"] > .5
    assert report["harmonic_residual_max"] < 1e-12
    assert report["steklov_residual_max"] < 1e-9


def test_b3_validation_does_not_claim_paper_accuracy(b3_domain, b3):
    report = validate_surface(b3_domain, b3, radial_points=70, angular_points=200)
    assert not report["passed"]
    assert set(report["failures"]) == {
        "boundary sphere tolerance", "mean curvature tolerance", "free-boundary angle tolerance"
    }
    assert .08 < report["boundary_sphere_error"] < .1
    assert .1 < report["mean_curvature_max"] < .25
    assert 3 < report["free_boundary_angle_max_degrees"] < 3.5
    assert len(report["boundary_components"]) == 3
    assert report["immersion_jacobian_min"] > .2


def test_surface_metrics_stable_on_denser_grid(b3_domain, b3):
    coarse = validate_surface(b3_domain, b3, radial_points=70, angular_points=200)
    fine = validate_surface(b3_domain, b3, radial_points=100, angular_points=400, boundary_points=4000)
    for key in ("boundary_sphere_error", "mean_curvature_max", "free_boundary_angle_max_degrees",
                "conformal_scale_error", "conformal_angle_error"):
        np.testing.assert_allclose(coarse[key], fine[key], rtol=.02, atol=2e-4)
