import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from spectral_geometry import eigenvalue_optimization
from spectral_geometry.domain import BoundaryDensityError, Omega, pack_params
from spectral_geometry.examples import initial_example_domain
from spectral_geometry.multiplicity_aware_optimization import (
    normalized_eigenvalue_branches_and_jacobian,
    normalized_eigenvalue_gradient,
)
from spectral_geometry.eigenvalue_optimization import (
    HybridStartOptions,
    HybridWorkerInput,
    ResolutionLevel,
    default_resolution_schedule,
    optimize_extremal_steklov_epigraph,
    optimize_extremal_steklov_hybrid,
)


def test_default_resolution_schedule_increases_validation_resolution():
    assert default_resolution_schedule(1600, 32) == [
        (600, 18, 1201, 24),
        (1000, 24, 2001, 30),
        (1600, 32, 3201, 38),
    ]
    assert default_resolution_schedule(200, 8) == [
        (200, 8, 401, 14),
    ]


def test_checkpoint_signature_rejects_changed_optimizer_configuration(tmp_path):
    candidate = (
        np.array([[0.0, 0.0]]),
        np.array([0.2]),
        np.array([[0.0], [np.log(5)]]),
    )
    first_options = HybridStartOptions(
        cluster_size=3,
        schedule=(ResolutionLevel(200, 8, 301, 10),),
        presolver_maxiter=10,
        presolver_tolerance=1e-5,
        handoff_cluster_tolerance=1e-3,
        sdp_maxiter=(20,),
        density_samples=64,
        density_parameterization="log_fourier",
        checkpoint_dir=tmp_path,
        resume=True,
    )
    second_options = HybridStartOptions(
        **{
            **first_options.__dict__,
            "sdp_maxiter": (21,),
        }
    )
    first = HybridWorkerInput(0, candidate, first_options)
    second = HybridWorkerInput(0, candidate, second_options)
    result = OptimizeResult(
        x=pack_params(*candidate),
        centers=candidate[0],
        radii=candidate[1],
        rho_coeffs=candidate[2],
        success=True,
        message="checkpoint",
        fun=-1.0,
        nit=0,
    )
    first_signature = eigenvalue_optimization._checkpoint_signature(first)
    second_signature = eigenvalue_optimization._checkpoint_signature(second)

    eigenvalue_optimization._checkpoint_result(
        tmp_path, 0, "presolve", result, first_signature
    )

    assert first_signature != second_signature
    assert eigenvalue_optimization._load_checkpoint_candidate(
        tmp_path, 0, 1, first_signature
    ) is not None
    assert eigenvalue_optimization._load_checkpoint_candidate(
        tmp_path, 0, 1, second_signature
    ) is None


def test_selected_branch_jacobian_matches_simple_eigenvalue_gradient():
    centers = np.array([[-.32, .05], [.28, -.08]])
    radii = np.array([.13, .11])
    rho = np.array([[1.], [5.], [5.]])
    params = pack_params(centers, radii, rho)

    values, jacobian = normalized_eigenvalue_branches_and_jacobian(
        params, 2, 1, 1, 300, 10
    )
    expected = normalized_eigenvalue_gradient(
        params, 2, 1, 0, 300, 10
    )

    assert values.shape == (1,)
    np.testing.assert_allclose(jacobian[0], expected, rtol=2e-6, atol=2e-6)


def test_epigraph_uses_ipopt_backend(monkeypatch):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )

    def unchanged(model, variables, lower, upper, maxiter, tolerance):
        return OptimizeResult(
            x=variables,
            success=True,
            status=0,
            message="unchanged",
            nit=0,
        )

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization._ipopt_epigraph_solve",
        unchanged,
    )

    result = optimize_extremal_steklov_epigraph(
        centers,
        radii,
        rho,
        cluster_size=3,
        L=200,
        M=8,
        maxiter=1,
        density_parameterization="log_fourier",
    )

    assert result.success
    assert result.backend == "ipopt"
    assert result.minimum_constraint >= 0


@pytest.mark.parametrize("callback", ["fun", "jac"])
@pytest.mark.parametrize("error_type", [
    BoundaryDensityError, np.linalg.LinAlgError, ValueError,
])
def test_ipopt_rejects_invalid_evaluations_without_hiding_other_errors(
    monkeypatch, callback, error_type,
):
    import sys
    from types import SimpleNamespace

    class EvaluationError(Exception):
        pass

    def invalid(candidate):
        raise error_type("invalid trial")

    def minimize(objective, variables, **options):
        expected = ValueError if error_type is ValueError else EvaluationError
        with pytest.raises(expected, match="invalid trial" if expected is ValueError else None):
            options["constraints"]["fun" if callback == "fun" else "jac"](variables)
        return OptimizeResult(x=variables)

    monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(
        CyIpoptEvaluationError=EvaluationError, minimize_ipopt=minimize,
    ))
    model = SimpleNamespace(
        objective=lambda variables: 0.,
        objective_jacobian=lambda variables: np.zeros_like(variables),
        constraints=invalid,
        constraint_jacobian=invalid,
    )
    eigenvalue_optimization._ipopt_epigraph_solve(
        model, np.ones(2), np.zeros(2), np.full(2, 2.), 1, 1e-5,
    )


def test_ipopt_runtime_dll_path_keeps_conda_directory_available(
    monkeypatch, tmp_path,
):
    library_bin = tmp_path / "Library" / "bin"
    library_bin.mkdir(parents=True)
    state = {"open": False, "path": None}

    class Handle:
        def close(self):
            state["open"] = False

    def add_dll_directory(path):
        state["open"] = True
        state["path"] = path
        return Handle()

    monkeypatch.setattr(
        eigenvalue_optimization.os,
        "add_dll_directory",
        add_dll_directory,
        raising=False,
    )

    with eigenvalue_optimization._ipopt_runtime_dll_path(
        platform="win32", prefix=tmp_path,
    ):
        assert state["open"]
        assert state["path"] == str(library_bin)

    assert not state["open"]


def test_epigraph_invalid_trial_avoids_undefined_spectral_jacobian(
    monkeypatch,
):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )
    params = pack_params(centers, radii, rho)
    invalid = params.copy()
    invalid[:4] = 0
    variables = np.concatenate((invalid, [0.0]))
    model = eigenvalue_optimization._EpigraphModel(
        2, 1, 3, 100, 5, 32, "log_fourier"
    )
    cached_jacobian = np.arange(27, dtype=float).reshape(3, 9)
    model._cached_jacobian = cached_jacobian
    monkeypatch.setattr(
        model,
        "branches",
        lambda candidate: (_ for _ in ()).throw(
            AssertionError("invalid geometry must not evaluate spectral data")
        ),
    )

    with pytest.raises(eigenvalue_optimization._InvalidEpigraphDomain):
        model.constraints(variables)

    jacobian = model.constraint_jacobian(variables)
    np.testing.assert_array_equal(jacobian[:3, :-1], cached_jacobian)
    np.testing.assert_array_equal(jacobian[:3, -1], -np.ones(3))


def test_epigraph_unresolved_trial_reuses_last_spectral_jacobian(
    monkeypatch,
):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )
    params = pack_params(centers, radii, rho)
    variables = np.concatenate((params, [0.0]))
    model = eigenvalue_optimization._EpigraphModel(
        2, 1, 3, 100, 5, 32, "log_fourier"
    )
    cached_jacobian = np.arange(27, dtype=float).reshape(3, 9)
    model._cached_jacobian = cached_jacobian
    monkeypatch.setattr(
        model,
        "branches",
        lambda candidate: (_ for _ in ()).throw(
            np.linalg.LinAlgError("unresolved trial")
        ),
    )

    jacobian = model.constraint_jacobian(variables)

    np.testing.assert_array_equal(jacobian[:3, :-1], cached_jacobian)
    np.testing.assert_array_equal(jacobian[:3, -1], -np.ones(3))


def test_epigraph_uses_feasible_start_when_solver_returns_invalid_geometry(
    monkeypatch,
):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )

    def invalid_result(model, variables, lower, upper, maxiter, tolerance):
        invalid = variables.copy()
        invalid[:4] = 0
        return OptimizeResult(
            x=invalid,
            success=False,
            status=2,
            message="infeasible iterate",
            nit=3,
        )

    monkeypatch.setattr(
        eigenvalue_optimization,
        "_ipopt_epigraph_solve",
        invalid_result,
    )

    result = optimize_extremal_steklov_epigraph(
        centers,
        radii,
        rho,
        cluster_size=3,
        L=100,
        M=5,
        density_samples=32,
        maxiter=3,
    )

    assert not result.success
    assert result.used_feasible_fallback
    np.testing.assert_allclose(result.centers, centers)
    np.testing.assert_allclose(result.radii, radii)
    np.testing.assert_allclose(result.rho_coeffs, rho)
    assert result.minimum_constraint >= 0
    assert "using the feasible initial candidate" in result.message


def test_hybrid_runs_stages_selects_best_and_checkpoints(monkeypatch, tmp_path):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.pad(
        np.vstack(
            [domain.outer.rho_coeffs]
            + [hole.rho_coeffs for hole in domain.holes]
        ),
        ((0, 0), (0, 2)),
    )
    presolve_calls = []
    sdp_calls = []

    def fake_branches(params, num_holes, num_rho_coeffs, cluster_size, *args):
        return np.array([1., 1.1, 1.2]), np.zeros(
            (cluster_size, len(params))
        )

    def fake_presolve(start_centers, start_radii, start_rho, **options):
        index = len(presolve_calls)
        presolve_calls.append(options)
        params = pack_params(start_centers, start_radii, start_rho)
        return OptimizeResult(
            x=params,
            fun=-(2 + index),
            success=True,
            status=0,
            message="presolved",
            nit=2,
            centers=start_centers,
            radii=start_radii,
            rho_coeffs=start_rho,
            omega=Omega(
                start_centers, start_radii, start_rho, "log_fourier"
            ),
            normalized_sigmas=np.array([1., 1.1, 1.2]),
            cluster_relative_spread=.2,
            handoff_ready=False,
            minimum_constraint=.1,
            backend="ipopt",
        )

    def fake_sdp(start_centers, start_radii, start_rho, **options):
        start_index = len(sdp_calls) // 2
        level_index = len(sdp_calls) % 2
        sdp_calls.append(options)
        value = 10 + start_index + .1 * level_index
        params = pack_params(start_centers, start_radii, start_rho)
        return OptimizeResult(
            x=np.concatenate((params, [value])),
            fun=-value,
            success=level_index == 1,
            status=0 if level_index == 1 else 1,
            message="polished",
            nit=3,
            centers=start_centers,
            radii=start_radii,
            rho_coeffs=start_rho,
            omega=Omega(
                start_centers, start_radii, start_rho, "log_fourier"
            ),
            nonsmooth_optimality_verified=level_index == 1,
            cluster_relative_spread=1e-7,
            resolution_validation={"passed": level_index == 1},
        )

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.normalized_eigenvalue_branches_and_jacobian",
        fake_branches,
    )
    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov_epigraph",
        fake_presolve,
    )
    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov",
        fake_sdp,
    )

    result = optimize_extremal_steklov_hybrid(
        centers,
        radii,
        rho,
        num_starts=2,
        random_seed=9,
        parallel_workers=1,
        resolution_schedule=[
            (200, 8, 301, 10),
            (300, 10, 401, 12),
        ],
        presolver_maxiter=2,
        sdp_maxiter=(2, 3),
        density_parameterization="log_fourier",
        checkpoint_dir=tmp_path,
        progress=False,
    )

    assert result.success
    assert result.best_start_index == 1
    assert result.num_successful_starts == 2
    assert result.parallel_workers == 1
    assert len(presolve_calls) == 2
    assert len(sdp_calls) == 4
    assert len(list(tmp_path.glob("*.npz"))) == 6
    assert len(list(tmp_path.glob("*.json"))) == 6


def test_hybrid_skips_presolve_for_existing_cluster(monkeypatch):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.normalized_eigenvalue_branches_and_jacobian",
        lambda params, *args: (
            np.array([2., 2., 2.]),
            np.zeros((3, len(params))),
        ),
    )
    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov_epigraph",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("presolver should be skipped")
        ),
    )

    def fake_sdp(start_centers, start_radii, start_rho, **options):
        params = pack_params(start_centers, start_radii, start_rho)
        return OptimizeResult(
            x=np.concatenate((params, [2.])),
            fun=-2.,
            success=True,
            status=0,
            message="verified",
            nit=0,
            centers=start_centers,
            radii=start_radii,
            rho_coeffs=start_rho,
            omega=Omega(
                start_centers, start_radii, start_rho, "log_fourier"
            ),
            nonsmooth_optimality_verified=True,
            cluster_relative_spread=0.,
            resolution_validation={"passed": True},
        )

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov",
        fake_sdp,
    )
    result = optimize_extremal_steklov_hybrid(
        centers,
        radii,
        rho,
        num_starts=1,
        parallel_workers=1,
        resolution_schedule=[(200, 8, 301, 10)],
        sdp_maxiter=(1,),
        density_parameterization="log_fourier",
        progress=False,
    )

    assert result.success
    assert result.presolve.backend == "skipped"


def test_hybrid_resumes_from_latest_checkpoint(monkeypatch, tmp_path):
    domain = initial_example_domain(3)
    centers = np.array([[hole.x, hole.y] for hole in domain.holes])
    radii = np.array([hole.radius for hole in domain.holes])
    rho = np.vstack(
        [domain.outer.rho_coeffs]
        + [hole.rho_coeffs for hole in domain.holes]
    )
    stem = tmp_path / "start-000-resolution-0"
    np.savez_compressed(
        stem.with_suffix(".npz"),
        x=np.empty(0),
        centers=centers,
        radii=radii,
        rho_coeffs=rho,
    )
    calls = []

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.normalized_eigenvalue_branches_and_jacobian",
        lambda params, *args: (
            np.array([2., 2.1, 2.2]),
            np.zeros((3, len(params))),
        ),
    )
    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov_epigraph",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("presolver should not rerun")
        ),
    )

    def fake_sdp(start_centers, start_radii, start_rho, **options):
        calls.append((options["L"], options["M"]))
        params = pack_params(start_centers, start_radii, start_rho)
        return OptimizeResult(
            x=np.concatenate((params, [2.])),
            fun=-2.,
            success=True,
            status=0,
            message="verified",
            nit=0,
            centers=start_centers,
            radii=start_radii,
            rho_coeffs=start_rho,
            omega=Omega(
                start_centers, start_radii, start_rho, "log_fourier"
            ),
            nonsmooth_optimality_verified=True,
            cluster_relative_spread=0.,
            resolution_validation={"passed": True},
        )

    monkeypatch.setattr(
        "spectral_geometry.eigenvalue_optimization.optimize_extremal_steklov",
        fake_sdp,
    )
    result = optimize_extremal_steklov_hybrid(
        centers,
        radii,
        rho,
        num_starts=1,
        parallel_workers=1,
        resolution_schedule=[
            (200, 8, 301, 10),
            (300, 10, 401, 12),
        ],
        sdp_maxiter=(1, 1),
        density_parameterization="log_fourier",
        checkpoint_dir=tmp_path,
        resume=True,
        progress=False,
    )

    assert result.success
    assert calls == [(300, 10)]
    assert result.resumed_from == "resolution-0"
