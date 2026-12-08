import json

import numpy as np
import pytest
from scipy.linalg import qr
import scipy.linalg as la
from types import SimpleNamespace

from spectral_geometry.domain import Omega
from spectral_geometry.examples import near_extremal_b3_domain
from spectral_geometry.harmonic_basis import (
    evaluate_harmonic_eigenspace, harmonic_basis_parameters,
)
from spectral_geometry.solution_records import save_solution, selected_start_iterations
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


def test_solution_record_reproduces_reconstruction(catenoid_domain, catenoid, tmp_path):
    surface = SimpleNamespace(**dict(catenoid), omega=catenoid_domain)
    path = save_solution(surface, b=2, directory=tmp_path / "solutions")
    record = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "r0-b2.json"
    assert record["run_index"] == 0
    assert save_solution(surface, b=2, directory=tmp_path / "solutions").name == "r1-b2.json"
    (tmp_path / "solutions" / "r7-b3.json").write_text("{}")
    assert save_solution(surface, b=2, directory=tmp_path / "solutions").name == "r2-b2.json"
    assert path.read_text(encoding="utf-8") == json.dumps(record, indent=2) + "\n"
    assert np.allclose(record["eigenvalues"]["length_normalized_sigmas"], 10.47478, atol=1e-4)
    eigenfunctions = record["eigenfunctions"]
    coefficients = np.array(eigenfunctions["coefficients"])
    assert len(eigenfunctions["basis_labels"]) == len(coefficients)
    domain = Omega(
        record["domain"]["hole_centers"], record["domain"]["hole_radii"],
        record["domain"]["density_coefficients"],
        record["domain"]["density_parameterization"],
    )
    centers, radii = harmonic_basis_parameters(domain)
    boundary = np.exp(1j * np.linspace(0, 2 * np.pi, 7, endpoint=False))
    values, _ = evaluate_harmonic_eigenspace(
        np.concatenate((boundary, centers[0] + radii[0] * boundary)),
        centers, radii, eigenfunctions["harmonic_order_M"], coefficients,
    )
    surface_points = values @ np.array(record["equation_18"]["A"])
    assert np.allclose(np.linalg.norm(surface_points, axis=1), 1, atol=1e-8)
    assert record["equation_18"]["J"] == pytest.approx(catenoid.J)


def test_selected_start_iterations_ignore_other_discovery_starts():
    def stage(nit, sdp=True, backend="ipopt"):
        return SimpleNamespace(nit=nit, multiplicity_aware=sdp, backend=backend)

    extremal = SimpleNamespace(
        discovery=True,
        best_start_index=1,
        promoted_candidate_indices=[7, 3],
        screening_results=[
            {"candidate_index": 3, "nit": 40},
            {"candidate_index": 7, "nit": 1000},
        ],
        stage_results=[stage(25, sdp=False), stage(10), stage(20), stage(5)],
        start_results=[SimpleNamespace(stage_results=[stage(9999)])],
    )

    iterations = selected_start_iterations(extremal)

    assert iterations["total"] == 40 + 25 + 10 + 20 + 5
    assert iterations["complete"]
    assert [item["stage"] for item in iterations["stages"]] == [
        "screening", "presolve (ipopt)", "sdp-1", "sdp-2", "sdp-3",
    ]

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


@pytest.mark.parametrize("centers,radii", [
    ([], []),
    ([[0, 0]], [0.3]),
    ([[-0.35, 0.1], [0.35, 0.1], [0.05, -0.6]], [0.3, 0.3, 0.12]),
    ([[0.6999, 0]], [0.3]),
    ([[-0.30005, 0], [0.30005, 0]], [0.3, 0.3]),
])
def test_surface_plot_mesh_matches_boundary_curves(centers, radii, monkeypatch):
    from matplotlib import pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    omega = Omega(centers, radii, np.ones((len(radii) + 1, 1)))
    captured = {}
    original_trisurf = Axes3D.plot_trisurf

    def capture_trisurf(axis, x, y, z, **options):
        captured["points"] = np.column_stack((x, y))
        captured["triangles"] = options["triangles"]
        return original_trisurf(axis, x, y, z, **options)

    def planar_map(z, reconstruction):
        return np.column_stack((z.real, z.imag, np.zeros(len(z))))

    monkeypatch.setattr(Axes3D, "plot_trisurf", capture_trisurf)
    monkeypatch.setattr("spectral_geometry.plotting.evaluate_free_boundary_map", planar_map)
    monkeypatch.setattr("spectral_geometry.plotting.plt.show", lambda: None)
    figure, axis = plot_free_boundary_surface(
        omega, SimpleNamespace(full_dimensional=True), "Mesh", num_radial=12, num_angular=40
    )
    try:
        triangles = captured["triangles"]
        edges = np.sort(np.concatenate([
            triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
        ]), axis=1)
        edges, counts = np.unique(edges, axis=0, return_counts=True)
        points = captured["points"]

        def edge_key(pair):
            return tuple(sorted(tuple(np.round(point, 12)) for point in pair))

        mesh_boundary = {edge_key(points[edge]) for edge in edges[counts == 1]}
        curve_boundary = set()
        for disk, line in zip(omega.boundary_components, axis.lines):
            x, y, _ = line.get_data_3d()
            curve = np.column_stack((x, y))
            np.testing.assert_allclose(
                np.linalg.norm(curve - [disk.x, disk.y], axis=1), disk.radius,
                atol=1e-14,
            )
            curve_boundary.update(edge_key(pair) for pair in zip(curve[:-1], curve[1:]))

        assert mesh_boundary == curve_boundary
        assert np.all(counts <= 2)
        # A disk with h holes has Euler characteristic 1-h.
        assert len(np.unique(triangles)) - len(edges) + len(triangles) == 1 - len(radii)
    finally:
        plt.close(figure)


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
