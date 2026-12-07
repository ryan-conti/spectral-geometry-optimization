import hashlib
import json
import multiprocessing
import os
import sys
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.optimize as opt

from .domain import BoundaryDensityError, Omega, pack_params, unpack_params
from .multiplicity_aware_optimization import (
    domain_constraint_jacobian,
    domain_constraint_values,
    generate_multistart_candidates,
    generate_structured_candidates,
    normalized_eigenvalue_branches_and_jacobian,
    normalized_eigenvalue_cluster,
    optimize_extremal_steklov,
    optimizer_bounds,
)
from .optimization_records import StartFailure
from .solver_diagnostics import _run_with_solver_warning_counts, _solver_warning_counts


@dataclass(frozen=True)
class ResolutionLevel:
    L: int
    M: int
    validation_L: int
    validation_M: int

    def as_tuple(self):
        return self.L, self.M, self.validation_L, self.validation_M


@dataclass(frozen=True)
class HybridStartOptions:
    cluster_size: int
    schedule: tuple[ResolutionLevel, ...]
    presolver_maxiter: int
    presolver_tolerance: float
    handoff_cluster_tolerance: float
    sdp_maxiter: tuple[int, ...]
    density_samples: int
    density_parameterization: str
    checkpoint_dir: str | Path | None
    resume: bool
    presolver_batch_size: int = 100
    density_coefficient_schedule: tuple[int, ...] = (1,)
    presolver_feasibility_margin: float = 1e-6
    final_stage_restarts: int | None = 0


@dataclass(frozen=True)
class HybridWorkerInput:
    start_index: int
    candidate: tuple[np.ndarray, np.ndarray, np.ndarray]
    options: HybridStartOptions


@dataclass
class HybridStartRecord:
    start_index: int
    result: opt.OptimizeResult | None
    stage_results: list
    failure: StartFailure | None = None


class _HybridStageError(RuntimeError):
    def __init__(self, stage, error):
        super().__init__(str(error))
        self.stage = stage
        self.error = error


def default_resolution_schedule(L, M):
    """Build increasing optimization and independent-validation levels."""
    if any(
        not isinstance(value, (int, np.integer)) or value < 1
        for value in (L, M)
    ):
        raise ValueError("L and M must be positive integers.")
    candidates = []
    for level_L, level_M in ((600, 18), (1000, 24), (L, M)):
        level_L, level_M = min(L, level_L), min(M, level_M)
        if not candidates or (level_L, level_M) != candidates[-1][:2]:
            candidates.append(
                (level_L, level_M, 2 * level_L + 1, level_M + 6)
            )
    return candidates


def _validate_final_stage_restarts(final_stage_restarts):
    if final_stage_restarts is None:
        return None
    if (
        not isinstance(final_stage_restarts, (int, np.integer))
        or isinstance(final_stage_restarts, bool)
        or final_stage_restarts < 0
    ):
        raise ValueError(
            "final_stage_restarts must be a nonnegative integer or None."
        )
    return int(final_stage_restarts)


def _validate_resolution_schedule(schedule):
    result = []
    previous_L = previous_M = 0
    for level in schedule:
        if len(level) != 4:
            raise ValueError(
                "Each resolution level must contain L, M, validation_L and validation_M."
            )
        L, M, validation_L, validation_M = level
        if any(
            not isinstance(value, (int, np.integer)) or value < 1
            for value in level
        ):
            raise ValueError("Resolution values must be positive integers.")
        if L < previous_L or M < previous_M:
            raise ValueError("Resolution levels must be nondecreasing.")
        if validation_L <= L or validation_M <= M:
            raise ValueError(
                "Every validation resolution must increase both L and M."
            )
        result.append(
            ResolutionLevel(
                int(L), int(M), int(validation_L), int(validation_M)
            )
        )
        previous_L, previous_M = L, M
    if not result:
        raise ValueError("Provide at least one resolution level.")
    return tuple(result)


def _validate_density_coefficient_schedule(schedule, initial_count):
    if schedule is None:
        return (initial_count,)
    if (
        not isinstance(schedule, (tuple, list))
        or not schedule
        or any(
            not isinstance(value, (int, np.integer))
            or value < initial_count
            or value % 2 != 1
            for value in schedule
        )
        or any(first > second for first, second in zip(schedule, schedule[1:]))
    ):
        raise ValueError(
            "density_coefficient_schedule must contain nondecreasing odd "
            "counts no smaller than the initial coefficient count."
        )
    return tuple(int(value) for value in schedule)


def _pad_density_coefficients(coefficients, count):
    if coefficients.shape[1] >= count:
        return coefficients
    return np.pad(
        coefficients,
        ((0, 0), (0, count - coefficients.shape[1])),
    )


class _InvalidEpigraphDomain(ValueError):
    pass


class _EpigraphModel:
    def __init__(
        self, num_holes, num_rho_coeffs, cluster_size, L, M,
        density_samples, density_parameterization, feasibility_margin=1e-6,
    ):
        self.num_holes = num_holes
        self.num_rho_coeffs = num_rho_coeffs
        self.cluster_size = cluster_size
        self.L = L
        self.M = M
        self.density_samples = density_samples
        self.density_parameterization = density_parameterization
        self.feasibility_margin = feasibility_margin
        self._cached_params = None
        self._cached_values = None
        self._cached_jacobian = None

    def branches(self, params):
        params = np.asarray(params, float)
        if self._cached_params is None or not np.array_equal(
            params, self._cached_params
        ):
            values, jacobian = normalized_eigenvalue_branches_and_jacobian(
                params,
                self.num_holes,
                self.num_rho_coeffs,
                self.cluster_size,
                self.L,
                self.M,
                self.density_parameterization,
            )
            self._cached_params = params.copy()
            self._cached_values = values
            self._cached_jacobian = jacobian
        return self._cached_values, self._cached_jacobian

    @staticmethod
    def objective(variables):
        return -float(variables[-1])

    @staticmethod
    def objective_jacobian(variables):
        gradient = np.zeros_like(variables)
        gradient[-1] = -1
        return gradient

    def constraints(self, variables):
        params, level = variables[:-1], variables[-1]
        geometry = domain_constraint_values(
            params,
            self.num_holes,
            self.num_rho_coeffs,
            density_samples=self.density_samples,
            feasibility_margin=self.feasibility_margin,
            density_parameterization=self.density_parameterization,
        )
        if not np.all(np.isfinite(geometry)) or np.any(geometry < 0):
            raise _InvalidEpigraphDomain(
                "The epigraph model is undefined outside the feasible domain."
            )
        values, _ = self.branches(params)
        return np.concatenate((values - level, geometry))

    def constraint_jacobian(self, variables):
        params = variables[:-1]
        geometry_values = domain_constraint_values(
            params,
            self.num_holes,
            self.num_rho_coeffs,
            density_samples=self.density_samples,
            feasibility_margin=self.feasibility_margin,
            density_parameterization=self.density_parameterization,
        )
        invalid_geometry = (
            not np.all(np.isfinite(geometry_values))
            or np.any(geometry_values < 0)
        )
        if invalid_geometry:
            spectral_jacobian = self._cached_jacobian
            if spectral_jacobian is None:
                spectral_jacobian = np.zeros(
                    (self.cluster_size, len(params))
                )
        else:
            try:
                _, spectral_jacobian = self.branches(params)
            except np.linalg.LinAlgError:
                if self._cached_jacobian is None:
                    raise
                spectral_jacobian = self._cached_jacobian
        spectral = np.column_stack((
            spectral_jacobian,
            -np.ones(self.cluster_size),
        ))
        geometry = domain_constraint_jacobian(
            params,
            self.num_holes,
            self.num_rho_coeffs,
            self.density_samples,
            self.density_parameterization,
        )
        geometry = np.column_stack((geometry, np.zeros(len(geometry))))
        return np.vstack((spectral, geometry))


@contextmanager
def _ipopt_runtime_dll_path(platform=None, prefix=None):
    platform = sys.platform if platform is None else platform
    prefix = sys.prefix if prefix is None else prefix
    add_dll_directory = getattr(os, "add_dll_directory", None)
    library_bin = Path(prefix) / "Library" / "bin"
    if platform != "win32" or add_dll_directory is None or not library_bin.is_dir():
        yield
        return

    handle = add_dll_directory(str(library_bin))
    try:
        yield
    finally:
        handle.close()


def _ipopt_epigraph_solve(model, variables, lower, upper, maxiter, tolerance):
    try:
        with _ipopt_runtime_dll_path():
            import cyipopt

            def constraint_values(candidate):
                try:
                    return model.constraints(candidate)
                except (
                    _InvalidEpigraphDomain,
                    BoundaryDensityError,
                    np.linalg.LinAlgError,
                ) as error:
                    raise cyipopt.CyIpoptEvaluationError() from error

            def constraint_jacobian(candidate):
                try:
                    return model.constraint_jacobian(candidate)
                except (
                    _InvalidEpigraphDomain,
                    BoundaryDensityError,
                    np.linalg.LinAlgError,
                ) as error:
                    raise cyipopt.CyIpoptEvaluationError() from error

            constraints = {
                "type": "ineq",
                "fun": constraint_values,
                "jac": constraint_jacobian,
            }
            bounds = list(zip(lower, upper))
            return cyipopt.minimize_ipopt(
                model.objective,
                variables,
                jac=model.objective_jacobian,
                bounds=bounds,
                constraints=constraints,
                options={
                    "max_iter": maxiter,
                    "tol": tolerance,
                    "print_level": 0,
                    "sb": "yes",
                },
            )
    except (ImportError, OSError) as error:
        raise ModuleNotFoundError(
            "The analytic presolver requires the 'cyipopt' package and a "
            "working IPOPT installation."
        ) from error


def optimize_extremal_steklov_epigraph(
    initial_centers, initial_radii, initial_rho_coeffs, cluster_size=3,
    L=600, M=18, density_samples=128,
    density_parameterization="log_fourier", maxiter=100,
    tolerance=1e-5, handoff_cluster_tolerance=1e-3,
    batch_size=100, feasibility_margin=1e-6,
):
    """Run a CyIpopt epigraph presolve before multiplicity polishing.

    ``feasibility_margin`` keeps holes away from the outer boundary and from
    each other during the presolve. Larger margins prevent the coarse model
    from drifting into pinched geometries whose eigenvalues it cannot resolve.
    """
    if (
        not isinstance(maxiter, (int, np.integer))
        or maxiter < 1
        or not np.isfinite(tolerance)
        or tolerance <= 0
        or not np.isfinite(handoff_cluster_tolerance)
        or handoff_cluster_tolerance <= 0
        or not isinstance(batch_size, (int, np.integer))
        or batch_size < 1
    ):
        raise ValueError("Presolver iteration limits and tolerances must be positive.")
    if not np.isfinite(feasibility_margin) or feasibility_margin < 0:
        raise ValueError("feasibility_margin must be finite and nonnegative.")

    centers = np.asarray(initial_centers, float)
    radii = np.asarray(initial_radii, float)
    rho_coeffs = np.asarray(initial_rho_coeffs, float)
    num_holes = len(radii)
    if centers.shape != (num_holes, 2):
        raise ValueError("Initial centers must have shape (num_holes, 2).")
    if rho_coeffs.ndim != 2 or rho_coeffs.shape[0] != num_holes + 1:
        raise ValueError("Provide one density coefficient row per boundary component.")
    num_rho_coeffs = rho_coeffs.shape[1]
    params = pack_params(centers, radii, rho_coeffs)
    parameter_bounds = optimizer_bounds(
        num_holes, num_rho_coeffs, density_parameterization
    )
    geometry = domain_constraint_values(
        params,
        num_holes,
        num_rho_coeffs,
        density_samples=density_samples,
        feasibility_margin=feasibility_margin,
        density_parameterization=density_parameterization,
    )
    if (
        np.any(params < parameter_bounds[:, 0])
        or np.any(params > parameter_bounds[:, 1])
        or np.any(geometry < 0)
    ):
        raise ValueError(
            "The epigraph presolver requires a feasible initial geometry and density."
        )

    model = _EpigraphModel(
        num_holes,
        num_rho_coeffs,
        cluster_size,
        L,
        M,
        density_samples,
        density_parameterization,
        feasibility_margin=feasibility_margin,
    )
    initial_values, _ = model.branches(params)
    level = float(
        np.min(initial_values)
        - max(1e-6, 1e-6 * abs(np.min(initial_values)))
    )
    variables = np.concatenate((params, [level]))
    lower = np.concatenate((parameter_bounds[:, 0], [-np.inf]))
    upper = np.concatenate((parameter_bounds[:, 1], [np.inf]))

    raw_results = []
    remaining_iterations = maxiter
    result = None
    while remaining_iterations > 0:
        current_batch = min(batch_size, remaining_iterations)
        result = _ipopt_epigraph_solve(
            model, variables, lower, upper, current_batch, tolerance
        )
        raw_results.append(result)
        candidate = np.asarray(result.x, float)
        if candidate.shape != variables.shape or not np.all(np.isfinite(candidate)):
            break
        candidate_params = candidate[:-1]
        candidate_geometry = domain_constraint_values(
            candidate_params,
            num_holes,
            num_rho_coeffs,
            density_samples=density_samples,
            feasibility_margin=feasibility_margin,
            density_parameterization=density_parameterization,
        )
        if (
            np.any(candidate_params < parameter_bounds[:, 0])
            or np.any(candidate_params > parameter_bounds[:, 1])
            or np.any(candidate_geometry < 0)
        ):
            break
        variables = candidate
        candidate_values, _ = model.branches(candidate_params)
        candidate_spread = float(
            np.ptp(candidate_values) / np.mean(candidate_values)
        )
        remaining_iterations -= current_batch
        if (
            result.success
            or candidate_spread <= handoff_cluster_tolerance
            or int(getattr(result, "nit", 0)) < current_batch
        ):
            break
    total_iterations = sum(
        int(getattr(item, "nit", 0)) for item in raw_results
    )

    solver_variables = np.asarray(result.x, float)
    solver_params = solver_variables[:-1]
    solver_geometry = (
        domain_constraint_values(
            solver_params,
            num_holes,
            num_rho_coeffs,
            density_samples=density_samples,
            feasibility_margin=feasibility_margin,
            density_parameterization=density_parameterization,
        )
        if solver_variables.shape == variables.shape
        and np.all(np.isfinite(solver_variables))
        else np.array([-np.inf])
    )
    used_feasible_fallback = bool(
        solver_variables.shape != variables.shape
        or not np.all(np.isfinite(solver_variables))
        or np.any(solver_params < parameter_bounds[:, 0])
        or np.any(solver_params > parameter_bounds[:, 1])
        or np.any(solver_geometry < 0)
    )
    final_variables = variables if used_feasible_fallback else solver_variables
    final_params = final_variables[:-1]
    values, _ = model.branches(final_params)
    final_constraints = model.constraints(final_variables)
    centers, radii, rho_coeffs = unpack_params(
        final_params, num_holes, num_rho_coeffs
    )
    omega = Omega(
        centers, radii, rho_coeffs, density_parameterization
    )
    spread = float(np.ptp(values) / np.mean(values))
    feasible = bool(np.min(final_constraints) >= -10 * tolerance)
    message = str(result.message)
    if used_feasible_fallback:
        message += (
            " The presolver returned an infeasible final geometry; "
            "using the feasible initial candidate for the SDP handoff."
        )
    return opt.OptimizeResult(
        x=final_params,
        fun=-float(np.min(values)),
        success=bool(result.success) and feasible and not used_feasible_fallback,
        status=result.status,
        message=message,
        nit=total_iterations,
        centers=centers,
        radii=radii,
        rho_coeffs=rho_coeffs,
        omega=omega,
        normalized_sigmas=values,
        cluster_relative_spread=spread,
        handoff_ready=spread <= handoff_cluster_tolerance,
        minimum_constraint=float(np.min(final_constraints)),
        backend="ipopt",
        used_feasible_fallback=used_feasible_fallback,
        raw_result=result,
        raw_results=raw_results,
        handoff_reason=(
            "cluster"
            if spread <= handoff_cluster_tolerance
            else "solver"
            if bool(result.success)
            else "iteration_limit"
        ),
    )


def _checkpoint_result(
    checkpoint_dir, start_index, stage_name, result, signature,
):
    if checkpoint_dir is None:
        return None
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"start-{start_index:03d}-{stage_name}"
    np.savez_compressed(
        stem.with_suffix(".npz"),
        x=np.asarray(result.x, float),
        centers=np.asarray(result.centers, float),
        radii=np.asarray(result.radii, float),
        rho_coeffs=np.asarray(result.rho_coeffs, float),
    )
    metadata = {
        "schema_version": 1,
        "signature": signature,
        "start_index": start_index,
        "stage": stage_name,
        "success": bool(result.success),
        "message": str(result.message),
        "fun": float(result.fun),
        "nit": int(getattr(result, "nit", 0)),
    }
    stem.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return str(stem)


def _checkpoint_matches(path, signature):
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        return True
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("signature", signature) == signature


def _load_checkpoint_candidate(
    checkpoint_dir, start_index, schedule_length, signature,
):
    if checkpoint_dir is None:
        return None
    directory = Path(checkpoint_dir)
    if not directory.exists():
        return None
    prefix = f"start-{start_index:03d}-"
    resolution_files = []
    for path in directory.glob(f"{prefix}resolution-*.npz"):
        try:
            level_index = int(path.stem.rsplit("-", 1)[1])
        except ValueError:
            continue
        if _checkpoint_matches(path, signature):
            resolution_files.append((level_index, path))
    if resolution_files:
        completed_level, path = max(resolution_files)
        next_level = min(completed_level + 1, schedule_length - 1)
        with np.load(path) as checkpoint:
            return (
                checkpoint["centers"],
                checkpoint["radii"],
                checkpoint["rho_coeffs"],
                next_level,
                f"resolution-{completed_level}",
            )
    presolve = directory / f"{prefix}presolve.npz"
    if presolve.exists() and _checkpoint_matches(presolve, signature):
        with np.load(presolve) as checkpoint:
            return (
                checkpoint["centers"],
                checkpoint["radii"],
                checkpoint["rho_coeffs"],
                0,
                "presolve",
            )
    return None


def _checkpoint_signature(worker):
    digest = hashlib.sha256()
    for array in worker.candidate:
        values = np.ascontiguousarray(array, dtype=float)
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    options = worker.options
    payload = {
        "cluster_size": options.cluster_size,
        "schedule": [level.as_tuple() for level in options.schedule],
        "presolver_maxiter": options.presolver_maxiter,
        "presolver_tolerance": options.presolver_tolerance,
        "handoff_cluster_tolerance": options.handoff_cluster_tolerance,
        "presolver_batch_size": options.presolver_batch_size,
        "presolver_feasibility_margin": options.presolver_feasibility_margin,
        "sdp_maxiter": options.sdp_maxiter,
        "density_coefficient_schedule": options.density_coefficient_schedule,
        "density_samples": options.density_samples,
        "density_parameterization": options.density_parameterization,
    }
    digest.update(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return digest.hexdigest()


def _failure_record(start_index, stage_results, error):
    stage = None
    if isinstance(error, _HybridStageError):
        stage = error.stage
        error = error.error
    return HybridStartRecord(
        start_index=start_index,
        result=None,
        stage_results=stage_results,
        failure=StartFailure.from_error(start_index, error, stage=stage),
    )


def _checkpoint_failure(checkpoint_dir, start_index, signature, failure):
    if checkpoint_dir is None:
        return
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1,
        "signature": signature,
        **failure.as_dict(),
    }
    (directory / f"start-{start_index:03d}-failure.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _make_handoff_result(
    centers,
    radii,
    rho_coeffs,
    normalized_sigmas,
    minimum_constraint,
    density_parameterization,
    backend,
    message,
):
    params = pack_params(centers, radii, rho_coeffs)
    return opt.OptimizeResult(
        x=params,
        fun=-float(np.min(normalized_sigmas)),
        success=True,
        status=0,
        message=message,
        nit=0,
        centers=centers,
        radii=radii,
        rho_coeffs=rho_coeffs,
        omega=Omega(
            centers, radii, rho_coeffs, density_parameterization
        ),
        normalized_sigmas=normalized_sigmas,
        cluster_relative_spread=float(
            np.ptp(normalized_sigmas) / np.mean(normalized_sigmas)
        ),
        handoff_ready=True,
        minimum_constraint=minimum_constraint,
        backend=backend,
    )


def _run_sdp_level(
    centers,
    radii,
    rho_coeffs,
    level_index,
    worker,
    stage_results,
    signature,
):
    options = worker.options
    level = options.schedule[level_index]
    coefficient_count = options.density_coefficient_schedule[
        min(level_index, len(options.density_coefficient_schedule) - 1)
    ]
    rho_coeffs = _pad_density_coefficients(
        rho_coeffs, coefficient_count
    )
    try:
        final = optimize_extremal_steklov(
            centers,
            radii,
            rho_coeffs,
            cluster_size=options.cluster_size,
            L=level.L,
            M=level.M,
            validation_L=level.validation_L,
            validation_M=level.validation_M,
            density_samples=options.density_samples,
            density_parameterization=options.density_parameterization,
            maxiter=options.sdp_maxiter[
                min(level_index, len(options.sdp_maxiter) - 1)
            ],
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        raise _HybridStageError(
            f"resolution-{level_index}", error
        ) from error
    final.density_coefficient_count = rho_coeffs.shape[1]
    stage_results.append(final)
    _checkpoint_result(
        options.checkpoint_dir,
        worker.start_index,
        f"resolution-{level_index}",
        final,
        signature,
    )
    return final


def _run_sdp_continuation(
    centers,
    radii,
    rho_coeffs,
    level_start,
    worker,
    stage_results,
    signature,
):
    options = worker.options
    final = None
    for level_index in range(level_start, len(options.schedule)):
        final = _run_sdp_level(
            centers, radii, rho_coeffs, level_index, worker,
            stage_results, signature,
        )
        centers, radii, rho_coeffs = (
            final.centers,
            final.radii,
            final.rho_coeffs,
        )
    # Warm-restart a nonconverged final stage while it continues to improve.
    final_level_index = len(options.schedule) - 1
    restarts = 0
    while (
        final is not None
        and not bool(final.success)
        and (
            options.final_stage_restarts is None
            or restarts < options.final_stage_restarts
        )
    ):
        previous_fun = float(final.fun)
        final = _run_sdp_level(
            centers, radii, rho_coeffs, final_level_index, worker,
            stage_results, signature,
        )
        centers, radii, rho_coeffs = (
            final.centers,
            final.radii,
            final.rho_coeffs,
        )
        restarts += 1
        improvement = previous_fun - float(final.fun)
        if not bool(final.success) and improvement <= (
            1e-12 * max(1., abs(previous_fun))
        ):
            break
    return final


def _run_hybrid_start(worker):
    options = worker.options
    start_index = worker.start_index
    centers, radii, rho_coeffs = worker.candidate
    stage_results = []
    signature = _checkpoint_signature(worker)
    try:
        resumed_from = None
        level_start = 0
        if options.resume:
            checkpoint = _load_checkpoint_candidate(
                options.checkpoint_dir,
                start_index,
                len(options.schedule),
                signature,
            )
            if checkpoint is not None:
                centers, radii, rho_coeffs, level_start, resumed_from = checkpoint
        first_level = options.schedule[0]
        num_holes = len(radii)
        num_rho_coeffs = rho_coeffs.shape[1]
        initial_params = pack_params(centers, radii, rho_coeffs)
        initial_values, _ = normalized_eigenvalue_branches_and_jacobian(
            initial_params,
            num_holes,
            num_rho_coeffs,
            options.cluster_size,
            first_level.L,
            first_level.M,
            options.density_parameterization,
        )
        initial_spread = float(
            np.ptp(initial_values) / np.mean(initial_values)
        )
        minimum_constraint = float(
            np.min(
                domain_constraint_values(
                    initial_params,
                    num_holes,
                    num_rho_coeffs,
                    density_samples=options.density_samples,
                    density_parameterization=(
                        options.density_parameterization
                    ),
                )
            )
        )
        if resumed_from is not None:
            presolve = _make_handoff_result(
                centers,
                radii,
                rho_coeffs,
                initial_values,
                minimum_constraint,
                options.density_parameterization,
                "checkpoint",
                f"Resumed from checkpoint stage {resumed_from}.",
            )
        elif initial_spread <= options.handoff_cluster_tolerance:
            presolve = _make_handoff_result(
                centers,
                radii,
                rho_coeffs,
                initial_values,
                minimum_constraint,
                options.density_parameterization,
                "skipped",
                "IPOPT presolve skipped because the active cluster is "
                "already near multiplicity.",
            )
        else:
            try:
                presolve = optimize_extremal_steklov_epigraph(
                    centers,
                    radii,
                    rho_coeffs,
                    cluster_size=options.cluster_size,
                    L=first_level.L,
                    M=first_level.M,
                    density_samples=options.density_samples,
                    density_parameterization=options.density_parameterization,
                    maxiter=options.presolver_maxiter,
                    tolerance=options.presolver_tolerance,
                    handoff_cluster_tolerance=(
                        options.handoff_cluster_tolerance
                    ),
                    batch_size=options.presolver_batch_size,
                    feasibility_margin=options.presolver_feasibility_margin,
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                raise _HybridStageError("presolve", error) from error
            # The coarse presolve can drift into geometries the finer
            # validation resolution cannot resolve; fall back to the stage
            # entry geometry rather than failing at the first SDP stage.
            handoff_params = pack_params(
                presolve.centers, presolve.radii, presolve.rho_coeffs
            )
            try:
                normalized_eigenvalue_cluster(
                    handoff_params,
                    num_holes,
                    presolve.rho_coeffs.shape[1],
                    options.cluster_size,
                    first_level.validation_L,
                    first_level.validation_M,
                    options.density_parameterization,
                )
            except (
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
                BoundaryDensityError,
            ):
                presolve = _make_handoff_result(
                    centers,
                    radii,
                    rho_coeffs,
                    initial_values,
                    minimum_constraint,
                    options.density_parameterization,
                    "ipopt",
                    "The presolve handoff geometry is unresolvable at the "
                    "validation resolution; using the stage entry geometry "
                    "for the SDP handoff.",
                )
                presolve.handoff_validation_fallback = True
        stage_results.append(presolve)
        _checkpoint_result(
            options.checkpoint_dir,
            start_index,
            "presolve",
            presolve,
            signature,
        )
        centers, radii, rho_coeffs = (
            presolve.centers,
            presolve.radii,
            presolve.rho_coeffs,
        )

        final = _run_sdp_continuation(
            centers,
            radii,
            rho_coeffs,
            level_start,
            worker,
            stage_results,
            signature,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        record = _failure_record(start_index, stage_results, error)
        _checkpoint_failure(
            options.checkpoint_dir,
            start_index,
            signature,
            record.failure,
        )
        return record

    final.hybrid = True
    final.start_index = start_index
    final.presolve = presolve
    final.stage_results = stage_results
    final.resolution_schedule = [
        level.as_tuple() for level in options.schedule
    ]
    final.density_coefficient_schedule = (
        options.density_coefficient_schedule
    )
    final.resumed_from = resumed_from
    if options.checkpoint_dir is not None:
        failure_path = (
            Path(options.checkpoint_dir)
            / f"start-{start_index:03d}-failure.json"
        )
        if failure_path.exists():
            failure_path.unlink()
    return HybridStartRecord(
        start_index=start_index,
        result=final,
        stage_results=stage_results,
    )


def _hybrid_result_rank(indexed_result):
    _, result = indexed_result
    validation = getattr(result, "resolution_validation", {})
    return (
        not bool(result.success),
        not bool(getattr(result, "nonsmooth_optimality_verified", False)),
        not bool(validation.get("passed", False)),
        float(getattr(result, "cluster_relative_spread", np.inf)),
        float(result.fun),
    )


def _report_start_progress(record, total_starts):
    state = (
        "failed"
        if record.failure is not None
        else "converged"
        if record.result.success
        else "completed"
    )
    print(
        f"Hybrid start {record.start_index + 1}/{total_starts} {state}."
    )
    if record.failure is not None:
        stage = (
            f" during {record.failure.stage}"
            if record.failure.stage is not None
            else ""
        )
        print(
            f"  {record.failure.error_type}{stage}: "
            f"{record.failure.message}"
        )


def optimize_extremal_steklov_hybrid(
    initial_centers, initial_radii, initial_rho_coeffs, cluster_size=3,
    L=1600, M=32, num_starts=8, random_seed=0,
    center_perturbation=.08, radius_perturbation=.15,
    density_perturbation=.15,
    parallel_workers=None, resolution_schedule=None,
    presolver_maxiter=100, presolver_tolerance=1e-5,
    handoff_cluster_tolerance=1e-3, presolver_batch_size=100,
    sdp_maxiter=(50, 100, 300), density_coefficient_schedule=None,
    density_samples=128, density_parameterization="log_fourier",
    checkpoint_dir=None, resume=True, progress=True,
    final_stage_restarts=0,
):
    """Run parallel epigraph presolves followed by staged SDP verification."""
    if (
        parallel_workers is not None
        and (
            not isinstance(parallel_workers, (int, np.integer))
            or parallel_workers < 1
        )
    ):
        raise ValueError("parallel_workers must be a positive integer or None.")
    if not isinstance(resume, (bool, np.bool_)) or not isinstance(
        progress, (bool, np.bool_)
    ):
        raise ValueError("resume and progress must be booleans.")
    if (
        not isinstance(presolver_batch_size, (int, np.integer))
        or presolver_batch_size < 1
    ):
        raise ValueError("presolver_batch_size must be a positive integer.")
    if (
        not isinstance(sdp_maxiter, (tuple, list))
        or not sdp_maxiter
        or any(
            not isinstance(value, (int, np.integer)) or value < 1
            for value in sdp_maxiter
        )
    ):
        raise ValueError("sdp_maxiter must contain positive iteration limits.")
    schedule = _validate_resolution_schedule(
        default_resolution_schedule(L, M)
        if resolution_schedule is None
        else resolution_schedule
    )
    density_coefficient_schedule = _validate_density_coefficient_schedule(
        density_coefficient_schedule,
        np.asarray(initial_rho_coeffs).shape[1],
    )
    candidates = generate_multistart_candidates(
        initial_centers,
        initial_radii,
        initial_rho_coeffs,
        num_starts=num_starts,
        random_seed=random_seed,
        center_perturbation=center_perturbation,
        radius_perturbation=radius_perturbation,
        density_perturbation=density_perturbation,
        density_samples=density_samples,
        density_parameterization=density_parameterization,
    )
    if parallel_workers is None:
        parallel_workers = min(
            len(candidates), max(1, min(4, os.cpu_count() or 1))
        )

    start_options = HybridStartOptions(
        cluster_size=cluster_size,
        schedule=schedule,
        presolver_maxiter=presolver_maxiter,
        presolver_tolerance=presolver_tolerance,
        handoff_cluster_tolerance=handoff_cluster_tolerance,
        presolver_batch_size=int(presolver_batch_size),
        sdp_maxiter=tuple(int(value) for value in sdp_maxiter),
        density_coefficient_schedule=density_coefficient_schedule,
        density_samples=density_samples,
        density_parameterization=density_parameterization,
        checkpoint_dir=checkpoint_dir,
        resume=bool(resume),
        final_stage_restarts=_validate_final_stage_restarts(
            final_stage_restarts
        ),
    )
    worker_inputs = [
        HybridWorkerInput(
            start_index=start_index,
            candidate=candidate,
            options=start_options,
        )
        for start_index, candidate in enumerate(candidates)
    ]
    records = _execute_hybrid_starts(
        worker_inputs, parallel_workers, progress, num_starts
    )
    return _aggregate_hybrid_records(
        records, num_starts, parallel_workers, density_coefficient_schedule
    )


def _run_workers_in_pool(function, workers, parallel_workers):
    """Run workers in spawned processes, isolating fork-unsafe thread state.

    Forked workers inherit initialized BLAS/IPOPT/Jupyter threads and can die
    abruptly; ``spawn`` avoids that, and any worker whose process is still
    lost to an abrupt pool failure is returned for a serial in-process rerun.
    """
    outcomes = []
    broken = []
    warning_counts = _solver_warning_counts.get()
    with ProcessPoolExecutor(
        max_workers=parallel_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {}
        for worker in workers:
            try:
                if warning_counts is None:
                    future = executor.submit(function, worker)
                else:
                    future = executor.submit(_run_with_solver_warning_counts, function, worker)
                futures[future] = worker
            except BrokenProcessPool:
                broken.append(worker)
        for future in as_completed(futures):
            worker = futures[future]
            try:
                result = future.result()
                if warning_counts is not None:
                    result, worker_counts = result
                    warning_counts.update(worker_counts)
                outcomes.append((worker, result, None))
            except BrokenProcessPool:
                broken.append(worker)
            except (RuntimeError, ValueError) as error:
                outcomes.append((worker, None, error))
    return outcomes, broken


def _execute_hybrid_starts(
    worker_inputs, parallel_workers, progress, total_starts,
):
    records = []
    serial = list(worker_inputs)
    if parallel_workers > 1:
        outcomes, serial = _run_workers_in_pool(
            _run_hybrid_start, worker_inputs, parallel_workers
        )
        for worker, record, error in outcomes:
            if error is not None:
                record = _failure_record(worker.start_index, [], error)
            records.append(record)
            if progress:
                _report_start_progress(record, total_starts)
        if serial and progress:
            print(
                "The process pool terminated abruptly; rerunning "
                f"{len(serial)} start(s) serially in-process."
            )
    for worker in sorted(serial, key=lambda item: item.start_index):
        record = _run_hybrid_start(worker)
        records.append(record)
        if progress:
            _report_start_progress(record, total_starts)
    records.sort(key=lambda record: record.start_index)
    return records


def _aggregate_hybrid_records(
    records, num_starts, parallel_workers, density_coefficient_schedule,
):
    failures = [
        record.failure for record in records
        if record.failure is not None
    ]
    indexed_results = [
        (record.start_index, record.result)
        for record in records
        if record.result is not None
    ]
    if not indexed_results:
        details = "; ".join(
            f"start {failure.start_index}: {failure.message}"
            for failure in failures
        )
        raise RuntimeError(
            "Every hybrid optimization start failed before returning a result. "
            + details
        )

    successful = [
        item for item in indexed_results if bool(item[1].success)
    ]
    if successful:
        best_index, best = min(
            successful, key=lambda item: float(item[1].fun)
        )
    else:
        best_index, best = min(indexed_results, key=_hybrid_result_rank)
    aggregate = opt.OptimizeResult(best)
    aggregate.best_start_index = best_index
    aggregate.num_starts = num_starts
    aggregate.num_successful_starts = len(successful)
    aggregate.start_results = [
        result for _, result in indexed_results
    ]
    aggregate.start_failures = [
        failure.as_dict() for failure in failures
    ]
    aggregate.parallel_workers = parallel_workers
    aggregate.hybrid = True
    aggregate.density_coefficient_schedule = density_coefficient_schedule
    if not successful:
        aggregate.message = (
            f"No hybrid start converged ({len(successful)}/{num_starts}). "
            f"Best run {best_index}: {best.message}"
        )
    return aggregate


@dataclass(frozen=True)
class ScreeningOptions:
    cluster_size: int
    L: int
    M: int
    maxiter: int
    tolerance: float
    handoff_cluster_tolerance: float
    batch_size: int
    density_samples: int
    density_parameterization: str
    feasibility_margin: float = 1e-6


@dataclass(frozen=True)
class ScreeningWorkerInput:
    candidate_index: int
    candidate: tuple[np.ndarray, np.ndarray, np.ndarray]
    family: str
    options: ScreeningOptions


@dataclass
class ScreeningRecord:
    candidate_index: int
    family: str
    result: opt.OptimizeResult | None
    failure: StartFailure | None = None


def _screening_signature(worker):
    digest = hashlib.sha256()
    for array in worker.candidate:
        values = np.ascontiguousarray(array, dtype=float)
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    options = worker.options
    payload = {
        "stage": "screening",
        "cluster_size": options.cluster_size,
        "L": options.L,
        "M": options.M,
        "maxiter": options.maxiter,
        "tolerance": options.tolerance,
        "handoff_cluster_tolerance": options.handoff_cluster_tolerance,
        "batch_size": options.batch_size,
        "density_samples": options.density_samples,
        "density_parameterization": options.density_parameterization,
        "feasibility_margin": options.feasibility_margin,
    }
    digest.update(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return digest.hexdigest()


def _run_screening_candidate(worker):
    centers, radii, rho_coeffs = worker.candidate
    options = worker.options
    try:
        result = optimize_extremal_steklov_epigraph(
            centers,
            radii,
            rho_coeffs,
            cluster_size=options.cluster_size,
            L=options.L,
            M=options.M,
            density_samples=options.density_samples,
            density_parameterization=options.density_parameterization,
            maxiter=options.maxiter,
            tolerance=options.tolerance,
            handoff_cluster_tolerance=options.handoff_cluster_tolerance,
            batch_size=options.batch_size,
            feasibility_margin=options.feasibility_margin,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        return ScreeningRecord(
            candidate_index=worker.candidate_index,
            family=worker.family,
            result=None,
            failure=StartFailure.from_error(
                worker.candidate_index, error, stage="screening"
            ),
        )
    return ScreeningRecord(
        candidate_index=worker.candidate_index,
        family=worker.family,
        result=result,
    )


def _checkpoint_screening_record(checkpoint_dir, record, signature):
    if checkpoint_dir is None:
        return
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"screen-{record.candidate_index:03d}"
    metadata = {
        "schema_version": 1,
        "signature": signature,
        "candidate_index": record.candidate_index,
        "family": record.family,
    }
    if record.failure is not None:
        metadata["failure"] = record.failure.as_dict()
    else:
        result = record.result
        metadata.update(
            success=bool(result.success),
            message=str(result.message),
            fun=float(result.fun),
            nit=int(getattr(result, "nit", 0)),
        )
        np.savez_compressed(
            stem.with_suffix(".npz"),
            centers=np.asarray(result.centers, float),
            radii=np.asarray(result.radii, float),
            rho_coeffs=np.asarray(result.rho_coeffs, float),
        )
    stem.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _load_screening_record(checkpoint_dir, worker, signature):
    if checkpoint_dir is None:
        return None
    stem = Path(checkpoint_dir) / f"screen-{worker.candidate_index:03d}"
    metadata_path = stem.with_suffix(".json")
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if metadata.get("signature") != signature:
        return None
    if "failure" in metadata:
        failure = metadata["failure"]
        return ScreeningRecord(
            candidate_index=worker.candidate_index,
            family=worker.family,
            result=None,
            failure=StartFailure(
                start_index=failure.get("start_index", worker.candidate_index),
                error_type=failure.get("error_type", "RuntimeError"),
                message=failure.get("message", ""),
                stage=failure.get("stage", "screening"),
            ),
        )
    npz_path = stem.with_suffix(".npz")
    if not npz_path.exists():
        return None
    with np.load(npz_path) as checkpoint:
        centers = checkpoint["centers"]
        radii = checkpoint["radii"]
        rho_coeffs = checkpoint["rho_coeffs"]
    result = opt.OptimizeResult(
        x=pack_params(centers, radii, rho_coeffs),
        fun=float(metadata["fun"]),
        success=bool(metadata["success"]),
        message=str(metadata.get("message", "Resumed screening checkpoint.")),
        nit=metadata.get("nit"),
        centers=centers,
        radii=radii,
        rho_coeffs=rho_coeffs,
        backend="checkpoint",
    )
    return ScreeningRecord(
        candidate_index=worker.candidate_index,
        family=worker.family,
        result=result,
    )


def _report_screening_summary(records):
    successes = [
        record for record in records if record.result is not None
    ]
    summary = (
        f"Screened {len(records)} candidates: {len(successes)} succeeded, "
        f"{len(records) - len(successes)} failed."
    )
    if successes:
        best = min(float(record.result.fun) for record in successes)
        summary += f" Best normalized eigenvalue {-best:.6f}."
    print(summary)


def _screen_candidates(
    candidates, families, options, parallel_workers, progress,
    checkpoint_dir, resume,
):
    workers = [
        ScreeningWorkerInput(index, candidate, family, options)
        for index, (candidate, family) in enumerate(zip(candidates, families))
    ]
    signatures = {
        worker.candidate_index: _screening_signature(worker)
        for worker in workers
    }
    records = {}
    pending = []
    for worker in workers:
        cached = (
            _load_screening_record(
                checkpoint_dir, worker, signatures[worker.candidate_index]
            )
            if resume
            else None
        )
        if cached is not None:
            records[worker.candidate_index] = cached
        else:
            pending.append(worker)

    def finish(record):
        records[record.candidate_index] = record
        _checkpoint_screening_record(
            checkpoint_dir, record, signatures[record.candidate_index]
        )

    if parallel_workers == 1:
        for worker in pending:
            finish(_run_screening_candidate(worker))
    else:
        outcomes, broken = _run_workers_in_pool(
            _run_screening_candidate, pending, parallel_workers
        )
        for worker, record, error in outcomes:
            if error is not None:
                record = ScreeningRecord(
                    candidate_index=worker.candidate_index,
                    family=worker.family,
                    result=None,
                    failure=StartFailure.from_error(
                        worker.candidate_index, error, stage="screening"
                    ),
                )
            finish(record)
        if broken:
            if progress:
                print(
                    "The process pool terminated abruptly; rerunning "
                    f"{len(broken)} screening candidate(s) serially "
                    "in-process."
                )
            for worker in sorted(
                broken, key=lambda item: item.candidate_index
            ):
                finish(_run_screening_candidate(worker))
    ordered = [records[index] for index in sorted(records)]
    if progress:
        _report_screening_summary(ordered)
    return ordered


def _configuration_fingerprint(centers, radii):
    """Rank configurations invariantly to rotations and reflections about the origin."""
    centers = np.asarray(centers, float).reshape(-1, 2)
    radii = np.asarray(radii, float)
    origin_distances = np.linalg.norm(centers, axis=1)
    pairwise = np.linalg.norm(
        centers[:, None, :] - centers[None, :, :], axis=-1
    )
    upper = pairwise[np.triu_indices(len(centers), k=1)]
    return np.concatenate(
        (np.sort(radii), np.sort(origin_distances), np.sort(upper))
    )


def _select_promotion_candidates(screening_records, basin_tolerance):
    """Order screened candidates by objective, keeping one per distinct basin."""
    ranked = sorted(
        (
            record for record in screening_records
            if record.result is not None
        ),
        key=lambda record: float(record.result.fun),
    )
    selected = []
    for record in ranked:
        fingerprint = _configuration_fingerprint(
            record.result.centers, record.result.radii
        )
        duplicate = False
        for kept, kept_fingerprint in selected:
            same_value = (
                abs(float(record.result.fun) - float(kept.result.fun))
                <= basin_tolerance * max(1., abs(float(kept.result.fun)))
            )
            same_geometry = bool(
                np.max(np.abs(fingerprint - kept_fingerprint))
                <= basin_tolerance
            )
            if same_value and same_geometry:
                duplicate = True
                break
        if not duplicate:
            selected.append((record, fingerprint))
    return [record for record, _ in selected]


def _candidate_resolvable_at_level(
    record, cluster_size, level, density_parameterization,
):
    """Check the screened geometry solves at the stage and validation resolutions.

    Coarse screening can accept geometries (for example holes close to the
    outer boundary) whose quadrature is unresolved at the stage resolutions,
    which would fail immediately after promotion.
    """
    result = record.result
    params = pack_params(result.centers, result.radii, result.rho_coeffs)
    for L, M in (
        (level.L, level.M),
        (level.validation_L, level.validation_M),
    ):
        try:
            normalized_eigenvalue_cluster(
                params,
                len(result.radii),
                result.rho_coeffs.shape[1],
                cluster_size,
                L,
                M,
                density_parameterization,
            )
        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
            BoundaryDensityError,
        ):
            return False
    return True


def discover_extremal_steklov_hybrid(
    num_holes, cluster_size=3, L=1600, M=32,
    num_candidates=32, top_k=3, random_seed=0,
    structural_asymmetry=.03, num_density_coeffs=9,
    screening_L=400, screening_M=12, screening_maxiter=60,
    screening_tolerance=1e-4, basin_tolerance=.02,
    presolve_feasibility_margin=.05,
    parallel_workers=None, resolution_schedule=None,
    presolver_maxiter=100, presolver_tolerance=1e-5,
    handoff_cluster_tolerance=1e-3, presolver_batch_size=100,
    sdp_maxiter=(50, 100, 300), density_coefficient_schedule=None,
    density_samples=128, density_parameterization="log_fourier",
    checkpoint_dir=None, resume=True, progress=True,
    final_stage_restarts=0,
):
    """Discover extremal domains without a warm start.

    Structured ring and center-plus-ring candidates are screened with a
    coarse-resolution epigraph presolve; the best representatives of
    distinct basins are promoted to the full staged hybrid pipeline. The
    presolve stages keep ``presolve_feasibility_margin`` of clearance between
    holes and the outer boundary so the coarse model cannot drift into
    pinched geometries that finer resolutions cannot resolve. The returned
    aggregate matches :func:`optimize_extremal_steklov_hybrid` with
    additional ``screening_results`` and promotion metadata.
    """
    if (
        not isinstance(top_k, (int, np.integer))
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")
    if any(
        not isinstance(value, (int, np.integer)) or value < 1
        for value in (screening_L, screening_M, screening_maxiter)
    ):
        raise ValueError("Screening resolutions and iterations must be positive integers.")
    if not np.isfinite(basin_tolerance) or basin_tolerance <= 0:
        raise ValueError("basin_tolerance must be positive and finite.")
    if (
        not np.isfinite(presolve_feasibility_margin)
        or presolve_feasibility_margin < 0
    ):
        raise ValueError(
            "presolve_feasibility_margin must be finite and nonnegative."
        )
    if (
        parallel_workers is not None
        and (
            not isinstance(parallel_workers, (int, np.integer))
            or parallel_workers < 1
        )
    ):
        raise ValueError("parallel_workers must be a positive integer or None.")
    if not isinstance(resume, (bool, np.bool_)) or not isinstance(
        progress, (bool, np.bool_)
    ):
        raise ValueError("resume and progress must be booleans.")
    if (
        not isinstance(sdp_maxiter, (tuple, list))
        or not sdp_maxiter
        or any(
            not isinstance(value, (int, np.integer)) or value < 1
            for value in sdp_maxiter
        )
    ):
        raise ValueError("sdp_maxiter must contain positive iteration limits.")
    schedule = _validate_resolution_schedule(
        default_resolution_schedule(L, M)
        if resolution_schedule is None
        else resolution_schedule
    )
    density_coefficient_schedule = _validate_density_coefficient_schedule(
        density_coefficient_schedule, num_density_coeffs
    )
    candidates, families = generate_structured_candidates(
        num_holes,
        num_candidates=num_candidates,
        random_seed=random_seed,
        num_density_coeffs=num_density_coeffs,
        density_samples=density_samples,
        density_parameterization=density_parameterization,
        asymmetry=structural_asymmetry,
        feasibility_margin=presolve_feasibility_margin,
    )
    if parallel_workers is None:
        parallel_workers = min(
            len(candidates), max(1, min(4, os.cpu_count() or 1))
        )

    screening_options = ScreeningOptions(
        cluster_size=cluster_size,
        L=screening_L,
        M=screening_M,
        maxiter=screening_maxiter,
        tolerance=screening_tolerance,
        handoff_cluster_tolerance=handoff_cluster_tolerance,
        batch_size=int(presolver_batch_size),
        density_samples=density_samples,
        density_parameterization=density_parameterization,
        feasibility_margin=presolve_feasibility_margin,
    )
    screening_records = _screen_candidates(
        candidates,
        families,
        screening_options,
        parallel_workers,
        progress,
        checkpoint_dir,
        resume,
    )
    basins = _select_promotion_candidates(screening_records, basin_tolerance)
    if not basins:
        details = "; ".join(
            f"candidate {record.candidate_index}: {record.failure.message}"
            for record in screening_records
            if record.failure is not None
        )
        raise RuntimeError(
            "Every screening candidate failed before promotion. " + details
        )

    start_options = HybridStartOptions(
        cluster_size=cluster_size,
        schedule=schedule,
        presolver_maxiter=presolver_maxiter,
        presolver_tolerance=presolver_tolerance,
        handoff_cluster_tolerance=handoff_cluster_tolerance,
        presolver_batch_size=int(presolver_batch_size),
        sdp_maxiter=tuple(int(value) for value in sdp_maxiter),
        density_coefficient_schedule=density_coefficient_schedule,
        density_samples=density_samples,
        density_parameterization=density_parameterization,
        checkpoint_dir=checkpoint_dir,
        resume=bool(resume),
        presolver_feasibility_margin=presolve_feasibility_margin,
        final_stage_restarts=_validate_final_stage_restarts(
            final_stage_restarts
        ),
    )
    # Continue to the next wave unless one start actually converged.
    first_level = schedule[0]
    remaining = iter(basins)
    promoted = []
    unresolvable = []
    all_records = []
    while True:
        wave = []
        for record in remaining:
            if _candidate_resolvable_at_level(
                record, cluster_size, first_level, density_parameterization
            ):
                wave.append(record)
                if len(wave) == top_k:
                    break
            else:
                unresolvable.append(record)
        if not wave:
            break
        if progress:
            summary = ", ".join(
                f"candidate {record.candidate_index} ({record.family}, "
                f"normalized eigenvalue {-float(record.result.fun):.4f})"
                for record in wave
            )
            print(
                f"Promoting {len(wave)} distinct basin(s): {summary}."
            )
        worker_inputs = [
            HybridWorkerInput(
                start_index=len(promoted) + offset,
                candidate=(
                    record.result.centers,
                    record.result.radii,
                    record.result.rho_coeffs,
                ),
                options=start_options,
            )
            for offset, record in enumerate(wave)
        ]
        records = _execute_hybrid_starts(
            worker_inputs,
            min(parallel_workers, len(worker_inputs)),
            progress,
            len(worker_inputs),
        )
        promoted.extend(wave)
        all_records.extend(records)
        if any(
            record.result is not None and record.result.success
            for record in records
        ):
            break
        if progress:
            print(
                "No promoted start in this wave converged; "
                "promoting the next distinct basins."
            )
    if not promoted:
        raise RuntimeError(
            f"All {len(unresolvable)} distinct screened basins are "
            f"unresolvable at the first resolution level "
            f"(L={first_level.L}, M={first_level.M}; validation "
            f"L={first_level.validation_L}, M={first_level.validation_M}). "
            "Increase L and M or reduce screening aggressiveness."
        )
    aggregate = _aggregate_hybrid_records(
        all_records,
        len(promoted),
        parallel_workers,
        density_coefficient_schedule,
    )
    aggregate.discovery = True
    aggregate.num_candidates = len(candidates)
    aggregate.candidate_families = list(families)
    aggregate.promoted_candidate_indices = [
        record.candidate_index for record in promoted
    ]
    aggregate.promoted_families = [record.family for record in promoted]
    aggregate.unresolvable_candidate_indices = [
        record.candidate_index for record in unresolvable
    ]
    aggregate.screening_results = [
        {
            "candidate_index": record.candidate_index,
            "family": record.family,
            "fun": (
                float(record.result.fun)
                if record.result is not None
                else None
            ),
            "nit": (
                getattr(record.result, "nit", None)
                if record.result is not None
                else None
            ),
            "failure": (
                record.failure.as_dict()
                if record.failure is not None
                else None
            ),
        }
        for record in screening_records
    ]
    return aggregate
