import hashlib
import json
import os
import sys
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.optimize as opt

from .domain import BoundaryDensityError, Omega, pack_params, unpack_params
from .multiplicity_aware_optimization import (
    domain_constraint_jacobian,
    domain_constraint_values,
    generate_multistart_candidates,
    normalized_eigenvalue_branches_and_jacobian,
    optimize_extremal_steklov,
    optimizer_bounds,
)
from .optimization_records import StartFailure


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


class _InvalidEpigraphDomain(ValueError):
    pass


class _EpigraphModel:
    def __init__(
        self, num_holes, num_rho_coeffs, cluster_size, L, M,
        density_samples, density_parameterization,
    ):
        self.num_holes = num_holes
        self.num_rho_coeffs = num_rho_coeffs
        self.cluster_size = cluster_size
        self.L = L
        self.M = M
        self.density_samples = density_samples
        self.density_parameterization = density_parameterization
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
):
    """Run a CyIpopt epigraph presolve before multiplicity polishing."""
    if (
        not isinstance(maxiter, (int, np.integer))
        or maxiter < 1
        or not np.isfinite(tolerance)
        or tolerance <= 0
        or not np.isfinite(handoff_cluster_tolerance)
        or handoff_cluster_tolerance <= 0
    ):
        raise ValueError("Presolver iteration limits and tolerances must be positive.")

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
    )
    initial_values, _ = model.branches(params)
    level = float(
        np.min(initial_values)
        - max(1e-6, 1e-6 * abs(np.min(initial_values)))
    )
    variables = np.concatenate((params, [level]))
    lower = np.concatenate((parameter_bounds[:, 0], [-np.inf]))
    upper = np.concatenate((parameter_bounds[:, 1], [np.inf]))

    result = _ipopt_epigraph_solve(
        model, variables, lower, upper, maxiter, tolerance
    )

    solver_variables = np.asarray(result.x, float)
    solver_params = solver_variables[:-1]
    solver_geometry = (
        domain_constraint_values(
            solver_params,
            num_holes,
            num_rho_coeffs,
            density_samples=density_samples,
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
        nit=int(getattr(result, "nit", 0)),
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
        "sdp_maxiter": options.sdp_maxiter,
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
    return HybridStartRecord(
        start_index=start_index,
        result=None,
        stage_results=stage_results,
        failure=StartFailure.from_error(start_index, error),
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
        level = options.schedule[level_index]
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
        stage_results.append(final)
        _checkpoint_result(
            options.checkpoint_dir,
            worker.start_index,
            f"resolution-{level_index}",
            final,
            signature,
        )
        centers, radii, rho_coeffs = (
            final.centers,
            final.radii,
            final.rho_coeffs,
        )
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
            )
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
        return _failure_record(start_index, stage_results, error)

    final.hybrid = True
    final.start_index = start_index
    final.presolve = presolve
    final.stage_results = stage_results
    final.resolution_schedule = [
        level.as_tuple() for level in options.schedule
    ]
    final.resumed_from = resumed_from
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


def optimize_extremal_steklov_hybrid(
    initial_centers, initial_radii, initial_rho_coeffs, cluster_size=3,
    L=1600, M=32, num_starts=8, random_seed=0,
    center_perturbation=.08, radius_perturbation=.15,
    density_perturbation=.15,
    parallel_workers=None, resolution_schedule=None,
    presolver_maxiter=100, presolver_tolerance=1e-5,
    handoff_cluster_tolerance=1e-3, sdp_maxiter=(50, 100, 300),
    density_samples=128, density_parameterization="log_fourier",
    checkpoint_dir=None, resume=True, progress=True,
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
        sdp_maxiter=tuple(int(value) for value in sdp_maxiter),
        density_samples=density_samples,
        density_parameterization=density_parameterization,
        checkpoint_dir=checkpoint_dir,
        resume=bool(resume),
    )
    worker_inputs = [
        HybridWorkerInput(
            start_index=start_index,
            candidate=candidate,
            options=start_options,
        )
        for start_index, candidate in enumerate(candidates)
    ]
    records = []
    if parallel_workers == 1:
        for worker in worker_inputs:
            record = _run_hybrid_start(worker)
            records.append(record)
            if progress:
                _report_start_progress(record, num_starts)
    else:
        with ProcessPoolExecutor(max_workers=parallel_workers) as executor:
            futures = {
                executor.submit(_run_hybrid_start, worker): worker.start_index
                for worker in worker_inputs
            }
            for future in as_completed(futures):
                start_index = futures[future]
                try:
                    records.append(future.result())
                except (RuntimeError, ValueError) as error:
                    records.append(
                        _failure_record(start_index, [], error)
                    )
                if progress:
                    _report_start_progress(records[-1], num_starts)
    records.sort(key=lambda record: record.start_index)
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
    if not successful:
        aggregate.message = (
            f"No hybrid start converged ({len(successful)}/{num_starts}). "
            f"Best run {best_index}: {best.message}"
        )
    return aggregate
