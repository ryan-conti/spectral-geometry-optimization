"""JSON records of the quantities used by an Equation (18) reconstruction."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .domain import boundary_quadrature

SOLUTION_SCHEMA_VERSION = 1


def harmonic_basis_labels(num_holes, M):
    """Name the columns of ``evaluate_harmonic_eigenspace`` in their stored order."""
    labels = ["1"]
    for k in range(1, M):
        labels.extend((f"Re(z^{k})", f"Im(z^{k})"))
    for hole in range(num_holes):
        for k in range(1, M + 1):
            term = f"(r_{hole + 1}/(z - c_{hole + 1}))^{k}"
            labels.extend((f"Re({term})", f"Im({term})"))
    labels.extend(f"log|z - c_{hole + 1}|" for hole in range(num_holes))
    return labels


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def selected_start_iterations(extremal):
    """Iterations along the path of the selected start only.

    For discovery this is the winning candidate's screening run, then that
    start's presolve and every SDP stage, including final-stage restarts.
    Stages completed before a checkpoint resume are not re-counted.
    """
    stages = []
    if getattr(extremal, "discovery", False):
        candidate = extremal.promoted_candidate_indices[extremal.best_start_index]
        screening = next(
            item for item in extremal.screening_results
            if item["candidate_index"] == candidate
        )
        stages.append({"stage": "screening", "nit": screening.get("nit")})
    stage_results = getattr(extremal, "stage_results", None)
    if stage_results is None:
        stage_results = [extremal]
    sdp_count = 0
    for stage in stage_results:
        if getattr(stage, "multiplicity_aware", False):
            sdp_count += 1
            name = f"sdp-{sdp_count}"
        else:
            name = f"presolve ({getattr(stage, 'backend', 'unknown')})"
        stages.append({"stage": name, "nit": getattr(stage, "nit", None)})
    counts = [stage["nit"] for stage in stages]
    return {
        "total": int(sum(count for count in counts if count is not None)),
        "complete": all(count is not None for count in counts),
        "stages": stages,
    }


def _optimization_record(surface):
    extremal = getattr(surface, "extremal_optimization", None)
    if extremal is None:
        return None
    record = {
        "selected_start_index": getattr(extremal, "best_start_index", 0),
        "success": bool(extremal.success),
        "message": str(extremal.message),
        "resumed_from": getattr(extremal, "resumed_from", None),
        "iterations": selected_start_iterations(extremal),
    }
    if getattr(extremal, "discovery", False):
        record["selected_candidate_index"] = (
            extremal.promoted_candidate_indices[extremal.best_start_index]
        )
        record["selected_candidate_family"] = (
            extremal.promoted_families[extremal.best_start_index]
        )
    return record


def solution_record(surface, *, b=None):
    """Return the reconstruction inputs and outputs of ``surface`` as JSON data.

    Eigenfunction coefficients are the weighted-trace-orthonormalized columns
    actually passed to Equation (18): ``phi_j(z) = sum_k C[k, j] basis_k(z)``
    with ``basis_k`` named by ``basis_labels``.
    """
    omega = surface.omega
    centers, radii, rho_coeffs = omega.optimization_parameters()
    num_holes = len(radii)
    b = num_holes + 1 if b is None else b
    if b != num_holes + 1:
        raise ValueError("b does not match the number of boundary components.")
    M = surface.M
    coefficients = np.asarray(surface.coefficients)
    labels = harmonic_basis_labels(num_holes, M)
    if coefficients.shape[0] != len(labels):
        raise ValueError("Eigenfunction coefficients do not match the harmonic basis.")
    L = surface.L
    # Match normalized_eigenvalue_cluster's boundary-length quadrature.
    _, _, rho, ds, _ = boundary_quadrature(
        omega, L,
        minimum_per_component=max(4 * M + 4, 4 * rho_coeffs.shape[1]),
    )
    boundary_length = float(np.sum(rho * ds))
    sigmas = np.asarray(surface.sigmas, dtype=float)
    record = {
        "schema_version": SOLUTION_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "b": b,
        "elapsed_seconds": getattr(surface, "elapsed_seconds", None),
        "optimization": _optimization_record(surface),
        "domain": {
            "outer_radius": 1.0,
            "hole_centers": centers,
            "hole_radii": radii,
            "density_parameterization": omega.density_parameterization,
            "density_coefficients": rho_coeffs,
            "density_coefficient_layout": (
                "row 0 is the outer circle, row i is hole i; columns are "
                "[mean, cos(theta), sin(theta), cos(2 theta), sin(2 theta), ...]"
                + (" of log(rho)" if omega.density_parameterization == "log_fourier" else "")
            ),
        },
        "eigenvalues": {
            "sigmas": sigmas,
            "weighted_boundary_length": boundary_length,
            "length_normalized_sigmas": sigmas * boundary_length,
            "relative_spread": surface.relative_eigenvalue_spread,
        },
        "eigenfunctions": {
            "boundary_samples_L": L,
            "harmonic_order_M": M,
            "eigensolver": surface.eigensolver,
            "basis_labels": labels,
            "coefficients": coefficients,
        },
        "equation_18": {
            "A": surface.matrix,
            "Q": surface.metric,
            "Q_eigenvalues": surface.metric_eigenvalues,
            "J": surface.J,
            "objective_components": surface.objective_components,
            "boundary_sphere_error": surface.boundary_sphere_error,
            "design_rank": surface.design_rank,
            "design_condition": surface.design_condition,
            "map_rank": surface.map_rank,
            "psd_fallback_used": surface.psd_fallback_used,
            "resolution": getattr(surface, "reconstruction_resolution", None),
        },
    }
    return _json_value(record)


def next_run_index(directory, b):
    """Return one more than the largest ``r{N}-b{b}.json`` index, or 0."""
    pattern = re.compile(rf"r(\d+)-b{b}\.json")
    matches = (pattern.fullmatch(path.name) for path in Path(directory).glob(f"r*-b{b}.json"))
    return max((int(match.group(1)) for match in matches if match), default=-1) + 1


def save_solution(surface, *, b=None, directory="solutions"):
    """Write ``solution_record(surface)`` to a new ``directory/r{N}-b{b}.json``.

    ``N`` counts runs independently for each ``b``; existing logs are never
    overwritten.
    """
    record = solution_record(surface, b=b)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        index = next_run_index(directory, record["b"])
        record["run_index"] = index
        text = json.dumps(record, indent=2) + "\n"
        path = directory / f"r{index}-b{record['b']}.json"
        try:
            with open(path, "x", encoding="utf-8") as file:
                file.write(text)
        except FileExistsError:
            continue
        return path
