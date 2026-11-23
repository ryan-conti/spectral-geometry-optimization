import numpy as np

from .domain import boundary_quadrature
from .reconstruction_optimization import (
    equation_18_residuals, optimize_equation_18,
    sample_equation_18_boundary, sample_equation_18_interior,
)
from .harmonic_basis import evaluate_harmonic_eigenspace
from .quadrature import interior_quadrature


def _interior_surface_metrics(
    omega, reconstruction, radial_points, angular_points, immersion_tolerance,
):
    z, area_weights = interior_quadrature(
        omega, radial_points, angular_points, 0.217
    )
    _, gradients, hessians = evaluate_harmonic_eigenspace(
        z,
        reconstruction.centers,
        reconstruction.radii,
        reconstruction.M,
        reconstruction.coefficients @ reconstruction.matrix,
        return_hessians=True,
    )
    ux, uy = gradients[:, :, 0], gradients[:, :, 1]
    cross = np.cross(ux, uy)
    jacobian = np.linalg.norm(cross, axis=1)
    immersed = jacobian > immersion_tolerance
    normal = np.divide(
        cross,
        jacobian[:, None],
        out=np.zeros_like(cross),
        where=immersed[:, None],
    )
    E = np.sum(ux**2, axis=1)
    F = np.sum(ux * uy, axis=1)
    G = np.sum(uy**2, axis=1)
    e = np.sum(normal * hessians[:, :, 0, 0], axis=1)
    f = np.sum(normal * hessians[:, :, 0, 1], axis=1)
    g = np.sum(normal * hessians[:, :, 1, 1], axis=1)
    curvature = np.divide(
        np.abs(G * e - 2 * F * f + E * g),
        2 * jacobian**2,
        out=np.full_like(jacobian, np.inf),
        where=immersed,
    )
    directions = np.column_stack(
        (np.cos(np.angle(z)), np.sin(np.angle(z)))
    )
    tangent_directions = np.column_stack(
        (-directions[:, 1], directions[:, 0])
    )
    radial = np.einsum("pnd,pd->pn", gradients, directions)
    tangential = np.einsum(
        "pnd,pd->pn", gradients, tangent_directions
    )
    return {
        "area_weights": area_weights,
        "radial_derivatives": radial,
        "tangential_derivatives": tangential,
        "jacobian": jacobian,
        "immersed": immersed,
        "curvature": curvature,
        "conformal_scale": np.abs(
            np.sum(radial**2 - tangential**2, axis=1)
        ),
        "conformal_angle": np.abs(
            np.sum(radial * tangential, axis=1)
        ),
        "harmonic_residual": np.linalg.norm(
            hessians[:, :, 0, 0] + hessians[:, :, 1, 1],
            axis=1,
        ),
    }


def _boundary_surface_metrics(
    omega, reconstruction, boundary_points, immersion_tolerance,
):
    points, normals, density, weights, counts = boundary_quadrature(
        omega, boundary_points, 0.371, 8 * reconstruction.M + 8
    )
    boundary_z = points[:, 0] + 1j * points[:, 1]
    values, gradients = evaluate_harmonic_eigenspace(
        boundary_z,
        reconstruction.centers,
        reconstruction.radii,
        reconstruction.M,
        reconstruction.coefficients @ reconstruction.matrix,
    )
    normal_derivative = np.einsum("pnd,pd->pn", gradients, normals)
    planar_tangents = np.column_stack((-normals[:, 1], normals[:, 0]))
    tangent = np.einsum(
        "pnd,pd->pn", gradients, planar_tangents
    )
    tangent_norm2 = np.sum(tangent**2, axis=1)
    tangential_part = np.divide(
        np.sum(normal_derivative * tangent, axis=1),
        tangent_norm2,
        out=np.zeros_like(tangent_norm2),
        where=tangent_norm2 > immersion_tolerance**2,
    )
    conormal = normal_derivative - tangential_part[:, None] * tangent
    denominator = (
        np.linalg.norm(conormal, axis=1)
        * np.linalg.norm(values, axis=1)
    )
    regular = (
        (denominator > immersion_tolerance)
        & (tangent_norm2 > immersion_tolerance**2)
    )
    cosine = np.divide(
        np.sum(conormal * values, axis=1),
        denominator,
        out=np.full_like(denominator, np.nan),
        where=regular,
    )
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    angles[~regular] = np.inf
    sigma = np.mean(reconstruction.sigmas)
    return {
        "weights": weights,
        "counts": counts,
        "values": values,
        "sphere": np.abs(np.sum(values**2, axis=1) - 1),
        "angles": angles,
        "regular": regular,
        "steklov": np.linalg.norm(
            normal_derivative - sigma * density[:, None] * values,
            axis=1,
        ),
    }


def validate_surface(
    omega, reconstruction, boundary_points=2400, radial_points=90, angular_points=320,
    sphere_tolerance=1e-3, curvature_tolerance=1e-2, angle_tolerance_degrees=1.0,
    immersion_tolerance=1e-10,
):
    if reconstruction.matrix.shape != (3, 3):
        raise ValueError("Geometric surface validation requires a three-dimensional map.")
    if not reconstruction.full_dimensional:
        raise ValueError("A rank-deficient map cannot be validated as an immersed surface.")
    interior = _interior_surface_metrics(
        omega,
        reconstruction,
        radial_points,
        angular_points,
        immersion_tolerance,
    )
    boundary = _boundary_surface_metrics(
        omega,
        reconstruction,
        boundary_points,
        immersion_tolerance,
    )
    residuals = equation_18_residuals(
        np.eye(3).ravel(),
        boundary["values"],
        interior["radial_derivatives"],
        interior["tangential_derivatives"],
        boundary["weights"],
        interior["area_weights"],
    )
    boundary_count = len(boundary["weights"])
    interior_count = len(interior["area_weights"])
    failures = []
    if np.max(boundary["sphere"]) > sphere_tolerance:
        failures.append("boundary sphere tolerance")
    if np.max(interior["curvature"]) > curvature_tolerance:
        failures.append("mean curvature tolerance")
    if np.max(boundary["angles"]) >= angle_tolerance_degrees:
        failures.append("free-boundary angle tolerance")
    if not np.all(interior["immersed"]) or not np.all(boundary["regular"]):
        failures.append("immersion degeneracy")
    report = {
        "passed": not failures, "failures": failures,
        "boundary_sphere_error": float(np.max(boundary["sphere"])),
        "conformal_scale_error": float(
            np.max(interior["conformal_scale"])
        ),
        "conformal_angle_error": float(
            np.max(interior["conformal_angle"])
        ),
        "mean_curvature_max": float(np.max(interior["curvature"])),
        "free_boundary_angle_max_degrees": float(
            np.max(boundary["angles"])
        ),
        "immersion_jacobian_min": float(
            np.min(interior["jacobian"])
        ),
        "harmonic_residual_max": float(
            np.max(interior["harmonic_residual"])
        ),
        "steklov_residual_max": float(np.max(boundary["steklov"])),
        "objective_components": {
            "sphere": float(np.sum(residuals[:boundary_count]**2)),
            "conformal_scale": float(np.sum(residuals[boundary_count:boundary_count + interior_count]**2)),
            "conformal_angle": float(np.sum(residuals[boundary_count + interior_count:]**2)),
        },
        "boundary_components": [],
        "sampling": {"boundary": boundary_count, "interior": interior_count,
                     "boundary_offset": 0.371, "interior_offset_radians": 0.217},
    }
    start = 0
    for count in boundary["counts"]:
        stop = start + count
        report["boundary_components"].append({
            "sphere_error": float(
                np.max(boundary["sphere"][start:stop])
            ),
            "angle_max_degrees": float(
                np.max(boundary["angles"][start:stop])
            ),
            "steklov_residual_max": float(
                np.max(boundary["steklov"][start:stop])
            ),
        })
        start = stop
    return report


def compare_equation18_quadrature(
    omega, reconstruction, boundary_points=1920, radial_points=100, angular_points=320,
):
    boundary, weights = sample_equation_18_boundary(
        omega, reconstruction.coefficients, reconstruction.M, boundary_points, angular_offset=0.371
    )
    dr, dt, area = sample_equation_18_interior(
        omega, reconstruction.coefficients, reconstruction.M, radial_points, angular_points,
        angular_offset=0.217,
    )
    refined = optimize_equation_18(boundary, dr, dt, weights, area)
    return {
        "relative_metric_change": float(np.linalg.norm(refined.metric - reconstruction.metric)
                                       / np.linalg.norm(reconstruction.metric)),
        "objective_change": float(abs(refined.J - reconstruction.J)),
        "refined_J": float(refined.J),
    }
