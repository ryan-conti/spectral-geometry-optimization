import numpy as np


class BoundaryDensityError(ValueError):
    """A boundary density is nonpositive or not representable as a finite float."""


class Omega:
    def __init__(self, centers, radii, rho_coeffs, density_parameterization="fourier"):
        centers = np.asarray(centers, dtype=float).reshape(-1, 2)
        radii = np.asarray(radii, dtype=float)
        rho_coeffs = np.asarray(rho_coeffs, dtype=float)
        if radii.ndim != 1 or len(centers) != len(radii):
            raise ValueError("Provide one planar center per hole radius.")
        if (rho_coeffs.ndim != 2 or rho_coeffs.shape[0] != len(radii) + 1
                or rho_coeffs.shape[1] % 2 != 1):
            raise ValueError("Density coefficients must contain a mean and cosine/sine pairs.")
        if not all(np.all(np.isfinite(a)) for a in (centers, radii, rho_coeffs)):
            raise ValueError("Geometry and density coefficients must be finite.")
        if density_parameterization not in ("fourier", "log_fourier"):
            raise ValueError("Unknown density parameterization.")
        if np.any(radii <= 0) or np.any(np.linalg.norm(centers, axis=1) + radii >= 1):
            raise ValueError("Holes must have positive radii and lie strictly inside the disk.")
        for i in range(len(radii)):
            for j in range(i):
                if np.linalg.norm(centers[i] - centers[j]) <= radii[i] + radii[j]:
                    raise ValueError("Hole boundaries must be strictly disjoint.")
        self.density_parameterization = density_parameterization
        self.outer = Disk(0.0, 0.0, 1.0, rho_coeffs[0], False, density_parameterization)
        self.holes = [
            Disk(
                x=centers[i, 0],
                y=centers[i, 1],
                radius=radii[i],
                rho_coeffs=rho_coeffs[i + 1],
                hole=True,
                density_parameterization=density_parameterization,
            )
            for i in range(len(radii))
        ]

    @property
    def boundary_components(self):
        return (self.outer, *self.holes)

    def optimization_parameters(self):
        """Return copies of the arrays used by the optimization APIs."""
        centers = np.array(
            [[hole.x, hole.y] for hole in self.holes], dtype=float
        ).reshape(-1, 2)
        radii = np.array([hole.radius for hole in self.holes])
        rho_coeffs = np.vstack(
            [component.rho_coeffs for component in self.boundary_components]
        )
        return centers, radii, rho_coeffs

    def validate_geometry(self):
        centers, radii, _ = self.optimization_parameters()
        if np.any(radii <= 0):
            raise ValueError("Hole radii must be positive.")
        if len(radii) and np.any(
            np.linalg.norm(centers, axis=1) + radii >= self.outer.radius
        ):
            raise ValueError("Every hole must lie strictly inside the outer disk.")
        for first in range(len(radii)):
            for second in range(first + 1, len(radii)):
                if (
                    np.linalg.norm(centers[first] - centers[second])
                    <= radii[first] + radii[second]
                ):
                    raise ValueError("Hole boundaries must be strictly disjoint.")


class Disk:
    def __init__(self, x, y, radius, rho_coeffs, hole, density_parameterization="fourier"):
        self.x = x
        self.y = y
        self.radius = radius
        self.rho_coeffs = rho_coeffs
        self.hole = hole
        self.density_parameterization = density_parameterization

    @staticmethod
    def boundary_angles(n, angular_offset=0.0):
        return 2 * np.pi * (np.arange(n) + angular_offset) / n

    def boundary_points(self, n: int, angular_offset=0.0) -> np.ndarray:
        theta = self.boundary_angles(n, angular_offset)
        x_points = self.x + self.radius * np.cos(theta)
        y_points = self.y + self.radius * np.sin(theta)
        return np.column_stack((x_points, y_points))

    def boundary_normals(self, n: int, angular_offset=0.0) -> np.ndarray:
        theta = self.boundary_angles(n, angular_offset)
        x_normals = np.cos(theta)
        y_normals = np.sin(theta)
        sign = -1 if self.hole else 1
        return np.column_stack((sign * x_normals, sign * y_normals))

    def boundry_normals(self, n: int, angular_offset=0.0) -> np.ndarray:
        """Compatibility alias for the original misspelled method."""
        return self.boundary_normals(n, angular_offset)

    def density(self, theta):
        series = fourier_basis(theta, len(self.rho_coeffs)) @ self.rho_coeffs
        if self.density_parameterization == "log_fourier":
            try:
                with np.errstate(over="raise", under="raise", invalid="raise"):
                    series = np.exp(series)
            except FloatingPointError as error:
                raise BoundaryDensityError(
                    "Boundary density must be finite and strictly positive."
                ) from error
        if not np.all(np.isfinite(series)) or np.any(series <= 0):
            raise BoundaryDensityError("Boundary density must be finite and strictly positive.")
        return series

    def boundary_rho(self, n: int, angular_offset=0.0) -> np.ndarray:
        return self.density(self.boundary_angles(n, angular_offset))

    def density_jacobian(self, theta):
        basis = fourier_basis(theta, len(self.rho_coeffs))
        if self.density_parameterization == "log_fourier":
            return self.density(theta)[:, None] * basis
        return basis


def fourier_basis(theta, count):
    theta = np.asarray(theta)
    columns = [np.ones_like(theta)]
    for k in range(1, (count + 1) // 2):
        columns.extend((np.cos(k * theta), np.sin(k * theta)))
    return np.column_stack(columns)


def fix_log_density_gauge(coefficients):
    """Fix the outer mean log density; normalized eigenvalues are scale invariant."""
    result = np.array(coefficients, dtype=float, copy=True)
    result[:, 0] -= result[0, 0]
    return result


def boundary_quadrature(omega, num_points, angular_offset=0.0, minimum_per_component=3):
    if num_points < 3 or minimum_per_component < 3:
        raise ValueError("Boundary quadrature requires at least three points.")
    disks = omega.boundary_components
    radii = np.array([d.radius for d in disks])
    counts = np.maximum(minimum_per_component, np.round(num_points * radii / radii.sum()).astype(int))
    points = np.vstack([d.boundary_points(n, angular_offset) for d, n in zip(disks, counts)])
    normals = np.vstack([d.boundary_normals(n, angular_offset) for d, n in zip(disks, counts)])
    rho = np.concatenate([d.boundary_rho(n, angular_offset) for d, n in zip(disks, counts)])
    weights = np.concatenate([np.full(n, 2 * np.pi * d.radius / n) for d, n in zip(disks, counts)])
    return points, normals, rho, weights, counts


def pack_params(centers, radii, rho_coeffs):
    return np.concatenate([
        centers.ravel(),
        radii.ravel(),
        rho_coeffs.ravel(),
    ])


def unpack_params(params, num_holes, num_rho_coeffs):
    n_centers = 2 * num_holes
    n_radii = num_holes
    n_rho = (num_holes + 1) * num_rho_coeffs

    centers = params[:n_centers].reshape(num_holes, 2)
    radii = params[n_centers:n_centers + n_radii]
    rho_coeffs = params[n_centers + n_radii:n_centers + n_radii + n_rho]
    rho_coeffs = rho_coeffs.reshape(num_holes + 1, num_rho_coeffs)

    return centers, radii, rho_coeffs


