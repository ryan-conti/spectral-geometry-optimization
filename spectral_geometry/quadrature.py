import numpy as np
from numpy.polynomial.legendre import leggauss


def interior_quadrature(omega, num_radial, num_angular, angular_offset=0.0):
    """Integrate radial intervals clipped exactly against every circular hole."""
    if num_radial < 2 or num_angular < 8:
        raise ValueError("Interior quadrature requires at least 2 radial and 8 angular nodes.")
    cuts = [angular_offset, angular_offset + 2 * np.pi]
    for hole in omega.holes:
        center = hole.x + 1j * hole.y
        distance = abs(center)
        if distance > hole.radius:
            angle = np.angle(center)
            half_width = np.arcsin(hole.radius / distance)
            for tangent in (angle - half_width, angle + half_width):
                cuts.append(angular_offset + (tangent - angular_offset) % (2 * np.pi))
    cuts = np.unique(cuts)
    radial_nodes, radial_weights = leggauss(num_radial)
    points, weights = [], []
    for left, right in zip(cuts[:-1], cuts[1:]):
        count = max(8, int(np.ceil(num_angular * (right - left) / (2 * np.pi))))
        nodes, angular_weights = leggauss(count)
        # A cosine change of variables resolves the square-root tangency endpoints.
        phase = np.pi * (nodes + 1) / 2
        angles = left + (right - left) * (1 - np.cos(phase)) / 2
        angular_weights = angular_weights * (right - left) * np.pi * np.sin(phase) / 4
        for theta, angular_weight in zip(angles, angular_weights):
            direction = np.exp(1j * theta)
            intervals = [(0.0, omega.outer.radius)]
            for hole in omega.holes:
                c = hole.x + 1j * hole.y
                projection = np.real(c * np.conj(direction))
                discriminant = hole.radius**2 - np.imag(c * np.conj(direction))**2
                if discriminant <= 0:
                    continue
                start = max(0.0, projection - np.sqrt(discriminant))
                stop = min(omega.outer.radius, projection + np.sqrt(discriminant))
                if stop <= start:
                    continue
                clipped = []
                for a, b in intervals:
                    if stop <= a or start >= b:
                        clipped.append((a, b))
                    else:
                        if a < start:
                            clipped.append((a, start))
                        if stop < b:
                            clipped.append((stop, b))
                intervals = clipped
            for a, b in intervals:
                radius = a + (radial_nodes + 1) * (b - a) / 2
                points.append(radius * direction)
                weights.append(angular_weight * radial_weights * (b - a) * radius / 2)
    if not points:
        raise ValueError("The quadrature found no interior area.")
    return np.concatenate(points), np.concatenate(weights)
