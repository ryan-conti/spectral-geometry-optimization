import numpy as np
from scipy.optimize import brentq

from .domain import Omega


def initial_example_domain(b):
    """Create a symmetric initial domain with ``b`` boundary components."""
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 2:
        raise ValueError("b must be an integer of at least 2 boundary components.")

    num_holes = b - 1
    if num_holes == 1:
        centers = np.zeros((1, 2))
        radii = np.array([0.2])
    else:
        center_radius = 0.45
        angles = 2 * np.pi * np.arange(num_holes) / num_holes
        centers = center_radius * np.column_stack((np.cos(angles), np.sin(angles)))
        neighbor_distance = 2 * center_radius * np.sin(np.pi / num_holes)
        hole_radius = 0.35 * min(neighbor_distance, 1 - center_radius)
        radii = np.full(num_holes, hole_radius)

    log_density_means = np.concatenate(([0.0], np.log(1 / radii)))
    return Omega(
        centers,
        radii,
        log_density_means[:, None],
        density_parameterization="log_fourier",
    )


def critical_catenoid_domain():
    t = brentq(lambda t: t * np.tanh(t) - 1, 1, 2)
    s = np.exp(-2 * t)
    return Omega([[0, 0]], [s], [[1], [1 / s]])


def near_extremal_b3_domain():
    """The existing approximate fixture, not a paper-accuracy optimized surface."""
    return Omega(
        [[-0.14196083, -0.09912613], [0.14296381, 0.02261720]],
        [0.08270730, 0.08258307],
        [
            [1.0, 0.00143216, -0.06887950, -0.17131283, -0.18286818,
             -0.02288570, 0.01886242, 0.00193977, 0.00971155],
            [11.6993766, 3.36685118, 1.44595203, -1.57545745, -1.83627930,
             -0.34715928, -1.10705170, 0.03641584, -0.25041425],
            [11.5868192, -3.46465536, -1.43893940, -1.69355515, -1.56427933,
             0.50689289, 1.10880602, 0.00176912, -0.30095889],
        ],
    )
