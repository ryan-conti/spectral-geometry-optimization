import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from .reconstruction_optimization import evaluate_free_boundary_map

def plot_free_boundary_surface(omega, reconstruction, title, num_radial=80, num_angular=180):
    if not reconstruction.full_dimensional:
        raise ValueError("Refusing to plot a rank-deficient reconstruction as a surface.")
    radial_values = np.linspace(0, omega.outer.radius, num_radial)
    angular_values = np.linspace(0, 2 * np.pi, num_angular, endpoint=False)
    radius_grid, angle_grid = np.meshgrid(radial_values, angular_values, indexing="ij")
    z = (radius_grid * np.exp(1j * angle_grid)).ravel()

    inside_domain = np.ones(len(z), dtype=bool)
    for hole in omega.holes:
        inside_domain &= np.abs(z - (hole.x + 1j * hole.y)) >= hole.radius
    z = z[inside_domain]

    triangulation = Triangulation(np.real(z), np.imag(z))
    triangle_centers = np.mean(z[triangulation.triangles], axis=1)
    masked_triangles = np.zeros(len(triangulation.triangles), dtype=bool)
    for hole in omega.holes:
        masked_triangles |= np.abs(triangle_centers - (hole.x + 1j * hole.y)) < hole.radius
    triangulation.set_mask(masked_triangles)

    surface = evaluate_free_boundary_map(z, reconstruction)
    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_trisurf(
        surface[:, 0], surface[:, 1], surface[:, 2],
        triangles=triangulation.get_masked_triangles(),
        cmap="viridis", linewidth=0, antialiased=True, alpha=0.94,
    )

    boundary_angles = np.linspace(0, 2 * np.pi, 240, endpoint=True)
    for disk in [omega.outer] + omega.holes:
        boundary_z = disk.x + 1j * disk.y + disk.radius * np.exp(1j * boundary_angles)
        boundary = evaluate_free_boundary_map(boundary_z, reconstruction)
        axis.plot(boundary[:, 0], boundary[:, 1], boundary[:, 2], color="black", linewidth=2.0)

    axis.set_title(title)
    axis.set_xlabel("u1")
    axis.set_ylabel("u2")
    axis.set_zlabel("u3")
    axis.set_xlim(-1, 1)
    axis.set_ylim(-1, 1)
    axis.set_zlim(-1, 1)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=22, azim=-58)
    plt.tight_layout()
    plt.show()
    return figure, axis
