import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.tri import Triangulation
from .reconstruction_optimization import evaluate_free_boundary_map

def plot_free_boundary_surface(omega, reconstruction, title, num_radial=80, num_angular=180):
    if not reconstruction.full_dimensional:
        raise ValueError("Refusing to plot a rank-deficient reconstruction as a surface.")
    if num_radial < 2 or num_angular < 3:
        raise ValueError("Surface meshing requires at least two radial and three angular samples.")
    radial_values = np.linspace(0, omega.outer.radius, num_radial)[1:-1]
    angular_values = np.linspace(0, 2 * np.pi, num_angular, endpoint=False)
    radius_grid, angle_grid = np.meshgrid(radial_values, angular_values, indexing="ij")
    z = np.concatenate(([0j], (radius_grid * np.exp(1j * angle_grid)).ravel()))

    inside_domain = np.ones(len(z), dtype=bool)
    for hole in omega.holes:
        inside_domain &= np.abs(z - (hole.x + 1j * hole.y)) > hole.radius + 32 * np.finfo(float).eps
    z = z[inside_domain]

    boundary_count = max(240, num_angular)
    boundary_points = [
        disk.boundary_points(boundary_count) for disk in omega.boundary_components
    ]
    boundary_start = len(z)
    z = np.concatenate([z] + [
        points[:, 0] + 1j * points[:, 1] for points in boundary_points
    ])
    triangulation = Triangulation(np.real(z), np.imag(z))
    triangle_centers = np.mean(z[triangulation.triangles], axis=1)
    masked_triangles = np.zeros(len(triangulation.triangles), dtype=bool)
    # The empty circular holes make their sampled polygon edges Delaunay edges.
    # Clip to those polygons, not the circles, to retain the thin boundary triangles.
    centers_xy = np.column_stack((triangle_centers.real, triangle_centers.imag))
    for points in boundary_points[1:]:
        masked_triangles |= Path(points).contains_points(centers_xy)
    triangulation.set_mask(masked_triangles)

    surface = evaluate_free_boundary_map(z, reconstruction)
    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_trisurf(
        surface[:, 0], surface[:, 1], surface[:, 2],
        triangles=triangulation.get_masked_triangles(),
        cmap="viridis", linewidth=0, antialiased=True, alpha=0.94,
    )

    for index in range(len(boundary_points)):
        start = boundary_start + index * boundary_count
        boundary = surface[start:start + boundary_count]
        boundary = np.vstack((boundary, boundary[0]))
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
