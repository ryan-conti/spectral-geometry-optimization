import numpy as np
import scipy.linalg as la


def weighted_trace_orthonormalizer(values, weights):
    """Return a transform that orthonormalizes sampled traces."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    if values.ndim != 2 or weights.shape != (len(values),):
        raise ValueError("Trace values and weights have incompatible shapes.")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)):
        raise ValueError("Trace values and weights must be finite.")
    if np.any(weights <= 0):
        raise ValueError("Trace weights must be strictly positive.")

    gram = values.T @ (weights[:, None] * values)
    eigenvalues, vectors = la.eigh(gram)
    if eigenvalues[-1] <= 0 or (
        eigenvalues[0]
        <= np.finfo(float).eps * len(eigenvalues) * eigenvalues[-1]
    ):
        raise la.LinAlgError("The active eigenspace trace is rank deficient.")
    return (vectors / np.sqrt(eigenvalues)) @ vectors.T


def orthonormalize_trace(values, weights):
    """Orthonormalize sampled traces in a weighted boundary inner product."""
    return np.asarray(values) @ weighted_trace_orthonormalizer(values, weights)


def steklov_boundary_residuals(
    values, gradients, normals, density, weights, spectral_operator,
):
    """Return relative residuals of the sampled Steklov boundary condition."""
    values = np.asarray(values, float)
    gradients = np.asarray(gradients, float)
    normals = np.asarray(normals, float)
    density = np.asarray(density, float)
    weights = np.asarray(weights, float)
    operator = np.asarray(spectral_operator, float)
    if (
        values.ndim != 2
        or gradients.shape != (*values.shape, 2)
        or normals.shape != (len(values), 2)
        or density.shape != (len(values),)
        or weights.shape != (len(values),)
    ):
        raise ValueError("Steklov residual inputs have incompatible shapes.")
    if operator.ndim == 0:
        target_values = values * operator
    elif operator.ndim == 1 and operator.shape == (values.shape[1],):
        target_values = values * operator[None, :]
    elif operator.ndim == 2 and operator.shape == (
        values.shape[1],
        values.shape[1],
    ):
        target_values = values @ operator
    else:
        raise ValueError("The spectral operator has an incompatible shape.")

    normal_derivative = np.einsum("pnd,pd->pn", gradients, normals)
    target = density[:, None] * target_values
    numerator = np.sum(
        weights[:, None] * (normal_derivative - target) ** 2,
        axis=0,
    )
    denominator = np.sum(weights[:, None] * target**2, axis=0)
    if np.any(denominator <= 0):
        raise ValueError("Steklov residual normalization must be positive.")
    return np.sqrt(numerator / denominator)
