import numpy as np


def harmonic_basis_parameters(omega):
    return (
        np.array([h.x + 1j * h.y for h in omega.holes]),
        np.array([h.radius for h in omega.holes]),
    )


def evaluate_harmonic_eigenspace(z, centers, radii, M, coefficients=None, return_hessians=False):
    z = np.asarray(z, dtype=complex).ravel()
    if M < 1:
        raise ValueError("Harmonic order M must be positive.")
    values = [np.ones(len(z))]
    gradients = [np.zeros((len(z), 2))]
    hessians = [np.zeros((len(z), 2, 2))] if return_hessians else []

    def add(g, gp, gpp, imaginary=True):
        values.append(g.real)
        gradients.append(np.column_stack((gp.real, -gp.imag)))
        if return_hessians:
            hessians.append(np.stack((
                np.column_stack((gpp.real, -gpp.imag)),
                np.column_stack((-gpp.imag, -gpp.real)),
            ), axis=1))
        if imaginary:
            values.append(g.imag)
            gradients.append(np.column_stack((gp.imag, gp.real)))
            if return_hessians:
                hessians.append(np.stack((
                    np.column_stack((gpp.imag, gpp.real)),
                    np.column_stack((gpp.real, -gpp.imag)),
                ), axis=1))

    for k in range(1, M):
        gpp = k * (k - 1) * z**(k - 2) if k > 1 else np.zeros(len(z), complex)
        add(z**k, k * z**(k - 1), gpp)
    for c, r in zip(centers, radii):
        w = z - c
        for k in range(1, M + 1):
            g = (r / w)**k
            add(g, -k * g / w, k * (k + 1) * g / w**2)
    for c in centers:
        w = z - c
        add(np.log(w), 1 / w, -1 / w**2, imaginary=False)
    values = np.column_stack(values)
    gradients = np.stack(gradients, axis=1)
    if coefficients is None:
        if return_hessians:
            return values, gradients, np.stack(hessians, axis=1)
        return values, gradients
    values = values @ coefficients
    gradients = np.einsum("pbd,bn->pnd", gradients, coefficients)
    if return_hessians:
        hessians = np.einsum("pbde,bn->pnde", np.stack(hessians, axis=1), coefficients)
        return values, gradients, hessians
    return values, gradients
