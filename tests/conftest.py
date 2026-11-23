import pytest

from spectral_geometry.reconstruction_optimization import reconstruct_free_boundary_surface
from spectral_geometry.examples import critical_catenoid_domain, near_extremal_b3_domain


@pytest.fixture(scope="session")
def catenoid_domain():
    return critical_catenoid_domain()


@pytest.fixture(scope="session")
def catenoid(catenoid_domain):
    return reconstruct_free_boundary_surface(catenoid_domain, L=800, M=24)


@pytest.fixture(scope="session")
def b3_domain():
    return near_extremal_b3_domain()


@pytest.fixture(scope="session")
def b3(b3_domain):
    return reconstruct_free_boundary_surface(
        b3_domain, L=1600, M=32, boundary_points=960, radial_points=70, angular_points=160
    )
