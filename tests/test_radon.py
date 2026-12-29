from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest

from imops._configs import radon_configs
from imops.backend import Backend
from imops.radon import inverse_radon, radon
from imops.testing import fill_outside, sample_ct, sk_iradon, sk_radon
from imops.utils import make_immutable


np.random.seed(1337)

almost_eq = np.testing.assert_array_almost_equal


@dataclass
class Alien5(Backend):
    pass


@pytest.fixture(params=radon_configs, ids=map(str, radon_configs))
def backend(request):
    return request.param


@pytest.mark.parametrize('alien_backend', ['', Alien5(), 'Alien6'], ids=['empty', 'Alien5', 'Alien6'])
def test_alien_backend(alien_backend):
    image = sample_ct(4, 64)
    sinogram = sk_radon(image)

    with pytest.raises(ValueError):
        radon(image, axes=(1, 2), backend=alien_backend)

    with pytest.raises(ValueError):
        inverse_radon(sinogram, axes=(1, 2), backend=alien_backend)


def test_nonsquare_image(backend):
    image = sample_ct(16, 64)

    with pytest.raises(ValueError):
        radon(image, axes=(0, 1), backend=backend)


@pytest.mark.parametrize('dtype, decimal', [(np.float32, 2), (np.float64, 6)])
@pytest.mark.parametrize('n_angles', [1, 2, 45, 179, 180])
def test_inverse_radon(backend, dtype, decimal, n_angles):
    angles = np.linspace(0, 180, n_angles, endpoint=False)

    for slices in [1, 4, 17, 32]:
        for size in [40, 47, 64]:
            image = sample_ct(slices, size)
            sinogram = sk_radon(image, angles).astype(dtype)

            ref = sk_iradon(sinogram)
            ref_0 = sk_iradon(sinogram[[0]])

            if np.random.binomial(1, 0.5):
                make_immutable(sinogram)

            inv = inverse_radon(sinogram, axes=(1, 2), backend=backend)

            almost_eq(ref, inv, decimal)

            almost_eq(inv[:2], inverse_radon(sinogram[:2], axes=(1, 2), backend=backend), decimal)
            almost_eq(inv[[0]], inverse_radon(sinogram[[0]], axes=(1, 2), backend=backend), decimal)
            almost_eq(inv[0], inverse_radon(sinogram[0]), decimal)

            almost_eq(ref_0, inverse_radon(sinogram[[0]], axes=(1, 2), backend=backend), decimal)
            almost_eq(inv, np.stack(list(map(partial(inverse_radon, backend=backend), sinogram))), decimal)


@pytest.mark.parametrize('dtype, decimal', [(np.float32, 0), (np.float64, 6)])
@pytest.mark.parametrize('n_angles', [1, 2, 45, 179, 180])
def test_radon(backend, dtype, decimal, n_angles):
    angles = np.linspace(0, 180, n_angles, endpoint=False)
    imops_radon = partial(radon, theta=n_angles, backend=backend)

    for slices in [1, 4]:
        for size in [40, 47, 64]:
            image = sample_ct(slices, size).astype(dtype)

            ref = sk_radon(image, angles)
            ref_0 = sk_radon(image[[0]], angles)

            if np.random.binomial(1, 0.5):
                make_immutable(image)

            sinogram = imops_radon(image, axes=(1, 2))
            almost_eq(ref, sinogram, decimal)
            almost_eq(sinogram, imops_radon(fill_outside(image, -1000), axes=(1, 2)))

            almost_eq(sinogram[:2], imops_radon(image[:2], axes=(1, 2)))
            almost_eq(sinogram[[0]], imops_radon(image[[0]], axes=(1, 2)))
            almost_eq(sinogram[0], imops_radon(image[0]))

            almost_eq(ref_0, imops_radon(image[[0]], axes=(1, 2)), decimal)
            almost_eq(sinogram, np.stack(list(map(imops_radon, image))), 3)


def test_uneven_theta(backend):
    image = sample_ct(4, 47)
    theta = np.linspace(0, 13, 45) ** 2
    sinogram = sk_radon(image, theta)

    almost_eq(sinogram, radon(image, axes=(1, 2), theta=theta, backend=backend))
    almost_eq(sk_iradon(sinogram, theta), inverse_radon(sinogram, axes=(1, 2), theta=theta, backend=backend))


@pytest.mark.parametrize('size', [40, 47, 64])
def test_inverse_radon_fill_value(backend, size):
    sinogram = sk_radon(sample_ct(4, size))
    squared = np.arange(-(size // 2), size - size // 2) ** 2
    outside = squared[:, None] + squared[None, :] > (size // 2) ** 2

    reconstructed = inverse_radon(sinogram, axes=(1, 2), backend=backend)
    filled = inverse_radon(sinogram, axes=(1, 2), fill_value=-1000, backend=backend)

    np.testing.assert_array_equal(filled, np.where(outside, -1000, reconstructed))


def test_inverse_radon_num_threads(backend):
    """Every output pixel is summed by one thread in one order, so the thread count cannot move it."""
    sinogram = sk_radon(sample_ct(4, 64))

    np.testing.assert_array_equal(
        inverse_radon(sinogram, axes=(1, 2), num_threads=1, backend=backend),
        inverse_radon(sinogram, axes=(1, 2), num_threads=4, backend=backend),
    )
