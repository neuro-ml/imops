from dataclasses import dataclass

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt as scipy_distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import (
    binary_closing as sk_binary_closing,
    binary_dilation as sk_binary_dilation,
    binary_erosion as sk_binary_erosion,
    binary_opening as sk_binary_opening,
)

from imops._configs import morphology_configs
from imops.backend import Backend, Scipy
from imops.morphology import binary_closing, binary_dilation, binary_erosion, binary_opening, distance_transform_edt
from imops.pad import restore_crop
from imops.utils import make_immutable


np.random.seed(1337)

assert_eq = np.testing.assert_array_equal
n_samples = 8
test_pairs = [
    [sk_binary_erosion, binary_erosion],
    [sk_binary_dilation, binary_dilation],
    [sk_binary_opening, binary_opening],
    [sk_binary_closing, binary_closing],
]


@dataclass
class Alien7(Backend):
    pass


@pytest.fixture(params=[False, True], ids=['boxed=False', 'boxed=True'])
def boxed(request):
    return request.param


@pytest.fixture(params=morphology_configs, ids=map(str, morphology_configs))
def backend(request):
    return request.param


@pytest.fixture(params=test_pairs, ids=(x[0].__name__ for x in test_pairs))
def pair(request):
    return request.param


@pytest.fixture(
    params=[lambda x: 2 * x, lambda x: 2 * x - 1, lambda x: x],
    ids=['even shaped footprint', 'odd shaped footprint', 'random shaped footprint'],
)
def footprint_shape_modifier(request):
    return request.param


@pytest.mark.parametrize('alien_backend', ['', Alien7(), 'Alien8'], ids=['empty', 'Alien7', 'Alien8'])
def test_alien_backend(alien_backend):
    inp = np.random.binomial(1, 0.5, (32, 32))

    with pytest.raises(ValueError):
        binary_dilation(inp, backend=alien_backend)

    with pytest.raises(ValueError):
        distance_transform_edt(inp, backend=alien_backend)


def test_single_threaded_warning(pair):
    _, imops_op = pair
    with pytest.warns(UserWarning):
        imops_op(np.ones(1), num_threads=2, backend='Scipy')
    with pytest.warns(UserWarning):
        distance_transform_edt(np.ones(1), num_threads=2, backend='Scipy')


def test_empty(pair, backend):
    _, imops_op = pair
    with pytest.raises(RuntimeError):
        imops_op(np.ones(1), np.array([]))


def test_wrong_footprint(pair, backend):
    imops_op = pair[1]

    inp = np.ones((3, 4, 5))
    footprint = np.ones((1, 2))

    if backend != Scipy():
        with pytest.raises(ValueError):
            imops_op(inp, footprint=footprint, backend=backend)


def test_scipy_warning(pair, backend):
    imops_op = pair[1]

    inp = np.ones((3, 4, 5, 6))

    if backend != Scipy():
        with pytest.warns(UserWarning):
            imops_op(inp, backend=backend)

        with pytest.warns(UserWarning):
            distance_transform_edt(inp, backend=backend)


def test_output_shape_mismatch(pair, backend, boxed):
    imops_op = pair[1]
    boxed = boxed and backend != Scipy()

    inp = np.ones((3, 4, 5))
    output = np.empty((3, 4, 6), dtype=bool)

    with pytest.raises(ValueError):
        imops_op(inp, output=output, backend=backend, boxed=boxed)


def test_output_c_contiguity_mismatch(pair, backend, boxed):
    imops_op = pair[1]
    boxed = boxed and backend != Scipy()

    inp = np.ones((3, 4, 5))
    output = np.empty((6, 8, 10), dtype=bool)[::2, ::2, ::2]

    with pytest.raises(ValueError):
        imops_op(inp, output=output, backend=backend, boxed=boxed)


def test_trivial_input_warning(pair, backend, boxed):
    imops_op = pair[1]

    inp = np.ones((3, 4, 5)).astype(bool)

    if backend != Scipy():
        with pytest.warns(UserWarning):
            imops_op(inp, backend=backend, boxed=boxed)

        with pytest.warns(UserWarning):
            imops_op((1 - inp).astype(bool), backend=backend, boxed=boxed)


def test_stress(pair, backend, footprint_shape_modifier, boxed):
    # FIXME
    def take_by_coords(array, coords):
        copy_array = np.copy(array)
        for coord in coords:
            copy_array = copy_array[coord]

        return copy_array

    sk_op, imops_op = pair

    for i in range(2 * n_samples):
        shape = np.random.randint(64, 128, size=np.random.randint(1, 4))

        if boxed:
            box_size = np.asarray([np.random.randint(s // 3, s + 1) for s in shape])
            box_pos = np.asarray([np.random.randint(0, s - bs + 1) for bs, s in zip(box_size, shape)])
            box_coord = np.array([box_pos, box_pos + box_size])
            inp = np.random.binomial(1, 0.7, box_size)
            inp = restore_crop(inp, box_coord, shape, 0).astype(bool)
        else:
            inp = np.random.binomial(1, 0.5, shape).astype(bool)

        if np.random.binomial(1, 0.5):
            make_immutable(inp)

        footprint_shape = footprint_shape_modifier(np.random.randint(1, 4, size=inp.ndim))
        footprint = np.random.binomial(1, 0.5, footprint_shape) if np.random.binomial(1, 0.5) else None

        if footprint is not None and np.random.binomial(1, 0.5):
            make_immutable(footprint)

        if backend == Scipy() and boxed:
            with pytest.raises(ValueError):
                imops_op(inp, footprint, backend=backend, boxed=boxed)
            return

        if (
            boxed
            and footprint is not None
            and (
                ((np.asarray(footprint.shape) % 2) == 0).any()
                or take_by_coords(footprint, np.asarray(footprint.shape) // 2) != 1
            )
        ):
            return

        desired_out = sk_op(inp, footprint)
        output = np.empty_like(inp)

        if np.random.binomial(1, 0.5) or boxed:
            output = imops_op(inp, footprint, backend=backend, boxed=boxed)
        else:
            imops_op(inp, footprint, output=output, backend=backend, boxed=boxed)

        assert_eq(
            output,
            desired_out,
            err_msg=f'{i, shape, footprint, box_coord if boxed else None}',
        )


@pytest.fixture(params=range(1, 4))
def num_threads(request):
    return request.param


@pytest.fixture(params=[False, True])
def return_distances(request):
    return request.param


@pytest.fixture(params=[False, True])
def return_indices(request):
    return request.param


@pytest.fixture(params=[False, True])
def sampling_enabled(request):
    return request.param


def test_stress_edt(backend, num_threads, return_distances, return_indices, sampling_enabled):
    if not return_distances and not return_indices:
        with pytest.raises(RuntimeError):
            distance_transform_edt(
                np.ones(1),
                return_distances=return_distances,
                return_indices=return_indices,
                num_threads=num_threads,
                backend=backend,
            )
        return

    for _ in range(n_samples):
        sampling = None
        size = np.random.randint(1, 4)
        if sampling_enabled:
            sampling = tuple(np.random.uniform(0.5, 1.5, size=size))
        shape = np.random.randint(48, 96, size=size)
        x = np.random.randint(5, size=shape)

        if np.random.binomial(1, 0.5):
            make_immutable(x)

        out = distance_transform_edt(
            x,
            sampling=sampling,
            return_distances=return_distances,
            return_indices=return_indices,
            num_threads=num_threads,
            backend=backend,
        )
        ref_out = scipy_distance_transform_edt(
            x, sampling=sampling, return_distances=return_distances, return_indices=return_indices
        )

        if isinstance(out, tuple):
            np.testing.assert_allclose(out[0], ref_out[0], rtol=1e-6)
            np.testing.assert_equal(out[1], ref_out[1])
        else:
            np.testing.assert_allclose(out, ref_out, rtol=1e-6)


@pytest.mark.parametrize('dtype', [bool, 'u1', 'i8', 'f4'])
@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_edt_matches_scipy(monkeypatch, ndim, dtype):
    """Sizes around 32 and 64 cross the tiles and the words of the kernel."""
    monkeypatch.setattr('imops.morphology.MIN_VOXELS_PER_THREAD', 1)
    for _ in range(10 * n_samples):
        shape = np.random.choice([1, 2, 7, 9, 31, 32, 33, 64, 65, 130], size=ndim)
        image = (np.random.rand(*shape) < np.random.choice([0.02, 0.5, 0.98, 0.999])).astype(dtype)
        image.flat[np.random.randint(image.size)] = 0
        if dtype == 'f4':
            image[image > 0] = np.random.choice([np.nan, -1, 0.1])
        sampling = [None, np.random.uniform(0.3, 5, size=ndim), (5, 0.3, 0.3)[-ndim:]][np.random.randint(3)]

        for inp in (image, np.asfortranarray(image), np.moveaxis(image, 0, -1), image[::-1]):
            make_immutable(inp)
            out = distance_transform_edt(inp, sampling, num_threads=1)

            assert out.dtype == np.float32
            np.testing.assert_allclose(out, scipy_distance_transform_edt(inp, sampling), rtol=1e-6)
            for edt_num_threads in (2, 3, 8):
                assert_eq(out, distance_transform_edt(inp, sampling, num_threads=edt_num_threads))


def test_edt_long_axis():
    """With 27 thousand rows float32 cannot tell the two closest background voxels apart, and may prefer either."""
    for shape, spacing in (((31131, 12, 2), 54.1), ((34275, 12, 2), 56.8), ((25736, 19, 2), 38.05)):
        image = np.ones(shape, dtype=bool)
        image[0, -2] = image[1, -1] = False
        for sampling in ((1, spacing, 1), (1, spacing, 0)):
            np.testing.assert_allclose(
                distance_transform_edt(image, sampling), scipy_distance_transform_edt(image, sampling), rtol=1e-6
            )


@pytest.mark.parametrize(
    'shape', [(5,), (3, 70), (70, 3), (4, 33, 65), (40, 1, 65), (0,), (4, 0), (0, 4, 5), (4, 5, 0)]
)
def test_edt_without_background(shape):
    assert_eq(distance_transform_edt(np.ones(shape)), np.full(shape, np.inf))
    assert_eq(distance_transform_edt(np.zeros(shape)), np.zeros(shape))


def test_edt_keeps_fortran_order():
    image = np.asfortranarray(np.random.randint(0, 2, size=(12, 14, 16)))
    assert distance_transform_edt(image).flags.f_contiguous
    assert distance_transform_edt(np.ascontiguousarray(image)).flags.c_contiguous


def test_edt_sampling():
    """`scipy` is wrong for some of the zero and negative spacings."""
    image = np.random.rand(20, 30, 40) < 0.99
    for sampling in (0, 2, -2, (0, 1, 2), (1, 0, 2), (1, 2, 0), (-1, 2, 0.5)):
        background = cKDTree(np.argwhere(~image) * sampling)
        expected, _ = background.query(np.argwhere(np.ones_like(image)) * sampling)
        np.testing.assert_allclose(distance_transform_edt(image, sampling).ravel(), expected, rtol=1e-6)

    for sampling in (np.nan, (1, np.inf, 1)):
        with pytest.raises(ValueError):
            distance_transform_edt(image, sampling)
    with pytest.raises(RuntimeError):
        distance_transform_edt(image, (1, 2))


def test_edt_unusual_images():
    expected = np.float32([0, 1, 2, 3, 2, 1, 0])
    # A bool array over foreign memory may hold any bytes
    assert_eq(distance_transform_edt(np.frombuffer(bytes([0, 1, 2, 254, 1, 1, 0]), dtype=bool)), expected)
    assert_eq(distance_transform_edt(np.ma.masked_array([0, 1, 1, 1, 1, 1, 0], mask=False)), expected)


def test_edt_4d_falls_back_to_scipy():
    image = np.pad(np.ones((2, 3, 4, 5)), 1)
    with pytest.warns(UserWarning, match='ndim<=3'):
        assert_eq(distance_transform_edt(image), scipy_distance_transform_edt(image))
