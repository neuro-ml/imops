import math
from collections import namedtuple
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
from scipy.ndimage import center_of_mass as scipy_center_of_mass
from skimage.measure import label as skimage_label

from .backend import BackendLike, Cython, resolve_backend
from .env import LABEL_MAX_NUM_THREADS
from .src._label import _component_sizes, _find_components, _paint_components
from .src._measure import _center_of_mass, _labeled_center_of_mass
from .utils import get_c_contiguous_permutaion, inverse_permutation, normalize_num_threads


# Labeling fewer voxels takes less time than it takes to wake a thread up
MIN_VOXELS_PER_THREAD = 2**16
# The numbers of runs have 31 bits
MAX_VOXELS = 2**31


def _fast_label(
    image: np.ndarray,
    background: int,
    connectivity: int,
    dtype: Optional[type],
    return_sizes: bool,
    num_threads: int,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Returns the labeled image, the number of components and, if needed, their sizes. Needs ndim <= 3."""
    if image.dtype == bool:
        image = image.view(np.uint8)
    if image.dtype == np.float16:
        image = image.astype(np.float32)
    if image.dtype.kind in 'iu':
        if not np.iinfo(image.dtype).min <= background <= np.iinfo(image.dtype).max:
            image = image.astype(np.int64, casting='safe')
        # Labeling only tests equality, so unsigned kernels serve the signed types too
        unsigned = f'uint{8 * image.itemsize}'
        background = np.array(background, dtype=image.dtype).view(unsigned)[()]
        image = image.view(unsigned)

    # The missing axes have one voxel each, so they add no neighbors
    if connectivity == image.ndim > 1:
        connectivity = 3
    num_threads = min(num_threads, max(1, image.size // MIN_VOXELS_PER_THREAD))

    permutation = get_c_contiguous_permutaion(image)
    if permutation is None:
        permutation = np.arange(image.ndim)
    image = np.ascontiguousarray(np.transpose(image, permutation))

    volume = image.reshape((1,) * (3 - image.ndim) + image.shape)
    # Masks come in all types, and other images are told from them by the first few rows
    components = _find_components(volume, background, True, connectivity, num_threads)
    if components is None:
        components = _find_components(volume, background, False, connectivity, num_threads)

    num_components = components.count
    if dtype is None:
        dtype = np.uint16 if num_components <= np.iinfo(np.uint16).max else np.uint32
    elif dtype not in (np.uint16, np.uint32, np.uint64):
        raise ValueError(f'`dtype` must be one of np.uint16, np.uint32, np.uint64, got {dtype}.')
    elif num_components > np.iinfo(dtype).max:
        raise ValueError(f'`dtype` {dtype} is too small for {num_components} components.')

    labeled = np.zeros(image.shape, dtype=dtype)
    _paint_components(labeled.reshape(math.prod(image.shape[:-1]), image.shape[-1]), components, num_threads)

    return (
        np.transpose(labeled, inverse_permutation(permutation)),
        num_components,
        _component_sizes(components) if return_sizes else None,
    )


def label(
    label_image: np.ndarray,
    background: Optional[int] = None,
    connectivity: Optional[int] = None,
    return_num: bool = False,
    return_labels: bool = False,
    return_sizes: bool = False,
    dtype: Optional[type] = None,
    num_threads: int = -1,
) -> Union[np.ndarray, NamedTuple]:
    """
    Fast version of `skimage.measure.label` which optionally returns number of connected components, labels and sizes.
    Splits into the same connected components, but may number them in another order. Works faster for ndim <= 3
    If 2 or more outputs are requested `NamedTuple` is returned.

    Parameters
    ----------
    label_image: np.ndarray
        image to label
    background: int
        consider all pixels with this value as background pixels, and label them as 0. By default, 0-valued pixels are
        considered as background pixels
    connectivity: int
        maximum number of orthogonal hops to consider a pixel/voxel as a neighbor. Accepted values are ranging from 1
        to input.ndim. If None, a full connectivity of input.ndim is used
    return_num: bool
        whether to return the number of connected components
    return_labels: bool
        whether to return assigned labels
    return_sizes: bool
        whether to return sizes of connected components (excluding background)
    dtype:
        if specified, must be one of np.uint16, np.uint32 or np.uint64. By default, the smallest of them which holds
        the number of connected components
    num_threads: int
        the number of threads to use for computation. Default = the cpu count. If negative value passed
        cpu count + num_threads + 1 threads will be used

    Returns
    -------
    labeled_image: np.ndarray
        array of np.uint16, np.uint32 or np.uint64 numbers depending on the number of connected components and
        `dtype`
    num_components: int
        number of connected components excluding background. Returned if `return_num` is True
    labels: np.ndarray
        components labels. Returned if `return_labels` is True
    sizes: np.ndarray
        components sizes. Returned if `return_sizes` is True

    Examples
    --------
    ```python
    labeled = label(x)
    labeled, num_components, sizes = label(x, return_num=True, return_sizes=True)
    out = label(x, return_labels=True, return_sizes=True)
    out.labeled_image, out.labels, out.sizes  # output fields can be accessed this way
    ```
    """
    ndim = label_image.ndim
    connectivity = connectivity or ndim

    if not 1 <= connectivity <= ndim:
        raise ValueError(f'Connectivity for {ndim}D image should be in [1, ..., {ndim}]. Got {connectivity}.')

    if ndim > 3 or label_image.size > MAX_VOXELS:
        warn(
            "Fast label is only supported for ndim<=3 and size<=2**31. Falling back to scikit-image's implementation.",
            stacklevel=2,
        )
        labeled_image, num_components = skimage_label(
            label_image, background=background, return_num=True, connectivity=connectivity
        )
        if dtype is not None:
            labeled_image = labeled_image.astype(dtype, copy=False)
        sizes = np.bincount(labeled_image.ravel().astype(np.int64, copy=False))[1:] if return_sizes else None
    else:
        num_threads = min(normalize_num_threads(num_threads, Cython(), warn_stacklevel=3), LABEL_MAX_NUM_THREADS)
        labeled_image, num_components, sizes = _fast_label(
            label_image, background or 0, connectivity, dtype, return_sizes, num_threads
        )

    res = [('labeled_image', labeled_image)]

    if return_num:
        res.append(('num_components', num_components))
    if return_labels:
        res.append(('labels', np.arange(1, num_components + 1)))
    if return_sizes:
        res.append(('sizes', sizes))

    if len(res) == 1:
        return labeled_image

    return namedtuple('Labeling', [subres[0] for subres in res])(*[subres[1] for subres in res])


def center_of_mass(
    array: np.ndarray,
    labels: Union[np.ndarray, None] = None,
    index: Union[int, Sequence[int], None] = None,
    num_threads: int = -1,
    backend: BackendLike = None,
) -> Union[Tuple[float, ...], List[Tuple[float, ...]]]:
    """
    Calculate the center of mass of the values.

    Works faster for ndim <= 3

    Parameters
    ----------
    array: np.ndarray
        data from which to calculate center-of-mass. The masses can either be positive or negative
    labels: np.ndarray
        labels for objects in input, as generated by `imops.measure.label`. Dimensions must be the same as input. If
        specified, `index` also must be specified and have same dtype
    index: Union[int, Sequence[int]]
        labels for which to calculate centers-of-mass. If specified, `labels` also must be specified and have same dtype
    num_threads: int
        the number of threads to use for computation. Default = the cpu count. If negative value passed
        cpu count + num_threads + 1 threads will be used. If `labels` and `index` are specified, only 1 thread will be
        used
    backend: BackendLike
        which backend to use. `cython` and `scipy` are available, `cython` is used by default

    Returns
    -------
    center_of_mass: tuple, or list of tuples
        coordinates of centers-of-mass

    Examples
    --------
    ```python
    center = center_of_mass(np.ones((2, 2)))  # (0.5, 0.5)
    ```
    """
    if (labels is None) ^ (index is None):
        raise ValueError('`labels` and `index` should be both specified or both not specified.')

    backend = resolve_backend(backend, warn_stacklevel=3)

    if backend.name not in ('Scipy', 'Cython'):
        raise ValueError(f'Unsupported backend "{backend.name}".')

    num_threads = normalize_num_threads(num_threads, backend, warn_stacklevel=3)

    if backend.name == 'Scipy':
        return scipy_center_of_mass(array, labels, index)

    ndim = array.ndim
    if ndim > 3:
        warn("Fast center-of-mass is only supported for ndim<=3. Falling back to scipy's implementation.", stacklevel=2)
        return scipy_center_of_mass(array, labels, index)

    if labels is not None:
        is_sequence = isinstance(index, (Sequence, np.ndarray))
        index = np.array([index] if not is_sequence else index)

        if labels.shape != array.shape:
            raise ValueError(f'`array` and `labels` must be the same shape, got {array.shape} and {labels.shape}.')

        if labels.dtype != index.dtype:
            raise ValueError(f'`labels` and `index` must have same dtype, got {labels.dtype} and {index.dtype}.')

        if len(index) != len(np.unique(index)):
            raise ValueError('`index` should consist of unique values.')

        if num_threads > 1:
            warn('Using single-threaded implementation as `labels` and `index` are specified.', stacklevel=2)

    if array.dtype not in ('float32', 'float64'):
        array = array.astype(np.float32)

    n_dummy = 3 - ndim
    if n_dummy:
        array = array[(None,) * n_dummy]

    if labels is None:
        return tuple(_center_of_mass(array, num_threads))[n_dummy:]

    output = [tuple(x)[n_dummy:] for x in _labeled_center_of_mass(array, labels[(None,) * n_dummy], index)]

    return output if is_sequence else output[0]
