# cython: boundscheck = False
# cython: initializedcheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

import numpy as np

cimport numpy as np

from cython.parallel import prange
from cython.parallel cimport threadid
from libc.math cimport INFINITY, sqrt, sqrtf
from libc.string cimport memcpy, memset


ctypedef np.float32_t FLOAT
ctypedef np.uint8_t uint8


cdef extern from *:
    """
    #if defined(_MSC_VER)
    #include <intrin.h>
    #define lowest_bit(word) ((int)_tzcnt_u64(word))
    #else
    #define lowest_bit(word) __builtin_ctzll(word)
    #endif

    /* The ternary takes one instruction on x86 but two on ARM, and fminf is a call on x86 */
    #if defined(__aarch64__)
    #define least(a, b) __builtin_fminf(a, b)
    #else
    #define least(a, b) ((a) < (b) ? (a) : (b))
    #endif
    """
    int lowest_bit(np.uint64_t word) noexcept nogil
    FLOAT least(FLOAT a, FLOAT b) noexcept nogil


cdef enum:
    # Columns solved together
    LANES = 32
    # Rows this far apart are solved by halving, the rows between them share their bounds
    STRIDE = 8


# A pass finds output[row] = min over k of values[k] + square[|row - k|] for a tile of LANES columns at once.
# The best k only grows with the row, so solved rows bound the search for the rows between them.
# Values are squared distances to the background of a whole line, so a row of them is either all finite or all infinite.
cdef struct Tile:
    Py_ssize_t rows
    double spacing
    const FLOAT* square  # of the distance between two rows
    FLOAT* values
    FLOAT* highest  # value of a row, 0 for background
    int* candidates  # rows with finite values
    int* before  # the number of candidates before a row
    int* low  # the first and the last candidate to try for a row
    int* high


cdef struct Image:
    Py_ssize_t depth
    Py_ssize_t height
    Py_ssize_t width
    Py_ssize_t tiles  # along x
    Py_ssize_t plane_stride  # of the mask and the output
    Py_ssize_t row_stride
    const uint8* mask
    FLOAT* output
    uint8* has_foreground  # depth x height x tiles
    uint8* has_background  # depth


cdef inline Tile make_tile(Py_ssize_t rows, double spacing, const FLOAT* square, FLOAT* values,
                           int* numbers) noexcept nogil:
    cdef Tile tile

    tile.rows = rows
    tile.spacing = spacing
    tile.square = square
    tile.values = values
    tile.highest = values + rows * LANES
    tile.candidates = numbers
    tile.before = numbers + rows
    tile.low = numbers + 2 * rows + 1
    tile.high = numbers + 3 * rows + 1
    return tile


cdef inline void load_row(Tile* tile, Py_ssize_t row, const FLOAT* source, Py_ssize_t lanes) noexcept nogil:
    cdef FLOAT* values = tile.values + row * LANES
    cdef int[LANES] bits
    cdef int highest = 0
    cdef Py_ssize_t i

    memcpy(values, source, lanes * sizeof(FLOAT))
    # Lanes out of the image repeat the last one, so they do not widen the search
    for i in range(lanes, LANES):
        values[i] = values[lanes - 1]
    # Floats above zero compare as their bits do, and compilers find the maximum of integers with SIMD
    memcpy(bits, values, LANES * sizeof(FLOAT))
    for i in range(LANES):
        highest = max(highest, bits[i])
    memcpy(tile.highest + row, &highest, sizeof(FLOAT))


cdef inline void load_background(Tile* tile, Py_ssize_t row) noexcept nogil:
    memset(tile.values + row * LANES, 0, LANES * sizeof(FLOAT))
    tile.highest[row] = 0


cdef int find_candidates(Tile* tile) noexcept nogil:
    cdef Py_ssize_t row
    cdef int count = 0

    for row in range(tile.rows):
        tile.before[row] = count
        if tile.highest[row] < INFINITY:
            tile.candidates[count] = <int>row
            count += 1
    tile.before[tile.rows] = count

    return count


cdef inline Py_ssize_t reach_of(const Tile* tile, Py_ssize_t row) noexcept nogil:
    """The best k is not farther, because k = row gives at most `highest`."""
    if tile.highest[row] == 0:
        return 0
    # Zero spacing makes the ratio infinite
    return <Py_ssize_t>min(sqrt(tile.highest[row]) / tile.spacing + 1, <double>tile.rows)


cdef void find_bounds(Tile* tile, int count) noexcept nogil:
    """
    Bounds known before the search. They only grow with the row, and solved rows get bounds within those of their
    neighbors, so the lower bound never exceeds the upper one, whatever the rounding.
    """
    cdef Py_ssize_t row
    cdef int low = 0, high = count - 1

    for row in range(tile.rows):
        if tile.highest[row] < INFINITY:
            low = max(low, tile.before[max(0, row - reach_of(tile, row))])
        tile.low[row] = low

    for row in range(tile.rows - 1, -1, -1):
        if tile.highest[row] < INFINITY:
            high = min(high, tile.before[min(tile.rows, row + reach_of(tile, row) + 1)] - 1)
        tile.high[row] = high


cdef inline const FLOAT* values_of(const Tile* tile, int candidate) noexcept nogil:
    return tile.values + tile.candidates[candidate] * LANES


cdef inline FLOAT cost_of(const Tile* tile, Py_ssize_t row, int candidate) noexcept nogil:
    cdef Py_ssize_t shift = row - tile.candidates[candidate]
    return tile.square[shift if shift > 0 else -shift]


cdef inline void try_four(FLOAT* best, const FLOAT* a, FLOAT a_cost, const FLOAT* b, FLOAT b_cost, const FLOAT* c,
                          FLOAT c_cost, const FLOAT* d, FLOAT d_cost) noexcept nogil:
    cdef int i

    for i in range(LANES):
        best[i] = least(best[i], least(least(a[i] + a_cost, b[i] + b_cost), least(c[i] + c_cost, d[i] + d_cost)))


cdef inline void find_best(Tile* tile, Py_ssize_t row, Py_ssize_t above, Py_ssize_t below,
                           FLOAT* best) noexcept nogil:
    """`above` and `below` are solved rows, or are out of the tile."""
    cdef int i, first, second, third, fourth, last

    if above >= 0:
        tile.low[row] = max(tile.low[row], tile.low[above])
    if below < tile.rows:
        tile.high[row] = min(tile.high[row], tile.high[below])

    for i in range(LANES):
        best[i] = INFINITY
    first, last = tile.low[row], tile.high[row]
    while first <= last:
        second = min(first + 1, last)
        third = min(first + 2, last)
        fourth = min(first + 3, last)
        try_four(
            best,
            values_of(tile, first), cost_of(tile, row, first), values_of(tile, second), cost_of(tile, row, second),
            values_of(tile, third), cost_of(tile, row, third), values_of(tile, fourth), cost_of(tile, row, fourth),
        )
        first += 4


cdef inline bint is_best(const Tile* tile, Py_ssize_t row, int candidate, const FLOAT* best) noexcept nogil:
    """In any lane."""
    cdef const FLOAT* values = values_of(tile, candidate)
    cdef FLOAT cost = cost_of(tile, row, candidate)
    cdef int i, found = 0

    for i in range(LANES):
        found |= values[i] + cost == best[i]
    return found


cdef inline void write_row(const FLOAT* best, FLOAT* output, Py_ssize_t lanes, bint take_root) noexcept nogil:
    cdef Py_ssize_t i

    if take_root:
        for i in range(lanes):
            output[i] = sqrtf(best[i])
    else:
        memcpy(output, best, lanes * sizeof(FLOAT))


cdef void solve(Tile* tile, FLOAT* output, Py_ssize_t stride, Py_ssize_t lanes, bint take_root) noexcept nogil:
    """Leaves the background rows as they are."""
    cdef Py_ssize_t row, above, i, step = STRIDE
    cdef int count = find_candidates(tile)
    cdef FLOAT[LANES] best

    if count == 0:
        for row in range(tile.rows):
            for i in range(lanes):
                output[row * stride + i] = INFINITY
        return

    find_bounds(tile, count)

    while 2 * step <= tile.rows:
        step *= 2
    while step >= STRIDE:
        for i in range((tile.rows + step) // (2 * step)):
            row = (2 * i + 1) * step - 1
            if tile.highest[row] > 0:
                find_best(tile, row, row - step, row + step, best)
                write_row(best, output + row * stride, lanes, take_root)
                while not is_best(tile, row, tile.low[row], best):
                    tile.low[row] += 1
                while not is_best(tile, row, tile.high[row], best):
                    tile.high[row] -= 1
        step //= 2

    for row in range(tile.rows):
        above = (row + 1) // STRIDE * STRIDE - 1
        if row != above and tile.highest[row] > 0:
            find_best(tile, row, above, above + STRIDE, best)
            write_row(best, output + row * stride, lanes, take_root)


cdef inline np.uint64_t pack_bits(const uint8* mask, Py_ssize_t count) noexcept nogil:
    """Up to 64 voxels, a bit per voxel."""
    cdef np.uint64_t[8] eights
    cdef uint8* flags = <uint8*>eights
    cdef np.uint64_t bits = 0
    cdef Py_ssize_t i

    memset(eights, 0, 64)
    for i in range(count):
        flags[i] = mask[i] != 0
    for i in range(8):
        bits |= (eights[i] * 0x0102040810204080ULL >> 56) << (8 * i)
    return bits


cdef inline void measure_run(FLOAT* values, const FLOAT* square, Py_ssize_t start, Py_ssize_t end,
                             Py_ssize_t middle) noexcept nogil:
    """The background is right before the start and right after the end, the closest one changes in the middle."""
    cdef Py_ssize_t x

    for x in range(start, middle):
        values[x] = square[x - start + 1]
    for x in range(middle, end):
        values[x] = square[end - x]


cdef bint measure_row(const uint8* mask, Py_ssize_t width, const FLOAT* square, FLOAT* values,
                      uint8* has_foreground) noexcept nogil:
    """Squared distances to the background of the row, returns False if there is none."""
    cdef Py_ssize_t start = -1, x, i, position
    cdef np.uint64_t bits, changes, last = 0

    memset(values, 0, width * sizeof(FLOAT))
    for x in range(0, width, 64):
        bits = pack_bits(mask + x, min(64, width - x))
        for i in range((min(64, width - x) + LANES - 1) // LANES):
            has_foreground[x // LANES + i] = <np.uint32_t>(bits >> i * LANES) != 0

        changes = bits ^ (bits << 1 | last)
        last = bits >> 63
        while changes:
            position = x + lowest_bit(changes)
            changes &= changes - 1
            if start < 0:
                start = position
            elif position < width:
                measure_run(values, square, start, position, (start + position) // 2 if start > 0 else 0)
                start = -1

    if start > 0:
        measure_run(values, square, start, width, width)
    if start == 0:
        for x in range(width):
            values[x] = INFINITY
    return start != 0


cdef void solve_plane(const Image* image, Py_ssize_t z, const FLOAT* x_square, Tile* tile, FLOAT* plane) noexcept nogil:
    """Passes along x and y. A plane without background is left for the pass along z."""
    cdef const uint8* mask = image.mask + z * image.plane_stride
    cdef FLOAT* output = image.output + z * image.plane_stride
    cdef uint8* has_foreground = image.has_foreground + z * image.height * image.tiles
    cdef Py_ssize_t y, x, i, lanes
    cdef bint is_empty

    for y in range(image.height):
        image.has_background[z] |= measure_row(mask + y * image.row_stride, image.width, x_square,
                                               plane + y * image.width, has_foreground + y * image.tiles)
    if not image.has_background[z]:
        return

    for i in range(image.tiles):
        x = i * LANES
        lanes = min(LANES, image.width - x)
        is_empty = True
        for y in range(image.height):
            if has_foreground[y * image.tiles + i]:
                load_row(tile, y, plane + y * image.width + x, lanes)
                is_empty = False
            else:
                load_background(tile, y)
        if not is_empty:
            solve(tile, output + x, image.row_stride, lanes, False)


cdef void solve_depth(const Image* image, Py_ssize_t y, Py_ssize_t i, Tile* tile) noexcept nogil:
    """Pass along z for one tile, takes the square root."""
    cdef Py_ssize_t x = i * LANES, lanes = min(LANES, image.width - i * LANES), z
    cdef FLOAT* output = image.output + y * image.row_stride + x
    cdef bint is_empty = True

    for z in range(image.depth):
        if not image.has_background[z]:
            tile.highest[z] = INFINITY
        elif image.has_foreground[(z * image.height + y) * image.tiles + i]:
            load_row(tile, z, output + z * image.plane_stride, lanes)
        else:
            load_background(tile, z)
        is_empty &= tile.highest[z] == 0
    if not is_empty:
        solve(tile, output, image.plane_stride, lanes, True)


def squares(Py_ssize_t count, double spacing):
    return np.square(np.arange(count) * spacing).astype(np.float32)


def _distance_transform_edt(const uint8[:, :, :] mask, FLOAT[:, :, :] output, const double[:] spacing,
                            Py_ssize_t num_threads):
    """`output` comes filled with zeros. Rows of both arrays are contiguous."""
    cdef Py_ssize_t depth = mask.shape[0], height = mask.shape[1], width = mask.shape[2]
    cdef Py_ssize_t tiles = (width + LANES - 1) // LANES, rows = max(depth, height), z, column, thread
    cdef uint8[::1] has_foreground = np.empty(depth * height * tiles, np.uint8)
    cdef uint8[::1] has_background = np.zeros(depth, np.uint8)

    cdef FLOAT[::1] z_square = squares(depth, spacing[0]), y_square = squares(height, spacing[1])
    cdef FLOAT[::1] x_square = squares(width, spacing[2])
    cdef FLOAT[:, ::1] planes = np.empty((num_threads, height * width), np.float32)
    cdef FLOAT[:, ::1] values = np.empty((num_threads, rows * (LANES + 1)), np.float32)
    cdef int[:, ::1] numbers = np.empty((num_threads, 4 * rows + 1), np.int32)
    cdef Tile tile
    cdef Image image = Image(
        depth, height, width, tiles, mask.strides[0], mask.strides[1], &mask[0, 0, 0], &output[0, 0, 0],
        &has_foreground[0], &has_background[0],
    )

    for z in prange(depth, nogil=True, num_threads=num_threads, schedule='dynamic'):
        thread = threadid()
        tile = make_tile(height, spacing[1], &y_square[0], &values[thread, 0], &numbers[thread, 0])
        solve_plane(&image, z, &x_square[0], &tile, &planes[thread, 0])

    for column in prange(height * tiles, nogil=True, num_threads=num_threads, schedule='dynamic'):
        thread = threadid()
        tile = make_tile(depth, spacing[0], &z_square[0], &values[thread, 0], &numbers[thread, 0])
        solve_depth(&image, column // tiles, column % tiles, &tile)
