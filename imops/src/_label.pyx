# cython: boundscheck = False
# cython: initializedcheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

import numpy as np

cimport numpy as np

from cython.parallel import prange
from libc.string cimport memset


ctypedef fused VALUE:
    np.uint8_t
    np.uint16_t
    np.uint32_t
    np.uint64_t
    np.float32_t
    np.float64_t

ctypedef fused LABEL:
    np.uint16_t
    np.uint32_t
    np.uint64_t


cdef extern from *:
    """
    #include <stdint.h>
    #include <string.h>

    #if defined(_MSC_VER)
    #include <intrin.h>
    #define lowest_bit(word) ((int)_tzcnt_u64(word))
    #define count_bits(word) ((int)__popcnt64(word))
    #else
    #define lowest_bit(word) __builtin_ctzll(word)
    #define count_bits(word) __builtin_popcountll(word)
    #endif

    #if defined(__SSE2__) || defined(_M_X64)
    #include <immintrin.h>
    #endif

    /* 64 bytes of 0 or 1 -> 64 bits */
    static inline uint64_t pack_bits(const uint8_t* flags) {
        uint64_t bits = 0;
    #if defined(__AVX2__)
        for (int i = 0; i < 2; i++) {
            __m256i part = _mm256_loadu_si256((const __m256i*)(flags + 32 * i));
            bits |= (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(part, 7)) << (32 * i);
        }
    #elif defined(__SSE2__) || defined(_M_X64)
        for (int i = 0; i < 4; i++) {
            __m128i part = _mm_loadu_si128((const __m128i*)(flags + 16 * i));
            bits |= (uint64_t)_mm_movemask_epi8(_mm_slli_epi16(part, 7)) << (16 * i);
        }
    #else
        for (int i = 0; i < 8; i++) {
            uint64_t part;
            memcpy(&part, flags + 8 * i, 8);
            bits |= (part * 0x0102040810204080ull >> 56) << (8 * i);
        }
    #endif
        return bits;
    }
    """
    int lowest_bit(np.uint64_t word) noexcept nogil
    int count_bits(np.uint64_t word) noexcept nogil
    np.uint64_t pack_bits(const np.uint8_t* flags) noexcept nogil


# Marks a parent which holds the number of a component instead
cdef np.uint32_t NUMBERED = 1 << 31

cdef Py_ssize_t ROWS_TO_SAMPLE = 1024


# Masks of full connectivity are labeled by bundles of 2 x 2 rows: any two foreground voxels of a bundle with x
# differing by at most 1 touch, so the union of its rows can be treated as one row. Otherwise a bundle is a row.
# A run is a maximal stretch of one foreground value in a bundle. Runs are numbered in the order of bundles, with gaps.
# Bitmaps hold a row in `n_words` words, a bit per voxel.
cdef struct Runs:
    Py_ssize_t rows
    Py_ssize_t height
    Py_ssize_t columns
    Py_ssize_t n_words
    int bundle_side
    Py_ssize_t bundles
    Py_ssize_t bundles_in_plane
    bint one_value  # all the foreground is taken to be of the same value
    bint mixed  # which turned out to be wrong
    np.uint64_t* foreground  # of rows
    np.uint64_t* starts  # of runs in bundles
    np.uint32_t* next_run  # the first run to start in the word of the bundle or after it
    np.uint32_t* parent
    np.uint64_t* blank  # a row without foreground


cdef inline Py_ssize_t bundle_of(const Runs* runs, Py_ssize_t row) noexcept nogil:
    cdef Py_ssize_t z, y

    if runs.bundle_side == 1:
        return row
    z = row // runs.height
    y = row % runs.height

    return z // runs.bundle_side * runs.bundles_in_plane + y // runs.bundle_side


cdef inline Py_ssize_t first_row(const Runs* runs, Py_ssize_t bundle) noexcept nogil:
    cdef Py_ssize_t z = bundle // runs.bundles_in_plane, y = bundle % runs.bundles_in_plane

    return runs.bundle_side * (z * runs.height + y)


cdef inline const np.uint64_t* row_bits(const Runs* runs, Py_ssize_t z, Py_ssize_t y, bint is_used) noexcept nogil:
    """Foreground of the row, blank if the row is not used or is out of the image."""
    cdef Py_ssize_t row = z * runs.height + y

    if is_used and 0 <= y < runs.height and 0 <= row < runs.rows:
        return runs.foreground + row * runs.n_words
    return runs.blank


cdef inline np.uint64_t first_bits(Py_ssize_t count) noexcept nogil:
    return ~<np.uint64_t>0 if count >= 64 else (<np.uint64_t>1 << count) - 1


cdef inline np.uint64_t foreground_bits(const VALUE* values, Py_ssize_t count, VALUE background) noexcept nogil:
    cdef np.uint8_t[64] flags
    cdef int i

    if count >= 64:
        for i in range(64):
            flags[i] = values[i] != background
    else:
        memset(flags, 0, 64)
        for i in range(<int>count):
            flags[i] = values[i] != background

    return pack_bits(flags)


cdef inline np.uint64_t equal_bits(const VALUE* image, Py_ssize_t size, Py_ssize_t first,
                                   Py_ssize_t second) noexcept nogil:
    """Bit i tells image[first + i] == image[second + i], it is 0 outside of the image."""
    cdef np.uint8_t[64] flags
    cdef const VALUE* left = image + first
    cdef const VALUE* right = image + second
    cdef int i

    if min(first, second) >= 0 and max(first, second) + 64 <= size:
        for i in range(64):
            flags[i] = left[i] == right[i]
    else:
        memset(flags, 0, 64)
        for i in range(<int>max(0, -min(first, second)), <int>min(64, size - max(first, second))):
            flags[i] = left[i] == right[i]

    return pack_bits(flags)


cdef inline np.uint64_t shifted(const np.uint64_t* bitmap, Py_ssize_t word, Py_ssize_t n_words,
                                int shift) noexcept nogil:
    """Bit i of the result is the bit 64 * word + i + shift of the bitmap."""
    cdef np.uint64_t bits = bitmap[word]

    if shift < 0:
        return bits << 1 | (bitmap[word - 1] >> 63 if word else 0)
    if shift > 0:
        return bits >> 1 | (bitmap[word + 1] << 63 if word + 1 < n_words else 0)

    return bits


cdef inline np.uint64_t matches(const VALUE* image, Runs* runs, Py_ssize_t row, Py_ssize_t other, Py_ssize_t word,
                                int shift) noexcept nogil:
    """Foreground voxels of `row` equal to those of `other` at x + shift."""
    cdef np.uint64_t foreground = runs.foreground[row * runs.n_words + word]

    if runs.one_value:
        return foreground & shifted(runs.foreground + other * runs.n_words, word, runs.n_words, shift)

    # The comparison may run over the ends of the rows, where there is nothing to match
    if shift < 0 and word == 0:
        foreground &= ~<np.uint64_t>1
    if shift > 0:
        foreground &= first_bits(runs.columns - 64 * word - 1)

    return foreground & equal_bits(image, runs.rows * runs.columns, row * runs.columns + 64 * word,
                                   other * runs.columns + 64 * word + shift)


cdef inline np.uint64_t stop_bits(Runs* runs, Py_ssize_t row, Py_ssize_t word) noexcept nogil:
    """Last voxels of the runs."""
    cdef Py_ssize_t offset = row * runs.n_words
    cdef np.uint64_t next_foreground = shifted(runs.foreground + offset, word, runs.n_words, 1)
    cdef np.uint64_t next_starts = shifted(runs.starts + offset, word, runs.n_words, 1)

    return runs.foreground[offset + word] & ~(next_foreground & ~next_starts)


cdef inline void unite(np.uint32_t* parent, np.uint32_t run, np.uint32_t other) noexcept nogil:
    """
    Rem's union-find with splicing: climbs both trees at once, always from the larger parent.
    Parents only decrease, so a root is the first run of its component in raster order.
    """
    cdef np.uint32_t low, high, climber

    while parent[run] != parent[other]:
        climber = run if parent[run] > parent[other] else other
        low = min(parent[run], parent[other])
        high = max(parent[run], parent[other])
        other = other if climber == run else run
        parent[climber] = low
        if climber == high:
            return
        run = high


cdef inline np.uint32_t run_at(Runs* runs, Py_ssize_t row, Py_ssize_t x) noexcept nogil:
    cdef Py_ssize_t word = row * runs.n_words + (x >> 6)
    cdef np.uint64_t up_to_x = (<np.uint64_t>2 << (x & 63)) - 1

    return runs.next_run[word] + count_bits(runs.starts[word] & up_to_x) - 1


cdef inline void unite_at(Runs* runs, Py_ssize_t row, Py_ssize_t other, Py_ssize_t word, np.uint64_t bits,
                          int shift) noexcept nogil:
    cdef Py_ssize_t x

    while bits:
        x = 64 * word + lowest_bit(bits)
        unite(runs.parent, run_at(runs, row, x), run_at(runs, other, x + shift))
        bits &= bits - 1


cdef inline np.uint64_t find_foreground(const VALUE* image, VALUE background, VALUE* seen, Runs* runs, Py_ssize_t row,
                                        Py_ssize_t word) noexcept nogil:
    """`seen` is a foreground value found before, or the background."""
    cdef Py_ssize_t first = row * runs.columns + 64 * word, count = runs.rows * runs.columns - first
    cdef np.uint64_t foreground = first_bits(runs.columns - 64 * word) & foreground_bits(
        image + first, count, background
    )

    runs.foreground[row * runs.n_words + word] = foreground
    if runs.one_value and foreground:
        if seen[0] == background:
            seen[0] = image[first + lowest_bit(foreground)]
        if foreground & foreground_bits(image + first, count, seen[0]):
            runs.mixed = True

    return foreground


cdef inline np.uint32_t add_runs(Runs* runs, Py_ssize_t bundle, Py_ssize_t word, np.uint64_t starts,
                                 np.uint32_t run) noexcept nogil:
    """Numbers the runs from `run` on, returns the number for the next one."""
    cdef np.uint32_t end = run + count_bits(starts)

    runs.starts[bundle * runs.n_words + word] = starts
    runs.next_run[bundle * runs.n_words + word] = run
    while run < end:
        runs.parent[run] = run
        run += 1

    return end


cdef np.uint32_t find_runs_of_row(const VALUE* image, VALUE background, VALUE* seen, Runs* runs, Py_ssize_t row,
                                  np.uint32_t run) noexcept nogil:
    cdef Py_ssize_t word
    cdef np.uint64_t foreground

    for word in range(runs.n_words):
        foreground = find_foreground(image, background, seen, runs, row, word)
        run = add_runs(runs, row, word, foreground & ~matches(image, runs, row, row, word, -1), run)

    return run


cdef np.uint32_t find_runs_of_bundle(const VALUE* image, VALUE background, VALUE* seen, Runs* runs, Py_ssize_t bundle,
                                     np.uint32_t run) noexcept nogil:
    cdef Py_ssize_t row = first_row(runs, bundle), word
    cdef bint has_y = row % runs.height + 1 < runs.height, has_z = row + runs.height < runs.rows
    cdef np.uint64_t foreground, last = 0

    for word in range(runs.n_words):
        foreground = find_foreground(image, background, seen, runs, row, word)
        if has_y:
            foreground |= find_foreground(image, background, seen, runs, row + 1, word)
        if has_z:
            foreground |= find_foreground(image, background, seen, runs, row + runs.height, word)
        if has_y and has_z:
            foreground |= find_foreground(image, background, seen, runs, row + runs.height + 1, word)
        run = add_runs(runs, bundle, word, foreground & ~(foreground << 1 | last), run)
        last = foreground >> 63

    return run


cdef Py_ssize_t estimate_work(const VALUE* image, VALUE background, const Runs* runs, Py_ssize_t row) noexcept nogil:
    """Linking a run takes about as long as scanning a word."""
    cdef Py_ssize_t size = runs.rows * runs.columns, first, work = runs.n_words

    for first in range(row * runs.columns, (row + 1) * runs.columns, 64):
        work += count_bits(
            foreground_bits(image + first, size - first, background) & ~equal_bits(image, size, first, first - 1)
        )

    return work


# A preceding neighbor of a row
cdef struct Neighbor:
    Py_ssize_t row
    int hops


cdef void link_row(const VALUE* image, Runs* runs, Py_ssize_t row, const Neighbor* neighbors, int n_neighbors,
                   int connectivity) noexcept nogil:
    """Unites the runs of the row with the runs they touch in the neighbors."""
    cdef Py_ssize_t word, offset = row * runs.n_words
    cdef int i, hops
    cdef np.uint64_t foreground, starts, stops, linked, todo, same, left, right
    cdef np.uint64_t[4] last = [0, 0, 0, 0]

    for word in range(runs.n_words):
        foreground = runs.foreground[offset + word]
        if foreground == 0:
            for i in range(4):
                last[i] = 0
            continue

        starts = runs.starts[offset + word]
        stops = stop_bits(runs, row, word)
        # Voxels which already match a voxel that is next to all their candidates in the neighbors to come:
        # uniting them again adds nothing
        linked = 0
        for i in range(n_neighbors):
            hops = neighbors[i].hops
            todo = foreground & ~linked
            if connectivity == 3 and todo == 0:
                last[i] = 0
                continue

            same = matches(image, runs, row, neighbors[i].row, word, 0)
            # A stretch of matches within one run needs one union
            unite_at(runs, row, neighbors[i].row, word, same & todo & (starts | ~(same << 1 | last[i])), 0)
            last[i] = same >> 63

            left = right = 0
            if hops < connectivity:
                # Corners matter only where the straight neighbors do not match
                todo = (todo if connectivity == 3 else foreground) & ~same
                left = todo & starts
                if left:
                    left &= matches(image, runs, row, neighbors[i].row, word, -1)
                    unite_at(runs, row, neighbors[i].row, word, left, -1)
                right = todo & stops
                if right:
                    right &= matches(image, runs, row, neighbors[i].row, word, 1)
                    unite_at(runs, row, neighbors[i].row, word, right, 1)

            if hops == 1 and connectivity == 2:
                linked |= same
            elif hops == 1 and connectivity == 3:
                linked |= same | left & right


cdef void link_to_rows(const VALUE* image, int connectivity, Runs* runs, Py_ssize_t row,
                       Py_ssize_t begin, Py_ssize_t end) noexcept nogil:
    """Links the row to its preceding neighbors within [begin, end)."""
    cdef Py_ssize_t other, y = row % runs.height
    cdef Neighbor[4] neighbors
    cdef int i, hops, n_neighbors = 0

    # `link_row` relies on the order: (z - 1, y), (z - 1, y + 1), (z, y - 1), (z - 1, y - 1)
    cdef int[4] dz = [-1, -1, 0, -1]
    cdef int[4] dy = [0, 1, -1, -1]

    for i in range(4):
        hops = (dz[i] != 0) + (dy[i] != 0)
        other = row + dz[i] * runs.height + dy[i]
        if hops <= connectivity and 0 <= y + dy[i] < runs.height and begin <= other < end:
            neighbors[n_neighbors].row = other
            neighbors[n_neighbors].hops = hops
            n_neighbors += 1

    link_row(image, runs, row, neighbors, n_neighbors, connectivity)


cdef inline void unite_touching(Runs* runs, Py_ssize_t bundle, Py_ssize_t other, Py_ssize_t word, np.uint64_t ours,
                                np.uint64_t theirs, np.uint64_t before, np.uint64_t after) noexcept nogil:
    """`before` and `after` are `theirs` at x - 1 and x + 1."""
    cdef np.uint64_t same = ours & theirs, borders

    if same:
        # One union is enough until a run starts. The addition carries from each start to the first match
        borders = runs.starts[bundle * runs.n_words + word] | runs.starts[other * runs.n_words + word]
        unite_at(runs, bundle, other, word, same & ((~same & ~(borders >> 1)) + (borders | 1)), 0)
    # Corners matter only where the straight neighbors do not match
    ours &= ~theirs
    unite_at(runs, bundle, other, word, ours & before & ~(same << 1), -1)
    unite_at(runs, bundle, other, word, ours & after & ~(same >> 1), 1)


cdef void link_to_bundles(Runs* runs, Py_ssize_t bundle, Py_ssize_t begin, Py_ssize_t end) noexcept nogil:
    """Links the bundle to its preceding neighbors within [begin, end)."""
    cdef Py_ssize_t z = 2 * (bundle // runs.bundles_in_plane), y = 2 * (bundle % runs.bundles_in_plane)
    cdef Py_ssize_t above = bundle - runs.bundles_in_plane, word, n_words = runs.n_words
    cdef bint has_left = begin <= bundle - 1 < end, has_top = begin <= above < end
    cdef const np.uint64_t* row = row_bits(runs, z, y, True)
    cdef const np.uint64_t* row_y = row_bits(runs, z, y + 1, True)
    cdef const np.uint64_t* row_z = row_bits(runs, z + 1, y, True)
    cdef const np.uint64_t* left = row_bits(runs, z, y - 1, has_left)
    cdef const np.uint64_t* left_z = row_bits(runs, z + 1, y - 1, has_left)
    cdef const np.uint64_t* top = row_bits(runs, z - 1, y, has_top)
    cdef const np.uint64_t* top_y = row_bits(runs, z - 1, y + 1, has_top)
    cdef const np.uint64_t* top_left = row_bits(runs, z - 1, y - 1, begin <= above - 1 < end)
    cdef const np.uint64_t* top_right = row_bits(runs, z - 1, y + 2, begin <= above + 1 < end)

    for word in range(n_words):
        if not (row[word] | row_y[word] | row_z[word]):
            continue
        unite_touching(runs, bundle, above, word, row[word] | row_y[word], top[word] | top_y[word],
                       shifted(top, word, n_words, -1) | shifted(top_y, word, n_words, -1),
                       shifted(top, word, n_words, 1) | shifted(top_y, word, n_words, 1))
        unite_touching(runs, bundle, bundle - 1, word, row[word] | row_z[word], left[word] | left_z[word],
                       shifted(left, word, n_words, -1) | shifted(left_z, word, n_words, -1),
                       shifted(left, word, n_words, 1) | shifted(left_z, word, n_words, 1))
        # What touches a row between the two is linked through it
        unite_touching(runs, bundle, above - 1, word, row[word] & ~top[word] & ~left[word], top_left[word],
                       shifted(top_left, word, n_words, -1), shifted(top_left, word, n_words, 1))
        unite_touching(runs, bundle, above + 1, word, row_y[word] & ~top_y[word], top_right[word],
                       shifted(top_right, word, n_words, -1), shifted(top_right, word, n_words, 1))


cdef void link(const VALUE* image, int connectivity, Runs* runs, Py_ssize_t bundle, Py_ssize_t begin,
               Py_ssize_t end) noexcept nogil:
    if runs.bundle_side == 1:
        link_to_rows(image, connectivity, runs, bundle, begin, end)
    else:
        link_to_bundles(runs, bundle, begin, end)


# The part of a run within one word
cdef struct Piece:
    np.uint32_t run
    int start
    int stop


cdef inline np.uint64_t piece_starts(np.uint64_t foreground, np.uint64_t starts) noexcept nogil:
    return foreground & (starts | ~(foreground << 1))


cdef inline Piece piece_at(const Runs* runs, np.uint64_t foreground, Py_ssize_t word, int start) noexcept nogil:
    """`word` is that of the bundle."""
    cdef Piece piece
    cdef np.uint64_t up_to_start = (<np.uint64_t>2 << start) - 1
    cdef np.uint64_t stops = (~foreground | runs.starts[word]) & ~up_to_start

    piece.run = runs.next_run[word] + count_bits(runs.starts[word] & up_to_start) - 1
    piece.start = start
    piece.stop = lowest_bit(stops) if stops else 64

    return piece


cdef inline np.uint32_t component_of(const np.uint32_t* parent, np.uint32_t run) noexcept nogil:
    while not parent[run] & NUMBERED:
        run = parent[run]

    return parent[run] ^ NUMBERED


cdef Py_ssize_t count_roots(const np.uint32_t* parent, np.uint32_t begin, np.uint32_t end) noexcept nogil:
    cdef Py_ssize_t count = 0
    cdef np.uint32_t run

    for run in range(begin, end):
        count += parent[run] == run

    return count


cdef void number_runs(np.uint32_t* parent, np.uint32_t begin, np.uint32_t end, np.uint32_t number) noexcept nogil:
    """
    Numbers the runs of a block, of which `number` roots are before it. The runs which lead out of the block
    are only moved right to their parent there: other threads are numbering it.
    """
    cdef np.uint32_t run, value
    cdef bint is_root

    for run in range(begin, end):
        if parent[run] < begin:
            continue

        # A parent precedes its run, so it is done. A mask instead of a branch, which noise would make mispredicted
        is_root = parent[run] == run
        number += is_root
        value = parent[parent[run]]
        parent[run] = value ^ ((value ^ (number | NUMBERED)) & -<np.uint32_t>is_root)


cdef void paint_row(LABEL* out, Runs* runs, Py_ssize_t row) noexcept nogil:
    cdef Py_ssize_t offset = bundle_of(runs, row) * runs.n_words, word, first, x, i
    cdef np.uint64_t foreground, starts
    cdef Piece piece
    cdef LABEL component

    for word in range(runs.n_words):
        first = 64 * word
        foreground = runs.foreground[row * runs.n_words + word]
        starts = piece_starts(foreground, runs.starts[offset + word])
        while starts:
            piece = piece_at(runs, foreground, offset + word, lowest_bit(starts))
            starts &= starts - 1
            component = <LABEL>component_of(runs.parent, piece.run)
            # Whole chunks of 8 save the branches on the length, which are mispredicted on short runs
            if first + piece.stop + 8 <= runs.columns:
                for x in range(first + piece.start, first + piece.stop, 8):
                    for i in range(8):
                        out[x + i] = component
                for i in range(8):
                    out[first + piece.stop + i] = 0
            else:
                for x in range(first + piece.start, first + piece.stop):
                    out[x] = component


cdef class Components:
    cdef Runs runs
    cdef object buffers  # own the memory of `runs`
    cdef readonly Py_ssize_t count


cdef balance_blocks(const VALUE* image, VALUE background, const Runs* runs, Py_ssize_t[::1] bounds,
                    Py_ssize_t num_threads):
    """Splits the bundles into blocks of about equal work, judging by a few of them."""
    cdef Py_ssize_t n_samples = min(ROWS_TO_SAMPLE, runs.bundles), n_blocks = len(bounds) - 1, sample
    cdef Py_ssize_t[::1] work = np.zeros(n_samples + 1, dtype=np.intp)

    for sample in prange(n_samples, num_threads=num_threads, nogil=True):
        work[sample + 1] = estimate_work(image, background, runs,
                                         first_row(runs, sample * runs.bundles // n_samples))

    work_before = np.cumsum(work)
    work_of_block = work_before[n_samples] / n_blocks
    np.asarray(bounds)[:n_blocks] = np.interp(
        np.arange(n_blocks) * work_of_block, work_before, np.linspace(0, runs.bundles, n_samples + 1)
    )


def _find_components(const VALUE[:, :, ::1] image, VALUE background, bint one_value, int connectivity,
                     Py_ssize_t num_threads) -> Components:
    """Finds the components and numbers them from 1. Returns None if there is more than `one_value` after all."""
    cdef const VALUE* values = &image[0, 0, 0]
    cdef Py_ssize_t height = image.shape[1], columns = image.shape[2], rows = image.shape[0] * height
    cdef Py_ssize_t n_words = (columns + 63) // 64
    cdef int bundle_side = 2 if one_value and connectivity == 3 else 1
    cdef Py_ssize_t bundles_in_plane = (height + bundle_side - 1) // bundle_side
    cdef Py_ssize_t bundles = (image.shape[0] + bundle_side - 1) // bundle_side * bundles_in_plane
    cdef Py_ssize_t max_runs = (columns + 1) // 2 if one_value else columns

    # Only the beginning of each block of `parent` is ever touched, so the rest takes no physical memory
    cdef np.uint64_t[::1] foreground = np.empty(rows * n_words, dtype=np.uint64)
    cdef np.uint64_t[::1] starts = np.empty(bundles * n_words, dtype=np.uint64)
    cdef np.uint32_t[::1] next_run = np.empty(bundles * n_words, dtype=np.uint32)
    cdef np.uint32_t[::1] parent = np.empty(bundles * max_runs, dtype=np.uint32)
    cdef np.uint64_t[::1] blank = np.zeros(n_words, dtype=np.uint64)

    cdef Components components = Components()
    components.buffers = foreground, starts, next_run, parent, blank
    cdef Runs* runs = &components.runs
    runs.rows = rows if columns else 0
    runs.height = height
    runs.columns = columns
    runs.bundle_side = bundle_side
    runs.bundles = bundles if columns else 0
    runs.bundles_in_plane = bundles_in_plane
    runs.n_words = n_words
    runs.one_value = one_value
    runs.mixed = False
    runs.foreground = &foreground[0]
    runs.starts = &starts[0]
    runs.next_run = &next_run[0]
    runs.parent = &parent[0]
    runs.blank = &blank[0]

    cdef Py_ssize_t n_blocks = num_threads
    cdef Py_ssize_t[::1] bounds = np.zeros(n_blocks + 1, dtype=np.intp)
    bounds[n_blocks] = runs.bundles
    if n_blocks > 1:
        balance_blocks(values, background, runs, bounds, num_threads)

    cdef VALUE[::1] seen = np.full(n_blocks, background, dtype=np.asarray(image).dtype)
    cdef np.uint32_t[::1] run_end = np.empty(n_blocks, dtype=np.uint32)
    cdef Py_ssize_t[::1] n_roots = np.zeros(n_blocks + 1, dtype=np.intp)
    cdef Py_ssize_t bundle, block, next_block, step
    cdef np.uint32_t run, bundle_end

    # One pass: the neighbors of a bundle are still in the cache when it is linked to them
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        run = <np.uint32_t>(bounds[block] * max_runs)
        for bundle in range(bounds[block], bounds[block + 1]):
            if bundle_side == 1:
                bundle_end = find_runs_of_row(values, background, &seen[block], runs, bundle, run)
            else:
                bundle_end = find_runs_of_bundle(values, background, &seen[block], runs, bundle, run)
            if run < bundle_end:
                link(values, connectivity, runs, bundle, bounds[block], bundle)
            run = bundle_end
            if runs.mixed:
                break
        run_end[block] = run

    for block in range(n_blocks):
        for next_block in range(block):
            if seen[block] != background and seen[next_block] != background and seen[block] != seen[next_block]:
                runs.mixed = True
    if one_value and runs.mixed:
        return None

    # Merge the blocks pairwise as a tree: the pairs of one level share no runs, so they merge in parallel
    step = 1
    while step < n_blocks:
        for block in prange(0, n_blocks - step, 2 * step, num_threads=num_threads, nogil=True,
                            schedule='static', chunksize=1):
            next_block = block + step
            for bundle in range(bounds[next_block], min(bounds[next_block] + bundles_in_plane + 1,
                                                        bounds[min(next_block + step, n_blocks)])):
                link(values, connectivity, runs, bundle, bounds[block], bounds[next_block])
        step *= 2

    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        n_roots[block + 1] = count_roots(runs.parent, <np.uint32_t>(bounds[block] * max_runs), run_end[block])
    for block in range(n_blocks):
        n_roots[block + 1] += n_roots[block]
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        number_runs(runs.parent, <np.uint32_t>(bounds[block] * max_runs), run_end[block],
                    <np.uint32_t>n_roots[block])

    components.count = n_roots[n_blocks]
    return components


def _paint_components(LABEL[:, ::1] labeled, Components components, Py_ssize_t num_threads):
    """`labeled` holds zeros: only the foreground is written."""
    cdef Py_ssize_t row

    for row in prange(components.runs.rows, num_threads=num_threads, nogil=True):
        paint_row(&labeled[row, 0], &components.runs, row)


def _component_sizes(Components components) -> np.ndarray:
    cdef np.uint64_t[::1] sizes = np.zeros(components.count, dtype=np.uint64)
    cdef Runs* runs = &components.runs
    cdef Py_ssize_t row, offset, word
    cdef np.uint64_t foreground, starts
    cdef Piece piece

    for row in range(runs.rows):
        offset = bundle_of(runs, row) * runs.n_words
        for word in range(runs.n_words):
            foreground = runs.foreground[row * runs.n_words + word]
            starts = piece_starts(foreground, runs.starts[offset + word])
            while starts:
                piece = piece_at(runs, foreground, offset + word, lowest_bit(starts))
                starts &= starts - 1
                sizes[component_of(runs.parent, piece.run) - 1] += piece.stop - piece.start

    return np.asarray(sizes)
