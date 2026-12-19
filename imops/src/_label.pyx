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


# A run is a maximal stretch [start, stop) of one foreground value in a row.
# Runs are numbered in raster order: those of row `r` are first_run[r], ..., first_run[r + 1] - 1.
# Bitmaps hold a row in `n_words` words, a bit per voxel.
cdef struct Runs:
    Py_ssize_t size
    Py_ssize_t columns
    Py_ssize_t n_words
    bint one_value  # all the foreground is of the same value
    np.uint64_t* foreground
    np.uint64_t* starts
    np.uint32_t* runs_before  # in the row before the word
    Py_ssize_t* first_run
    np.uint32_t* start
    np.uint32_t* stop
    np.uint32_t* parent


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

    return foreground & equal_bits(image, runs.size, row * runs.columns + 64 * word,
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

    return <np.uint32_t>(
        runs.first_run[row] + runs.runs_before[word] + count_bits(runs.starts[word] & up_to_x) - 1
    )


cdef inline void unite_at(Runs* runs, Py_ssize_t row, Py_ssize_t other, Py_ssize_t word, np.uint64_t bits,
                          int shift) noexcept nogil:
    cdef Py_ssize_t x

    while bits:
        x = 64 * word + lowest_bit(bits)
        unite(runs.parent, run_at(runs, row, x), run_at(runs, other, x + shift))
        bits &= bits - 1


cdef void find_runs(const VALUE* image, VALUE background, Runs* runs, Py_ssize_t row) noexcept nogil:
    """Fills the bitmaps of the row and the number of its runs."""
    cdef Py_ssize_t offset = row * runs.n_words, word, first
    cdef np.uint32_t count = 0

    for word in range(runs.n_words):
        first = row * runs.columns + 64 * word
        runs.foreground[offset + word] = first_bits(runs.columns - 64 * word) & foreground_bits(
            image + first, runs.size - first, background
        )
        runs.starts[offset + word] = (
            runs.foreground[offset + word] & ~matches(image, runs, row, row, word, -1)
        )
        runs.runs_before[offset + word] = count
        count += count_bits(runs.starts[offset + word])

    runs.first_run[row + 1] = count


cdef void locate_runs(Runs* runs, Py_ssize_t row) noexcept nogil:
    cdef Py_ssize_t offset = row * runs.n_words, word
    cdef np.uint32_t* start = runs.start + runs.first_run[row]
    cdef np.uint32_t* stop = runs.stop + runs.first_run[row]
    cdef np.uint64_t bits

    for word in range(runs.n_words):
        bits = runs.starts[offset + word]
        while bits:
            start[0] = <np.uint32_t>(64 * word + lowest_bit(bits))
            start += 1
            bits &= bits - 1

        bits = stop_bits(runs, row, word)
        while bits:
            stop[0] = <np.uint32_t>(64 * word + lowest_bit(bits) + 1)
            stop += 1
            bits &= bits - 1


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


cdef void link_block(const VALUE* image, Py_ssize_t height, int connectivity, Runs* runs,
                     Py_ssize_t begin, Py_ssize_t end, Py_ssize_t other_begin, Py_ssize_t other_end) noexcept nogil:
    """Link the rows [begin, end) to their preceding neighbors within [other_begin, other_end)."""
    cdef Py_ssize_t row, other, y
    cdef Neighbor[4] neighbors
    cdef int i, hops, n_neighbors

    # `link_row` relies on the order: (z - 1, y), (z - 1, y + 1), (z, y - 1), (z - 1, y - 1)
    cdef int[4] dz = [-1, -1, 0, -1]
    cdef int[4] dy = [0, 1, -1, -1]

    for row in range(begin, end):
        if runs.first_run[row] == runs.first_run[row + 1]:
            continue

        y = row % height
        n_neighbors = 0
        for i in range(4):
            hops = (dz[i] != 0) + (dy[i] != 0)
            other = row + dz[i] * height + dy[i]
            if hops <= connectivity and 0 <= y + dy[i] < height and other_begin <= other < other_end:
                neighbors[n_neighbors].row = other
                neighbors[n_neighbors].hops = hops
                n_neighbors += 1

        link_row(image, runs, row, neighbors, n_neighbors, connectivity)


def _find_components(const VALUE[:, :, ::1] image, VALUE background, bint one_value, int connectivity,
                     Py_ssize_t num_threads):
    """Returns first_run, start, stop, the component of each run (from 1, in raster order) and their number."""
    cdef const VALUE* values = &image[0, 0, 0]
    cdef Py_ssize_t height = image.shape[1], columns = image.shape[2], rows = image.shape[0] * height
    cdef Py_ssize_t n_words = (columns + 63) // 64
    cdef Py_ssize_t row, block, next_block, step, run

    cdef Py_ssize_t[::1] first_run = np.zeros(rows + 1, dtype=np.intp)
    cdef np.uint64_t[::1] foreground = np.empty(rows * n_words, dtype=np.uint64)
    cdef np.uint64_t[::1] starts = np.empty(rows * n_words, dtype=np.uint64)
    cdef np.uint32_t[::1] runs_before = np.empty(rows * n_words, dtype=np.uint32)
    cdef Runs runs
    runs.size = rows * columns
    runs.columns = columns
    runs.n_words = n_words
    runs.one_value = one_value
    runs.foreground = &foreground[0]
    runs.starts = &starts[0]
    runs.runs_before = &runs_before[0]
    runs.first_run = &first_run[0]

    for row in prange(rows, num_threads=num_threads, nogil=True):
        find_runs(values, background, &runs, row)
    for row in range(rows):
        first_run[row + 1] += first_run[row]

    cdef Py_ssize_t n_runs = first_run[rows]
    if n_runs > np.iinfo(np.uint32).max:
        raise ValueError(f'The image is too fragmented: {n_runs} runs of equal values do not fit in uint32.')

    cdef np.uint32_t[::1] start = np.empty(n_runs, dtype=np.uint32)
    cdef np.uint32_t[::1] stop = np.empty(n_runs, dtype=np.uint32)
    cdef np.uint32_t[::1] parent = np.empty(n_runs, dtype=np.uint32)
    runs.start = &start[0]
    runs.stop = &stop[0]
    runs.parent = &parent[0]

    # Blocks of equal work: linking a run takes about as long as scanning a word
    cdef Py_ssize_t n_blocks = num_threads, total_work = n_runs + rows * n_words
    cdef Py_ssize_t[::1] bounds = np.full(n_blocks + 1, rows, dtype=np.intp)
    block = 0
    for row in range(rows):
        while block < n_blocks and (first_run[row] + row * n_words) * n_blocks >= block * total_work:
            bounds[block] = row
            block += 1

    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        for row in range(bounds[block], bounds[block + 1]):
            locate_runs(&runs, row)
        for run in range(first_run[bounds[block]], first_run[bounds[block + 1]]):
            parent[run] = <np.uint32_t>run
        link_block(values, height, connectivity, &runs,
                   bounds[block], bounds[block + 1], bounds[block], bounds[block + 1])

    # Merge the blocks pairwise as a tree: the pairs of one level share no runs, so they merge in parallel
    step = 1
    while step < n_blocks:
        for block in prange(0, n_blocks - step, 2 * step, num_threads=num_threads, nogil=True,
                            schedule='static', chunksize=1):
            next_block = block + step
            link_block(values, height, connectivity, &runs,
                       bounds[next_block],
                       min(bounds[next_block] + height + 1, bounds[min(next_block + step, n_blocks)]),
                       bounds[block], bounds[next_block])
        step *= 2

    # A parent precedes its run, so it already holds its component here
    cdef np.uint32_t n_components = 0, component
    cdef bint is_root
    for run in range(n_runs):
        is_root = parent[run] == run
        component = parent[parent[run]]
        n_components += is_root
        # A mask instead of a branch, which would be mispredicted on noise
        parent[run] = component ^ ((component ^ n_components) & -<np.uint32_t>is_root)

    return np.asarray(first_run), np.asarray(start), np.asarray(stop), np.asarray(parent), n_components


def _paint_components(LABEL[:, ::1] labeled, const Py_ssize_t[::1] first_run, const np.uint32_t[::1] start,
                      const np.uint32_t[::1] stop, const np.uint32_t[::1] component, Py_ssize_t num_threads):
    """`labeled` holds zeros: only the foreground is written."""
    cdef Py_ssize_t row, run, x, i, columns = labeled.shape[1]
    cdef LABEL* out

    for row in prange(labeled.shape[0], num_threads=num_threads, nogil=True):
        out = &labeled[row, 0]
        for run in range(first_run[row], first_run[row + 1]):
            # Whole chunks of 8 save the branches on the length, which are mispredicted on short runs
            if stop[run] + 8 <= columns:
                for x in range(start[run], stop[run], 8):
                    for i in range(8):
                        out[x + i] = <LABEL>component[run]
                for i in range(8):
                    out[stop[run] + i] = 0
            else:
                for x in range(start[run], stop[run]):
                    out[x] = <LABEL>component[run]


def _component_sizes(const np.uint32_t[::1] start, const np.uint32_t[::1] stop, const np.uint32_t[::1] component,
                     Py_ssize_t num_components) -> np.ndarray:
    cdef np.uint64_t[::1] sizes = np.zeros(num_components, dtype=np.uint64)
    cdef Py_ssize_t run

    for run in range(len(component)):
        sizes[component[run] - 1] += stop[run] - start[run]

    return np.asarray(sizes)
