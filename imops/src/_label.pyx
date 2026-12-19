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


# A run is a maximal stretch of one foreground value in a row. Runs are numbered in raster order, with gaps.
# Bitmaps hold a row in `n_words` words, a bit per voxel.
cdef struct Runs:
    Py_ssize_t rows
    Py_ssize_t columns
    Py_ssize_t n_words
    bint one_value  # all the foreground is of the same value
    np.uint64_t* foreground
    np.uint64_t* starts
    np.uint32_t* next_run  # the first run to start in the word or after it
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


cdef inline int mark_runs(const VALUE* image, VALUE background, Runs* runs, Py_ssize_t row,
                          Py_ssize_t word) noexcept nogil:
    """Fills a word of the bitmaps, returns the number of runs which start in it."""
    cdef Py_ssize_t offset = row * runs.n_words, first = row * runs.columns + 64 * word

    runs.foreground[offset + word] = first_bits(runs.columns - 64 * word) & foreground_bits(
        image + first, runs.rows * runs.columns - first, background
    )
    runs.starts[offset + word] = runs.foreground[offset + word] & ~matches(image, runs, row, row, word, -1)

    return count_bits(runs.starts[offset + word])


cdef np.uint32_t find_runs(const VALUE* image, VALUE background, Runs* runs, Py_ssize_t row,
                           np.uint32_t run) noexcept nogil:
    """Finds the runs of the row and numbers them from `run` on. Returns the number for the next row."""
    cdef Py_ssize_t word
    cdef np.uint32_t end

    for word in range(runs.n_words):
        runs.next_run[row * runs.n_words + word] = run
        end = run + mark_runs(image, background, runs, row, word)
        while run < end:
            runs.parent[run] = run
            run += 1

    return run


cdef Py_ssize_t row_work(const VALUE* image, VALUE background, Runs* runs, Py_ssize_t row) noexcept nogil:
    """Linking a run takes about as long as scanning a word."""
    cdef Py_ssize_t word, work = runs.n_words

    for word in range(runs.n_words):
        work += mark_runs(image, background, runs, row, word)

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


cdef void link_to_rows(const VALUE* image, Py_ssize_t height, int connectivity, Runs* runs, Py_ssize_t row,
                       Py_ssize_t begin, Py_ssize_t end) noexcept nogil:
    """Links the row to its preceding neighbors within [begin, end)."""
    cdef Py_ssize_t other, y = row % height
    cdef Neighbor[4] neighbors
    cdef int i, hops, n_neighbors = 0

    # `link_row` relies on the order: (z - 1, y), (z - 1, y + 1), (z, y - 1), (z - 1, y - 1)
    cdef int[4] dz = [-1, -1, 0, -1]
    cdef int[4] dy = [0, 1, -1, -1]

    for i in range(4):
        hops = (dz[i] != 0) + (dy[i] != 0)
        other = row + dz[i] * height + dy[i]
        if hops <= connectivity and 0 <= y + dy[i] < height and begin <= other < end:
            neighbors[n_neighbors].row = other
            neighbors[n_neighbors].hops = hops
            n_neighbors += 1

    link_row(image, runs, row, neighbors, n_neighbors, connectivity)


# Walks over the runs of a row: the next start and the next stop always belong to the same run
cdef struct Cursor:
    Py_ssize_t row
    np.uint32_t run
    Py_ssize_t start
    Py_ssize_t stop
    Py_ssize_t start_word
    Py_ssize_t stop_word
    np.uint64_t starts  # yet to visit in `start_word`
    np.uint64_t stops


cdef inline Cursor before_row(Runs* runs, Py_ssize_t row) noexcept nogil:
    cdef Cursor cursor

    cursor.row = row
    cursor.run = runs.next_run[row * runs.n_words] - 1
    cursor.start = cursor.stop = 0
    cursor.start_word = cursor.stop_word = 0
    cursor.starts = runs.starts[row * runs.n_words]
    cursor.stops = stop_bits(runs, row, 0)

    return cursor


cdef inline bint advance(Runs* runs, Cursor* cursor) noexcept nogil:
    """Moves to the next run, returns False if there is none."""
    while cursor.starts == 0:
        cursor.start_word += 1
        if cursor.start_word == runs.n_words:
            return False
        cursor.starts = runs.starts[cursor.row * runs.n_words + cursor.start_word]
    while cursor.stops == 0:
        cursor.stop_word += 1
        cursor.stops = stop_bits(runs, cursor.row, cursor.stop_word)

    cursor.run += 1
    cursor.start = 64 * cursor.start_word + lowest_bit(cursor.starts)
    cursor.stop = 64 * cursor.stop_word + lowest_bit(cursor.stops) + 1
    cursor.starts &= cursor.starts - 1
    cursor.stops &= cursor.stops - 1

    return True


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
    cdef Cursor cursor = before_row(runs, row)
    cdef Py_ssize_t x, i
    cdef LABEL component

    while advance(runs, &cursor):
        component = <LABEL>component_of(runs.parent, cursor.run)
        # Whole chunks of 8 save the branches on the length, which are mispredicted on short runs
        if cursor.stop + 8 <= runs.columns:
            for x in range(cursor.start, cursor.stop, 8):
                for i in range(8):
                    out[x + i] = component
            for i in range(8):
                out[cursor.stop + i] = 0
        else:
            for x in range(cursor.start, cursor.stop):
                out[x] = component


cdef class Components:
    cdef Runs runs
    cdef object buffers  # own the memory of `runs`
    cdef readonly Py_ssize_t count


def _find_components(const VALUE[:, :, ::1] image, VALUE background, bint one_value, int connectivity,
                     Py_ssize_t num_threads) -> Components:
    """Finds the components and numbers them from 1 in raster order."""
    cdef const VALUE* values = &image[0, 0, 0]
    cdef Py_ssize_t height = image.shape[1], columns = image.shape[2], rows = image.shape[0] * height
    cdef Py_ssize_t n_words = (columns + 63) // 64
    cdef Py_ssize_t max_runs_in_row = (columns + 1) // 2 if one_value else columns

    # Only the beginning of each block of `parent` is ever touched, so the rest takes no physical memory
    cdef np.uint64_t[::1] foreground = np.empty(rows * n_words, dtype=np.uint64)
    cdef np.uint64_t[::1] starts = np.empty(rows * n_words, dtype=np.uint64)
    cdef np.uint32_t[::1] next_run = np.empty(rows * n_words, dtype=np.uint32)
    cdef np.uint32_t[::1] parent = np.empty(rows * max_runs_in_row, dtype=np.uint32)

    cdef Components components = Components()
    components.buffers = foreground, starts, next_run, parent
    cdef Runs* runs = &components.runs
    runs.rows = rows if columns else 0
    runs.columns = columns
    runs.n_words = n_words
    runs.one_value = one_value
    runs.foreground = &foreground[0]
    runs.starts = &starts[0]
    runs.next_run = &next_run[0]
    runs.parent = &parent[0]

    # Blocks of about equal work, judging by a few of their rows
    cdef Py_ssize_t n_blocks = num_threads, n_samples = min(ROWS_TO_SAMPLE, rows) if n_blocks > 1 else 0, sample
    cdef Py_ssize_t[::1] work = np.zeros(n_samples + 1, dtype=np.intp)
    for sample in prange(n_samples, num_threads=num_threads, nogil=True):
        work[sample + 1] = row_work(values, background, runs, sample * rows // n_samples)
    cdef Py_ssize_t[::1] bounds = np.interp(
        np.linspace(0, 1, n_blocks + 1), np.cumsum(work) / max(1, np.sum(work)), np.linspace(0, rows, n_samples + 1)
    ).astype(np.intp)
    bounds[n_blocks] = rows

    cdef np.uint32_t[::1] run_end = np.empty(n_blocks, dtype=np.uint32)
    cdef Py_ssize_t[::1] n_roots = np.zeros(n_blocks + 1, dtype=np.intp)
    cdef Py_ssize_t row, block, next_block, step
    cdef np.uint32_t run

    # One pass: the neighbors of a row are still in the cache when it is linked to them
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        run = <np.uint32_t>(bounds[block] * max_runs_in_row)
        for row in range(bounds[block], bounds[block + 1]):
            run = find_runs(values, background, runs, row, run)
            link_to_rows(values, height, connectivity, runs, row, bounds[block], row)
        run_end[block] = run

    # Merge the blocks pairwise as a tree: the pairs of one level share no runs, so they merge in parallel
    step = 1
    while step < n_blocks:
        for block in prange(0, n_blocks - step, 2 * step, num_threads=num_threads, nogil=True,
                            schedule='static', chunksize=1):
            next_block = block + step
            for row in range(bounds[next_block],
                             min(bounds[next_block] + height + 1, bounds[min(next_block + step, n_blocks)])):
                link_to_rows(values, height, connectivity, runs, row, bounds[block], bounds[next_block])
        step *= 2

    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        n_roots[block + 1] = count_roots(runs.parent, <np.uint32_t>(bounds[block] * max_runs_in_row), run_end[block])
    for block in range(n_blocks):
        n_roots[block + 1] += n_roots[block]
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        number_runs(runs.parent, <np.uint32_t>(bounds[block] * max_runs_in_row), run_end[block],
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
    cdef Cursor cursor
    cdef Py_ssize_t row

    for row in range(runs.rows):
        cursor = before_row(runs, row)
        while advance(runs, &cursor):
            sizes[component_of(runs.parent, cursor.run) - 1] += cursor.stop - cursor.start

    return np.asarray(sizes)
