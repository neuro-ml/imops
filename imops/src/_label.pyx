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


# A bit per voxel of a row
ctypedef const np.uint64_t* RowBits


cdef extern from *:
    """
    #include <stdint.h>
    #include <string.h>

    #if defined(_MSC_VER)
    #include <intrin.h>
    #define lowest_bit(word) ((int)_tzcnt_u64(word))
    #define count_bits(word) ((int)__popcnt64(word))
    #define atomic_add(target, value) _InterlockedExchangeAdd64((volatile __int64*)(target), value)
    #else
    #define lowest_bit(word) __builtin_ctzll(word)
    #define count_bits(word) __builtin_popcountll(word)
    #define atomic_add(target, value) __atomic_fetch_add(target, value, __ATOMIC_RELAXED)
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
    void atomic_add(np.uint64_t* target, np.uint64_t value) noexcept nogil
    np.uint64_t pack_bits(const np.uint8_t* flags) noexcept nogil


# Marks a parent which holds the number of a component instead
cdef np.uint32_t NUMBERED = 1 << 31

cdef Py_ssize_t ROWS_TO_SAMPLE = 256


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
    Py_ssize_t max_runs  # in a bundle
    bint one_value  # all the foreground is taken to be of the same value
    bint mixed  # which turned out to be wrong
    np.uint64_t* foreground  # of rows
    np.uint64_t* starts  # of runs in bundles
    np.uint32_t* next_run  # the first run to start in the word of the bundle or after it
    np.uint32_t* parent
    np.uint32_t* size  # voxels in the run, NULL if they are not needed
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


cdef inline RowBits row_bits(const Runs* runs, Py_ssize_t z, Py_ssize_t y, bint is_used) noexcept nogil:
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


cdef inline np.uint64_t shifted(RowBits bitmap, Py_ssize_t word, Py_ssize_t n_words,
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


cdef inline np.uint32_t run_at(const Runs* runs, Py_ssize_t bit) noexcept nogil:
    """`bit` is counted from the beginning of the bitmap."""
    cdef Py_ssize_t word = bit >> 6
    cdef np.uint64_t up_to_bit = (<np.uint64_t>2 << (bit & 63)) - 1

    return runs.next_run[word] + count_bits(runs.starts[word] & up_to_bit) - 1


cdef inline void unite_at(Runs* runs, Py_ssize_t word, np.uint64_t bits, Py_ssize_t distance) noexcept nogil:
    """Unites the run at each of the `bits` of the word with the run `distance` bits away."""
    cdef Py_ssize_t bit

    while bits:
        bit = 64 * word + lowest_bit(bits)
        unite(runs.parent, run_at(runs, bit), run_at(runs, bit + distance))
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


cdef inline np.uint32_t count_voxels(const np.uint64_t* rows, int bundle_side, np.uint64_t mask) noexcept nogil:
    if bundle_side == 1:
        return count_bits(rows[0] & mask)
    return (count_bits(rows[0] & mask) + count_bits(rows[1] & mask)
            + count_bits(rows[2] & mask) + count_bits(rows[3] & mask))


cdef inline void measure_runs(np.uint32_t* size, const np.uint64_t* rows, int bundle_side, np.uint64_t starts,
                              np.uint32_t run) noexcept nogil:
    """Counts the voxels of a word of a bundle. `run` is the first one to start in it."""
    cdef np.uint64_t start = starts & (0 - starts)
    cdef np.uint32_t count = count_voxels(rows, bundle_side, start - 1)

    if count:
        size[run - 1] += count
    while starts:
        starts ^= start
        # The bits from this start up to the next one
        size[run] = count_voxels(rows, bundle_side, (starts & (0 - starts)) - start)
        start = starts & (0 - starts)
        run += 1


cdef np.uint32_t find_runs(const VALUE* image, VALUE background, VALUE* seen, Runs* runs, Py_ssize_t bundle,
                           np.uint32_t run) noexcept nogil:
    """Numbers the runs of the bundle from `run` on, returns the number for the next one."""
    cdef Py_ssize_t row = first_row(runs, bundle), word
    cdef bint has_y = runs.bundle_side == 2 and row % runs.height + 1 < runs.height
    cdef bint has_z = runs.bundle_side == 2 and row + runs.height < runs.rows
    cdef np.uint64_t foreground, starts, last = 0
    cdef np.uint64_t[4] rows = [0, 0, 0, 0]
    cdef np.uint32_t end

    for word in range(runs.n_words):
        rows[0] = find_foreground(image, background, seen, runs, row, word)
        if has_y:
            rows[1] = find_foreground(image, background, seen, runs, row + 1, word)
        if has_z:
            rows[2] = find_foreground(image, background, seen, runs, row + runs.height, word)
        if has_y and has_z:
            rows[3] = find_foreground(image, background, seen, runs, row + runs.height + 1, word)
        foreground = rows[0] | rows[1] | rows[2] | rows[3]

        if runs.one_value:
            starts = foreground & ~(foreground << 1 | last)
            last = foreground >> 63
        else:
            starts = foreground & ~matches(image, runs, row, row, word, -1)

        runs.starts[bundle * runs.n_words + word] = starts
        runs.next_run[bundle * runs.n_words + word] = run
        if foreground and runs.size != NULL:
            measure_runs(runs.size, rows, runs.bundle_side, starts, run)
        end = run + count_bits(starts)
        while run < end:
            runs.parent[run] = run
            run += 1

    return run


# Not inline: within its callers the loops of `unite_at` run out of registers and get up to 1.2 times slower
cdef void unite_touching(Runs* runs, Py_ssize_t word, Py_ssize_t other, np.uint64_t same, np.uint64_t before,
                         np.uint64_t after) noexcept nogil:
    """The bits tell the voxels of `word` which match the voxels of the word `other` at x, x - 1 and x + 1."""
    cdef Py_ssize_t distance = 64 * (other - word)
    cdef np.uint64_t borders

    if same:
        # One union is enough until a run starts. The addition carries from each start to the first match
        borders = runs.starts[word] | runs.starts[other]
        unite_at(runs, word, same & ((~same & ~(borders >> 1)) + (borders | 1)), distance)
    # Corners matter only where the straight neighbors do not match
    unite_at(runs, word, before & ~(same | same << 1), distance - 1)
    unite_at(runs, word, after & ~(same | same >> 1), distance + 1)


cdef void link_row(const VALUE* image, int connectivity, Runs* runs, Py_ssize_t row, Py_ssize_t begin,
                   Py_ssize_t end) noexcept nogil:
    """Unites the runs of the row with those they touch in the preceding rows within [begin, end)."""
    cdef Py_ssize_t y = row % runs.height, other, word
    cdef Py_ssize_t[4] neighbors
    cdef int[4] hops
    cdef int i, n_hops, n_neighbors = 0
    cdef np.uint64_t foreground, same, before, after

    # The pruning at the end relies on this order
    cdef int[4] dz = [-1, -1, 0, -1]
    cdef int[4] dy = [0, 1, -1, -1]

    for i in range(4):
        n_hops = (dz[i] != 0) + (dy[i] != 0)
        other = row + dz[i] * runs.height + dy[i]
        if n_hops <= connectivity and 0 <= y + dy[i] < runs.height and begin <= other < end:
            neighbors[n_neighbors] = other
            hops[n_neighbors] = n_hops
            n_neighbors += 1

    for word in range(runs.n_words):
        foreground = runs.foreground[row * runs.n_words + word]
        for i in range(n_neighbors):
            if foreground == 0:
                break

            same = foreground & matches(image, runs, row, neighbors[i], word, 0)
            before = after = 0
            if hops[i] < connectivity and foreground & ~same:
                before = foreground & matches(image, runs, row, neighbors[i], word, -1)
                after = foreground & matches(image, runs, row, neighbors[i], word, 1)
            if same | before | after:
                unite_touching(runs, row * runs.n_words + word, neighbors[i] * runs.n_words + word, same, before, after)

            # These voxels match a voxel that touches all their candidates in the neighbors to come
            if connectivity == 3 and hops[i] == 1:
                foreground &= ~(same | before & after)


cdef inline void unite_with_rows(Runs* runs, Py_ssize_t bundle, Py_ssize_t other, Py_ssize_t word, np.uint64_t ours,
                                 RowBits first, RowBits second) noexcept nogil:
    """`first` and `second` are rows of `other`."""
    cdef np.uint64_t same, before, after

    if ours == 0:
        return

    same = ours & (first[word] | second[word])
    before = ours & (shifted(first, word, runs.n_words, -1) | shifted(second, word, runs.n_words, -1))
    after = ours & (shifted(first, word, runs.n_words, 1) | shifted(second, word, runs.n_words, 1))
    if same | before | after:
        unite_touching(runs, bundle * runs.n_words + word, other * runs.n_words + word, same, before, after)


cdef void link_bundle(Runs* runs, Py_ssize_t bundle, Py_ssize_t begin, Py_ssize_t end) noexcept nogil:
    """Unites the runs of the bundle with those they touch in the preceding bundles within [begin, end)."""
    cdef Py_ssize_t z = 2 * (bundle // runs.bundles_in_plane), y = 2 * (bundle % runs.bundles_in_plane)
    cdef Py_ssize_t left = bundle - 1, top = bundle - runs.bundles_in_plane, word
    cdef RowBits row = row_bits(runs, z, y, True)
    cdef RowBits row_y = row_bits(runs, z, y + 1, True)
    cdef RowBits row_z = row_bits(runs, z + 1, y, True)
    cdef RowBits left_row = row_bits(runs, z, y - 1, begin <= left < end)
    cdef RowBits left_row_z = row_bits(runs, z + 1, y - 1, begin <= left < end)
    cdef RowBits top_row = row_bits(runs, z - 1, y, begin <= top < end)
    cdef RowBits top_row_y = row_bits(runs, z - 1, y + 1, begin <= top < end)
    cdef RowBits top_left_row = row_bits(runs, z - 1, y - 1, begin <= top - 1 < end)
    cdef RowBits top_right_row = row_bits(runs, z - 1, y + 2, begin <= top + 1 < end)
    cdef np.uint64_t ours

    for word in range(runs.n_words):
        unite_with_rows(runs, bundle, top, word, row[word] | row_y[word], top_row, top_row_y)
        unite_with_rows(runs, bundle, left, word, row[word] | row_z[word], left_row, left_row_z)
        # What touches a row between the two is linked through it
        ours = row[word] & ~top_row[word] & ~left_row[word]
        unite_with_rows(runs, bundle, top - 1, word, ours, top_left_row, runs.blank)
        unite_with_rows(runs, bundle, top + 1, word, row_y[word] & ~top_row_y[word], top_right_row, runs.blank)


cdef void link(const VALUE* image, int connectivity, Runs* runs, Py_ssize_t bundle, Py_ssize_t begin,
               Py_ssize_t end) noexcept nogil:
    if runs.bundle_side == 1:
        link_row(image, connectivity, runs, bundle, begin, end)
    else:
        link_bundle(runs, bundle, begin, end)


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


cdef void gather_sizes(Runs* runs, np.uint32_t begin, np.uint32_t end) noexcept nogil:
    """Leaves sizes only to the roots of a block and to the few runs which lead out of it."""
    cdef np.uint32_t run, parent

    # A parent precedes its run, so it gets all it has to pass on before its turn
    for run in reversed(range(begin, end)):
        parent = runs.parent[run]
        if begin <= parent < run:
            runs.size[parent] += runs.size[run]
            runs.size[run] = 0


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


cdef void add_sizes(const Runs* runs, np.uint64_t* sizes, np.uint32_t begin, np.uint32_t end) noexcept nogil:
    """Adds up the components numbered in a block: no other block has these numbers."""
    cdef np.uint32_t run

    for run in range(begin, end):
        if runs.parent[run] & NUMBERED:
            sizes[(runs.parent[run] ^ NUMBERED) - 1] += runs.size[run]


cdef void add_sizes_across(const Runs* runs, np.uint64_t* sizes, np.uint32_t begin, np.uint32_t end) noexcept nogil:
    """Adds what the block has of the components numbered in the blocks before it."""
    cdef np.uint32_t run

    for run in range(begin, end):
        if not runs.parent[run] & NUMBERED and runs.size[run]:
            atomic_add(&sizes[component_of(runs.parent, run) - 1], runs.size[run])


cdef inline int stretch_stop(np.uint64_t foreground, np.uint64_t starts, int start) noexcept nogil:
    """The end, within the word, of the stretch of one run which begins at `start`."""
    cdef np.uint64_t stops = (~foreground | starts) & (~<np.uint64_t>1 << start)

    return lowest_bit(stops) if stops else 64


cdef void paint_row(LABEL* out, Runs* runs, Py_ssize_t row) noexcept nogil:
    cdef Py_ssize_t bundle = bundle_of(runs, row), word, x, stop, i
    cdef np.uint64_t foreground, starts, todo
    cdef LABEL component

    for word in range(runs.n_words):
        foreground = runs.foreground[row * runs.n_words + word]
        starts = runs.starts[bundle * runs.n_words + word]
        todo = foreground & (starts | ~(foreground << 1))
        while todo:
            x = 64 * word + lowest_bit(todo)
            stop = 64 * word + stretch_stop(foreground, starts, lowest_bit(todo))
            todo &= todo - 1
            component = <LABEL>component_of(runs.parent, run_at(runs, 64 * bundle * runs.n_words + x))
            # Whole chunks of 8 save the branches on the length, which are mispredicted on short runs
            if stop + 8 <= runs.columns:
                for x in range(x, stop, 8):
                    for i in range(8):
                        out[x + i] = component
                for i in range(8):
                    out[stop + i] = 0
            else:
                for x in range(x, stop):
                    out[x] = component


cdef class Components:
    cdef Runs runs
    cdef object buffer  # owns the memory of `runs`
    cdef readonly Py_ssize_t count
    cdef readonly object sizes


cdef Py_ssize_t count_changes(const VALUE* values, Py_ssize_t count) noexcept nogil:
    cdef Py_ssize_t i, changes = 0

    for i in range(1, count):
        changes += values[i] != values[i - 1]

    return changes


cdef Py_ssize_t[::1] split_into_blocks(const VALUE* image, const Runs* runs, Py_ssize_t n_blocks):
    """Returns the bounds of blocks of bundles of about equal work, judging by a few of the rows."""
    cdef Py_ssize_t n_samples = min(ROWS_TO_SAMPLE, runs.bundles), sample, row
    cdef Py_ssize_t[::1] work

    if n_blocks == 1:
        return np.array([0, runs.bundles], dtype=np.intp)

    work = np.zeros(n_samples + 1, dtype=np.intp)
    for sample in prange(n_samples, num_threads=n_blocks, nogil=True):
        row = first_row(runs, sample * runs.bundles // n_samples)
        # Linking a run, which is two changes, takes about as long as scanning a word
        work[sample + 1] = runs.n_words + count_changes(image + row * runs.columns, runs.columns) // 2

    work_before = np.cumsum(work)
    return np.interp(
        np.linspace(0, work_before[n_samples], n_blocks + 1), work_before, np.linspace(0, runs.bundles, n_samples + 1)
    ).astype(np.intp)


cdef Components allocate(Py_ssize_t depth, Py_ssize_t height, Py_ssize_t columns, bint one_value, int connectivity,
                         bint with_sizes):
    cdef Components components = Components()
    cdef Runs* runs = &components.runs
    cdef Py_ssize_t row_words, bundle_words, max_runs
    cdef np.uint64_t[::1] buffer

    runs.rows = depth * height if columns else 0
    runs.height = height
    runs.columns = columns
    runs.n_words = (columns + 63) // 64
    runs.bundle_side = 2 if one_value and connectivity == 3 else 1
    runs.bundles_in_plane = (height + runs.bundle_side - 1) // runs.bundle_side
    runs.bundles = (depth + runs.bundle_side - 1) // runs.bundle_side * runs.bundles_in_plane if columns else 0
    runs.max_runs = (columns + 1) // 2 if one_value else columns
    runs.one_value = one_value
    runs.mixed = False

    row_words = runs.rows * runs.n_words
    bundle_words = runs.bundles * runs.n_words
    max_runs = runs.bundles * runs.max_runs
    # With several buffers glibc more often returns the memory to the system after each call, which is slow.
    # Only the beginning of each block of runs is ever touched, so the rest takes no physical memory
    buffer = np.empty(
        row_words + bundle_words + runs.n_words + (bundle_words + (1 + with_sizes) * max_runs + 1) // 2, dtype=np.uint64
    )
    components.buffer = buffer
    runs.foreground = &buffer[0]
    runs.starts = runs.foreground + row_words
    runs.blank = runs.starts + bundle_words
    runs.next_run = <np.uint32_t*>(runs.blank + runs.n_words)
    runs.parent = runs.next_run + bundle_words
    runs.size = runs.parent + max_runs if with_sizes else NULL
    memset(runs.blank, 0, runs.n_words * sizeof(np.uint64_t))

    return components


def _find_components(const VALUE[:, :, ::1] image, VALUE background, bint one_value, int connectivity,
                     bint with_sizes, Py_ssize_t num_threads) -> Components:
    """Finds the components and numbers them from 1. Returns None if there is more than `one_value` after all."""
    cdef const VALUE* values = &image[0, 0, 0]
    cdef Components components = allocate(
        image.shape[0], image.shape[1], image.shape[2], one_value, connectivity, with_sizes
    )
    cdef Runs* runs = &components.runs

    cdef Py_ssize_t n_blocks = num_threads
    cdef Py_ssize_t[::1] bounds = split_into_blocks(values, runs, n_blocks)
    cdef VALUE[::1] seen = np.full(n_blocks, background, dtype=np.asarray(image).dtype)
    cdef np.uint32_t[::1] run_end = np.empty(n_blocks, dtype=np.uint32)
    cdef Py_ssize_t[::1] n_roots = np.zeros(n_blocks + 1, dtype=np.intp)
    cdef Py_ssize_t bundle, block, next_block, step
    cdef np.uint32_t run, bundle_end
    cdef np.uint64_t[::1] sizes

    # One pass: the neighbors of a bundle are still in the cache when it is linked to them
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        run = <np.uint32_t>(bounds[block] * runs.max_runs)
        for bundle in range(bounds[block], bounds[block + 1]):
            bundle_end = find_runs(values, background, &seen[block], runs, bundle, run)
            if run < bundle_end:
                link(values, connectivity, runs, bundle, bounds[block], bundle)
            run = bundle_end
            if runs.mixed:
                break
        run_end[block] = run

    for block in range(1, n_blocks):
        if seen[0] == background:
            seen[0] = seen[block]
        if seen[block] != background and seen[block] != seen[0]:
            runs.mixed = True
    if one_value and runs.mixed:
        return None

    # Merge the blocks pairwise as a tree: the pairs of one level share no runs, so they merge in parallel
    step = 1
    while step < n_blocks:
        for block in prange(0, n_blocks - step, 2 * step, num_threads=num_threads, nogil=True,
                            schedule='static', chunksize=1):
            next_block = block + step
            for bundle in range(bounds[next_block], min(bounds[next_block] + runs.bundles_in_plane + 1,
                                                        bounds[min(next_block + step, n_blocks)])):
                link(values, connectivity, runs, bundle, bounds[block], bounds[next_block])
        step *= 2

    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        if with_sizes and n_blocks > 1:
            gather_sizes(runs, <np.uint32_t>(bounds[block] * runs.max_runs), run_end[block])
        n_roots[block + 1] = count_roots(runs.parent, <np.uint32_t>(bounds[block] * runs.max_runs), run_end[block])
    for block in range(n_blocks):
        n_roots[block + 1] += n_roots[block]
    for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
        number_runs(runs.parent, <np.uint32_t>(bounds[block] * runs.max_runs), run_end[block],
                    <np.uint32_t>n_roots[block])

    components.count = n_roots[n_blocks]
    if with_sizes:
        sizes = np.zeros(components.count, dtype=np.uint64)
        for block in prange(n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
            add_sizes(runs, &sizes[0], <np.uint32_t>(bounds[block] * runs.max_runs), run_end[block])
        for block in prange(1, n_blocks, num_threads=num_threads, nogil=True, schedule='static', chunksize=1):
            add_sizes_across(runs, &sizes[0], <np.uint32_t>(bounds[block] * runs.max_runs), run_end[block])
        components.sizes = np.asarray(sizes)

    return components


def _paint_components(LABEL[:, ::1] labeled, Components components, Py_ssize_t num_threads):
    """`labeled` holds zeros: only the foreground is written."""
    cdef Py_ssize_t row

    for row in prange(components.runs.rows, num_threads=num_threads, nogil=True):
        paint_row(&labeled[row, 0], &components.runs, row)
