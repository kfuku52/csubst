import numpy
cimport numpy
cimport cython


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef mark_dependent_combinations_bitset_int64(
    numpy.ndarray[numpy.int64_t, ndim=2] row_combinations,
    numpy.ndarray[numpy.uint8_t, ndim=2] dependency_bitset,
):
    cdef Py_ssize_t num_combination = row_combinations.shape[0]
    cdef Py_ssize_t arity = row_combinations.shape[1]
    cdef Py_ssize_t num_row = dependency_bitset.shape[0]
    cdef Py_ssize_t expected_bytes_per_row = (num_row + 7) // 8
    cdef numpy.ndarray[numpy.uint8_t, ndim=1] out = numpy.zeros(num_combination, dtype=numpy.uint8)
    cdef const numpy.int64_t[:, :] combo_mv = row_combinations
    cdef const numpy.uint8_t[:, :] bitset_mv = dependency_bitset
    cdef numpy.uint8_t[:] out_mv = out
    cdef Py_ssize_t combo, i, j
    cdef long left, right
    cdef unsigned char mask
    if dependency_bitset.shape[1] < expected_bytes_per_row:
        raise ValueError('dependency_bitset has too few columns for its number of rows.')
    for combo in range(num_combination):
        for i in range(arity - 1):
            left = combo_mv[combo, i]
            if left < 0 or left >= num_row:
                raise IndexError('Combination row ID is out of range for dependency bitset.')
            for j in range(i + 1, arity):
                right = combo_mv[combo, j]
                if right < 0 or right >= num_row:
                    raise IndexError('Combination row ID is out of range for dependency bitset.')
                mask = <unsigned char>(1 << (right & 7))
                if bitset_mv[left, right >> 3] & mask:
                    out_mv[combo] = 1
                    break
            if out_mv[combo] != 0:
                break
    return out


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cdef unsigned long long _independent_suffixes(
    numpy.int64_t[:, ::1] rows, Py_ssize_t length, Py_ssize_t depth,
    numpy.int64_t[:] prefix, const numpy.uint8_t[:, :] blocked,
    numpy.int64_t[:, :] out, unsigned long long pos,
) except? -1:
    """Count, then emit, in the original lexicographic order."""
    cdef Py_ssize_t need = prefix.shape[0] - depth
    cdef Py_ssize_t i, j, kept
    cdef numpy.int64_t branch, other
    if need == 1:
        if pos + <unsigned long long>length < pos:
            raise OverflowError('Independent combination count exceeds uint64 capacity.')
        if out is not None:
            for i in range(length):
                for j in range(depth):
                    out[<Py_ssize_t>pos + i, j] = prefix[j]
                out[<Py_ssize_t>pos + i, depth] = rows[depth, i]
        return pos + length
    for i in range(length - need + 1):
        branch = rows[depth, i]
        prefix[depth] = branch
        kept = 0
        # Every remaining row already passes all earlier prefix tests.
        for j in range(i + 1, length):
            other = rows[depth, j]
            if not (blocked[other, branch >> 3] & (1 << (branch & 7))):
                rows[depth + 1, kept] = other
                kept += 1
        if kept >= need - 1:
            pos = _independent_suffixes(rows, kept, depth + 1, prefix, blocked, out, pos)
    return pos


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_independent_combinations_int64(
    numpy.ndarray[numpy.int64_t, ndim=1] candidate_rows,
    numpy.ndarray[numpy.uint8_t, ndim=2] dependency_bitset,
    int arity,
):
    cdef Py_ssize_t num_candidate = candidate_rows.shape[0]
    cdef Py_ssize_t num_row = dependency_bitset.shape[0]
    cdef Py_ssize_t expected_bytes_per_row = (num_row + 7) // 8
    cdef Py_ssize_t kk = <Py_ssize_t> arity
    cdef Py_ssize_t candidate_index
    cdef const numpy.int64_t[:] candidate_view = candidate_rows
    cdef const numpy.uint8_t[:, :] bitset_view = dependency_bitset
    cdef numpy.ndarray[numpy.int64_t, ndim=1] prefix
    cdef numpy.int64_t[:] prefix_view
    cdef unsigned long long total_ull
    cdef Py_ssize_t total
    cdef numpy.ndarray[numpy.int64_t, ndim=2] out
    cdef numpy.int64_t[:, :] out_view
    cdef Py_ssize_t written

    if kk <= 0:
        return numpy.zeros(shape=(0, 0), dtype=numpy.int64)
    if num_candidate < kk:
        return numpy.zeros(shape=(0, kk), dtype=numpy.int64)
    if dependency_bitset.shape[1] < expected_bytes_per_row:
        raise ValueError('dependency_bitset has too few columns for its number of rows.')
    for candidate_index in range(num_candidate):
        if candidate_view[candidate_index] < 0 or candidate_view[candidate_index] >= num_row:
            raise IndexError('Candidate row ID is out of range for dependency bitset.')

    prefix = numpy.empty(shape=(kk,), dtype=numpy.int64)
    prefix_view = prefix
    cdef numpy.int64_t[:, ::1] rows = numpy.empty((kk, num_candidate), dtype=numpy.int64)
    rows[0, :] = candidate_view
    total_ull = _independent_suffixes(rows, num_candidate, 0, prefix_view, bitset_view, None, 0)
    if total_ull == 0:
        return numpy.zeros(shape=(0, kk), dtype=numpy.int64)
    if total_ull > <unsigned long long> 9223372036854775807:
        raise OverflowError('Independent combination array exceeds platform index capacity.')
    total = <Py_ssize_t> total_ull
    out = numpy.empty(shape=(total, kk), dtype=numpy.int64)
    out_view = out
    written = _independent_suffixes(rows, num_candidate, 0, prefix_view, bitset_view, out_view, 0)
    if written != total:
        raise RuntimeError('Independent combination generation count mismatch.')
    return out


@cython.nonecheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False) # turn off negative index wrapping for entire function
cdef where_equal_1d(long[:] data, long val):
    cdef int xmax = data.shape[0]
    cdef Py_ssize_t x
    cdef int count = 0
    cdef Py_ssize_t[:] xind = numpy.zeros(xmax, dtype=numpy.int64)
    for x in range(xmax):
        if (data[x] == val):
            xind[count] = x
            count += 1
    return xind[0:count]

@cython.nonecheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False) # turn off negative index wrapping for entire function
cpdef generate_id_chunk(long[:,:] chunk, int start, int arity, Py_ssize_t[:] ind2, long[:] rows, long[:] cols, long[:] unique_cols):
    cdef Py_ssize_t[:] row_ind
    cdef Py_ssize_t i,j
    for i in range(chunk.shape[0]):
        row_ind = where_equal_1d(cols, unique_cols[i+start])
        for j in ind2:
            chunk[i,j] = rows[row_ind[j]]
    return numpy.asarray(chunk)


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_all_triples_from_sorted_nodes_int64(numpy.ndarray[numpy.int64_t, ndim=1] unique_nodes):
    cdef Py_ssize_t n = unique_nodes.shape[0]
    cdef unsigned long long total_ull
    cdef Py_ssize_t total
    cdef numpy.ndarray[numpy.int64_t, ndim=2] out
    cdef numpy.int64_t[:, :] out_view
    cdef numpy.int64_t[:] nodes_view = unique_nodes
    cdef Py_ssize_t i, j, k, pos
    if n < 3:
        return numpy.zeros(shape=(0, 3), dtype=numpy.int64)
    total_ull = (<unsigned long long> n) * (<unsigned long long> (n - 1)) * (<unsigned long long> (n - 2)) // 6
    total = <Py_ssize_t> total_ull
    out = numpy.empty(shape=(total, 3), dtype=numpy.int64)
    out_view = out
    pos = 0
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                out_view[pos, 0] = nodes_view[i]
                out_view[pos, 1] = nodes_view[j]
                out_view[pos, 2] = nodes_view[k]
                pos += 1
    return out


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_all_k_combinations_from_sorted_nodes_int64(
    numpy.ndarray[numpy.int64_t, ndim=1] unique_nodes,
    int k,
):
    cdef Py_ssize_t n = unique_nodes.shape[0]
    cdef Py_ssize_t kk = <Py_ssize_t> k
    cdef Py_ssize_t i, j, pos
    cdef unsigned long long total_ull = 1
    cdef Py_ssize_t total
    cdef numpy.ndarray[numpy.int64_t, ndim=2] out
    cdef numpy.int64_t[:, :] out_view
    cdef numpy.int64_t[:] nodes_view = unique_nodes
    cdef numpy.ndarray[numpy.int64_t, ndim=1] idx
    cdef numpy.int64_t[:] idx_view
    cdef bint found

    if kk <= 0:
        return numpy.zeros(shape=(0, 0), dtype=numpy.int64)
    if n < kk:
        return numpy.zeros(shape=(0, kk), dtype=numpy.int64)
    if kk == 1:
        out = numpy.empty(shape=(n, 1), dtype=numpy.int64)
        out_view = out
        for i in range(n):
            out_view[i, 0] = nodes_view[i]
        return out
    if kk == 2:
        total_ull = (<unsigned long long> n) * (<unsigned long long> (n - 1)) // 2
        total = <Py_ssize_t> total_ull
        out = numpy.empty(shape=(total, 2), dtype=numpy.int64)
        out_view = out
        pos = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                out_view[pos, 0] = nodes_view[i]
                out_view[pos, 1] = nodes_view[j]
                pos += 1
        return out
    if kk == 3:
        return generate_all_triples_from_sorted_nodes_int64(unique_nodes)

    total_ull = 1
    for i in range(1, kk + 1):
        total_ull = (total_ull * <unsigned long long> (n - kk + i)) // <unsigned long long> i
    total = <Py_ssize_t> total_ull
    if total <= 0:
        return numpy.zeros(shape=(0, kk), dtype=numpy.int64)

    out = numpy.empty(shape=(total, kk), dtype=numpy.int64)
    out_view = out
    idx = numpy.empty(shape=(kk,), dtype=numpy.int64)
    idx_view = idx
    for i in range(kk):
        idx_view[i] = i

    pos = 0
    while True:
        for j in range(kk):
            out_view[pos, j] = nodes_view[idx_view[j]]
        pos += 1
        found = False
        for i in range(kk - 1, -1, -1):
            if idx_view[i] < (i + n - kk):
                idx_view[i] += 1
                for j in range(i + 1, kk):
                    idx_view[j] = idx_view[j - 1] + 1
                found = True
                break
        if not found:
            break
    return out


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_union_encoded_arity3_dense_int64(
    numpy.ndarray[numpy.int64_t, ndim=2] remapped_pairs,
    Py_ssize_t num_nodes,
):
    cdef Py_ssize_t num_edges = remapped_pairs.shape[0]
    cdef numpy.int64_t[:, :] pairs_view = remapped_pairs
    cdef numpy.ndarray[numpy.uint8_t, ndim=2] adj
    cdef numpy.uint8_t[:, :] adj_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] degree
    cdef numpy.int64_t[:] degree_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] offsets
    cdef numpy.int64_t[:] offsets_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] neighbors
    cdef numpy.int64_t[:] neighbors_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] cursor
    cdef numpy.int64_t[:] cursor_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] encoded
    cdef numpy.int64_t[:] encoded_view
    cdef Py_ssize_t i, a, b
    cdef Py_ssize_t pos, start, end, center, ii, jj
    cdef Py_ssize_t u, v, uv_min, uv_max, low, high, mid
    cdef Py_ssize_t neighbor_len, max_candidates
    cdef Py_ssize_t write_pos = 0
    cdef unsigned long long deg_ull
    cdef unsigned long long max_candidates_ull = 0
    if (num_nodes < 3) or (num_edges < 2):
        return numpy.zeros(shape=(0,), dtype=numpy.int64)

    adj = numpy.zeros(shape=(num_nodes, num_nodes), dtype=numpy.uint8)
    adj_view = adj
    degree = numpy.zeros(shape=(num_nodes,), dtype=numpy.int64)
    degree_view = degree
    for i in range(num_edges):
        a = pairs_view[i, 0]
        b = pairs_view[i, 1]
        adj_view[a, b] = 1
        adj_view[b, a] = 1
        degree_view[a] += 1
        degree_view[b] += 1

    offsets = numpy.empty(shape=(num_nodes + 1,), dtype=numpy.int64)
    offsets_view = offsets
    offsets_view[0] = 0
    for i in range(num_nodes):
        offsets_view[i + 1] = offsets_view[i] + degree_view[i]
        deg_ull = <unsigned long long> degree_view[i]
        if deg_ull >= 2:
            max_candidates_ull += (deg_ull * (deg_ull - 1)) // 2

    neighbor_len = offsets_view[num_nodes]
    neighbors = numpy.empty(shape=(neighbor_len,), dtype=numpy.int64)
    neighbors_view = neighbors
    cursor = numpy.empty(shape=(num_nodes,), dtype=numpy.int64)
    cursor_view = cursor
    for i in range(num_nodes):
        cursor_view[i] = offsets_view[i]
    for i in range(num_edges):
        a = pairs_view[i, 0]
        b = pairs_view[i, 1]
        pos = cursor_view[a]
        neighbors_view[pos] = b
        cursor_view[a] = pos + 1
        pos = cursor_view[b]
        neighbors_view[pos] = a
        cursor_view[b] = pos + 1

    max_candidates = <Py_ssize_t> max_candidates_ull
    if max_candidates <= 0:
        return numpy.zeros(shape=(0,), dtype=numpy.int64)
    encoded = numpy.empty(shape=(max_candidates,), dtype=numpy.int64)
    encoded_view = encoded
    for center in range(num_nodes):
        start = offsets_view[center]
        end = offsets_view[center + 1]
        if (end - start) < 2:
            continue
        for ii in range(start, end - 1):
            u = neighbors_view[ii]
            for jj in range(ii + 1, end):
                v = neighbors_view[jj]
                if u < v:
                    uv_min = u
                    uv_max = v
                else:
                    uv_min = v
                    uv_max = u
                if (adj_view[uv_min, uv_max] != 0) and (center > uv_min):
                    continue
                if center < uv_min:
                    low = center
                else:
                    low = uv_min
                if center > uv_max:
                    high = center
                else:
                    high = uv_max
                mid = center + u + v - low - high
                encoded_view[write_pos] = ((low * num_nodes) + mid) * num_nodes + high
                write_pos += 1
    return encoded[:write_pos]


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_union_candidates_arity4_from_triples_int64(
    numpy.ndarray[numpy.int64_t, ndim=2] sorted_triples,
):
    cdef Py_ssize_t num_rows = sorted_triples.shape[0]
    cdef numpy.int64_t[:, :] triples_view = sorted_triples
    cdef Py_ssize_t num_entries = num_rows * 3
    cdef numpy.ndarray[numpy.int64_t, ndim=1] key_a
    cdef numpy.ndarray[numpy.int64_t, ndim=1] key_b
    cdef numpy.ndarray[numpy.int64_t, ndim=1] vals
    cdef numpy.int64_t[:] key_a_view
    cdef numpy.int64_t[:] key_b_view
    cdef numpy.int64_t[:] vals_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] order
    cdef numpy.int64_t[:] order_view
    cdef Py_ssize_t i, j, t, idx
    cdef Py_ssize_t start, end, run_len
    cdef Py_ssize_t write_pos = 0
    cdef unsigned long long total_ull = 0
    cdef Py_ssize_t total_out
    cdef numpy.ndarray[numpy.int64_t, ndim=2] out
    cdef numpy.int64_t[:, :] out_view
    cdef numpy.int64_t cur_a, cur_b
    cdef numpy.int64_t a, b, c, d, tmp
    cdef numpy.int64_t val_i
    if num_rows < 2:
        return numpy.zeros(shape=(0, 4), dtype=numpy.int64)

    key_a = numpy.empty(shape=(num_entries,), dtype=numpy.int64)
    key_b = numpy.empty(shape=(num_entries,), dtype=numpy.int64)
    vals = numpy.empty(shape=(num_entries,), dtype=numpy.int64)
    key_a_view = key_a
    key_b_view = key_b
    vals_view = vals

    for i in range(num_rows):
        a = triples_view[i, 0]
        b = triples_view[i, 1]
        c = triples_view[i, 2]
        idx = i * 3
        key_a_view[idx] = b
        key_b_view[idx] = c
        vals_view[idx] = a
        idx += 1
        key_a_view[idx] = a
        key_b_view[idx] = c
        vals_view[idx] = b
        idx += 1
        key_a_view[idx] = a
        key_b_view[idx] = b
        vals_view[idx] = c

    order = numpy.lexsort((key_b, key_a))
    order_view = order
    if order_view.shape[0] < 2:
        return numpy.zeros(shape=(0, 4), dtype=numpy.int64)

    cur_a = key_a_view[order_view[0]]
    cur_b = key_b_view[order_view[0]]
    run_len = 1
    for t in range(1, order_view.shape[0]):
        idx = order_view[t]
        if (key_a_view[idx] == cur_a) and (key_b_view[idx] == cur_b):
            run_len += 1
            continue
        if run_len >= 2:
            total_ull += (<unsigned long long> run_len) * (<unsigned long long> (run_len - 1)) // 2
        cur_a = key_a_view[idx]
        cur_b = key_b_view[idx]
        run_len = 1
    if run_len >= 2:
        total_ull += (<unsigned long long> run_len) * (<unsigned long long> (run_len - 1)) // 2
    total_out = <Py_ssize_t> total_ull
    if total_out <= 0:
        return numpy.zeros(shape=(0, 4), dtype=numpy.int64)

    out = numpy.empty(shape=(total_out, 4), dtype=numpy.int64)
    out_view = out
    start = 0
    while start < order_view.shape[0]:
        idx = order_view[start]
        cur_a = key_a_view[idx]
        cur_b = key_b_view[idx]
        end = start + 1
        while end < order_view.shape[0]:
            idx = order_view[end]
            if (key_a_view[idx] != cur_a) or (key_b_view[idx] != cur_b):
                break
            end += 1
        run_len = end - start
        if run_len >= 2:
            for i in range(start, end - 1):
                val_i = vals_view[order_view[i]]
                for j in range(i + 1, end):
                    c = val_i
                    d = vals_view[order_view[j]]
                    a = cur_a
                    b = cur_b
                    # Sorting network for 4 values
                    if a > b:
                        tmp = a
                        a = b
                        b = tmp
                    if c > d:
                        tmp = c
                        c = d
                        d = tmp
                    if a > c:
                        tmp = a
                        a = c
                        c = tmp
                    if b > d:
                        tmp = b
                        b = d
                        d = tmp
                    if b > c:
                        tmp = b
                        b = c
                        c = tmp
                    out_view[write_pos, 0] = a
                    out_view[write_pos, 1] = b
                    out_view[write_pos, 2] = c
                    out_view[write_pos, 3] = d
                    write_pos += 1
        start = end
    return out[:write_pos, :]


@cython.nonecheck(False)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef generate_union_candidates_shared_subset_int64(
    numpy.ndarray[numpy.int64_t, ndim=2] sorted_nodes,
    object dependency_bitset=None,
):
    cdef Py_ssize_t num_rows = sorted_nodes.shape[0]
    cdef Py_ssize_t width = sorted_nodes.shape[1]
    cdef Py_ssize_t key_len = width - 1
    cdef Py_ssize_t out_width = width + 1
    cdef numpy.int64_t[:, :] nodes_view = sorted_nodes
    cdef Py_ssize_t num_entries
    cdef numpy.ndarray[numpy.int64_t, ndim=2] keys
    cdef numpy.int64_t[:, :] keys_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] vals
    cdef numpy.int64_t[:] vals_view
    cdef numpy.ndarray[numpy.int64_t, ndim=1] order
    cdef numpy.int64_t[:] order_view
    cdef numpy.ndarray[numpy.int64_t, ndim=2] out
    cdef numpy.int64_t[:, :] out_view
    cdef Py_ssize_t i, j, d, col
    cdef Py_ssize_t idx, idx2
    cdef Py_ssize_t start, end, run_len
    cdef Py_ssize_t p, r
    cdef Py_ssize_t write_pos = 0
    cdef unsigned long long total_ull = 0
    cdef unsigned long long pair_count
    cdef unsigned long long uint64_max = <unsigned long long>-1
    cdef Py_ssize_t total_out
    cdef numpy.int64_t a, b, lo, hi
    cdef bint differs
    cdef bint use_dependency = dependency_bitset is not None
    cdef numpy.ndarray[numpy.uint8_t, ndim=2] dependency_array
    cdef const numpy.uint8_t[:, :] dependency_view
    cdef unsigned char dependency_mask
    cdef Py_ssize_t expected_dependency_bytes

    if num_rows < 2:
        return numpy.zeros(shape=(0, out_width), dtype=numpy.int64)
    if width < 2:
        return numpy.zeros(shape=(0, out_width), dtype=numpy.int64)
    if use_dependency:
        dependency_array = numpy.ascontiguousarray(dependency_bitset, dtype=numpy.uint8)
        if dependency_array.ndim != 2:
            raise ValueError('dependency_bitset should be a 2D array.')
        dependency_view = dependency_array
        expected_dependency_bytes = (dependency_view.shape[0] + 7) // 8
        if dependency_view.shape[1] < expected_dependency_bytes:
            raise ValueError('dependency_bitset has too few columns for its number of rows.')

    num_entries = num_rows * width
    keys = numpy.empty(shape=(num_entries, key_len), dtype=numpy.int64)
    vals = numpy.empty(shape=(num_entries,), dtype=numpy.int64)
    keys_view = keys
    vals_view = vals

    idx = 0
    for i in range(num_rows):
        for d in range(width):
            vals_view[idx] = nodes_view[i, d]
            for col in range(d):
                keys_view[idx, col] = nodes_view[i, col]
            for col in range(d, key_len):
                keys_view[idx, col] = nodes_view[i, col + 1]
            idx += 1

    order = numpy.lexsort(keys.T[::-1])
    order_view = order
    if order_view.shape[0] < 2:
        return numpy.zeros(shape=(0, out_width), dtype=numpy.int64)

    start = 0
    while start < order_view.shape[0]:
        idx = order_view[start]
        end = start + 1
        while end < order_view.shape[0]:
            idx2 = order_view[end]
            differs = False
            for col in range(key_len):
                if keys_view[idx2, col] != keys_view[idx, col]:
                    differs = True
                    break
            if differs:
                break
            end += 1
        run_len = end - start
        if run_len >= 2:
            if use_dependency:
                for i in range(start, end - 1):
                    a = vals_view[order_view[i]]
                    if a < 0 or a >= dependency_view.shape[0]:
                        raise IndexError('Candidate row ID is out of range for dependency bitset.')
                    for j in range(i + 1, end):
                        b = vals_view[order_view[j]]
                        if b < 0 or b >= dependency_view.shape[0]:
                            raise IndexError('Candidate row ID is out of range for dependency bitset.')
                        dependency_mask = <unsigned char>(1 << (b & 7))
                        if dependency_view[a, b >> 3] & dependency_mask:
                            continue
                        if total_ull == uint64_max:
                            raise OverflowError('Union candidate count exceeds uint64 capacity.')
                        total_ull += 1
            else:
                pair_count = (<unsigned long long> run_len) * (<unsigned long long> (run_len - 1)) // 2
                if pair_count > (uint64_max - total_ull):
                    raise OverflowError('Union candidate count exceeds uint64 capacity.')
                total_ull += pair_count
        start = end

    if total_ull > <unsigned long long> 9223372036854775807:
        raise OverflowError('Union candidate array exceeds platform index capacity.')
    total_out = <Py_ssize_t> total_ull
    if total_out <= 0:
        return numpy.zeros(shape=(0, out_width), dtype=numpy.int64)

    out = numpy.empty(shape=(total_out, out_width), dtype=numpy.int64)
    out_view = out

    start = 0
    while start < order_view.shape[0]:
        idx = order_view[start]
        end = start + 1
        while end < order_view.shape[0]:
            idx2 = order_view[end]
            differs = False
            for col in range(key_len):
                if keys_view[idx2, col] != keys_view[idx, col]:
                    differs = True
                    break
            if differs:
                break
            end += 1
        run_len = end - start
        if run_len >= 2:
            for i in range(start, end - 1):
                a = vals_view[order_view[i]]
                for j in range(i + 1, end):
                    b = vals_view[order_view[j]]
                    if use_dependency:
                        dependency_mask = <unsigned char>(1 << (b & 7))
                        if dependency_view[a, b >> 3] & dependency_mask:
                            continue
                    if a < b:
                        lo = a
                        hi = b
                    else:
                        lo = b
                        hi = a
                    if lo == hi:
                        continue
                    p = 0
                    r = 0
                    while (p < key_len) and (keys_view[idx, p] < lo):
                        out_view[write_pos, r] = keys_view[idx, p]
                        p += 1
                        r += 1
                    out_view[write_pos, r] = lo
                    r += 1
                    while (p < key_len) and (keys_view[idx, p] < hi):
                        out_view[write_pos, r] = keys_view[idx, p]
                        p += 1
                        r += 1
                    out_view[write_pos, r] = hi
                    r += 1
                    while p < key_len:
                        out_view[write_pos, r] = keys_view[idx, p]
                        p += 1
                        r += 1
                    write_pos += 1
        start = end
    return out[:write_pos, :]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _site_visit(
    const numpy.int64_t[:] ids, const double[:, :] values,
    const numpy.uint64_t[:] edges, const numpy.int64_t[:] after,
    double minimum, numpy.int64_t[:, :] choices, numpy.uint64_t[:, :] bits,
    numpy.int64_t[:] path, double[:, :] products,
    numpy.int64_t[:, :] out, numpy.uint64_t[:] hits,
    Py_ssize_t depth, Py_ssize_t length, bint tied, Py_ssize_t pos,
) except -1:
    cdef Py_ssize_t need = path.shape[0] - depth
    cdef Py_ssize_t i, j, a, left, right, kept, offset
    cdef numpy.uint64_t mask, shared
    cdef double value, total
    cdef bint equal
    for i in range(length - need + 1):
        left = choices[depth, i]
        if tied and ids[left] < after[depth]:
            continue
        equal = tied and ids[left] == after[depth]
        if need == 1 and equal:
            continue
        mask = bits[depth, i]
        total = 0.
        for a in range(values.shape[1]):
            value = values[left, a]
            if depth:
                value *= products[depth - 1, a]
            products[depth, a] = value
            total += value
        if total < minimum:
            continue
        path[depth] = ids[left]
        if need == 1:
            for a in range(path.shape[0]):
                out[pos, a] = path[a]
            hits[pos] = mask
            pos += 1
        else:
            kept = 0
            offset = ((left * (2 * ids.shape[0] - left - 1)) >> 1) - left - 1
            for j in range(i + 1, length):
                right = choices[depth, j]
                shared = mask & bits[depth, j] & edges[offset + right]
                if shared:
                    choices[depth + 1, kept] = right
                    bits[depth + 1, kept] = shared
                    kept += 1
            if kept >= need - 1:
                pos = _site_visit(ids, values, edges, after, minimum, choices, bits,
                                  path, products, out, hits, depth + 1, kept, equal, pos)
        if pos == out.shape[0]:
            break
    return pos


cpdef site_candidate_page(
    const numpy.int64_t[:] ids, const double[:, :] values,
    const numpy.uint64_t[:] edges, const numpy.uint64_t[:] masks,
    const numpy.int64_t[:] after, numpy.uint64_t pending,
    double minimum, int arity, int capacity,
):
    """Enumerate one bounded page in branch-ID order, excluding the cursor."""
    cdef Py_ssize_t n = ids.shape[0]
    cdef Py_ssize_t length = 0, i, count
    if (arity < 2 or arity > 64 or capacity < 1 or capacity > 65536
            or values.shape[0] != n or masks.shape[0] != n or values.shape[1] == 0
            or edges.shape[0] != (n * (n - 1)) // 2 or after.shape[0] not in (0, arity)):
        raise ValueError('Invalid site candidate dimensions.')
    cdef numpy.int64_t[:, :] choices = numpy.empty((arity, n), dtype=numpy.int64)
    cdef numpy.uint64_t[:, :] bits = numpy.empty((arity, n), dtype=numpy.uint64)
    for i in range(n):
        if masks[i] & pending:
            choices[0, length] = i
            bits[0, length] = masks[i] & pending
            length += 1
    out = numpy.empty((capacity, arity), dtype=numpy.int64)
    hits = numpy.empty(capacity, dtype=numpy.uint64)
    count = _site_visit(ids, values, edges, after, minimum, choices, bits,
                        numpy.empty(arity, dtype=numpy.int64),
                        numpy.empty((arity, values.shape[1]), dtype=numpy.float64),
                        out, hits, 0, length, after.shape[0] != 0, 0)
    return out[:count], hits[:count]


cpdef site_edges(
    const numpy.int64_t[:] ids, const numpy.uint64_t[:] masks,
    const numpy.int64_t[:] offsets, const numpy.int64_t[:] labels,
    const numpy.uint64_t[:] exclusions,
):
    """Intersect sorted membership lists only for pairs sharing a draw."""
    cdef Py_ssize_t n = ids.shape[0]
    cdef Py_ssize_t i, j, left, right, a, b, end_a, end_b, pos = 0
    cdef numpy.uint64_t bits
    if n > 1024 or masks.shape[0] != n or exclusions.shape[0] != labels.shape[0]:
        raise ValueError('Invalid site graph dimensions.')
    result = numpy.empty(n * (n - 1) // 2, dtype=numpy.uint64)
    cdef numpy.uint64_t[:] edges = result
    for i in range(n):
        left = ids[i]
        if left < 0 or left >= offsets.shape[0] - 1:
            raise IndexError('Branch ID is out of range for site graph.')
        if offsets[left] < 0 or offsets[left + 1] < offsets[left] or offsets[left + 1] > labels.shape[0]:
            raise ValueError('Invalid site graph membership offsets.')
    with cython.boundscheck(False), cython.wraparound(False):
        for i in range(n):
            left = ids[i]
            end_a = offsets[left + 1]
            for j in range(i + 1, n):
                bits = masks[i] & masks[j]
                if bits:
                    right = ids[j]
                    a = offsets[left]
                    b = offsets[right]
                    end_b = offsets[right + 1]
                    while bits and a < end_a and b < end_b:
                        if labels[a] < labels[b]:
                            a += 1
                        elif labels[a] > labels[b]:
                            b += 1
                        else:
                            bits &= ~(exclusions[a] & exclusions[b])
                            a += 1
                            b += 1
                edges[pos] = bits
                pos += 1
    return result


cdef class _SitePage:
    """Keep the heap head in its numeric page until it wins the merge."""
    cdef object pages
    cdef const numpy.int64_t[:, :] keys
    cdef const numpy.uint64_t[:] masks
    cdef Py_ssize_t row, arity

    cdef bint refill(self) except -1:
        page = next(self.pages, None)
        if page is None:
            return False
        self.keys, self.masks = page
        if (self.keys.shape[1] != self.arity or self.keys.shape[0] == 0 or
                self.keys.shape[0] != self.masks.shape[0]):
            raise ValueError('Invalid site merge dimensions.')
        self.row = 0
        return True

    def __lt__(self, _SitePage other):
        cdef Py_ssize_t j
        for j in range(self.arity):
            if self.keys[self.row, j] != other.keys[other.row, j]:
                return self.keys[self.row, j] < other.keys[other.row, j]
        return False


def merge_site_pages(streams, int arity):
    """Merge sorted numeric pages without expanding the whole heap to Python tuples."""
    from heapq import heapify, heappop, heapreplace
    cdef _SitePage head
    cdef Py_ssize_t i
    cdef list heap = []
    cdef numpy.uint64_t bits = 0
    for stream in streams:
        head = _SitePage()
        head.pages = iter(stream)
        head.arity = arity
        if head.refill():
            heap.append(head)
    heapify(heap)
    previous = None
    while heap:
        head = heap[0]
        key = tuple([head.keys[head.row, i] for i in range(arity)])
        if previous is not None and key != previous:
            yield previous, bits
            bits = 0
        previous = key
        bits |= head.masks[head.row]
        head.row += 1
        if head.row == head.keys.shape[0] and not head.refill():
            heappop(heap)
        else:
            heapreplace(heap, head)
    if previous is not None:
        yield previous, bits
