import numpy as np
import pandas as pd
import scipy.sparse as sp

import os
import re
import tempfile
import time
from collections import OrderedDict, defaultdict

from csubst import asrv, table
from csubst import parallel
from csubst import runtime
from csubst._extensions import load_optional_extension, warn_extension_fallback
from csubst import substitution_sparse
from csubst import ete
from csubst import output_stat
from csubst import sequence
from csubst import site_storage

substitution_cy = load_optional_extension('substitution_cy')
substitution_sparse_cy = load_optional_extension('substitution_sparse_cy')

_CB_BASE_SUBSTITUTIONS = ("any2any", "spe2any", "any2spe", "spe2spe")
_CYTHON_FALLBACK_WARNED = set()
_SPARSE_CB_SUMMARY_GRAM_MIN_COMBINATIONS = 512
_SPARSE_CB_SUMMARY_GRAM_MAX_BRANCHES = 512
# CSR Gram remained faster on the representative expected-N tensor at about
# 78% projected density. Densify only when the projection is nearly full; this
# still caps CSR's worst-case storage overhead for genuinely dense inputs.
_SPARSE_CB_PROJECTION_DENSE_CUTOFF = 0.90
_SPARSE_CB_PROJECTION_GRAM_MIN_PAIR_COVERAGE = 0.01
_SPARSE_CB_PROJECTION_GRAM_MAX_PAIR_COVERAGE = 0.25
_SPARSE_CB_PROJECTION_ARITY3_DENSE_CUTOFF = 0.35
_SPARSE_CB_PROJECTION_ARITY3_DENSE_MIN_COMBINATIONS = 10000
_SPARSE_CB_PROJECTION_ARITY3_DENSE_MAX_BRANCHES = 256
_SPARSE_CB_PROJECTION_ARITY3_DENSE_MAX_BYTES = 134217728
_SPARSE_SUB_TENSOR_INDEXED_CHILD_MAX_DENSITY = 0.35
_SUB_TENSOR_PARALLEL_SITE_BLOCK_SIZE = 5000
_DENSE_CYTHON_MIN_COMBINATIONS_PER_JOB = 5000
_DENSE_CYTHON_MIN_OPERATIONS_PER_JOB = 500000000
_SPARSE_PROJECTION_CACHE_MAX_ITEMS = 3
_SPARSE_PROJECTION_CACHE_MAX_BYTES = 64 * 1024 * 1024


def _warn_cython_fallback(fastpath_name, exc):
    warn_extension_fallback(
        fastpath_name, exc, _CYTHON_FALLBACK_WARNED, fallback_name='Python'
    )


def _warn_sparse_fallback(fastpath_name, exc):
    warning_key = 'sparse:' + fastpath_name
    warn_extension_fallback(
        fastpath_name,
        exc,
        _CYTHON_FALLBACK_WARNED,
        fallback_name='compatibility',
        warning_key=warning_key,
        accelerator_name='Sparse fast path',
    )


def _resolve_cb_base_substitutions(selected_base_stats=None):
    if selected_base_stats is None:
        return list(_CB_BASE_SUBSTITUTIONS)
    if isinstance(selected_base_stats, str):
        selected_base_stats = [s for s in selected_base_stats.split(',')]
    tokens = [str(s).strip().lower() for s in selected_base_stats if str(s).strip() != ""]
    if len(tokens) == 0:
        raise ValueError("At least one base statistic should be specified.")
    invalid = sorted(set(tokens).difference(set(_CB_BASE_SUBSTITUTIONS)))
    if len(invalid):
        txt = "Unsupported base statistics: {}. Supported: {}."
        raise ValueError(txt.format(", ".join(invalid), ", ".join(_CB_BASE_SUBSTITUTIONS)))
    selected = []
    seen = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        selected.append(token)
    return [s for s in _CB_BASE_SUBSTITUTIONS if s in selected]


def _normalize_branch_ids(branch_ids):
    if branch_ids is None:
        return np.array([], dtype=np.int64)
    arr = np.asarray(branch_ids, dtype=object)
    arr = np.atleast_1d(arr).reshape(-1)
    if arr.size == 0:
        return np.array([], dtype=np.int64)
    normalized = []
    for value in arr.tolist():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('state_loaded_branch_ids should be integer-like.')
        if isinstance(value, (int, np.integer)):
            normalized.append(int(value))
            continue
        if isinstance(value, (float, np.floating)):
            if (not np.isfinite(value)) or (not float(value).is_integer()):
                raise ValueError('state_loaded_branch_ids should be integer-like.')
            normalized.append(int(value))
            continue
        value_txt = str(value).strip()
        if (value_txt == '') or (not bool(re.fullmatch(r'[+-]?[0-9]+(?:\.0+)?', value_txt))):
            raise ValueError('state_loaded_branch_ids should be integer-like.')
        normalized.append(int(value_txt.split('.', 1)[0]))
    return np.array(normalized, dtype=np.int64)


def _parse_bool_like(value, param_name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ['1', 'true', 'yes', 'y', 'on']:
            return True
        if normalized in ['0', 'false', 'no', 'n', 'off']:
            return False
        txt = '{} should be boolean-like (yes/no, true/false, 1/0).'
        raise ValueError(txt.format(param_name))
    return bool(value)


def _get_selected_branch_set(g):
    selected_branch_ids = g.get('state_loaded_branch_ids', None)
    if selected_branch_ids is None:
        return None
    return set(int(v) for v in _normalize_branch_ids(selected_branch_ids))


def _collect_sub_tensor_branch_pairs(g, state_tensor_anc, selected_branch_set):
    state_has_mass = (state_tensor_anc.sum(axis=(1, 2)) >= g['float_tol'])
    branch_pairs = []
    for node in g['tree'].traverse():
        if ete.is_root(node):
            continue
        child = int(ete.get_prop(node, "numerical_label"))
        if (selected_branch_set is not None) and (child not in selected_branch_set):
            continue
        # Leaves remain valid child branches even when state_tensor_anc only stores
        # ancestral states. Skip only state-less internal branches, such as rerooted
        # synthetic nodes that have no corresponding IQ-TREE .state row.
        if (not ete.is_leaf(node)) and (not ete.node_has_state(node, state_has_mass=state_has_mass)):
            continue
        parent_node = ete.get_effective_state_parent(node, state_has_mass=state_has_mass)
        if parent_node is None:
            continue
        parent = int(ete.get_prop(parent_node, "numerical_label"))
        branch_pairs.append((child, parent))
    return branch_pairs


def _estimate_sub_tensor_parallel_items(num_branch_pairs, state_tensor, mode):
    if num_branch_pairs <= 0:
        return int(num_branch_pairs)
    if state_tensor is None:
        return int(num_branch_pairs)
    if (not hasattr(state_tensor, 'shape')) or (len(state_tensor.shape) < 2):
        return int(num_branch_pairs)
    num_site = int(state_tensor.shape[1])
    site_blocks = max(1, (num_site + (_SUB_TENSOR_PARALLEL_SITE_BLOCK_SIZE - 1)) // _SUB_TENSOR_PARALLEL_SITE_BLOCK_SIZE)
    if mode == 'asis':
        num_state = int(state_tensor.shape[2]) if len(state_tensor.shape) > 2 else 1
    elif mode == 'syn':
        # Synonymous tensors are grouped into small state blocks; keep the scaling conservative.
        num_state = 6
    else:
        num_state = int(state_tensor.shape[2]) if len(state_tensor.shape) > 2 else 1
    state_factor = max(1, num_state // 10)
    return int(num_branch_pairs) * int(site_blocks) * int(state_factor)


def _resolve_sub_tensor_parallel_n_jobs(num_branch_pairs, g, state_tensor=None, mode=''):
    estimated_items = _estimate_sub_tensor_parallel_items(
        num_branch_pairs=num_branch_pairs,
        state_tensor=state_tensor,
        mode=mode,
    )
    effective_items = max(int(num_branch_pairs), int(estimated_items))
    return parallel.resolve_task_n_jobs(
        num_items=effective_items,
        threads=int(g.get('threads', 1)),
        task='sub_tensor',
    )


def _resolve_output_dtype(source_dtype, default_dtype):
    if np.dtype(source_dtype) == np.dtype(bool):
        return np.int32
    return default_dtype


def _resolve_cb_stat_columns(selected, arity):
    stat_col = {stat: arity + i for i, stat in enumerate(selected)}
    return (
        stat_col.get('any2any'),
        stat_col.get('spe2any'),
        stat_col.get('any2spe'),
        stat_col.get('spe2spe'),
    )


def _build_branch_id_columns(arity):
    return ["branch_id_" + str(num + 1) for num in range(0, arity)]


def _resolve_reducer_chunks(id_combinations, n_jobs):
    chunk_factor = parallel.resolve_chunk_factor(task='reducer')
    return parallel.get_chunks(id_combinations, n_jobs, chunk_factor=chunk_factor)


def _write_reducer_chunk_to_mmap(writer, ids, sub_tensor, path, original, axis, dtype, mmap_start, writer_kwargs):
    # Check the reopened handle before mapping it writable, even if the path was swapped.
    with open(path, 'r+b') as scratch:
        if not os.path.samestat(original, os.fstat(scratch.fileno())):
            raise OSError(f"Reducer memory map replaced before worker write: {path}")
        df_mmap = np.memmap(scratch, dtype=dtype, shape=axis, mode='r+')
        writer(ids, sub_tensor, mmap=True, df_mmap=df_mmap, mmap_start=mmap_start, **writer_kwargs)
        df_mmap.flush()


def _run_parallel_reducer_to_dataframe(task, writer, id_combinations, sub_tensor, n_jobs, axis, columns, **writer_kwargs):
    id_chunks, mmap_starts = _resolve_reducer_chunks(id_combinations=id_combinations, n_jobs=n_jobs)
    dtype = _resolve_output_dtype(source_dtype=sub_tensor.dtype, default_dtype=sub_tensor.dtype)
    directory = runtime.get_run_tempdir() or runtime._configured_tempdir()
    if directory is not None:
        os.makedirs(directory, exist_ok=True)
    pid = os.getpid()
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=f'tmp.csubst.{task}.out.', suffix='.mmap', delete=False,
    ) as scratch:
        try:
            original = os.fstat(scratch.fileno())
            df_mmap = np.memmap(scratch, dtype=dtype, shape=axis, mode='w+')
            if not os.path.samestat(original, os.lstat(scratch.name)):
                raise OSError(f"Reducer memory map replaced during allocation: {scratch.name}")
            tasks = [
                (writer, ids, sub_tensor, scratch.name, original, axis, dtype, ms, writer_kwargs)
                for ids, ms in zip(id_chunks, mmap_starts)
            ]
            parallel.run_starmap(
                func=_write_reducer_chunk_to_mmap,
                args_iterable=tasks,
                n_jobs=n_jobs,
                backend=parallel.resolve_parallel_backend(),
            )
            df_mmap.flush()
            return pd.DataFrame(df_mmap, columns=columns)
        finally:
            # Unlink only our file. Pandas may still hold a view of the mapping.
            runtime._unlink_state_memmap(scratch.name, os.fstat(scratch.fileno()), pid)


def _initialize_reducer_output_array(mmap, df_mmap, shape, source_dtype, default_dtype):
    if mmap:
        return df_mmap
    out_dtype = _resolve_output_dtype(source_dtype=source_dtype, default_dtype=default_dtype)
    return np.zeros(shape=shape, dtype=out_dtype)


def _get_combo_index_range(mmap_start, num_combinations):
    start = mmap_start
    end = mmap_start + num_combinations
    return start, end


def dense_to_sparse_sub_tensor(sub_tensor, tol=0):
    return substitution_sparse.dense_to_sparse_substitution_tensor(sub_tensor=sub_tensor, tol=tol)

def sparse_to_dense_sub_tensor(sparse_sub_tensor):
    return substitution_sparse.sparse_to_dense_substitution_tensor(sparse_tensor=sparse_sub_tensor)

def _is_sparse_sub_tensor(sub_tensor):
    return isinstance(sub_tensor, substitution_sparse.SparseSubstitutionTensor)

def estimate_sub_tensor_density(sub_tensor, tol=0):
    if _is_sparse_sub_tensor(sub_tensor):
        return sub_tensor.density
    arr = np.asarray(sub_tensor)
    if arr.size == 0:
        return 0.0
    if tol > 0:
        nnz = np.count_nonzero(np.abs(arr) > tol)
    else:
        nnz = np.count_nonzero(arr)
    return nnz / arr.size

def get_reducer_sub_tensor(sub_tensor, g, label=''):
    if _is_sparse_sub_tensor(sub_tensor):
        return sub_tensor
    if 'reducer_sub_tensor_cache' not in g.keys():
        g['reducer_sub_tensor_cache'] = dict()
    if label in g['reducer_sub_tensor_cache']:
        return g['reducer_sub_tensor_cache'][label]
    tol = float(g.get('float_tol', 0))
    sparse_sub_tensor = dense_to_sparse_sub_tensor(sub_tensor=sub_tensor, tol=tol)
    txt = 'Converted substitution tensor{} to sparse: density={:.6f} ({:,}/{:,}), storage={:,} bytes, compression={:.1f}x'
    lbl = '' if label == '' else ' for {}'.format(label)
    print(
        txt.format(
            lbl,
            sparse_sub_tensor.density,
            sparse_sub_tensor.nnz,
            sparse_sub_tensor.size,
            sparse_sub_tensor.nbytes,
            sparse_sub_tensor.compression_ratio,
        ),
        flush=True,
    )
    if label != '':
        g['reducer_sub_tensor_cache'][label] = sparse_sub_tensor
    return sparse_sub_tensor

def _get_sparse_group_block_index(sub_tensor):
    cache = getattr(sub_tensor, '_group_block_index', None)
    if cache is not None:
        return cache
    index = [list() for _ in range(sub_tensor.num_group)]
    for (group_id, a, d), mat in sub_tensor.blocks.items():
        index[int(group_id)].append((int(a), int(d), mat))
    cache = tuple(index)
    setattr(sub_tensor, '_group_block_index', cache)
    return cache




def _get_sparse_combination_group_tensor(sub_tensor, branch_ids, sg, data_type=None, group_block_index=None, row_cache=None):
    if data_type is None:
        data_type = sub_tensor.dtype
    arity = len(branch_ids)
    out = np.zeros(
        shape=(arity, sub_tensor.num_site, sub_tensor.num_state_from, sub_tensor.num_state_to),
        dtype=data_type,
    )
    for bi, bid in enumerate(branch_ids):
        start = int(sub_tensor.matrix.indptr[int(bid)])
        end = int(sub_tensor.matrix.indptr[int(bid) + 1])
        packed_cols = sub_tensor.matrix.indices[start:end]
        event_ids, sites = np.divmod(packed_cols, sub_tensor.num_site)
        event_sg, a, d = sub_tensor.decode_event_ids(event_ids)
        selected = event_sg == int(sg)
        if selected.any():
            out[bi, sites[selected], a[selected], d[selected]] = sub_tensor.matrix.data[start:end][selected]
    return out


def _accumulate_sparse_sub_tensor_chunk(branch_pairs, state_tensor, state_tensor_anc, mode, amino_acid_orders, syn_indices_list):
    # key -> {row(branch_id): (cols, data)}
    sparse_entries = defaultdict(dict)
    if mode == 'asis':
        num_state = state_tensor.shape[2]
    elif mode != 'syn':
        raise ValueError('Unsupported mode for sparse substitution tensor: {}'.format(mode))
    for child, parent in branch_pairs:
        child_id = int(child)
        parent_matrix = state_tensor_anc[parent, :, :]
        child_matrix = state_tensor[child_id, :, :]
        if mode == 'asis':
            child_density = np.count_nonzero(child_matrix) / child_matrix.size
            if child_density <= _SPARSE_SUB_TENSOR_INDEXED_CHILD_MAX_DENSITY:
                child_payload = []
                for d in range(num_state):
                    child_state = child_matrix[:, d]
                    child_nz = np.flatnonzero(child_state)
                    if child_nz.shape[0] == 0:
                        child_payload.append(None)
                        continue
                    child_payload.append((child_nz, child_state[child_nz]))
                for d, payload in enumerate(child_payload):
                    if payload is None:
                        continue
                    child_nz, child_vals = payload
                    vals_by_from = parent_matrix[child_nz, :] * child_vals[:, None]
                    for a in range(num_state):
                        if a == d:
                            continue
                        vals = vals_by_from[:, a]
                        nz_local = np.flatnonzero(vals)
                        if nz_local.shape[0] == 0:
                            continue
                        if nz_local.shape[0] == child_nz.shape[0]:
                            nz = child_nz
                            selected_vals = vals
                        else:
                            nz = child_nz[nz_local]
                            selected_vals = vals[nz_local]
                        sparse_entries[(0, a, d)][child_id] = (
                            np.asarray(nz, dtype=np.int32),
                            np.asarray(selected_vals, dtype=state_tensor.dtype),
                        )
            else:
                for a in range(num_state):
                    parent_state = parent_matrix[:, a]
                    if not np.any(parent_state):
                        continue
                    for d in range(num_state):
                        if a == d:
                            continue
                        vals = parent_state * child_matrix[:, d]
                        nz = np.where(vals != 0)[0]
                        if nz.shape[0] == 0:
                            continue
                        sparse_entries[(0, a, d)][child_id] = (
                            np.asarray(nz, dtype=np.int32),
                            np.asarray(vals[nz], dtype=state_tensor.dtype),
                        )
        elif mode == 'syn':
            for sg, ind in enumerate(syn_indices_list):
                size = ind.shape[0]
                if size <= 1:
                    continue
                parent_sub = state_tensor_anc[parent, :, ind]
                child_sub = state_tensor[child_id, :, ind]
                # Advanced indexing keeps state as the first axis, but normalize defensively.
                if parent_sub.shape[0] != size:
                    parent_sub = parent_sub.T
                if child_sub.shape[0] != size:
                    child_sub = child_sub.T
                child_density = np.count_nonzero(child_sub) / child_sub.size
                if child_density <= _SPARSE_SUB_TENSOR_INDEXED_CHILD_MAX_DENSITY:
                    child_payload = []
                    for d in range(size):
                        child_state = child_sub[d, :]
                        child_nz = np.flatnonzero(child_state)
                        if child_nz.shape[0] == 0:
                            child_payload.append(None)
                            continue
                        child_payload.append((child_nz, child_state[child_nz]))
                    for d, payload in enumerate(child_payload):
                        if payload is None:
                            continue
                        child_nz, child_vals = payload
                        vals_by_from = parent_sub[:, child_nz].T * child_vals[:, None]
                        for a in range(size):
                            if a == d:
                                continue
                            vals = vals_by_from[:, a]
                            nz_local = np.flatnonzero(vals)
                            if nz_local.shape[0] == 0:
                                continue
                            if nz_local.shape[0] == child_nz.shape[0]:
                                nz = child_nz
                                selected_vals = vals
                            else:
                                nz = child_nz[nz_local]
                                selected_vals = vals[nz_local]
                            sparse_entries[(sg, a, d)][child_id] = (
                                np.asarray(nz, dtype=np.int32),
                                np.asarray(selected_vals, dtype=state_tensor.dtype),
                            )
                else:
                    for a in range(size):
                        parent_state = parent_sub[a, :]
                        if not np.any(parent_state):
                            continue
                        for d in range(size):
                            if a == d:
                                continue
                            vals = parent_state * child_sub[d, :]
                            nz = np.where(vals != 0)[0]
                            if nz.shape[0] == 0:
                                continue
                            sparse_entries[(sg, a, d)][child_id] = (
                                np.asarray(nz, dtype=np.int32),
                                np.asarray(vals[nz], dtype=state_tensor.dtype),
                            )
    return sparse_entries


def _merge_sparse_entry_maps(entry_maps):
    merged = defaultdict(dict)
    for entry_map in entry_maps:
        for key, row_map in entry_map.items():
            out_row_map = merged[key]
            for row, cols_data in row_map.items():
                out_row_map[int(row)] = cols_data
    return merged


def _finalize_sparse_substitution_tensor(
    sparse_entries,
    num_branch,
    num_site,
    num_syngroup,
    num_state,
    dtype,
):
    blocks = dict()
    shape = (int(num_branch), int(num_site))
    dtype = np.dtype(dtype)
    for key, row_map in sparse_entries.items():
        if len(row_map) == 0:
            continue
        indptr = np.zeros(shape=(num_branch + 1,), dtype=np.int64)
        nnz = 0
        for row, (cols, _vals) in row_map.items():
            row = int(row)
            indptr[row + 1] = int(cols.shape[0])
            nnz += int(cols.shape[0])
        np.cumsum(indptr, out=indptr)
        indices = np.empty(shape=(nnz,), dtype=np.int32)
        data = np.empty(shape=(nnz,), dtype=dtype)
        for row, (cols, vals) in row_map.items():
            row = int(row)
            start = int(indptr[row])
            end = int(indptr[row + 1])
            indices[start:end] = np.asarray(cols, dtype=np.int32)
            data[start:end] = np.asarray(vals, dtype=dtype)
        mat = sp.csr_matrix((data, indices, indptr), shape=shape, dtype=dtype)
        if mat.nnz > 0:
            blocks[key] = mat
    tensor_shape = (num_branch, num_site, num_syngroup, num_state, num_state)
    out = substitution_sparse.SparseSubstitutionTensor(shape=tensor_shape, dtype=dtype, blocks=blocks)
    txt = 'Generated sparse substitution tensor: shape={}, density={:.6f} ({:,}/{:,}), storage={:,} bytes, compression={:.1f}x'
    print(
        txt.format(out.shape, out.density, out.nnz, out.size, out.nbytes, out.compression_ratio),
        flush=True,
    )
    return out


def _can_use_cython_packed_sub_tensor_builder(state_tensor, state_tensor_anc, mode):
    if substitution_sparse_cy is None:
        return False
    if not isinstance(state_tensor, np.ndarray) or not isinstance(state_tensor_anc, np.ndarray):
        return False
    if state_tensor.dtype != np.float64 or state_tensor_anc.dtype != np.float64:
        return False
    if state_tensor.ndim != 3 or state_tensor_anc.ndim != 3:
        return False
    func_name = 'build_packed_sub_tensor_{}_double'.format(mode)
    return hasattr(substitution_sparse_cy, func_name)


def _build_cython_packed_substitution_tensor(
    state_tensor,
    state_tensor_anc,
    branch_pairs,
    mode,
    num_syngroup,
    num_state,
    syn_indices_list,
):
    pairs = np.ascontiguousarray(branch_pairs, dtype=np.int64).reshape((-1, 2))
    if mode == 'asis':
        data, indices, indptr = substitution_sparse_cy.build_packed_sub_tensor_asis_double(
            state_tensor,
            state_tensor_anc,
            pairs,
            int(state_tensor.shape[0]),
        )
    else:
        state_indices = np.full((num_syngroup, num_state), -1, dtype=np.int64)
        for sg, indices_sg in enumerate(syn_indices_list):
            state_indices[int(sg), :indices_sg.shape[0]] = indices_sg
        data, indices, indptr = substitution_sparse_cy.build_packed_sub_tensor_syn_double(
            state_tensor,
            state_tensor_anc,
            pairs,
            state_indices,
            int(state_tensor.shape[0]),
        )
    tensor_shape = (
        int(state_tensor.shape[0]),
        int(state_tensor.shape[1]),
        int(num_syngroup),
        int(num_state),
        int(num_state),
    )
    out = substitution_sparse.SparseSubstitutionTensor.from_packed(
        shape=tensor_shape,
        dtype=state_tensor.dtype,
        data=data,
        indices=indices,
        indptr=indptr,
    )
    txt = 'Generated packed sparse substitution tensor (Cython two-pass): shape={}, density={:.6f} ({:,}/{:,}), storage={:,} bytes, compression={:.1f}x'
    print(
        txt.format(out.shape, out.density, out.nnz, out.size, out.nbytes, out.compression_ratio),
        flush=True,
    )
    return out


def _build_sparse_substitution_tensor(state_tensor, state_tensor_anc, mode, g):
    dtype = state_tensor.dtype
    num_branch = state_tensor.shape[0]
    num_site = state_tensor.shape[1]
    if mode == 'asis':
        num_syngroup = 1
        num_state = state_tensor.shape[2]
        amino_acid_orders = None
        syn_indices_list = None
    elif mode == 'syn':
        num_syngroup = len(g['amino_acid_orders'])
        num_state = g['max_synonymous_size']
        amino_acid_orders = list(g['amino_acid_orders'])
        syn_indices_list = [np.asarray(g['synonymous_indices'][aa], dtype=np.int64) for aa in amino_acid_orders]
    else:
        raise ValueError('Unsupported mode for sparse substitution tensor: {}'.format(mode))
    selected_branch_set = _get_selected_branch_set(g)
    branch_pairs = _collect_sub_tensor_branch_pairs(
        g=g,
        state_tensor_anc=state_tensor_anc,
        selected_branch_set=selected_branch_set,
    )
    if _can_use_cython_packed_sub_tensor_builder(
        state_tensor=state_tensor,
        state_tensor_anc=state_tensor_anc,
        mode=mode,
    ):
        try:
            return _build_cython_packed_substitution_tensor(
                state_tensor=state_tensor,
                state_tensor_anc=state_tensor_anc,
                branch_pairs=branch_pairs,
                mode=mode,
                num_syngroup=num_syngroup,
                num_state=num_state,
                syn_indices_list=syn_indices_list,
            )
        except Exception as exc:
            _warn_cython_fallback('packed_substitution_tensor_builder', exc)
    n_jobs = _resolve_sub_tensor_parallel_n_jobs(
        num_branch_pairs=len(branch_pairs),
        g=g,
        state_tensor=state_tensor,
        mode=mode,
    )
    txt = 'Sub-tensor scheduler (sparse, mode={}): branches={}, workers={} (threads={})'
    print(txt.format(mode, len(branch_pairs), n_jobs, int(g.get('threads', 1))), flush=True)
    if n_jobs == 1:
        sparse_entries = _accumulate_sparse_sub_tensor_chunk(
            branch_pairs=branch_pairs,
            state_tensor=state_tensor,
            state_tensor_anc=state_tensor_anc,
            mode=mode,
            amino_acid_orders=amino_acid_orders,
            syn_indices_list=syn_indices_list,
        )
    else:
        chunk_factor = parallel.resolve_chunk_factor(task='general')
        branch_chunks, _ = parallel.get_chunks(input_data=branch_pairs, threads=n_jobs, chunk_factor=chunk_factor)
        txt = 'Parallel sparse substitution-tensor generation: branches={}, workers={}, chunks={}'
        print(txt.format(len(branch_pairs), n_jobs, len(branch_chunks)), flush=True)
        tasks = [
            (chunk, state_tensor, state_tensor_anc, mode, amino_acid_orders, syn_indices_list)
            for chunk in branch_chunks
        ]
        chunk_maps = parallel.run_starmap(
            func=_accumulate_sparse_sub_tensor_chunk,
            args_iterable=tasks,
            n_jobs=n_jobs,
            backend='threading',
        )
        sparse_entries = _merge_sparse_entry_maps(chunk_maps)
    return _finalize_sparse_substitution_tensor(
        sparse_entries=sparse_entries,
        num_branch=num_branch,
        num_site=num_site,
        num_syngroup=num_syngroup,
        num_state=num_state,
        dtype=dtype,
    )




def _can_use_cython_sitewise_max_scan(branch_tensor):
    if substitution_sparse_cy is None:
        return False
    if not isinstance(branch_tensor, np.ndarray):
        return False
    if branch_tensor.dtype != np.float64:
        return False
    if branch_tensor.ndim != 4:
        return False
    return hasattr(substitution_sparse_cy, 'scan_sitewise_max_indices_double')


def get_branch_sub_counts(sub_tensor):
    if isinstance(sub_tensor, (substitution_sparse.ProjectedSubstitutionTensor,
                               substitution_sparse.SelectedBranchSubstitutionTensor,
                               site_storage.SiteEventTensor)):
        return sub_tensor.branch_site.sum(axis=1)
    if _is_sparse_sub_tensor(sub_tensor):
        return np.asarray(sub_tensor.matrix.sum(axis=1), dtype=np.float64).reshape(-1)
    return sub_tensor.sum(axis=(1, 2, 3, 4))


def get_site_sub_counts(sub_tensor):
    if isinstance(sub_tensor, (substitution_sparse.ProjectedSubstitutionTensor,
                               substitution_sparse.SelectedBranchSubstitutionTensor,
                               site_storage.SiteEventTensor)):
        return sub_tensor.branch_site.sum(axis=0)
    if _is_sparse_sub_tensor(sub_tensor):
        out = np.zeros(shape=(sub_tensor.num_site,), dtype=np.float64)
        np.add.at(out, sub_tensor.matrix.indices % sub_tensor.num_site, sub_tensor.matrix.data)
        return out
    return sub_tensor.sum(axis=(0, 2, 3, 4))


def get_branch_site_sub_counts(sub_tensor, branch_id):
    if isinstance(sub_tensor, (substitution_sparse.ProjectedSubstitutionTensor,
                               substitution_sparse.SelectedBranchSubstitutionTensor,
                               site_storage.SiteEventTensor)):
        return sub_tensor.branch_site[int(branch_id)]
    if _is_sparse_sub_tensor(sub_tensor):
        out = np.zeros(shape=(sub_tensor.num_site,), dtype=np.float64)
        start = int(sub_tensor.matrix.indptr[int(branch_id)])
        end = int(sub_tensor.matrix.indptr[int(branch_id) + 1])
        np.add.at(
            out,
            sub_tensor.matrix.indices[start:end] % sub_tensor.num_site,
            sub_tensor.matrix.data[start:end],
        )
        return out
    return sub_tensor[branch_id, :, :, :, :].sum(axis=(1, 2, 3))


def get_branch_set_stat_channels(sub_tensor, branch_id, set_stat_type):
    """Return site x set-channel probabilities without a dense branch tensor."""
    if not _is_sparse_sub_tensor(sub_tensor):
        branch_tensor = np.nan_to_num(
            np.asarray(sub_tensor[int(branch_id), :, :, :, :], dtype=np.float64),
            nan=0.0,
        )
        if set_stat_type == 'any':
            return branch_tensor.sum(axis=(1, 2, 3))[:, np.newaxis]
        if set_stat_type == 'spe':
            return branch_tensor.sum(axis=(1, 2))
        raise ValueError('Unsupported set substitution type: {}'.format(set_stat_type))
    branch_id = int(branch_id)
    start = int(sub_tensor.matrix.indptr[branch_id])
    end = int(sub_tensor.matrix.indptr[branch_id + 1])
    packed_cols = sub_tensor.matrix.indices[start:end]
    values = np.nan_to_num(
        np.asarray(sub_tensor.matrix.data[start:end], dtype=np.float64),
        nan=0.0,
    )
    sites = packed_cols % sub_tensor.num_site
    if set_stat_type == 'any':
        out = np.zeros((sub_tensor.num_site, 1), dtype=np.float64)
        np.add.at(out[:, 0], sites, values)
        return out
    if set_stat_type == 'spe':
        out = np.zeros((sub_tensor.num_site, sub_tensor.num_state_to), dtype=np.float64)
        event_ids = packed_cols // sub_tensor.num_site
        _sg, _a, d = sub_tensor.decode_event_ids(event_ids)
        np.add.at(out, (sites, d), values)
        return out
    raise ValueError('Unsupported set substitution type: {}'.format(set_stat_type))


def aggregate_sparse_branches(sub_tensor, branch_ids, operation):
    """Aggregate selected packed CSR rows while preserving event/site axes."""
    if not _is_sparse_sub_tensor(sub_tensor):
        raise TypeError('aggregate_sparse_branches requires a sparse substitution tensor.')
    ids = _normalize_branch_ids(branch_ids)
    if ids.shape[0] == 0:
        matrix = sp.csr_matrix((1, sub_tensor.matrix.shape[1]), dtype=sub_tensor.dtype)
    elif operation == 'sum':
        row_indices = []
        row_data = []
        for branch_id in ids.tolist():
            start = int(sub_tensor.matrix.indptr[int(branch_id)])
            end = int(sub_tensor.matrix.indptr[int(branch_id) + 1])
            row_indices.append(sub_tensor.matrix.indices[start:end])
            row_data.append(sub_tensor.matrix.data[start:end])
        indices = np.concatenate(row_indices) if row_indices else np.empty(0, dtype=np.int32)
        data = np.concatenate(row_data) if row_data else np.empty(0, dtype=sub_tensor.dtype)
        indptr = np.array([0, data.shape[0]], dtype=np.int64)
        matrix = sp.csr_matrix(
            (data, indices, indptr),
            shape=(1, sub_tensor.matrix.shape[1]),
            dtype=sub_tensor.dtype,
        )
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
    elif operation == 'product':
        matrix = sub_tensor.matrix.getrow(int(ids[0]))
        for branch_id in ids[1:].tolist():
            matrix = matrix.multiply(sub_tensor.matrix.getrow(int(branch_id))).tocsr()
        matrix.eliminate_zeros()
        matrix.sort_indices()
    else:
        raise ValueError('Unsupported sparse branch aggregation: {}'.format(operation))
    shape = (1,) + tuple(sub_tensor.shape[1:])
    return substitution_sparse.SparseSubstitutionTensor(
        shape=shape,
        dtype=sub_tensor.dtype,
        matrix=matrix,
    )


def get_total_substitution(sub_tensor):
    if isinstance(sub_tensor, (substitution_sparse.ProjectedSubstitutionTensor,
                               substitution_sparse.SelectedBranchSubstitutionTensor,
                               site_storage.SiteEventTensor)):
        return float(sub_tensor.branch_site.sum())
    if _is_sparse_sub_tensor(sub_tensor):
        return float(sub_tensor.matrix.data.sum())
    return float(sub_tensor.sum())


def get_group_state_totals(sub_tensor):
    if _is_sparse_sub_tensor(sub_tensor):
        gad = np.zeros(
            shape=(sub_tensor.num_group, sub_tensor.num_state_from, sub_tensor.num_state_to),
            dtype=np.float64,
        )
        for _branch, _site, sg, a, d, values in sub_tensor.iter_branch_coordinates():
            np.add.at(gad, (sg, a, d), values)
    else:
        gad = sub_tensor.sum(axis=(0, 1))
    ga = gad.sum(axis=2)
    gd = gad.sum(axis=1)
    return gad, ga, gd


def get_site_group_state_totals(sub_tensor):
    if _is_sparse_sub_tensor(sub_tensor):
        _, sub_sg = substitution_sparse.summarize_sparse_sub_tensor(
            sparse_tensor=sub_tensor,
            mode='spe2spe',
        )
        return sub_sg
    return sub_tensor.sum(axis=0)


def get_branch_group_state_totals(sub_tensor):
    if _is_sparse_sub_tensor(sub_tensor):
        sub_bg, _ = substitution_sparse.summarize_sparse_sub_tensor(
            sparse_tensor=sub_tensor,
            mode='spe2spe',
        )
        return sub_bg
    return sub_tensor.sum(axis=1)


def _get_sparse_branch_tensor(sub_tensor, branch_id):
    out = np.zeros(
        shape=(sub_tensor.num_site, sub_tensor.num_group, sub_tensor.num_state_from, sub_tensor.num_state_to),
        dtype=sub_tensor.dtype,
    )
    start = int(sub_tensor.matrix.indptr[int(branch_id)])
    end = int(sub_tensor.matrix.indptr[int(branch_id) + 1])
    packed_cols = sub_tensor.matrix.indices[start:end]
    event_ids, sites = np.divmod(packed_cols, sub_tensor.num_site)
    sg, a, d = sub_tensor.decode_event_ids(event_ids)
    out[sites, sg, a, d] = sub_tensor.matrix.data[start:end]
    return out


def get_branch_sub_tensor(sub_tensor, branch_id):
    branch_id = int(branch_id)
    num_branch = int(sub_tensor.shape[0])
    if (branch_id < 0) or (branch_id >= num_branch):
        txt = 'branch_id {} is out of bounds for substitution tensor with {} branch(es).'
        raise IndexError(txt.format(branch_id, num_branch))
    if _is_sparse_sub_tensor(sub_tensor):
        return _get_sparse_branch_tensor(sub_tensor=sub_tensor, branch_id=branch_id)
    return sub_tensor[branch_id, :, :, :, :]


def get_branches_sub_tensor(sub_tensor, branch_ids):
    branch_ids = _normalize_branch_ids(branch_ids)
    num_branch = int(sub_tensor.shape[0])
    is_invalid = (branch_ids < 0) | (branch_ids >= num_branch)
    if is_invalid.any():
        invalid_ids = ','.join([str(int(v)) for v in branch_ids[is_invalid].tolist()])
        txt = 'branch_id(s) {} are out of bounds for substitution tensor with {} branch(es).'
        raise IndexError(txt.format(invalid_ids, num_branch))
    if _is_sparse_sub_tensor(sub_tensor):
        out = np.zeros(shape=(branch_ids.shape[0],) + tuple(sub_tensor.shape[1:]), dtype=sub_tensor.dtype)
        for i, branch_id in enumerate(branch_ids.tolist()):
            out[i, :, :, :, :] = _get_sparse_branch_tensor(sub_tensor=sub_tensor, branch_id=int(branch_id))
        return out
    return sub_tensor[branch_ids, :, :, :, :]






def _get_sparse_branch_sitewise_max_indices(sub_tensor, branch_id, min_sitewise_pp):
    if isinstance(sub_tensor, substitution_sparse.ProjectedSubstitutionTensor):
        prob, anc, der = sub_tensor.sitewise_max
        selected = np.flatnonzero((prob[int(branch_id)] > 0) & (prob[int(branch_id)] >= min_sitewise_pp))
        return selected, anc[int(branch_id), selected], der[int(branch_id), selected]
    num_site = int(sub_tensor.num_site)
    max_prob = np.full(shape=(num_site,), fill_value=-np.inf, dtype=np.float64)
    max_a = np.full(shape=(num_site,), fill_value=-1, dtype=np.int64)
    max_d = np.full(shape=(num_site,), fill_value=-1, dtype=np.int64)
    seen = np.zeros(shape=(num_site,), dtype=np.uint8)
    branch_id = int(branch_id)
    start = int(sub_tensor.matrix.indptr[branch_id])
    end = int(sub_tensor.matrix.indptr[branch_id + 1])
    packed_cols = sub_tensor.matrix.indices[start:end]
    vals = sub_tensor.matrix.data[start:end]
    cython_fn = None if substitution_sparse_cy is None else getattr(
        substitution_sparse_cy,
        'scan_packed_sitewise_max_row_double',
        None,
    )
    if (
        cython_fn is not None
        and packed_cols.dtype in [np.int32, np.int64]
        and vals.dtype == np.float64
    ):
        try:
            return cython_fn(
                packed_cols,
                vals,
                int(sub_tensor.num_site),
                int(sub_tensor.num_state_from),
                int(sub_tensor.num_state_to),
                float(min_sitewise_pp),
            )
        except Exception as exc:
            _warn_cython_fallback('packed_sitewise_max_row', exc)
    event_ids, sites = np.divmod(packed_cols, num_site)
    _sg, anc, der = sub_tensor.decode_event_ids(event_ids)
    for site, a, d, value in zip(sites.tolist(), anc.tolist(), der.tolist(), vals.tolist()):
        if not np.isfinite(value):
            continue
        seen[int(site)] = 1
        if value > max_prob[int(site)]:
            max_prob[int(site)] = value
            max_a[int(site)] = int(a)
            max_d[int(site)] = int(d)
    selected = (seen != 0) & np.isfinite(max_prob) & (max_prob >= float(min_sitewise_pp))
    if not selected.any():
        empty = np.array([], dtype=np.int64)
        return empty, empty, empty
    return np.where(selected)[0].astype(np.int64, copy=False), max_a[selected], max_d[selected]


def _get_sparse_site_vectors(
    sub_tensor,
    branch_ids,
    data_type=np.float64,
    group_block_index=None,
    row_cache=None,
    selected_base_stats=None,
):
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    is_any2any = ("any2any" in selected)
    is_spe2any = ("spe2any" in selected)
    is_any2spe = ("any2spe" in selected)
    is_spe2spe = ("spe2spe" in selected)
    num_site = sub_tensor.num_site
    any2any = np.zeros(shape=(num_site,), dtype=data_type)
    spe2any = np.zeros(shape=(num_site,), dtype=data_type)
    any2spe = np.zeros(shape=(num_site,), dtype=data_type)
    spe2spe = np.zeros(shape=(num_site,), dtype=data_type)
    for sg in range(sub_tensor.num_group):
        sub_sg = _get_sparse_combination_group_tensor(
            sub_tensor=sub_tensor,
            branch_ids=branch_ids,
            sg=int(sg),
            data_type=data_type,
            group_block_index=group_block_index,
            row_cache=row_cache,
        )
        if is_any2any:
            any2any += sub_sg.sum(axis=(2, 3)).prod(axis=0)
        if is_spe2any:
            spe2any += sub_sg.sum(axis=3).prod(axis=0).sum(axis=1)
        if is_any2spe:
            any2spe += sub_sg.sum(axis=2).prod(axis=0).sum(axis=1)
        if is_spe2spe:
            spe2spe += sub_sg.prod(axis=0).sum(axis=(1, 2))
    return any2any, spe2any, any2spe, spe2spe


def get_cs_sparse(id_combinations, sub_tensor, attr):
    num_site = sub_tensor.shape[1]
    df = np.zeros([num_site, 5], dtype=np.float64)
    df[:, 0] = np.arange(num_site)
    ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
    for stat_index, stat in enumerate(_CB_BASE_SUBSTITUTIONS):
        projection = _get_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
        values = _calc_sparse_projection_products(
            projection=projection,
            id_combinations=ids,
            num_site=num_site,
        )
        df[:, stat_index + 1] = values.sum(axis=0)
    txt = 'Sparse cs backend: resolved=projection_product (combinations={}, sites={}, arity={})'
    print(txt.format(ids.shape[0], num_site, ids.shape[1]), flush=True)
    cn = ['site',] + [ 'OC'+attr+subs for subs in ["any2any","spe2any","any2spe","spe2spe"] ]
    df = pd.DataFrame(df, columns=cn)
    df = table.set_substitution_dtype(df=df)
    return df

def get_substitution_tensor(state_tensor, state_tensor_anc=None, mode='', g=None, mmap_attr=''):
    if g is None:
        raise ValueError('g is required.')
    from csubst import endpoint_io
    if endpoint_io.enabled(g):
        if state_tensor_anc is not None:
            raise ValueError('Joint endpoints cannot be constructed from two marginal state tensors.')
        return endpoint_io.observed_tensor(g, state_tensor, mode)
    if state_tensor_anc is None:
        state_tensor_anc = state_tensor
    return _build_sparse_substitution_tensor(
        state_tensor=state_tensor,
        state_tensor_anc=state_tensor_anc,
        mode=mode,
        g=g,
    )
def apply_min_sub_pp(g, sub_tensor):
    if g['min_sub_pp']==0:
        return sub_tensor
    if _parse_bool_like(g.get('ml_anc', False), 'ml_anc'):
        print('--ml_anc is set. --min_sub_pp will not be applied.')
    else:
        if isinstance(sub_tensor, site_storage.SiteEventTensor):
            return sub_tensor.thresholded(g['min_sub_pp'])
        if _is_sparse_sub_tensor(sub_tensor):
            threshold = g['min_sub_pp']
            eligible = getattr(sub_tensor, 'eligible', None)
            new_matrix = sub_tensor.matrix.copy()
            is_small = new_matrix.data < threshold
            if is_small.any():
                new_matrix.data[is_small] = 0
                new_matrix.eliminate_zeros()
            sub_tensor = substitution_sparse.SparseSubstitutionTensor(
                shape=sub_tensor.shape,
                dtype=sub_tensor.dtype,
                matrix=new_matrix,
            )
            if eligible is not None:
                sub_tensor.eligible = eligible
        else:
            sub_tensor[(sub_tensor<g['min_sub_pp'])] = 0
    return sub_tensor

def get_b(g, sub_tensor, attr, sitewise, min_sitewise_pp=0.5):
    column_names=['branch_name', 'branch_id', attr+'_sub']
    df = pd.DataFrame(np.nan, index=range(0, g['num_node']), columns=column_names)
    df['branch_name'] = df['branch_name'].astype(str)
    if sitewise:
        df[attr + '_sitewise'] = ''
    site_index_alignment = g.get('site_index_alignment', None)
    if site_index_alignment is not None:
        site_index_alignment = np.asarray(site_index_alignment, dtype=np.int64).reshape(-1)
        if site_index_alignment.shape[0] != int(sub_tensor.shape[1]):
            txt = 'site_index_alignment length ({}) did not match sub-tensor site axis ({}).'
            raise ValueError(txt.format(site_index_alignment.shape[0], sub_tensor.shape[1]))
    def _site_label(site_index):
        site_index = int(site_index)
        if site_index_alignment is None:
            return site_index + 1
        return int(site_index_alignment[site_index]) + 1
    branch_sub_counts = get_branch_sub_counts(sub_tensor) if _is_sparse_sub_tensor(sub_tensor) else None
    i=0
    for node in g['tree'].traverse():
        branch_id = int(ete.get_prop(node, "numerical_label"))
        df.at[i,'branch_name'] = getattr(node, 'name')
        df.at[i,'branch_id'] = branch_id
        if _is_sparse_sub_tensor(sub_tensor):
            df.at[i,attr+'_sub'] = branch_sub_counts[branch_id]
            if sitewise and (attr == 'N'):
                site_ids, anc_ids, der_ids = _get_sparse_branch_sitewise_max_indices(
                    sub_tensor=sub_tensor,
                    branch_id=branch_id,
                    min_sitewise_pp=min_sitewise_pp,
                )
                state_order = sequence.get_nonsyn_state_orders(g)
                sub_list = list()
                for s, anc, der in zip(site_ids.tolist(), anc_ids.tolist(), der_ids.tolist()):
                    ancestral_state = str(state_order[int(anc)])
                    derived_state = str(state_order[int(der)])
                    sub_string = ancestral_state + str(_site_label(s)) + derived_state
                    sub_list.append(sub_string)
                df.at[i, attr + '_sitewise'] = ','.join(sub_list)
                i += 1
                continue
            branch_tensor = _get_sparse_branch_tensor(sub_tensor=sub_tensor, branch_id=branch_id) if sitewise else None
        else:
            df.at[i,attr+'_sub'] = np.nansum(sub_tensor[branch_id,:,:,:,:])
            branch_tensor = sub_tensor[branch_id, :, :, :, :] if sitewise else None
        if sitewise:
            sub_list = list()
            if attr=='N':
                state_order = sequence.get_nonsyn_state_orders(g)
            elif attr=='S':
                raise ValueError('This function is not supported for synonymous substitutions.')
            if _can_use_cython_sitewise_max_scan(branch_tensor=branch_tensor):
                site_ids, anc_ids, der_ids = substitution_sparse_cy.scan_sitewise_max_indices_double(
                    branch_tensor=branch_tensor,
                    min_sitewise_pp=float(min_sitewise_pp),
                )
                for s, anc, der in zip(site_ids.tolist(), anc_ids.tolist(), der_ids.tolist()):
                    ancestral_state = str(state_order[int(anc)])
                    derived_state = str(state_order[int(der)])
                    sub_string = ancestral_state + str(_site_label(s)) + derived_state
                    sub_list.append(sub_string)
            else:
                for s in range(sub_tensor.shape[1]):
                    site_values = branch_tensor[s, :, :, :]
                    if not np.isfinite(site_values).any():
                        continue
                    max_value = np.nanmax(site_values)
                    if (not np.isfinite(max_value)) or (max_value < min_sitewise_pp):
                        continue
                    max_idx = np.where(site_values == max_value)
                    if (max_idx[1].shape[0] == 0) or (max_idx[2].shape[0] == 0):
                        continue
                    ancestral_state = str(state_order[max_idx[1][0]])
                    derived_state = str(state_order[max_idx[2][0]])
                    sub_string = ancestral_state + str(_site_label(s)) + derived_state
                    sub_list.append(sub_string)
            df.at[i, attr + '_sitewise'] = ','.join(sub_list)
        i+=1
    df = df.dropna(axis=0)
    df['branch_id'] = df['branch_id'].astype(int)
    df = df.sort_values(by='branch_id')
    df = table.set_substitution_dtype(df=df)
    return(df)

def get_s(sub_tensor, attr):
    column_names=['site',attr+'_sub']
    num_site = sub_tensor.shape[1]
    df = pd.DataFrame(0, index=np.arange(0,num_site), columns=column_names)
    df['site'] = np.arange(0, num_site)
    df[attr+'_sub'] = get_site_sub_counts(sub_tensor)
    df['site'] = df['site'].astype(int)
    df = df.sort_values(by='site')
    df = table.set_substitution_dtype(df=df)
    return(df)

def get_cs(id_combinations, sub_tensor, attr):
    if _is_sparse_sub_tensor(sub_tensor):
        return get_cs_sparse(id_combinations=id_combinations, sub_tensor=sub_tensor, attr=attr)
    num_site = sub_tensor.shape[1]
    df = np.zeros([num_site, 5])
    df[:, 0] = np.arange(num_site)
    for i in np.arange(id_combinations.shape[0]):
        for sg in np.arange(sub_tensor.shape[2]): # Couldn't this sg included in the matrix calc using .sum()?
            df[:, 1] += np.nan_to_num(sub_tensor[id_combinations[i,:], :, sg, :, :].sum(axis=(2, 3)).prod(axis=0))  # any2any
            df[:, 2] += np.nan_to_num(sub_tensor[id_combinations[i,:], :, sg, :, :].sum(axis=3).prod(axis=0).sum(axis=1))  # spe2any
            df[:, 3] += np.nan_to_num(sub_tensor[id_combinations[i,:], :, sg, :, :].sum(axis=2).prod(axis=0).sum(axis=1))  # any2spe
            df[:, 4] += np.nan_to_num(sub_tensor[id_combinations[i,:], :, sg, :, :].prod(axis=0).sum(axis=(1, 2)))  # spe2spe
    cn = ['site',] + [ 'OC'+attr+subs for subs in ["any2any","spe2any","any2spe","spe2spe"] ]
    df = pd.DataFrame(df, columns=cn)
    df = table.set_substitution_dtype(df=df)
    return (df)

def get_bs(S_tensor, N_tensor):
    num_site = S_tensor.shape[1]
    num_branch = S_tensor.shape[0]
    column_names=['branch_id','site','S_sub','N_sub']
    df = pd.DataFrame(np.nan, index=np.arange(0,num_branch*num_site), columns=column_names)
    for i in np.arange(num_branch):
        ind = np.arange(i*num_site, (i+1)*num_site)
        df.loc[ind, 'site'] = np.arange(0, num_site)
        df.loc[ind, 'branch_id'] = i
        df.loc[ind, 'S_sub'] = get_branch_site_sub_counts(S_tensor, i)
        df.loc[ind, 'N_sub'] = get_branch_site_sub_counts(N_tensor, i)
    df = table.set_substitution_dtype(df=df)
    return(df)

def _is_cython_dense_arity2_compatible(id_combinations, sub_tensor, mmap=False, df_mmap=None):
    if _is_sparse_sub_tensor(sub_tensor):
        return False
    if id_combinations.shape[1] != 2:
        return False
    if id_combinations.dtype.kind not in ['i', 'u']:
        return False
    if sub_tensor.dtype != np.float64:
        return False
    if mmap and ((df_mmap is None) or (df_mmap.dtype != np.float64)):
        return False
    return True


def _can_use_cython_dense_cb(id_combinations, sub_tensor, mmap=False, df_mmap=None, float_type=np.float64):
    if not _is_cython_dense_arity2_compatible(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=mmap,
        df_mmap=df_mmap,
    ):
        return False
    if float_type != np.float64:
        return False
    return hasattr(substitution_cy, 'calc_combinatorial_sub_double_arity2')

def _can_use_cython_dense_cbs(id_combinations, sub_tensor, mmap=False, df_mmap=None):
    if not _is_cython_dense_arity2_compatible(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=mmap,
        df_mmap=df_mmap,
    ):
        return False
    return hasattr(substitution_cy, 'calc_combinatorial_sub_by_site_double_arity2')


def _resolve_dense_cython_n_jobs(n_jobs, id_combinations, sub_tensor, task='cb'):
    if n_jobs <= 1:
        return 1
    num_comb = int(id_combinations.shape[0])
    ops_per_comb = int(sub_tensor.shape[1]) * int(sub_tensor.shape[2]) * int(sub_tensor.shape[3]) * int(sub_tensor.shape[4])
    total_ops = num_comb * ops_per_comb
    max_jobs_by_combos = max(1, num_comb // _DENSE_CYTHON_MIN_COMBINATIONS_PER_JOB)
    max_jobs_by_ops = max(1, total_ops // _DENSE_CYTHON_MIN_OPERATIONS_PER_JOB)
    resolved = max(1, min(int(n_jobs), max_jobs_by_combos, max_jobs_by_ops))
    txt = 'Dense Cython scheduler for {}: combos={}, estimated_ops={}, workers {} -> {}'
    print(txt.format(task, num_comb, total_ops, n_jobs, resolved), flush=True)
    return resolved


def _resolve_dense_reducer_batch_size(sub_tensor, arity, num_combinations, target_elements=8_000_000):
    if num_combinations <= 1:
        return 1
    combo_elements = (
        int(arity)
        * int(sub_tensor.shape[1])
        * int(sub_tensor.shape[2])
        * int(sub_tensor.shape[3])
        * int(sub_tensor.shape[4])
    )
    if combo_elements <= 0:
        return 1
    batch_size = int(target_elements // combo_elements)
    if batch_size < 1:
        batch_size = 1
    return min(int(num_combinations), batch_size)


def _resolve_reducer_progress_step(num_items, min_step=50_000, target_updates=20):
    if num_items <= 0:
        return min_step
    return max(int(num_items // max(target_updates, 1)), int(min_step))


def _extract_selected_stats_from_full_cb(full_df, selected, arity):
    if len(selected) == len(_CB_BASE_SUBSTITUTIONS):
        return full_df
    full_stat_cols = {
        "any2any": arity + 0,
        "spe2any": arity + 1,
        "any2spe": arity + 2,
        "spe2spe": arity + 3,
    }
    out = np.zeros(shape=(full_df.shape[0], arity + len(selected)), dtype=full_df.dtype)
    out[:, :arity] = full_df[:, :arity]
    for i, stat in enumerate(selected):
        out[:, arity + i] = full_df[:, full_stat_cols[stat]]
    return out








def _can_use_cython_sparse_summary_accumulator(rows, cols, vals):
    if substitution_sparse_cy is None:
        return False
    if not isinstance(rows, np.ndarray) or not isinstance(cols, np.ndarray) or not isinstance(vals, np.ndarray):
        return False
    if rows.dtype != np.int64:
        return False
    if cols.dtype != np.int64:
        return False
    if vals.dtype != np.float64:
        return False
    if rows.ndim != 1 or cols.ndim != 1 or vals.ndim != 1:
        return False
    if rows.shape[0] != cols.shape[0] or rows.shape[0] != vals.shape[0]:
        return False
    return hasattr(substitution_sparse_cy, 'accumulate_sparse_summary_block_double')


def _can_use_cython_sparse_summary_csr_accumulator(mat):
    if substitution_sparse_cy is None:
        return False
    if not sp.isspmatrix_csr(mat):
        return False
    if mat.data.dtype != np.float64:
        return False
    if mat.indices.dtype not in [np.int32, np.int64]:
        return False
    if mat.indptr.dtype not in [np.int32, np.int64]:
        return False
    return hasattr(substitution_sparse_cy, 'accumulate_sparse_summary_block_csr_double')


def _get_sparse_cb_summary_arrays(sub_tensor, selected):
    need_any2any = ('any2any' in selected)
    need_spe2any = ('spe2any' in selected)
    need_any2spe = ('any2spe' in selected)
    need_spe2spe = ('spe2spe' in selected)
    key = (need_any2any, need_spe2any, need_any2spe, need_spe2spe)
    cache = getattr(sub_tensor, '_cb_sparse_summary_cache', None)
    if cache is None:
        cache = dict()
    if key in cache:
        return cache[key]
    num_branch = int(sub_tensor.num_branch)
    num_site = int(sub_tensor.num_site)
    num_group = int(sub_tensor.num_group)
    num_state_from = int(sub_tensor.num_state_from)
    num_state_to = int(sub_tensor.num_state_to)
    num_state_pair = int(num_state_from * num_state_to)
    branch_group_site_total = None
    branch_group_from_site = None
    branch_group_to_site = None
    branch_group_pair_site = None
    total_flat = None
    from_flat = None
    to_flat = None
    pair_flat = None
    if need_any2any:
        branch_group_site_total = np.zeros(
            shape=(num_branch, num_group, num_site),
            dtype=np.float64,
        )
        total_flat = branch_group_site_total.reshape(-1)
    if need_spe2any:
        branch_group_from_site = np.zeros(
            shape=(num_branch, num_group, num_state_from, num_site),
            dtype=np.float64,
        )
        from_flat = branch_group_from_site.reshape(-1)
    if need_any2spe:
        branch_group_to_site = np.zeros(
            shape=(num_branch, num_group, num_state_to, num_site),
            dtype=np.float64,
        )
        to_flat = branch_group_to_site.reshape(-1)
    if need_spe2spe:
        branch_group_pair_site = np.zeros(
            shape=(num_branch, num_group, num_state_pair, num_site),
            dtype=np.float64,
        )
        pair_flat = branch_group_pair_site.reshape(-1)
    for (sg, a, d), mat in sub_tensor.blocks.items():
        if mat.nnz == 0:
            continue
        if _can_use_cython_sparse_summary_csr_accumulator(mat=mat):
            substitution_sparse_cy.accumulate_sparse_summary_block_csr_double(
                indptr=mat.indptr,
                indices=mat.indices,
                vals=mat.data,
                sg=int(sg),
                a=int(a),
                d=int(d),
                num_group=num_group,
                num_site=num_site,
                num_state_from=num_state_from,
                num_state_to=num_state_to,
                total_flat_obj=total_flat,
                from_flat_obj=from_flat,
                to_flat_obj=to_flat,
                pair_flat_obj=pair_flat,
                need_any2any=need_any2any,
                need_spe2any=need_spe2any,
                need_any2spe=need_any2spe,
                need_spe2spe=need_spe2spe,
            )
        else:
            coo = mat.tocoo(copy=False)
            rows = np.asarray(coo.row, dtype=np.int64)
            cols = np.asarray(coo.col, dtype=np.int64)
            vals = np.asarray(coo.data, dtype=np.float64)
            if _can_use_cython_sparse_summary_accumulator(rows=rows, cols=cols, vals=vals):
                substitution_sparse_cy.accumulate_sparse_summary_block_double(
                    rows=rows,
                    cols=cols,
                    vals=vals,
                    sg=int(sg),
                    a=int(a),
                    d=int(d),
                    num_group=num_group,
                    num_site=num_site,
                    num_state_from=num_state_from,
                    num_state_to=num_state_to,
                    total_flat_obj=total_flat,
                    from_flat_obj=from_flat,
                    to_flat_obj=to_flat,
                    pair_flat_obj=pair_flat,
                    need_any2any=need_any2any,
                    need_spe2any=need_spe2any,
                    need_any2spe=need_any2spe,
                    need_spe2spe=need_spe2spe,
                )
                continue
            if need_any2any:
                ind = ((rows * num_group) + int(sg)) * num_site + cols
                np.add.at(total_flat, ind, vals)
            if need_spe2any:
                ind = (((rows * num_group) + int(sg)) * num_state_from + int(a)) * num_site + cols
                np.add.at(from_flat, ind, vals)
            if need_any2spe:
                ind = (((rows * num_group) + int(sg)) * num_state_to + int(d)) * num_site + cols
                np.add.at(to_flat, ind, vals)
            if need_spe2spe:
                pair_index = int(a) * num_state_to + int(d)
                ind = (((rows * num_group) + int(sg)) * num_state_pair + pair_index) * num_site + cols
                np.add.at(pair_flat, ind, vals)
    out = (branch_group_site_total, branch_group_from_site, branch_group_to_site, branch_group_pair_site)
    cache[key] = out
    setattr(sub_tensor, '_cb_sparse_summary_cache', cache)
    return out


def _clear_sparse_cb_summary_arrays(sub_tensor, selected):
    need_any2any = ('any2any' in selected)
    need_spe2any = ('spe2any' in selected)
    need_any2spe = ('any2spe' in selected)
    need_spe2spe = ('spe2spe' in selected)
    key = (need_any2any, need_spe2any, need_any2spe, need_spe2spe)
    cache = getattr(sub_tensor, '_cb_sparse_summary_cache', None)
    if isinstance(cache, dict) and (key in cache):
        cache.pop(key, None)


def _can_use_sparse_cb_summary_gram(id_combinations, sub_tensor):
    if not _is_sparse_sub_tensor(sub_tensor):
        return False
    if id_combinations.shape[1] != 2:
        return False
    if id_combinations.dtype.kind not in ['i', 'u']:
        return False
    if int(id_combinations.shape[0]) < _SPARSE_CB_SUMMARY_GRAM_MIN_COMBINATIONS:
        return False
    if int(sub_tensor.num_branch) > _SPARSE_CB_SUMMARY_GRAM_MAX_BRANCHES:
        return False
    return True


def _can_use_sparse_cb_projection_gram(id_combinations, sub_tensor):
    if not _can_use_sparse_cb_summary_gram(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
    ):
        return False
    return _sparse_tensor_has_only_finite_explicit_values(sub_tensor)


def _sparse_tensor_has_only_finite_explicit_values(sub_tensor):
    # Sparse multiplication does not reproduce NumPy's propagation of
    # non-finite explicit values through implicit zeros. Keep those uncommon
    # tensors on the established dense-compatible reducer paths.
    return (sub_tensor.matrix.nnz == 0) or np.isfinite(sub_tensor.matrix.data).all()


def _can_use_sparse_projection_product(id_combinations, sub_tensor):
    if not _is_sparse_sub_tensor(sub_tensor):
        return False
    if (not isinstance(id_combinations, np.ndarray)) or id_combinations.ndim != 2:
        return False
    if id_combinations.shape[1] < 1:
        return False
    if id_combinations.dtype.kind not in ['i', 'u']:
        return False
    return _sparse_tensor_has_only_finite_explicit_values(sub_tensor)


def _build_sparse_cb_projection(sub_tensor, stat):
    return sub_tensor.project(stat)


def _sparse_matrix_nbytes(matrix):
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def _get_sparse_cb_projection(sub_tensor, stat):
    if stat == 'spe2spe':
        return _build_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
    cache = getattr(sub_tensor, '_cb_sparse_projection_cache', None)
    if cache is None:
        cache = OrderedDict()
        setattr(sub_tensor, '_cb_sparse_projection_cache', cache)
    projection = cache.get(stat, None)
    if projection is None:
        projection = _build_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
        projection_nbytes = _sparse_matrix_nbytes(projection)
        if projection_nbytes > _SPARSE_PROJECTION_CACHE_MAX_BYTES:
            return projection
        cache[stat] = projection
        cache.move_to_end(stat)
        cache_nbytes = sum(_sparse_matrix_nbytes(mat) for mat in cache.values())
        while (
            (len(cache) > _SPARSE_PROJECTION_CACHE_MAX_ITEMS)
            or (cache_nbytes > _SPARSE_PROJECTION_CACHE_MAX_BYTES and len(cache) > 1)
        ):
            _old_stat, old_projection = cache.popitem(last=False)
            cache_nbytes -= _sparse_matrix_nbytes(old_projection)
    else:
        cache.move_to_end(stat)
    return projection


def clear_sparse_cb_projection_cache(sub_tensor):
    cache = getattr(sub_tensor, '_cb_sparse_projection_cache', None)
    if not isinstance(cache, dict):
        return 0
    released_nbytes = 0
    for projection in cache.values():
        if sp.issparse(projection):
            released_nbytes += int(
                projection.data.nbytes
                + projection.indices.nbytes
                + projection.indptr.nbytes
            )
    cache.clear()
    return released_nbytes


def _can_use_cython_sparse_projection_product(projection, ids, by_site):
    if substitution_sparse_cy is None:
        return False
    if not sp.isspmatrix_csr(projection):
        return False
    if projection.data.dtype != np.float64:
        return False
    if projection.indices.dtype not in [np.int32, np.int64]:
        return False
    if projection.indptr.dtype != projection.indices.dtype:
        return False
    if (not isinstance(ids, np.ndarray)) or ids.dtype != np.int64 or ids.ndim != 2:
        return False
    func_name = (
        'calc_sparse_projection_product_by_site_double'
        if by_site
        else 'calc_sparse_projection_product_double'
    )
    return hasattr(substitution_sparse_cy, func_name)


def _calc_sparse_projection_products_python(projection, ids, num_site=None):
    if num_site is None:
        out = np.zeros(shape=(ids.shape[0],), dtype=np.float64)
    else:
        out = np.zeros(shape=(ids.shape[0], int(num_site)), dtype=np.float64)
    for combo_index, branch_ids in enumerate(ids):
        rows = []
        for branch_id in branch_ids:
            start = int(projection.indptr[int(branch_id)])
            end = int(projection.indptr[int(branch_id) + 1])
            rows.append((projection.indices[start:end], projection.data[start:end]))
        min_row = int(np.argmin([row_indices.shape[0] for row_indices, _row_data in rows]))
        common_indices = rows[min_row][0]
        products = rows[min_row][1]
        for row_index, (row_indices, row_data) in enumerate(rows):
            if row_index == min_row:
                continue
            common_indices, left, right = np.intersect1d(
                common_indices,
                row_indices,
                assume_unique=True,
                return_indices=True,
            )
            if common_indices.shape[0] == 0:
                products = np.array([], dtype=np.float64)
                break
            products = products[left] * row_data[right]
        if num_site is None:
            out[combo_index] = products.sum(dtype=np.float64)
        elif common_indices.shape[0] > 0:
            np.add.at(out[combo_index], common_indices % int(num_site), products)
    return out


def _can_use_dense_arity3_projection_product(projection, ids, num_site):
    if num_site is not None:
        return False
    if ids.shape[1] != 3:
        return False
    if ids.shape[0] < _SPARSE_CB_PROJECTION_ARITY3_DENSE_MIN_COMBINATIONS:
        return False
    if projection.shape[0] > _SPARSE_CB_PROJECTION_ARITY3_DENSE_MAX_BRANCHES:
        return False
    dense_bytes = int(projection.shape[0]) * int(projection.shape[1]) * np.dtype(np.float64).itemsize
    if dense_bytes > _SPARSE_CB_PROJECTION_ARITY3_DENSE_MAX_BYTES:
        return False
    return _get_sparse_matrix_density(projection) > _SPARSE_CB_PROJECTION_ARITY3_DENSE_CUTOFF


def _calc_dense_arity3_projection_products(projection, ids):
    matrix = np.asarray(projection.toarray(), dtype=np.float64)
    weighted = np.empty_like(matrix)
    out = np.zeros(shape=(ids.shape[0],), dtype=np.float64)
    for branch_id in np.unique(ids[:, 2]):
        np.multiply(matrix, matrix[int(branch_id), :], out=weighted)
        gram = weighted @ matrix.T
        selected = (ids[:, 2] == branch_id)
        out[selected] = gram[ids[selected, 0], ids[selected, 1]]
    return out


def _native_projection_products(projection, ids, num_site, threads):
    """Share one read-only projection between independent native reductions."""
    args = (projection.indptr, projection.indices, projection.data)
    if num_site is None:
        kernel = substitution_sparse_cy.calc_sparse_projection_product_double
    else:
        kernel = substitution_sparse_cy.calc_sparse_projection_product_by_site_double
        args += (int(num_site),)
    # A small batch can still cover millions of columns in a long alignment.
    # Use the average row length without walking a memory-mapped CSR index.
    if threads > 1 and len(ids) > 1:
        work = ids.size * int(projection.nnz) // projection.shape[0]
        workers = min(threads, len(ids), work // 500_000)
        if workers > 1:
            # Extra chunks balance combinations of sparse tips and dense ancestors.
            chunks = np.array_split(ids, min(len(ids), workers * 4))
            parts = parallel.run_starmap(
                kernel, ((part, *args) for part in chunks), n_jobs=workers, backend='threading',
            )
            return np.concatenate(parts, axis=0)
    return kernel(ids, *args)


def _calc_sparse_projection_products(projection, id_combinations, num_site=None, threads=1):
    ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
    if ids.ndim != 2 or ids.shape[1] < 1:
        raise ValueError('id_combinations should be a two-dimensional array with at least one branch column.')
    if ids.size > 0:
        if (ids.min() < 0) or (ids.max() >= projection.shape[0]):
            raise IndexError('branch ID is out of range for sparse projection.')
    if _can_use_dense_arity3_projection_product(
        projection=projection,
        ids=ids,
        num_site=num_site,
    ):
        return _calc_dense_arity3_projection_products(projection=projection, ids=ids)
    by_site = num_site is not None
    if _can_use_cython_sparse_projection_product(projection=projection, ids=ids, by_site=by_site):
        try:
            return _native_projection_products(projection, ids, num_site, threads)
        except Exception as exc:
            _warn_cython_fallback('sparse_projection_product', exc)
    return _calc_sparse_projection_products_python(
        projection=projection,
        ids=ids,
        num_site=num_site,
    )


def _get_sparse_matrix_density(mat):
    size = int(mat.shape[0]) * int(mat.shape[1])
    if size == 0:
        return 0.0
    return float(mat.nnz) / float(size)


def _calc_dense_gram_pair_values(matrix_2d, row_ids, col_ids):
    # Use the same BLAS runtime as pruning and pairwise accumulation. Calling
    # SciPy's BLAS here can initialize a second, independently linked runtime
    # for a single Gram product (e.g. NumPy OpenBLAS plus SciPy MKL).
    gram = matrix_2d @ matrix_2d.T
    return np.asarray(gram[row_ids, col_ids], dtype=np.float64).reshape(-1)


def _calc_projection_gram_pair_values(projection, row_ids, col_ids):
    density = _get_sparse_matrix_density(projection)
    if projection.shape[1] == 0:
        return np.zeros(shape=(row_ids.shape[0],), dtype=np.float64), density, 'sparse'
    if density > _SPARSE_CB_PROJECTION_DENSE_CUTOFF:
        values = _calc_dense_gram_pair_values(
            matrix_2d=np.asarray(projection.toarray(), dtype=np.float64),
            row_ids=row_ids,
            col_ids=col_ids,
        )
        return values, density, 'dense'
    cython_gram = None if substitution_sparse_cy is None else getattr(
        substitution_sparse_cy,
        'calc_csr_gram_dense_double',
        None,
    )
    if (
        cython_gram is not None
        and projection.has_canonical_format
        and projection.data.dtype == np.float64
        and projection.indptr.dtype in (np.dtype(np.int32), np.dtype(np.int64))
        and projection.indices.dtype in (np.dtype(np.int32), np.dtype(np.int64))
    ):
        try:
            gram = cython_gram(
                projection.indptr,
                projection.indices,
                projection.data,
                int(projection.shape[1]),
            )
            values = np.asarray(gram[row_ids, col_ids], dtype=np.float64).reshape(-1)
            return values, density, 'sparse'
        except Exception as exc:
            _warn_cython_fallback('sparse_projection_gram', exc)
    gram = projection @ projection.T
    values = np.asarray(gram[row_ids, col_ids], dtype=np.float64).reshape(-1)
    return values, density, 'sparse'


def _should_use_adaptive_projection_gram(id_combinations, projection):
    """Choose full Gram only when requested pair coverage amortizes its cost."""
    ids = np.asarray(id_combinations)
    num_branch = int(projection.shape[0])
    if ids.ndim != 2 or ids.shape[1] != 2 or num_branch < 2:
        return False, 0.0, 1.0
    if num_branch > _SPARSE_CB_SUMMARY_GRAM_MAX_BRANCHES:
        return False, 0.0, 1.0
    if projection.nnz and (not np.isfinite(projection.data).all()):
        return False, 0.0, 1.0
    low = np.minimum(ids[:, 0], ids[:, 1]).astype(np.int64, copy=False)
    high = np.maximum(ids[:, 0], ids[:, 1]).astype(np.int64, copy=False)
    valid = (low >= 0) & (high < num_branch) & (low != high)
    if not valid.any():
        return False, 0.0, 1.0
    pair_keys = low[valid] * num_branch + high[valid]
    requested_pairs = int(np.unique(pair_keys).shape[0])
    possible_pairs = num_branch * (num_branch - 1) // 2
    pair_coverage = min(1.0, float(requested_pairs) / float(possible_pairs))
    density = _get_sparse_matrix_density(projection)
    coverage_threshold = min(
        _SPARSE_CB_PROJECTION_GRAM_MAX_PAIR_COVERAGE,
        max(_SPARSE_CB_PROJECTION_GRAM_MIN_PAIR_COVERAGE, density),
    )
    return pair_coverage >= coverage_threshold, pair_coverage, coverage_threshold


def _run_sparse_cb_projection_gram(
    id_combinations,
    sub_tensor,
    selected,
    mmap,
    df_mmap,
    mmap_start,
    float_type,
):
    arity = id_combinations.shape[1]
    ids = np.asarray(id_combinations, dtype=np.int64)
    b0 = ids[:, 0]
    b1 = ids[:, 1]
    selected_df = np.zeros(shape=(ids.shape[0], arity + len(selected)), dtype=np.float64)
    selected_df[:, :arity] = ids
    for stat_index, stat in enumerate(selected):
        projection = _get_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
        values, density, backend = _calc_projection_gram_pair_values(
            projection=projection,
            row_ids=b0,
            col_ids=b1,
        )
        selected_df[:, arity + stat_index] = values
        txt = 'Sparse cb projection: stat={}, shape={}, nnz={:,}, density={:.6f}, gram={}'
        print(
            txt.format(stat, projection.shape, int(projection.nnz), density, backend),
            flush=True,
        )
    if mmap:
        row_start, row_end = _get_combo_index_range(
            mmap_start=mmap_start,
            num_combinations=id_combinations.shape[0],
        )
        df_mmap[row_start:row_end, :] = selected_df.astype(df_mmap.dtype, copy=False)
        return None
    return selected_df.astype(float_type, copy=False)


def _run_sparse_cb_projection_product(
    id_combinations,
    sub_tensor,
    selected,
    mmap,
    df_mmap,
    mmap_start,
    float_type,
):
    arity = id_combinations.shape[1]
    ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
    selected_df = np.zeros(shape=(ids.shape[0], arity + len(selected)), dtype=np.float64)
    selected_df[:, :arity] = ids
    for stat_index, stat in enumerate(selected):
        projection = _get_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
        product_backend = (
            'dense_arity3'
            if _can_use_dense_arity3_projection_product(
                projection=projection,
                ids=ids,
                num_site=None,
            )
            else 'sparse_intersection'
        )
        selected_df[:, arity + stat_index] = _calc_sparse_projection_products(
            projection=projection,
            id_combinations=ids,
        )
        txt = 'Sparse cb projection product: stat={}, arity={}, shape={}, nnz={:,}, density={:.6f}, backend={}'
        print(
            txt.format(
                stat,
                arity,
                projection.shape,
                int(projection.nnz),
                _get_sparse_matrix_density(projection),
                product_backend,
            ),
            flush=True,
        )
    if mmap:
        row_start, row_end = _get_combo_index_range(
            mmap_start=mmap_start,
            num_combinations=id_combinations.shape[0],
        )
        df_mmap[row_start:row_end, :] = selected_df.astype(df_mmap.dtype, copy=False)
        return None
    return selected_df.astype(float_type, copy=False)



def get_cb_from_pairwise_grams(id_combinations, pairwise, attr, selected_base_stats=None):
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    ids = np.asarray(id_combinations, dtype=np.int64)
    if ids.ndim != 2 or ids.shape[1] != 2:
        raise ValueError('Streaming endpoint scores require arity=2.')
    n = next(iter(pairwise.values())).shape[0]
    if ids.size and (ids.min() < 0 or ids.max() >= n):
        raise IndexError('Branch ID is out of range for streaming endpoint scores.')
    out = np.empty((len(ids), 2 + len(selected)))
    out[:, :2] = ids
    for i, stat in enumerate(selected):
        out[:, 2 + i] = pairwise[stat][ids[:, 0], ids[:, 1]]
    columns = _build_branch_id_columns(arity=2) + [attr + stat for stat in selected]
    return table.set_substitution_dtype(table.sort_branch_ids(pd.DataFrame(out, columns=columns)))


def get_cb_from_expected_reducer(id_combinations, reducer, attr, g, selected_base_stats=None):
    if 'pairwise' in reducer:
        return get_cb_from_pairwise_grams(id_combinations, reducer['pairwise'], attr, selected_base_stats)
    return get_cb_from_sparse_projections(id_combinations=id_combinations, projections=reducer['projections'],
                                          attr=attr, g=g, selected_base_stats=selected_base_stats)

def get_cb_from_sparse_projections(
    id_combinations,
    projections,
    attr,
    g,
    selected_base_stats=None,
):
    """Reduce precomputed branch projections without a 5-D tensor."""
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
    arity = ids.shape[1]
    out = np.zeros((ids.shape[0], arity + len(selected)), dtype=np.float64)
    out[:, :arity] = ids
    for stat_index, stat in enumerate(selected):
        projection = projections[stat]
        use_gram, pair_coverage, coverage_threshold = _should_use_adaptive_projection_gram(
            id_combinations=ids,
            projection=projection,
        )
        if use_gram:
            values, density, backend = _calc_projection_gram_pair_values(
                projection=projection,
                row_ids=ids[:, 0],
                col_ids=ids[:, 1],
            )
            resolved = 'projection_gram/{}'.format(backend)
        else:
            values = _calc_sparse_projection_products(
                projection=projection,
                id_combinations=ids,
                threads=g.get('threads', 1),
            )
            density = _get_sparse_matrix_density(projection)
            resolved = 'projection_product'
        out[:, arity + stat_index] = values
        print(
            'Expected sparse reducer: stat={}, shape={}, nnz={:,}, density={:.6f}, backend={}'.format(
                stat, projection.shape, projection.nnz, density,
                '{} (pair_coverage={:.3f}, threshold={:.3f})'.format(
                    resolved, pair_coverage, coverage_threshold
                ),
            ),
            flush=True,
        )
    columns = _build_branch_id_columns(arity=arity) + [attr + stat for stat in selected]
    df = pd.DataFrame(out, columns=columns)
    df = table.sort_branch_ids(df)
    return table.set_substitution_dtype(df)






def sub_tensor2cb(
    id_combinations,
    sub_tensor,
    mmap=False,
    df_mmap=None,
    mmap_start=0,
    float_type=np.float64,
    selected_base_stats=None,
):
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    arity = id_combinations.shape[1]
    use_full_stats = (len(selected) == len(_CB_BASE_SUBSTITUTIONS))
    can_use_cython = _can_use_cython_dense_cb(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=mmap,
        df_mmap=df_mmap,
        float_type=float_type,
    )
    if can_use_cython and (use_full_stats or (not mmap)):
        try:
            out = substitution_cy.calc_combinatorial_sub_double_arity2(
                id_combinations=np.asarray(id_combinations, dtype=np.int64),
                mmap_start=mmap_start,
                sub_tensor=sub_tensor,
                mmap=mmap,
                df_mmap=df_mmap,
            )
            if not mmap:
                return _extract_selected_stats_from_full_cb(
                    full_df=out,
                    selected=selected,
                    arity=arity,
                )
            return
        except Exception as exc:
            _warn_cython_fallback('sub_tensor2cb', exc)
    shape = (id_combinations.shape[0], arity + len(selected))
    df = _initialize_reducer_output_array(
        mmap=mmap,
        df_mmap=df_mmap,
        shape=shape,
        source_dtype=sub_tensor.dtype,
        default_dtype=float_type,
    )
    col_any2any, col_spe2any, col_any2spe, col_spe2spe = _resolve_cb_stat_columns(
        selected=selected,
        arity=arity,
    )
    start_time = time.time()
    start, end = _get_combo_index_range(mmap_start=mmap_start, num_combinations=id_combinations.shape[0])
    df[start:end, :arity] = id_combinations[:, :]  # branch_ids
    progress_step = _resolve_reducer_progress_step(num_items=id_combinations.shape[0])
    batch_size = _resolve_dense_reducer_batch_size(
        sub_tensor=sub_tensor,
        arity=arity,
        num_combinations=id_combinations.shape[0],
    )
    for batch_start in range(0, id_combinations.shape[0], batch_size):
        batch_end = min(batch_start + batch_size, id_combinations.shape[0])
        combo_batch = id_combinations[batch_start:batch_end, :]
        row_slice = slice(start + batch_start, start + batch_end)
        sub_batch = sub_tensor[combo_batch, :, :, :, :]
        if col_any2any is not None:
            df[row_slice, col_any2any] += sub_batch.sum(axis=(4, 5)).prod(axis=1).sum(axis=(1, 2))
        if col_spe2any is not None:
            df[row_slice, col_spe2any] += sub_batch.sum(axis=5).prod(axis=1).sum(axis=(1, 2, 3))
        if col_any2spe is not None:
            df[row_slice, col_any2spe] += sub_batch.sum(axis=4).prod(axis=1).sum(axis=(1, 2, 3))
        if col_spe2spe is not None:
            df[row_slice, col_spe2spe] += sub_batch.prod(axis=1).sum(axis=(1, 2, 3, 4))
        if (batch_start != 0) and (batch_start % progress_step == 0):
            mmap_end = mmap_start + id_combinations.shape[0]
            txt = 'cb: {:,}th in the id range {:,}-{:,}: {:,} sec'
            print(txt.format(batch_start, mmap_start, mmap_end, int(time.time() - start_time)), flush=True)
    if not mmap:
        return (df)

def sub_tensor2cb_sparse(
    id_combinations,
    sub_tensor,
    mmap=False,
    df_mmap=None,
    mmap_start=0,
    float_type=np.float64,
    selected_base_stats=None,
):
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    arity = id_combinations.shape[1]
    shape = (id_combinations.shape[0], arity + len(selected))
    df = _initialize_reducer_output_array(
        mmap=mmap,
        df_mmap=df_mmap,
        shape=shape,
        source_dtype=sub_tensor.dtype,
        default_dtype=float_type,
    )
    if _can_use_sparse_cb_projection_gram(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
    ):
        try:
            txt = 'Sparse cb backend: resolved=projection_gram (combinations={}, branches={})'
            print(txt.format(id_combinations.shape[0], int(sub_tensor.num_branch)), flush=True)
            out = _run_sparse_cb_projection_gram(
                id_combinations=id_combinations,
                sub_tensor=sub_tensor,
                selected=selected,
                mmap=mmap,
                df_mmap=df_mmap,
                mmap_start=mmap_start,
                float_type=float_type,
            )
            if not mmap:
                return out
            return
        except Exception as exc:
            _warn_sparse_fallback('sub_tensor2cb_sparse_projection_gram', exc)
    if _can_use_sparse_projection_product(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
    ):
        try:
            txt = 'Sparse cb backend: resolved=projection_product (combinations={}, branches={}, arity={})'
            print(txt.format(id_combinations.shape[0], int(sub_tensor.num_branch), arity), flush=True)
            out = _run_sparse_cb_projection_product(
                id_combinations=id_combinations,
                sub_tensor=sub_tensor,
                selected=selected,
                mmap=mmap,
                df_mmap=df_mmap,
                mmap_start=mmap_start,
                float_type=float_type,
            )
            if not mmap:
                return out
            return
        except Exception as exc:
            _warn_sparse_fallback('sub_tensor2cb_sparse_projection_product', exc)
    col_any2any, col_spe2any, col_any2spe, col_spe2spe = _resolve_cb_stat_columns(
        selected=selected,
        arity=arity,
    )
    start_time = time.time()
    start, end = _get_combo_index_range(mmap_start=mmap_start, num_combinations=id_combinations.shape[0])
    df[start:end, :arity] = id_combinations[:, :]  # branch_ids
    group_block_index = None
    row_cache = None
    progress_step = _resolve_reducer_progress_step(num_items=id_combinations.shape[0])
    for j, branch_ids in enumerate(id_combinations):
        i = start + j
        any2any, spe2any, any2spe, spe2spe = _get_sparse_site_vectors(
            sub_tensor=sub_tensor,
            branch_ids=branch_ids,
            data_type=df.dtype,
            group_block_index=group_block_index,
            row_cache=row_cache,
            selected_base_stats=selected,
        )
        if col_any2any is not None:
            df[i, col_any2any] += any2any.sum()
        if col_spe2any is not None:
            df[i, col_spe2any] += spe2any.sum()
        if col_any2spe is not None:
            df[i, col_any2spe] += any2spe.sum()
        if col_spe2spe is not None:
            df[i, col_spe2spe] += spe2spe.sum()
        if (j != 0) and (j % progress_step == 0):
            mmap_end = mmap_start + id_combinations.shape[0]
            txt = 'cb(sparse): {:,}th in the id range {:,}-{:,}: {:,} sec'
            print(txt.format(j, mmap_start, mmap_end, int(time.time() - start_time)), flush=True)
    if not mmap:
        return (df)


def _resolve_cb_writer_and_columns(sub_tensor, attr, arity, selected):
    columns = _build_branch_id_columns(arity=arity) + [attr + subs for subs in selected]
    writer = sub_tensor2cb_sparse if _is_sparse_sub_tensor(sub_tensor) else sub_tensor2cb
    return writer, columns


def _resolve_cb_n_jobs(id_combinations, sub_tensor, g, writer, selected):
    n_jobs = parallel.resolve_task_n_jobs(
        num_items=id_combinations.shape[0],
        threads=g['threads'],
        task='cb',
    )
    if (writer is sub_tensor2cb_sparse) and _can_use_sparse_cb_projection_gram(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
    ):
        if n_jobs != 1:
            txt = 'Sparse projection Gram scheduler: combinations={}, workers {} -> 1'
            print(txt.format(id_combinations.shape[0], n_jobs), flush=True)
        # Each Gram call covers all branch pairs. Splitting combinations would
        # rebuild identical projections and Gram matrices in every worker.
        n_jobs = 1
    if (
        (writer is sub_tensor2cb_sparse)
        and (id_combinations.shape[1] == 3)
        and _can_use_sparse_projection_product(id_combinations=id_combinations, sub_tensor=sub_tensor)
    ):
        uses_dense_arity3 = False
        ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
        for stat in selected:
            projection = _get_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
            if _can_use_dense_arity3_projection_product(projection=projection, ids=ids, num_site=None):
                uses_dense_arity3 = True
                break
        if uses_dense_arity3 and n_jobs != 1:
            txt = 'Dense arity-3 projection scheduler: combinations={}, workers {} -> 1'
            print(txt.format(id_combinations.shape[0], n_jobs), flush=True)
            # The dense kernel computes every branch-pair Gram for each third
            # branch. Chunking would repeat that full calculation per worker.
            n_jobs = 1
    if (
        (writer is sub_tensor2cb_sparse)
        and (id_combinations.shape[1] >= 3)
        and _can_use_sparse_projection_product(id_combinations=id_combinations, sub_tensor=sub_tensor)
        and n_jobs != 1
    ):
        txt = 'Sparse higher-order projection scheduler: combinations={}, workers {} -> 1'
        print(txt.format(id_combinations.shape[0], n_jobs), flush=True)
        # Projection construction and tensor pickling are otherwise repeated
        # for every process. Representative exhaustive arity-3 runs spent
        # more CPU without reducing wall time.
        n_jobs = 1
    if (writer is sub_tensor2cb) and _can_use_cython_dense_cb(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=False,
        df_mmap=None,
        float_type=g['float_type'],
    ):
        if len(selected) == len(_CB_BASE_SUBSTITUTIONS):
            n_jobs = _resolve_dense_cython_n_jobs(
                n_jobs=n_jobs,
                id_combinations=id_combinations,
                sub_tensor=sub_tensor,
                task='cb',
            )
        else:
            txt = 'Dense Cython cb reducer is bypassed for selective stats: {}'
            print(txt.format(','.join(selected)), flush=True)
    return n_jobs


def _run_cb_single_job(writer, id_combinations, sub_tensor, float_type, selected, columns):
    df = writer(
        id_combinations,
        sub_tensor,
        mmap=False,
        df_mmap=None,
        mmap_start=0,
        float_type=float_type,
        selected_base_stats=selected,
    )
    return pd.DataFrame(df, columns=columns)


def _run_cb_parallel_jobs(writer, id_combinations, sub_tensor, g, arity, selected, columns):
    n_jobs = _resolve_cb_n_jobs(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        g=g,
        writer=writer,
        selected=selected,
    )
    txt = 'cb reducer scheduler: combinations={}, workers={} (threads={})'
    print(txt.format(id_combinations.shape[0], n_jobs, g['threads']), flush=True)
    if n_jobs == 1:
        return _run_cb_single_job(
            writer=writer,
            id_combinations=id_combinations,
            sub_tensor=sub_tensor,
            float_type=g['float_type'],
            selected=selected,
            columns=columns,
        )
    return _run_parallel_reducer_to_dataframe(
        task='cb',
        writer=writer,
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        n_jobs=n_jobs,
        axis=(id_combinations.shape[0], arity + len(selected)),
        columns=columns,
        float_type=g['float_type'],
        selected_base_stats=selected,
    )


def _get_cb_totals(id_combinations, sub_tensor, g, attr, selected_base_stats):
    if isinstance(sub_tensor, substitution_sparse.PairwiseSubstitutionSummary):
        return get_cb_from_pairwise_grams(id_combinations, sub_tensor.pairwise, attr, selected_base_stats)
    if isinstance(sub_tensor, substitution_sparse.ProjectedSubstitutionTensor):
        return get_cb_from_sparse_projections(id_combinations, sub_tensor.projections,
                                              attr, g, selected_base_stats)
    sub_tensor = get_reducer_sub_tensor(sub_tensor=sub_tensor, g=g, label='cb_'+attr)
    arity = id_combinations.shape[1]
    selected = _resolve_cb_base_substitutions(selected_base_stats=selected_base_stats)
    writer, columns = _resolve_cb_writer_and_columns(
        sub_tensor=sub_tensor,
        attr=attr,
        arity=arity,
        selected=selected,
    )
    df = _run_cb_parallel_jobs(
        writer=writer,
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        g=g,
        arity=arity,
        selected=selected,
        columns=columns,
    )
    df = table.sort_branch_ids(df)
    df = df.dropna()
    if not attr.startswith('EC'):
        df = table.set_substitution_dtype(df=df)
    return df


def get_cb(id_combinations, sub_tensor, g, attr, selected_base_stats=None):
    cb = _get_cb_totals(id_combinations, sub_tensor, g, attr, selected_base_stats)
    stats = g.get('cutoff_ocn_stats') if attr == 'OCN' else None
    if not stats:
        return cb
    tensor = get_reducer_sub_tensor(sub_tensor, g, label='cb_OCN')
    base = output_stat.get_required_base_stats(stats)
    projections = {stat: _get_sparse_cb_projection(tensor, stat) for stat in base}
    ids = cb.loc[:, cb.columns.str.startswith('branch_id_')].to_numpy(dtype=np.int64)
    totals = {stat: np.zeros(len(cb)) for stat in stats}
    # Keep site vectors for a bounded number of combinations at a time.
    sites = tensor.num_site
    chunk = max(1, (8 * 1024**2) // max(1, 8 * sites * (len(base) + len(stats))))
    for start in range(0, len(ids), chunk):
        part = ids[start:start + chunk]
        values = {stat: _calc_sparse_projection_products(projection, part, num_site=sites, threads=g.get('threads', 1))
                  for stat, projection in projections.items()}
        if any(stat not in base for stat in stats):
            frame = pd.DataFrame({'OCN' + stat: array.ravel() for stat, array in values.items()})
            frame = add_dif_stats(frame, g['float_tol'], 'OC', output_stats=stats)
            for stat in stats:
                if stat not in values:
                    values[stat] = frame['OCN' + stat].to_numpy().reshape(len(part), sites)
        for stat in stats:
            pp = values[stat]
            totals[stat][start:start + len(part)] = np.sum(pp, axis=1, where=pp >= g['min_ocn_site_pp'])
    for stat in stats:
        cb['cutoff_OCN' + stat] = totals[stat]
    return cb


def sub_tensor2cbs(id_combinations, sub_tensor, mmap=False, df_mmap=None, mmap_start=0):
    if _can_use_cython_dense_cbs(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=mmap,
        df_mmap=df_mmap,
    ):
        try:
            out = substitution_cy.calc_combinatorial_sub_by_site_double_arity2(
                id_combinations=np.asarray(id_combinations, dtype=np.int64),
                mmap_start=mmap_start,
                sub_tensor=sub_tensor,
                mmap=mmap,
                df_mmap=df_mmap,
            )
            if not mmap:
                return out
            return
        except Exception as exc:
            _warn_cython_fallback('sub_tensor2cbs', exc)
    arity = id_combinations.shape[1]
    num_site = sub_tensor.shape[1]
    sites = np.arange(num_site)
    shape = (int(id_combinations.shape[0] * num_site), arity + 5)
    df = _initialize_reducer_output_array(
        mmap=mmap,
        df_mmap=df_mmap,
        shape=shape,
        source_dtype=sub_tensor.dtype,
        default_dtype=sub_tensor.dtype,
    )
    start_time = time.time()
    start, end = _get_combo_index_range(mmap_start=mmap_start, num_combinations=id_combinations.shape[0])
    progress_step = _resolve_reducer_progress_step(num_items=id_combinations.shape[0])
    batch_size = _resolve_dense_reducer_batch_size(
        sub_tensor=sub_tensor,
        arity=arity,
        num_combinations=id_combinations.shape[0],
    )
    for batch_start in range(0, id_combinations.shape[0], batch_size):
        batch_end = min(batch_start + batch_size, id_combinations.shape[0])
        combo_batch = id_combinations[batch_start:batch_end, :]
        batch_combo_num = combo_batch.shape[0]
        combo_global_start = start + batch_start
        row_start = combo_global_start * num_site
        row_end = row_start + (batch_combo_num * num_site)
        df[row_start:row_end, :arity] = np.repeat(combo_batch, repeats=num_site, axis=0)  # branch_ids
        df[row_start:row_end, arity] = np.tile(sites, batch_combo_num)  # site
        sub_batch = sub_tensor[combo_batch, :, :, :, :]
        df[row_start:row_end, arity + 1] += sub_batch.sum(axis=(4, 5)).prod(axis=1).sum(axis=2).reshape(-1)  # any2any
        df[row_start:row_end, arity + 2] += sub_batch.sum(axis=5).prod(axis=1).sum(axis=(2, 3)).reshape(-1)  # spe2any
        df[row_start:row_end, arity + 3] += sub_batch.sum(axis=4).prod(axis=1).sum(axis=(2, 3)).reshape(-1)  # any2spe
        df[row_start:row_end, arity + 4] += sub_batch.prod(axis=1).sum(axis=(2, 3, 4)).reshape(-1)  # spe2spe
        if (batch_start != 0) and (batch_start % progress_step == 0):
            mmap_end = mmap_start+id_combinations.shape[0]
            txt = 'cbs: {:,}th in the id range {:,}-{:,}: {:,} sec'
            print(txt.format(batch_start, mmap_start, mmap_end, int(time.time() - start_time)), flush=True)
    if not mmap:
        return df

def sub_tensor2cbs_sparse(id_combinations, sub_tensor, mmap=False, df_mmap=None, mmap_start=0):
    arity = id_combinations.shape[1]
    num_site = sub_tensor.shape[1]
    sites = np.arange(num_site)
    shape = (int(id_combinations.shape[0] * num_site), arity + 5)
    df = _initialize_reducer_output_array(
        mmap=mmap,
        df_mmap=df_mmap,
        shape=shape,
        source_dtype=sub_tensor.dtype,
        default_dtype=sub_tensor.dtype,
    )
    if _can_use_sparse_projection_product(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
    ):
        ids = np.ascontiguousarray(id_combinations, dtype=np.int64)
        start, _end = _get_combo_index_range(
            mmap_start=mmap_start,
            num_combinations=id_combinations.shape[0],
        )
        row_start = start * num_site
        row_end = row_start + (ids.shape[0] * num_site)
        df[row_start:row_end, :arity] = np.repeat(ids, repeats=num_site, axis=0)
        df[row_start:row_end, arity] = np.tile(sites, ids.shape[0])
        stats = ('any2any', 'spe2any', 'any2spe', 'spe2spe')
        for stat_index, stat in enumerate(stats):
            projection = _get_sparse_cb_projection(sub_tensor=sub_tensor, stat=stat)
            values = _calc_sparse_projection_products(
                projection=projection,
                id_combinations=ids,
                num_site=num_site,
            )
            df[row_start:row_end, arity + 1 + stat_index] = values.reshape(-1)
        txt = 'Sparse cbs backend: resolved=projection_product (combinations={}, sites={}, arity={})'
        print(txt.format(ids.shape[0], num_site, arity), flush=True)
        if not mmap:
            return df
        return
    start_time = time.time()
    group_block_index = _get_sparse_group_block_index(sub_tensor)
    row_cache = dict()
    start, end = _get_combo_index_range(mmap_start=mmap_start, num_combinations=id_combinations.shape[0])
    progress_step = _resolve_reducer_progress_step(num_items=id_combinations.shape[0])
    for combo_index, combo_branch_ids in enumerate(id_combinations):
        combo_global_index = start + combo_index
        row_start = combo_global_index * num_site
        row_end = row_start + num_site
        df[row_start:row_end, :arity] = combo_branch_ids  # branch_ids
        df[row_start:row_end, arity] = sites  # site
        any2any, spe2any, any2spe, spe2spe = _get_sparse_site_vectors(
            sub_tensor=sub_tensor,
            branch_ids=combo_branch_ids,
            data_type=df.dtype,
            group_block_index=group_block_index,
            row_cache=row_cache,
        )
        df[row_start:row_end,arity+1] += any2any
        df[row_start:row_end,arity+2] += spe2any
        df[row_start:row_end,arity+3] += any2spe
        df[row_start:row_end,arity+4] += spe2spe
        if (combo_index != 0) and (combo_index % progress_step == 0):
            mmap_end = mmap_start+id_combinations.shape[0]
            txt = 'cbs(sparse): {:,}th in the id range {:,}-{:,}: {:,} sec'
            print(txt.format(combo_index, mmap_start, mmap_end, int(time.time() - start_time)), flush=True)
    if not mmap:
        return df


def _resolve_cbs_writer_and_columns(sub_tensor, attr, arity):
    branch_columns = _build_branch_id_columns(arity=arity)
    site_column = ['site']
    stat_columns = ['OC' + attr + subs for subs in ["any2any", "spe2any", "any2spe", "spe2spe"]]
    columns = branch_columns + site_column + stat_columns
    writer = sub_tensor2cbs_sparse if _is_sparse_sub_tensor(sub_tensor) else sub_tensor2cbs
    return writer, columns


def _resolve_cbs_n_jobs(id_combinations, sub_tensor, g, writer):
    num_rows = int(id_combinations.shape[0]) * int(sub_tensor.shape[1])
    n_jobs = parallel.resolve_task_n_jobs(
        num_items=num_rows,
        threads=g['threads'],
        task='cbs',
    )
    if (writer is sub_tensor2cbs) and _can_use_cython_dense_cbs(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        mmap=False,
        df_mmap=None,
    ):
        n_jobs = _resolve_dense_cython_n_jobs(
            n_jobs=n_jobs,
            id_combinations=id_combinations,
            sub_tensor=sub_tensor,
            task='cbs',
        )
    return n_jobs


def _run_cbs_single_job(writer, id_combinations, sub_tensor, columns):
    df = writer(id_combinations, sub_tensor)
    return pd.DataFrame(df, columns=columns)


def _run_cbs_parallel_jobs(writer, id_combinations, sub_tensor, g, arity, columns):
    n_jobs = _resolve_cbs_n_jobs(
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        g=g,
        writer=writer,
    )
    num_rows = int(id_combinations.shape[0]) * int(sub_tensor.shape[1])
    txt = 'cbs reducer scheduler: rows={}, workers={} (threads={})'
    print(txt.format(num_rows, n_jobs, g['threads']), flush=True)
    if n_jobs == 1:
        return _run_cbs_single_job(
            writer=writer,
            id_combinations=id_combinations,
            sub_tensor=sub_tensor,
            columns=columns,
        )
    return _run_parallel_reducer_to_dataframe(
        task='cbs',
        writer=writer,
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        n_jobs=n_jobs,
        axis=(num_rows, arity + 5),
        columns=columns,
    )


def get_cbs(id_combinations, sub_tensor, attr, g):
    sub_tensor = get_reducer_sub_tensor(sub_tensor=sub_tensor, g=g, label='cbs_'+attr)
    print("Calculating combinatorial substitutions: attr =", attr, flush=True)
    arity = id_combinations.shape[1]
    writer, columns = _resolve_cbs_writer_and_columns(
        sub_tensor=sub_tensor,
        attr=attr,
        arity=arity,
    )
    df = _run_cbs_parallel_jobs(
        writer=writer,
        id_combinations=id_combinations,
        sub_tensor=sub_tensor,
        g=g,
        arity=arity,
        columns=columns,
    )
    df = df.dropna()
    df = table.sort_branch_ids(df)
    df = table.set_substitution_dtype(df=df)
    return(df)


def _resolve_asrv_mode(g):
    return str(g.get('asrv', 'no')).strip().lower()


def _resolve_asrv_dirichlet_alpha(g):
    alpha = float(g.get('asrv_dirichlet_alpha', 1.0))
    if not np.isfinite(alpha):
        raise ValueError('--asrv_dirichlet_alpha should be a finite number.')
    if alpha < 0:
        raise ValueError('--asrv_dirichlet_alpha should be >= 0.')
    return alpha


def _get_asrv_branch_ids(g, num_branch=None):
    branch_ids = g.get('_asrv_branch_ids', None)
    if branch_ids is None:
        branch_ids = np.array(
            [int(ete.get_prop(node, "numerical_label")) for node in g['tree'].traverse()],
            dtype=np.int64,
        )
        g['_asrv_branch_ids'] = branch_ids
    else:
        branch_ids = np.asarray(branch_ids, dtype=np.int64).reshape(-1)
        g['_asrv_branch_ids'] = branch_ids
    if num_branch is not None:
        if ((branch_ids < 0) | (branch_ids >= int(num_branch))).any():
            txt = 'Tree branch IDs out of bounds. Expected [0, {}).'
            raise ValueError(txt.format(int(num_branch)))
    return branch_ids


def get_asrv_site_mask(g, channel=None):
    if channel == 'N' and '_asrv_nonsynonymous_site_mask' in g:
        return g['_asrv_nonsynonymous_site_mask']
    return g['is_site_nonmissing']


def _get_asrv_nonmissing_site_indices(g, mask, branch_ids, mask_key):
    cache = g.get('_asrv_nonmissing_site_indices') or {}
    if mask_key not in cache:
        cache[mask_key] = tuple(np.flatnonzero(mask[nl]) for nl in branch_ids)
        g['_asrv_nonmissing_site_indices'] = cache
    return cache[mask_key]


def _get_asrv_is_site_nonmissing_uint8(g, mask, mask_key):
    cache = g.get('_asrv_is_site_nonmissing_uint8') or {}
    if mask_key not in cache:
        cache[mask_key] = mask.astype(np.uint8, copy=False)
        g['_asrv_is_site_nonmissing_uint8'] = cache
    return cache[mask_key]


def _can_use_cython_site_weight_normalization(nonadjusted_sub_sites, is_site_nonmissing_u8, branch_ids):
    if not hasattr(substitution_cy, 'normalize_branch_site_weights_double'):
        return False
    if not isinstance(nonadjusted_sub_sites, np.ndarray):
        return False
    if not isinstance(is_site_nonmissing_u8, np.ndarray):
        return False
    if not isinstance(branch_ids, np.ndarray):
        return False
    if nonadjusted_sub_sites.dtype != np.float64:
        return False
    if is_site_nonmissing_u8.dtype != np.uint8:
        return False
    if branch_ids.dtype != np.int64:
        return False
    if nonadjusted_sub_sites.ndim != 1:
        return False
    if is_site_nonmissing_u8.ndim != 2:
        return False
    if branch_ids.ndim != 1:
        return False
    if is_site_nonmissing_u8.shape[1] != nonadjusted_sub_sites.shape[0]:
        return False
    return True


def _normalize_site_weights_by_branch_python(nonadjusted_sub_sites, branch_ids, g, dirichlet_alpha,
                                             mask, mask_key, scaled=False):
    num_branch, num_site = mask.shape
    out = np.zeros(shape=(num_branch, num_site), dtype=g['float_type'])
    nonadjusted_sub_sites = np.asarray(nonadjusted_sub_sites, dtype=g['float_type']).reshape(-1)
    if nonadjusted_sub_sites.shape[0] != num_site:
        txt = 'Site weight length ({}) did not match site axis ({}) in branch-wise normalization.'
        raise ValueError(txt.format(nonadjusted_sub_sites.shape[0], num_site))
    if (nonadjusted_sub_sites < 0).any():
        raise ValueError('Site weights should be non-negative.')
    nonmissing_site_indices = _get_asrv_nonmissing_site_indices(g, mask, branch_ids, mask_key)
    for nl, site_indices in zip(branch_ids.tolist(), nonmissing_site_indices):
        if site_indices.shape[0] == 0:
            continue
        row_weights = nonadjusted_sub_sites[site_indices]
        tau = g.get('asrv_concentration')
        if scaled:
            mass, prior_per_site, prior = asrv.scaled_mass_parts(row_weights, dirichlet_alpha, tau)
            total = mass.sum() + prior
            if total > 0:
                out[nl, site_indices] = (mass + prior_per_site) / total
            continue
        total_sub_sites = row_weights.sum(dtype=g['float_type'])
        row_alpha = dirichlet_alpha if tau is None else float(tau) / site_indices.shape[0]
        if row_alpha > 0:
            total_sub_sites = total_sub_sites + (row_alpha * site_indices.shape[0])
            if total_sub_sites <= 0:
                continue
            out[nl, site_indices] = (row_weights + row_alpha) / total_sub_sites
            continue
        if total_sub_sites <= 0:
            continue
        out[nl, site_indices] = row_weights / total_sub_sites
    return out


def _normalize_site_weights_by_branch(nonadjusted_sub_sites, g, dirichlet_alpha=1.0, channel=None):
    dirichlet_alpha = _resolve_asrv_dirichlet_alpha({'asrv_dirichlet_alpha': dirichlet_alpha})
    mask = get_asrv_site_mask(g, channel)
    mask_key = 'S' if mask is g['is_site_nonmissing'] else 'N'
    branch_ids = _get_asrv_branch_ids(g=g, num_branch=mask.shape[0])
    nonadjusted_sub_sites = np.asarray(nonadjusted_sub_sites, dtype=g['float_type']).reshape(-1)
    if not np.isfinite(nonadjusted_sub_sites).all() or (nonadjusted_sub_sites < 0).any():
        raise ValueError('Site weights should be finite and non-negative.')
    tau = g.get('asrv_concentration')
    if tau is not None:
        tau = float(tau)
        if not np.isfinite(tau) or tau < 0:
            raise ValueError('--asrv_concentration must be finite and nonnegative.')
    # Bound the ordinary row sum and the native reciprocal before dispatch.
    # Extreme masses are scaled on each mask, so missing high-weight sites
    # cannot erase small nonmissing weights on another branch.
    limits = np.finfo(g['float_type'])
    sites = max(1, len(nonadjusted_sub_sites))
    row_limit = limits.max / (2 * sites)
    scaled = float(nonadjusted_sub_sites.max(initial=0)) > row_limit
    if tau is None:
        scaled = scaled or dirichlet_alpha > row_limit or (0 < dirichlet_alpha < limits.tiny)
        if dirichlet_alpha == 0:
            scaled = scaled or ((nonadjusted_sub_sites > 0) & (nonadjusted_sub_sites < limits.tiny)).any()
    else:
        scaled = scaled or tau > limits.max / 2 or (0 < tau < limits.tiny * sites)
    if not scaled and g['float_type'] == np.float64 and tau is None:
        is_site_nonmissing_u8 = _get_asrv_is_site_nonmissing_uint8(g, mask, mask_key)
        nonadjusted_sub_sites64 = nonadjusted_sub_sites.astype(np.float64, copy=False)
        if _can_use_cython_site_weight_normalization(
            nonadjusted_sub_sites=nonadjusted_sub_sites64,
            is_site_nonmissing_u8=is_site_nonmissing_u8,
            branch_ids=branch_ids,
        ):
            try:
                return substitution_cy.normalize_branch_site_weights_double(
                    nonadjusted_sub_sites=nonadjusted_sub_sites64,
                    is_site_nonmissing=is_site_nonmissing_u8,
                    branch_ids=branch_ids,
                    dirichlet_alpha=float(dirichlet_alpha),
                )
            except Exception as exc:
                _warn_cython_fallback('normalize_branch_site_weights_double', exc)
    return _normalize_site_weights_by_branch_python(
        nonadjusted_sub_sites=nonadjusted_sub_sites,
        branch_ids=branch_ids,
        g=g,
        dirichlet_alpha=dirichlet_alpha,
        mask=mask,
        mask_key=mask_key,
        scaled=scaled,
    )


def _get_mode_nonadjusted_sub_sites(sub_sg, mode, sg, a, d):
    if mode == 'spe2spe':
        return sub_sg[:, sg, a, d]
    if mode == 'spe2any':
        return sub_sg[:, sg, a]
    if mode == 'any2spe':
        return sub_sg[:, sg, d]
    if mode == 'any2any':
        return sub_sg[:, sg]
    raise ValueError('Unsupported ASRV mode for each-sub-site calculation: {}'.format(mode))


def _get_file_site_rates(g, num_site):
    rate_values = np.asarray(g['iqtree_rate_values'], dtype=g['float_type']).reshape(-1)
    if rate_values.shape[0] != int(num_site):
        txt = 'iqtree_rate_values length ({}) did not match current site axis ({}).'
        raise ValueError(txt.format(rate_values.shape[0], int(num_site)))
    if not np.isfinite(rate_values).all():
        raise ValueError('iqtree_rate_values should be finite.')
    if (rate_values < 0).any():
        raise ValueError('iqtree_rate_values should be non-negative.')
    return rate_values


def get_sub_sites(g, sS, sN, state_tensor, OS_tensor=None, ON_tensor=None):
    num_site = sS.shape[0]
    num_branch = int(state_tensor.shape[0])
    asrv_mode = _resolve_asrv_mode(g)
    g['asrv'] = asrv_mode
    dirichlet_alpha = _resolve_asrv_dirichlet_alpha(g)
    g.pop('_asrv_branch_ids', None)
    branch_ids = _get_asrv_branch_ids(g, num_branch)
    syn_mask = getattr(OS_tensor, 'eligible', None)
    nonsyn_mask = getattr(ON_tensor, 'eligible', None)
    if syn_mask is None:
        syn_mask = np.zeros((num_branch, num_site), dtype=bool)
        for nl in branch_ids:
            syn_mask[nl] = state_tensor[nl].sum(axis=1) != 0
    g['is_site_nonmissing'] = syn_mask
    g.pop('_asrv_nonsynonymous_site_mask', None)
    if nonsyn_mask is not None and nonsyn_mask is not syn_mask:
        g['_asrv_nonsynonymous_site_mask'] = nonsyn_mask
    g['_asrv_nonmissing_site_indices'] = None
    g['_asrv_is_site_nonmissing_uint8'] = None
    from csubst import asrv
    asrv.resolve_training_ids(g, num_branch)
    g['_asrv_diagnostics'] = {}
    g['_urn_expectation_methods'] = {}
    if g.get('asrv_training_branches', 'all') != 'all':
        if OS_tensor is None or ON_tensor is None:
            raise ValueError('ASRV training branches require N and S substitution tensors.')
        ids = g['_asrv_training_ids']
        sS = sS.copy()
        sN = sN.copy()
        sS['S_sub'] = asrv.training_site_summary(OS_tensor, 'any2any', ids).sum(axis=1)
        sN['N_sub'] = asrv.training_site_summary(ON_tensor, 'any2any', ids).sum(axis=1)
    g['sub_sites'] = dict()
    g['_asrv_static_mass'] = {}
    if asrv_mode == 'file' and g.get('asrv_posterior_draws'):
        return g
    if asrv_mode == 'no':
        sub_sites = np.ones(shape=[num_site,]) / num_site
    elif asrv_mode == 'pool':
        sub_sites = sS['S_sub'].values + sN['N_sub'].values
    elif asrv_mode == 'file':
        sub_sites = _get_file_site_rates(g=g, num_site=num_site)
    elif asrv_mode == 'sn':
        for SN, df in zip(['S', 'N'], [sS, sN]):
            sub_sites = df[SN + '_sub'].values
            g['_asrv_static_mass'][SN] = np.array(sub_sites, copy=True)
            g['sub_sites'][SN] = _normalize_site_weights_by_branch(
                nonadjusted_sub_sites=sub_sites,
                g=g,
                dirichlet_alpha=dirichlet_alpha,
                channel=SN,
            )
        return g
    elif asrv_mode in ('each', 'file_each', *asrv.EMPIRICAL_MODES):
        # These ASRV modes are resolved per substitution category in get_each_sub_sites().
        return g
    else:
        raise ValueError('Unsupported --asrv value: {}'.format(asrv_mode))
    g['_asrv_static_mass'][asrv_mode] = np.array(sub_sites, copy=True)
    g['sub_sites'][asrv_mode] = _normalize_site_weights_by_branch(sub_sites, g, dirichlet_alpha=0.0)
    if '_asrv_nonsynonymous_site_mask' in g:
        g['sub_sites']['N'] = _normalize_site_weights_by_branch(sub_sites, g, dirichlet_alpha=0.0, channel='N')
    return g

def get_each_sub_sites(sub_sg, mode, sg, a, d, g, channel=None):
    nonadjusted_sub_sites = _get_mode_nonadjusted_sub_sites(sub_sg=sub_sg, mode=mode, sg=sg, a=a, d=d)
    if _resolve_asrv_mode(g) == 'file_each':
        rate_values = _get_file_site_rates(g=g, num_site=nonadjusted_sub_sites.shape[0])
        nonadjusted_sub_sites = np.asarray(nonadjusted_sub_sites, dtype=g['float_type']) * rate_values
    dirichlet_alpha = _resolve_asrv_dirichlet_alpha(g)
    sub_sites = _normalize_site_weights_by_branch(
        nonadjusted_sub_sites=nonadjusted_sub_sites,
        g=g,
        dirichlet_alpha=dirichlet_alpha,
        channel=channel,
    )
    return sub_sites

def get_sub_branches(sub_bg, mode, sg, a, d):
    if mode == 'spe2spe':
        sub_branches = sub_bg[:, sg, a, d]
    elif mode == 'spe2any':
        sub_branches = sub_bg[:, sg, a]
    elif mode == 'any2spe':
        sub_branches = sub_bg[:, sg, d]
    elif mode == 'any2any':
        sub_branches = sub_bg[:, sg]
    return sub_branches

def get_substitutions_per_branch(cb, b, g):
    for a in np.arange(g['current_arity']):
        b_tmp = b.loc[:,['branch_id','S_sub','N_sub']]
        b_tmp.columns = [ c+'_'+str(a+1) for c in b_tmp.columns ]
        cb = pd.merge(cb, b_tmp, on='branch_id_'+str(a+1), how='left')
        del b_tmp
    return(cb)

def add_dif_column(cb, col_dif, col_any, col_spe, tol):
    if ((col_any in cb.columns) & (col_spe in cb.columns)):
        cb.loc[:, col_dif] = cb[col_any] - cb[col_spe]
        is_negative = (cb[col_dif] < -tol)
        is_almost_zero = (~is_negative)&(cb[col_dif] < tol)
        cb.loc[is_negative, col_dif] = np.nan
        cb.loc[is_almost_zero, col_dif] = 0
    return cb

def add_dif_stats(cb, tol, prefix, output_stats=None):
    if output_stats is None:
        requested = set([
            'any2any','spe2any','any2spe','spe2spe',
            'any2dif','dif2any','dif2spe','spe2dif','dif2dif',
        ])
    else:
        requested = set(output_stat.get_required_dif_stats(output_stats))
    for SN in ['S','N']:
        for anc in ['any','spe']:
            stat = anc + '2dif'
            if stat in requested:
                col_any = prefix+SN+anc+'2any'
                col_spe = prefix+SN+anc+'2spe'
                col_dif = prefix+SN+anc+'2dif'
                cb = add_dif_column(cb, col_dif, col_any, col_spe, tol)
        for des in ['any','spe','dif']:
            stat = 'dif2' + des
            if stat in requested:
                col_any = prefix+SN+'any2'+des
                col_spe = prefix+SN+'spe2'+des
                col_dif = prefix+SN+'dif2'+des
                cb = add_dif_column(cb, col_dif, col_any, col_spe, tol)
    return cb
