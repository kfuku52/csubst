"""Render observation eligibility at table boundaries, never in numeric tensors."""
import re

import numpy as np
import pandas as pd


def _branch_counts(mask, branches, sites):
    """Count jointly eligible cells in row order without grouping the table."""
    size = len(branches[0])
    counts: np.ndarray = np.zeros(size, dtype=np.int64)
    if not size or not mask.size:
        return counts
    if sites is not None:
        valid = sites >= 0
        selected = np.maximum(sites, 0)
        for ids in branches:
            valid &= (ids >= 0) & mask[np.maximum(ids, 0), selected]
        return valid.astype(np.int64)
    if len(branches) == 1 and size >= len(mask):
        ids = branches[0]
        return np.where(ids >= 0, mask.sum(axis=1)[np.maximum(ids, 0)], 0)

    # For large combination tables, intersect eight sites at a time. Keep
    # the packed copy bounded even for a memory-mapped alignment.
    packed = (len(branches) > 1 and size >= len(mask) and mask.size <= 128 * 1024**2
              and hasattr(np, 'bitwise_count'))
    rows = np.packbits(mask, axis=1) if packed else mask
    step = max(1, 2 * 1024**2 // rows.shape[1])
    for start in range(0, size, step):
        sl = slice(start, start + step)
        valid = branches[0][sl] >= 0
        joint = rows[np.maximum(branches[0][sl], 0)]
        for ids in branches[1:]:
            valid &= ids[sl] >= 0
            joint &= rows[np.maximum(ids[sl], 0)]
        if packed:
            np.bitwise_count(joint, out=joint)
        counts[sl] = joint.sum(axis=1) * valid
    return counts


def annotate(frame, g):
    tensors = g.get('_endpoint_tensors', {})
    masks = {kind: getattr(tensors.get(kind), 'eligible', None) for kind in ('S', 'N')}
    if all(mask is None for mask in masks.values()):
        return frame
    out = frame.copy()
    site_col = 'site' if 'site' in out else 'codon_site_alignment' if 'codon_site_alignment' in out else None
    sample = next(mask for mask in masks.values() if mask is not None)
    sites = None
    if site_col:
        alignment = pd.Index(g.get('site_index_alignment', np.arange(sample.shape[1])))
        sites = alignment.get_indexer(out[site_col] - int(site_col == 'codon_site_alignment'))
    branch_cols = [c for c in out if re.fullmatch(r'branch_id(?:_\d+)?', str(c))]
    ids = {col: out[col].to_numpy(dtype=np.int64, na_value=-1) for col in branch_cols}
    for kind, mask in masks.items():
        if mask is None:
            continue
        columns = [c for c in out if c == kind + '_sub' or re.match(r'[OE]C' + kind, str(c))]
        def coverage(branches=None):
            if branches is None:
                values = mask.sum(axis=0)
            else:
                branches = np.asarray(branches, dtype=int)
                values = mask[branches].all(axis=0).astype(int)
            if sites is None:
                return int(values.sum())
            result: np.ndarray = np.zeros(len(sites), dtype=int)
            valid = sites >= 0
            result[valid] = values[sites[valid]]
            return result
        # Per-branch site columns (sites command).
        for col in list(out):
            match = re.fullmatch(kind + r'_sub_(\d+)', str(col))
            if not match:
                continue
            slot = 'branch_id_' + match[1]
            if slot in out:
                count = _branch_counts(mask, [ids[slot]], sites)
                out[kind + '_eligible_count_' + match[1]] = count
            elif sites is not None:
                count = coverage([int(match[1])])
                out[kind + '_eligible_' + match[1]] = count.astype(bool)
            else:
                continue
            out.loc[count == 0, col] = np.nan
        if not columns:
            continue
        if branch_cols:
            count = _branch_counts(mask, list(ids.values()), sites)
        else:
            count = coverage()
        out[kind + '_eligible_count'] = count
        out.loc[np.asarray(count == 0) if np.ndim(count) else np.full(len(out), count == 0), columns] = np.nan
        combo_cols = [c for c in columns if re.match(r'[OE]C' + kind, str(c))]
        combinations = g.get('report_combinations')
        if combinations is None and g.get('branch_ids') is not None:
            combinations = [g['branch_ids']]
        if combo_cols and not branch_cols and combinations is not None:
            joint_count: np.ndarray = sum((coverage(branches) for branches in combinations), np.zeros(len(out), dtype=int))
            out[kind + '_combination_eligible_count'] = joint_count
            out.loc[joint_count == 0, combo_cols] = np.nan
    if 'S_eligible_count' in out and 'N_eligible_count' in out:
        unavailable = (out['S_eligible_count'] == 0) | (out['N_eligible_count'] == 0)
        for kind in ('S', 'N'):
            key = kind + '_combination_eligible_count'
            if key in out:
                unavailable |= out[key] == 0
        ratio_cols = [c for c in out if str(c).startswith(('omegaC', 'dNC', 'dSC'))]
        out.loc[unavailable, ratio_cols] = np.nan
    return out
