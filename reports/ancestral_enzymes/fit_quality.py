"""Check fit metadata and joint endpoints, including separate safe likelihood refits."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from csubst import ete, tree
from csubst.endpoint_io import read_rate_mixture
from check_marginals import KEY, examine
from fit import fit_one

HERE = Path(__file__).resolve().parent


def field(text, pattern):
    value, = re.findall(pattern, text, re.M)
    return value


def quality(folder, record):
    model, seed = (folder / 'complete').read_text().strip().split()
    report, = (folder / 'iqtree').glob('*.iqtree')
    text = report.read_text()
    log = report.with_suffix('.log').read_text()
    status = examine(folder)
    assert field(text, r'^Random seed number: (\d+)') == seed
    assert field(text, r'^Model of substitution: (\S+)') == model == 'ECMK07+F+R4'
    taxa, sites = map(int, field(text, r'^Input data: (\d+) sequences with (\d+) codon sites'))
    assert taxa == record.taxa and sites == record.sites
    rates, probs = read_rate_mixture(text)
    assert len(rates) == 4 and rates.min() > 0
    result = float(field(text, r'^Log-likelihood of the tree: ([-0-9.]+)'))
    score = float(field(log, r'^BEST SCORE FOUND\s*:\s*([-0-9.]+)'))
    np.testing.assert_allclose(result, score, rtol=0., atol=.00055)
    length = float(field(text, r'^Total tree length \(sum of branch lengths\): ([0-9.]+)'))
    near = re.findall(r'^WARNING: (\d+) near-zero internal branches', text, re.M)
    rare = re.findall(r'^WARNING: State\(s\) (.+) rarely appear', log, re.M)
    warnings = [s for s in log.splitlines() if s.startswith('WARNING:')]
    extra = len(warnings) - len(rare) - status['warning_lines']
    counts = pd.read_table(folder / 'counts.tsv')
    # The CLI deliberately masks all expectations on the two root-adjacent
    # edges. Verify the complete mask against the topology, independently of
    # the clade selection that removes those edges in the holdouts.
    topology = tree.add_numerical_node_labels(ete.PhyloNode((folder / 'tree.nwk').read_text(), format=1))
    roots = [ete.get_prop(v, 'numerical_label') for v in ete.get_children(topology)]
    root_pair = np.isin(counts[KEY], roots).any(axis=1)
    missing = pd.DataFrame(False, index=counts.index, columns=counts.columns)
    missing.loc[root_pair, ['ECNany2spe', 'ECSany2spe', 'codon', 'codon_ECS']] = True
    pd.testing.assert_frame_equal(counts.isna(), missing)
    if np.isinf(counts).any().any() or (counts < 0.).any().any() or counts.duplicated(KEY).any():
        raise ValueError(f'Invalid counts in {folder.name}.')
    for method in ['urn', 'codon']:
        run = json.loads((folder / method / 'csubst_search_run.json').read_text())
        if run['status'] != 'complete' or 'internal posteriors will be recomputed' not in (
                folder / (method + '.log')).read_text():
            raise ValueError(f'Unverified joint search in {folder.name}.')
    return dict(gene=folder.name, seed=int(seed), taxa=taxa, sites=sites, pairs=len(counts), masked=root_pair.sum(),
                likelihood=result, length=length, near_zero=sum(map(int, near)),
                min_rate=rates.min(), max_rate=rates.max(), mean_rate=rates @ probs,
                rare_states=','.join(rare) or '-', extra_warnings=extra, **status)


def safe_refit(source, fits, out, row):
    """Repeat the original pipeline with IQ-TREE's safe likelihood option."""
    program = shutil.which('iqtree')
    if not program:
        raise FileNotFoundError('iqtree')
    with TemporaryDirectory() as tmp:
        script = Path(tmp) / 'iqtree'
        command = shlex.quote(str(Path(program).resolve()))
        script.write_text('#!/bin/sh\nif [ "$1" = "-s" ]; then exec ' + command +
                          ' "$@" --safe; fi\nexec ' + command + ' "$@"\n')
        script.chmod(0o700)
        with patch.dict(os.environ, {'PATH': tmp + os.pathsep + os.environ['PATH']}):
            fit_one(source / row.gene, out, 'ECMK07+F+R4', row.seed)
    root = out / row.gene
    log, = (root / 'iqtree').glob('*.log')
    if ' --safe' not in field(log.read_text(), r'^Command: (.*)$'):
        raise ValueError('The safe likelihood refit did not use --safe.')
    check = quality(root, row)
    comparison = dict(gene=row.gene, likelihood_delta=check['likelihood'] - row.likelihood,
                      length_delta=check['length'] - row.length, nonfinite=check['nonfinite'],
                      warning_lines=check['warning_lines'], before_score=check['before_score'])
    original, new = [pd.read_table(p / row.gene / 'counts.tsv').sort_values(KEY) for p in [fits, out]]
    np.testing.assert_array_equal(original[KEY], new[KEY])
    for k in original.columns.drop(KEY):
        np.testing.assert_array_equal(original[k].isna(), new[k].isna())
        comparison['max_abs_change_' + k] = np.nanmax(np.abs(new[k].to_numpy() - original[k].to_numpy()))
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--panel', choices=['enzymes', 'taxa', 'replication', 'outside', 'validation',
                                            'validation_outside', 'confirmation'],
                        default='enzymes', help='Use validation for the next sample of 35 mammalian proteins.')
    parser.add_argument('--safe-refit', type=Path, metavar='SOURCE', help='Original panel folders for safe refits.')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir()
    directory = {'outside': 'ancestral_replication/nonmammals',
                 'confirmation': 'ancestral_structure/confirmation',
                 'validation_outside': 'ancestral_structure/validation/nonmammals',
                 'validation': 'ancestral_structure/validation'}.get(args.panel, 'ancestral_' + args.panel)
    panel = pd.read_table(HERE.parent / directory / 'manifest.tsv')
    records = [quality(args.fits / row.gene, row) for row in panel[panel.status == 'included'].itertuples()]
    df = pd.DataFrame(records)
    df.to_csv(out / 'quality.tsv', sep='\t', index=False, float_format='%.10g')
    bad = df[(df.nonfinite > 0) | (df.warning_lines > 0)]
    print(len(df), 'fits verified.', len(bad), 'with underflow or non-finite state tables.', flush=True)
    if args.safe_refit:
        results = [safe_refit(args.safe_refit.resolve(), args.fits.resolve(), out, row) for row in bad.itertuples()]
        pd.DataFrame(results).to_csv(out / 'safe.tsv', sep='\t', index=False, float_format='%.12g')


if __name__ == '__main__':
    main()
