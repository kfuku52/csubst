"""Recover unrounded N/S observations and expectations from the two fitted count models."""
from contextlib import chdir
from tempfile import TemporaryDirectory

import numpy as np

from csubst import cli, empirical_urn as urn, endpoint_io, param, parser_misc, runtime
from prepare import matches

OBS = ['OCNany2spe', 'OCSany2spe']
URN = ['ECNany2spe', 'ECSany2spe']


def codon_projections(args):
    options = args.copy()
    options[options.index('urn')] = 'codon_model'
    i = options.index('--asrv')
    del options[i:i+2]
    with TemporaryDirectory() as tmp, chdir(tmp):
        g = param.get_global_parameters(cli._build_parser().parse_args(options))
        g = runtime.ensure_output_layout(g, create_dir=True)
        g = parser_misc.prepare_input_context(g, include_foreground=True, include_marginal=True,
                                              resolve_state_subset=True, prepare_state=True)
        endpoint_io.prepare(g)
        return [g['_endpoint_reducers'][k]['projections']['any2spe'].toarray() for k in 'NS']


def projections(g, n, pairs, expected_n, expected_s):
    tensor = g['_endpoint_tensors']

    def reshape(a):
        return a.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1)

    def counts(a):
        return matches(a, pairs).sum(axis=1)

    y = matches(reshape(tensor['N'].project('any2spe').toarray()), pairs)
    s = counts(reshape(tensor['S'].project('any2spe').toarray()))
    values = urn.expected_counts(g, pairs, tensor['N'], tensor['S'], ['any2spe'])
    codon = reshape(expected_n)
    projected = {OBS[0]: y.sum(axis=1), OBS[1]: s, **values,
                 'codon': counts(codon), 'codon_ECS': counts(reshape(expected_s))}
    return projected, y, codon


def checked_reference(original, projected):
    """Check the CLI tables before replacing fixed-point counts. Never change distances."""
    aliases = {OBS[0]: 'obs_n', OBS[1]: 'obs_s', URN[0]: 'empirical_all',
               URN[1]: 'ecs', 'codon': 'codon', 'codon_ECS': 'codon_ecs'}
    result = original.copy()
    rescued = {}
    for name, key in aliases.items():
        a, b = original[key], projected[name]
        if a.shape != b.shape or not np.isfinite(b).all() or (b < 0.).any():
            raise ValueError(f'Invalid unrounded {name}.')
        if not np.allclose(a, b, rtol=1.e-9, atol=1.e-12):
            raise ValueError(f'Projection disagrees with the search table for {name}.')
        rescued[name] = int(np.count_nonzero((a == 0.) & (b > 0.)))
        result[key] = b
    return result, rescued
