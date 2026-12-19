"""Estimate partner-exchange weights from the 37 enzyme records, omitting each gene in turn."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exchange_inputs import BASES, attach, read, sample, signature, version
from exchanges import LIMITS, MODELS, NAMES, design, fit, statistics

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'exchange_weights.tsv'
METHODS = [f'{int(limit)}_{model}' for limit in LIMITS for model in MODELS]


def inputs(root, panel, gene):
    file = gene + '.npz'
    record = read(root / ('margin-' + panel) / file, panel, gene, version())
    return attach(root / ('exchange-' + panel) / file, signature(), dict(dataset=gene, panel=panel), record)


def calculate(root):
    enzymes, _ = sample('enzymes')
    output = {label: {} for label in BASES}
    for gene in enzymes:
        data = inputs(root, 'enzymes', gene)
        for label in BASES:
            b, x = design(data, label)
            output[label][gene] = statistics(data['pairs'], data['group'], data['OCNany2spe'], b, x)
        print(gene, *[output[label][gene][0] for label in BASES], 'supported exchanges', flush=True)
    return output


def rows(records):
    for label, block in records.items():
        for omit in [None, *sorted(block)]:
            chosen, weights = fit(block, omit)
            for method, beta in weights.items():
                yield dict(baseline=label, omitted=omit or 'none', model=method, genes=len(chosen),
                           **dict(zip(NAMES, beta, strict=True)))


def load(omit=None, path=WEIGHTS):
    table = pd.read_table(path, converters={k: float for k in NAMES})
    current = table[table.omitted == (omit or 'none')]
    result = {}
    if set(current.baseline) != set(BASES):
        raise ValueError('Missing fitted baseline or omitted gene.')
    for label, frame in current.groupby('baseline'):
        if sorted(frame.model) != sorted(METHODS):
            raise ValueError('Inconsistent fitted methods.')
        frame = frame.set_index('model')
        rules = {name: frame.loc[name, NAMES].to_numpy(float) for name in METHODS}
        for name, beta in rules.items():
            limit, model = name.split('_', 1)
            absent = [k for k, col in enumerate(NAMES) if col not in MODELS[model]]
            if (not np.isfinite(beta).all() or (beta < 0.).any() or beta.sum() > int(limit) + 1.e-12
                    or beta[absent].any()):
                raise ValueError('Invalid partner-exchange coefficients.')
        result[label] = rules
    return result


def run(root, out):
    records = calculate(root)
    weights = pd.DataFrame(rows(records))
    audit = []
    for label, block in records.items():
        for name, (n, mass, u, h, _) in block.items():
            info = dict(dataset=name, baseline=label, supported=n, mass=mass)
            if mass:
                info.update({'gradient_' + key: v / mass for key, v in zip(NAMES, u, strict=True)})
                info.update({'curvature_' + key: v / mass for key, v in zip(NAMES, np.diag(h), strict=True)})
            audit.append(info)
    out.mkdir()
    for name, table in [('exchange_weights', weights), ('exchange_training', pd.DataFrame(audit))]:
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, float_format='%.17g', na_rep='NA')
    for omit in [None, *sample('enzymes')[0]]:
        reloaded = load(omit, out / WEIGHTS.name)
        for label, block in records.items():
            _, repeated = fit(block, omit)
            for key in repeated:
                np.testing.assert_array_equal(reloaded[label][key], repeated[key])
    print(len(weights), 'coefficient vectors verified.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
