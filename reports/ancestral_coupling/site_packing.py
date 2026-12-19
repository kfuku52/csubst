"""Apply frozen packing and matched sequence controls to ordinary codon and urn profiles."""
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_composition'))
from compose import BASES, COLUMNS, HERE, site_features
from adaptive import DIRECTIONS, Strength
from conditional import geometry
from predict_composition import selections
from site_background import allocation_gain, count_gain
from scores import log_change

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_pair_traits'))
from apply_pairs import apply_pairs

SOURCE = HERE / 'weights.tsv'
PERMUTATION = 5083


def frozen(omit):
    table = pd.read_table(SOURCE, converters={k: float for k in COLUMNS})
    genes = sorted(set(table.heldout) - {'none'})
    if omit is not None and omit not in genes:
        raise ValueError('Unknown training gene for --packing_omit_gene. Choose from ' + ', '.join(genes))
    panel = 'enzymes' if omit is not None else 'replication'
    result = {}
    for base in BASES:
        settings = dict(selections(table, panel, omit, base))
        result[base] = {name: settings[name] for name in DIRECTIONS}
    return result, dict(omitted=omit, training_genes=len(genes) - int(omit is not None),
                        shuffle_seed=PERMUTATION, directions=list(DIRECTIONS))


@dataclass
class Transfer:
    weights: dict
    direct: dict | None = None
    sites: list = field(default_factory=list)
    traits: list = field(default_factory=list)


@dataclass
class Packing:
    ranks: np.ndarray
    active: np.ndarray
    transfer: Transfer

    @classmethod
    def fit(cls, distance, valid, xyz, test, site_model, transfer):
        packing = -geometry(xyz)[0]
        mapped = np.isfinite(xyz).all(axis=1)
        shuffle = packing.copy()
        shuffle[mapped] = np.random.default_rng(PERMUTATION).permutation(packing[mapped])
        x = site_features(distance, valid, ~test, site_model.means, site_model.count > 0, packing, shuffle)
        return cls(x, site_model.eligible, transfer)

    def apply(self, label, base, observed):
        if label not in self.transfer.weights:
            return {}, []
        values, settings = {}, []
        for name, beta in self.transfer.weights[label].items():
            key = 'packing_' + name
            z = self.ranks @ beta
            pooled, within = Strength(1., 0.).apply(base, z, self.active)
            np.testing.assert_allclose(within.sum(axis=1), base.sum(axis=1), rtol=1.e-12, atol=1.e-14)
            np.testing.assert_allclose(pooled.sum(), base.sum(), rtol=1.e-12, atol=1.e-14)
            values[key] = pooled.sum(axis=1)
            allocation = allocation_gain(observed, base, pooled)
            np.testing.assert_allclose(allocation, allocation_gain(observed, base, within),
                                       rtol=1.e-10, atol=1.e-12, equal_nan=True)
            fields = {'packing_' + col: beta[i] for i, col in enumerate(COLUMNS[:4])}
            settings.append(dict(baseline=label, model=key, status='frozen', **fields,
                                 count_gain_global=count_gain(observed, base, pooled),
                                 allocation_gain_global=allocation.sum()/observed.sum() if observed.sum() else np.nan))
            ranks = {'rank_' + col: self.ranks[:, i] for i, col in enumerate(COLUMNS[:4])}
            self.transfer.sites.append(pd.DataFrame(dict(
                baseline=label, model=key, site=np.arange(1, len(z)+1),
                **ranks, log_tilt=z, supported_pairs=self.active.sum(axis=0),
                observed_n=observed.sum(axis=0), decay_global=base.sum(axis=0),
                fixed_pair_n=within.sum(axis=0), pooled_n=pooled.sum(axis=0))))
        if self.transfer.direct is not None:
            features, predictions = apply_pairs(base, self.active, self.ranks, self.transfer.direct[label])
            b, y = base.sum(axis=1), observed.sum(axis=1)
            traits = {'mean_' + k: features[:, i] for i, k in enumerate(COLUMNS[:4])}
            self.transfer.traits.append(pd.DataFrame(dict(baseline=label, decay_global=b, **traits)))
            for name, prediction in predictions.items():
                key = 'pair_' + name
                values[key] = prediction
                beta = self.transfer.direct[label][name]
                fields = {'packing_' + col: beta[i] for i, col in enumerate(COLUMNS[:4])}
                gain = (log_change(y, prediction, b) - (prediction - b).sum()) / y.sum() if y.sum() else np.nan
                settings.append(dict(baseline=label, model=key, status='direct', **fields,
                                     count_gain_global=gain, allocation_gain_global=0. if y.sum() else np.nan))
        return values, settings
