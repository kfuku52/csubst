"""Post-plan control with background matching correlated by parent distance."""
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from model import SITES, TIPS, Tree
from experiment import block


class Drift(Tree):
    def simulate(self, seed):
        states, classes = super().simulate(seed)
        rng = np.random.default_rng(seed.spawn(1)[0])
        n, s = self.events(states)
        selected = rng.random(SITES) < .2
        latent = rng.random((15, SITES))
        for i in range(1, 15):
            inherited = rng.random(SITES) < np.exp(-4.*self.lengths[i])
            latent[i, inherited] = latent[self.parents[i], inherited]
        order = np.argsort(self.aa, kind='stable')
        for i in TIPS:
            active = n[i] & selected
            if not active.any():
                continue
            p = self.parents[i]
            source = states[p, active]
            prob = self.ps[i-1, classes[active], source][:, order]
            prob *= self.aa[order] != self.aa[source, None]
            cdf = prob.cumsum(axis=1)
            draw = latent[p, active]*cdf[:, -1]
            states[i, active] = order[(cdf <= draw[:, None]).sum(axis=1)]
        nn, ss = self.events(states)
        assert np.array_equal(n, nn) and np.array_equal(s, ss)
        return states, classes


if __name__ == '__main__':
    output, first, last = sys.argv[1:]
    tree = Drift()
    started = monotonic()
    rows = [row for i in range(int(first), int(last)) for row in block(tree, i)]
    pd.DataFrame(rows).to_csv(Path(output), sep='\t', index=False, mode='x', float_format='%.16g')
    print(first, last, len(rows), 'elapsed', round(monotonic()-started, 3))
