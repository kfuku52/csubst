"""Cross-check fitted-odds simulations against direct, independently binned estimates."""
from pathlib import Path
import sys

import numpy as np

from simulation_odds import MODELS, evaluate, summarize_effects
from panel_score import frequencies, summarize_one
from simulation_scores import METHODS, collapse


def check(folder):
    import json
    from panel_score import START, load_block

    cfg = json.loads((folder / 'panel.json').read_text())
    extended = 'starts' in cfg
    name = cfg['names'][0]
    seed = cfg['starts'][name] if extended else START[name] + cfg['offset']
    blocks = load_block(folder, name, cfg['scenarios'], seed, cfg['model'])
    for raw in blocks.values():
        reference = collapse(raw, False) if extended else summarize_one(raw)[0]
        choices = [('N_moment', 'decay')]
        if extended:
            choices.extend((key, 'bounded') for key in ['N_moment', 'N_internal', 'codon'])
        for label, family in choices:
            cube, scores, weights = evaluate(raw, label, family)
            assert len(weights) == 5
            for model in ['target', 'none', 'contact', 'global']:
                source = model
                if source == 'none':
                    source = label
                elif source != 'target' and family == 'bounded':
                    source = label + ':' + model
                np.testing.assert_array_equal(cube[MODELS.index(model)], reference[METHODS.index(source)])
            np.testing.assert_array_equal(scores[MODELS.index('none')], [0., 0.])
            changed = dict(raw)
            for key in ['obs_n', 'obs_s']:
                changed[key] = raw[key].copy()
                changed[key][raw['test']] *= 3.
            alternative, _, new_weights = evaluate(changed, label, family)
            np.testing.assert_array_equal(cube[..., 2:], alternative[..., 2:])
            for k in weights:
                assert weights[k].status == new_weights[k].status and weights[k].value == new_weights[k].value
    print(name, len(blocks), 'arms agree with stored four-count references and ignore focal responses.')


def simple():
    # Candidate corrects all of a one-log-unit level error but adds a one-log-unit distance error.
    raw = np.ones((3, len(MODELS), 4, 4))
    raw[:, MODELS.index('none'), :, 0] = np.e
    raw[:, MODELS.index('odds_contact'), 0, 0] = np.e
    raw[:, MODELS.index('odds_contact'), 1:, 0] = (4. - np.e) / 3.
    raw[-1, :, -1, 1] = 0.
    scores = np.zeros((3, len(MODELS), 2))
    scores[:, MODELS.index('odds_contact')] = [.5, -.45]
    weights = frequencies(3, np.random.default_rng(501), 500)
    summary = list(summarize_effects(raw, scores, weights))
    selected = [row for row in summary if row['candidate'] == 'odds_contact' and row['control'] == 'none']
    assert [e['valid'] for e in selected] == [3, 2, 3, 3]
    np.testing.assert_allclose([e['gain'] for e in selected], [1., -np.log(3. * np.e / (4. - np.e)), .5, -.45])
    print('Paired signs and undefined contrast check passed.')


if __name__ == '__main__':
    simple()
    for arg in sys.argv[1:]:
        check(Path(arg))
