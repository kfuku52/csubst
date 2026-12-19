"""Apply the frozen clade and site comparisons to the locked sample of other proteins."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_taxa'))
from evaluate_taxa import compare, profiles, validate
from predict import estimate

HERE = Path(__file__).resolve().parent
PANEL = 'proteins'


def prepare(root, folder, registry, name):
    gene = root / name
    if (gene / 'complete').read_text() != f'ECMK07+F+R4\t{347101 + registry.index.get_loc(name)}\n':
        raise ValueError(f'Unexpected settings for {name}')
    target = folder / (name + '.tsv')
    audit = folder / (name + '.audit.tsv')
    if not target.exists():
        with TemporaryDirectory(dir=folder) as tmp, chdir(tmp), (folder / (name + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            scores, _, checks = estimate(gene, registry=registry)
            scores['panel'] = PANEL
            summary = pd.DataFrame([dict(dataset=name, panel=PANEL, **checks)])
            validate(scores, summary, [name], panels=[PANEL])
            summary.to_csv(audit, sep='\t', index=False, float_format='%.17g')
            part = Path(tmp) / target.name
            scores.to_csv(part, sep='\t', na_rep='NA', float_format='%.17g', index=False)
            part.replace(target)
    stats, diagnostics = pd.read_table(target), pd.read_table(audit)
    validate(stats, diagnostics, [name], panels=[PANEL])
    print(name, 'verified', int(diagnostics.pairs.iloc[0] - diagnostics.sisters.iloc[0]), 'non-sister pairs',
          flush=True)
    return stats, diagnostics


def summarize(scores, checks, quality, genes, out):
    if sorted(quality.gene) != genes:
        raise ValueError('Incomplete fit diagnostics.')
    scores = profiles(scores)
    validate(scores, checks, genes, panels=[PANEL])
    tables = dict(genes=scores, diagnostics=checks,
                  contrasts=pd.DataFrame(compare(scores, genes, panels=[PANEL])))
    keep = sorted(quality.loc[quality[['warning_lines', 'nonfinite']].eq(0).all(axis=1), 'gene'])
    if keep and len(keep) < len(genes):
        clean = scores[scores.dataset.isin(keep)]
        tables['sensitivity'] = pd.DataFrame(compare(clean, keep, panels=[PANEL]))
    out.mkdir()
    for name, table in tables.items():
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(table), 'rows')


def run(args):
    registry = pd.read_table(HERE / 'manifest.tsv').set_index('gene')
    genes = sorted(registry.index[registry.status == 'included'])
    root = args.fits.resolve()
    cache = args.cache.resolve()
    cache.mkdir(exist_ok=args.resume or args.available)
    scores, checks = [], []
    for name in genes:
        if args.available and not (root / name / 'complete').is_file():
            continue
        df, audit = prepare(root, cache, registry, name)
        scores.append(df)
        checks.append(audit)
    if not args.available:
        summarize(pd.concat(scores), pd.concat(checks), pd.read_table(root / 'quality.tsv'), genes, args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--available', action='store_true')
    run(parser.parse_args())
