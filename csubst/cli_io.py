"""Preflight protection for CLI inputs, without importing numerical libraries."""

import argparse
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

from csubst import benchmark_inputs, local_search_config, output_safety, runtime


_REPORT_COMMANDS = ('doctor', 'benchmark', 'benchmark-plot')


def _path_actions(parser: argparse.ArgumentParser) -> Iterator[argparse.Action]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in {id(p): p for p in action.choices.values()}.values():
                yield from _path_actions(child)
        elif isinstance(action.metavar, str) and action.metavar.startswith('PATH'):
            yield action


def _raw_options(argv):
    for index, token in enumerate(argv):
        option, sep, value = str(token).partition('=')
        if not option.startswith('--'):
            continue
        if not sep:
            if index + 1 == len(argv) or str(argv[index + 1]).startswith('--'):
                continue
            value = str(argv[index + 1])
        yield option, value


def _recover_report_options(command, args, argv):
    # A failed subparser may leave only the subcommand on the parent namespace.
    # Recover the scan root and output choices even after the offending option.
    args.outdir = command.get_default('outdir')
    options = command._option_string_actions
    for option, value in _raw_options(argv):
        matches = [action for name, action in options.items() if name.startswith(option)]
        if len(matches) != 1:
            continue
        action = matches[0]
        if action.dest in ('outdir', 'log_file', 'output_manifest', 'benchmark_dir',
                           'benchmark_plot_recursive', 'benchmark_plot_format'):
            try:
                setattr(args, action.dest, action.type(value))
            except argparse.ArgumentTypeError:
                pass  # Keep the conservative default for an invalid boolean.


def _plot_inputs(args):
    # Both CLI checks and the command consume this invocation's snapshot.
    if not hasattr(args, 'benchmark_plot_inputs'):
        args.benchmark_plot_inputs = benchmark_inputs.discover(
            getattr(args, 'benchmark_dir', '.'), getattr(args, 'benchmark_plot_recursive', True),
        )
    return args.benchmark_plot_inputs


def _iqtree_state_companions(state_path: str) -> Iterator[tuple[str, str]]:
    # Compressing just the .state file can leave both original companions in place.
    states = [state_path]
    stem, extension = os.path.splitext(state_path)
    if extension.lower() == '.gz' and stem.endswith('.state'):
        states.append(stem)
    for state in states:
        yield 'input IQ-TREE checkpoint', state.removesuffix('.state') + '.ckp.gz'
        yield output_safety.iqtree_manifest_input(state)


def input_paths(
    parser: argparse.ArgumentParser, args: argparse.Namespace,
    argv: Sequence[str],
) -> Iterator[tuple[str, str]]:
    """Enumerate supplied and inferred inputs, including parse-error paths.

    Inspect raw path options too: argparse may stop before populating the
    namespace when an unrelated argument has an invalid value. Path metadata
    comes from the parser so new file options receive the same protection.
    """
    actions = list(_path_actions(parser))
    subcommand = str(getattr(args, 'subcommand', ''))
    defaults = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            command = action.choices.get(subcommand)
            if command is not None:
                defaults.update({item.dest: item.default for item in _path_actions(command)})
                if subcommand in _REPORT_COMMANDS and not hasattr(args, 'output_manifest'):
                    _recover_report_options(command, args, argv)
    paths: dict[str, set[str]] = {}
    for action in actions:
        value = getattr(args, action.dest, defaults.get(action.dest))
        if isinstance(value, str) and value:
            paths.setdefault(action.dest, set()).add(value)
    options = {option: action.dest for action in actions for option in action.option_strings}
    for option, value in _raw_options(argv):
        matches = [name for name in options if name == option or name.startswith(option)]
        for name in matches:
            paths.setdefault(options[name], set()).add(value)

    if subcommand == 'benchmark-plot':
        yield from _plot_inputs(args).protected_paths()

    # IQ-TREE files are also inputs when their locations are inferred. Protect
    # both alignment prefixes, including the full-CDS structure-aware mode.
    iqtree_outdirs = paths.get('iqtree_outdir', {'csubst_iqtree'})
    alignments = paths.get('alignment_file', set()) | paths.get('full_cds_alignment_file', set())
    inferred = {suffix for suffix in ('treefile', 'state', 'rate', 'iqtree', 'log')
                if 'infer' in paths.get('iqtree_' + suffix, {'infer'})}
    for alignment in alignments:
        if subcommand == 'doctor' and not alignment.strip():
            # Doctor reports the missing path and still checks other inputs.
            continue
        for outdir in iqtree_outdirs:
            prefix = runtime.infer_iqtree_output_prefix(alignment, outdir)
            for suffix in ('treefile', 'state', 'rate', 'iqtree', 'log'):
                dest = 'iqtree_' + suffix
                if suffix in inferred:
                    paths.setdefault(dest, set()).add(prefix + '.' + suffix)

    ignored = {'log_file', 'outdir', 'true_asr_prefix', 'epistasis_degree_outfile'}
    inferred_iqtree_inputs = {'iqtree_' + suffix for suffix in ('treefile', 'state', 'rate', 'iqtree', 'log')}
    for dest, values in paths.items():
        if dest in ignored:
            continue
        for value in values:
            if value.strip() == '':
                # A supplied whitespace-only filename can still alias an output.
                if subcommand == 'doctor' and value and dest in ('alignment_file', 'full_cds_alignment_file'):
                    yield 'input --' + dest, value
                continue
            if value == 'infer' and dest in inferred_iqtree_inputs:
                continue
            if value == 'besthit' and dest == 'pdb':
                continue
            # Some consumers trim surrounding whitespace; protect both the
            # supplied spelling and the normalized input they will open.
            candidates = list(dict.fromkeys((value, value.strip())))
            if dest in {'prostt5_cache_file', 'sa_state_cache_file', 'vep_cache_file'}:
                base_candidates = tuple(candidates)
                candidates.extend(os.path.join(outdir, candidate)
                                  for outdir in paths.get('outdir', {'.'})
                                  for candidate in base_candidates)
            for candidate in candidates:
                yield 'input --' + dest, candidate
                if dest == 'iqtree_state':
                    yield from _iqtree_state_companions(candidate)
                if dest in local_search_config.DATABASE_PATH_OPTIONS:
                    for filename in local_search_config.database_files(dest, candidate):
                        yield 'input --' + dest, filename


def validate_log_destination(log_path, parser, args, argv):
    for label, candidate in input_paths(parser, args, argv):
        if output_safety.same_path(candidate, log_path):
            raise ValueError('--log_file must not overwrite {}: {}'.format(label, candidate))
    # On parse errors, a log parent blocked by an existing report can make
    # layout recovery fall back to an unrelated csubst.log.
    if getattr(args, 'subcommand', '') in _REPORT_COMMANDS and getattr(args, 'log_file', '').strip():
        if runtime.ensure_output_layout(vars(args).copy())['log_file'] != log_path:
            raise ValueError(f'Cannot use --log_file: {args.log_file}')


def validate_output_destinations(layout, args, protected):
    log_path = Path(layout['log_file']).resolve()
    outdir = Path(layout['outdir']).resolve()
    # Creating the output tree also makes each missing ancestor a directory.
    if log_path.is_dir() or outdir.is_relative_to(log_path):
        raise ValueError(f'--log_file must not be a directory: {log_path}')

    command = getattr(args, 'subcommand', '')
    suffixes = []
    if command == 'dataset':
        from csubst import main_dataset

        destinations = main_dataset.dataset_output_paths(
            getattr(args, 'name', 'PGK'), iqtree_outdir=getattr(args, 'iqtree_outdir', None),
        )
        for path in destinations:
            output_safety.check_destination(path, protected)
        # A parse error can leave --force unset. Always protect the log above.
        if hasattr(args, 'force'):
            main_dataset._validate_existing_destinations(destinations, force=args.force)
            iqtree_outdir = runtime.ensure_iqtree_layout(vars(args).copy())['iqtree_outdir']
            main_dataset._validate_dataset_directories(destinations, iqtree_outdir, log_path=log_path)
    elif command in ('doctor', 'benchmark'):
        runtime.checked_summary_paths(layout, command, getattr(args, 'output_manifest', True), protected)
    elif command == 'benchmark-plot':
        # On parse errors the caller supplies only the log as a protected path.
        protected = dict.fromkeys([*protected, *_plot_inputs(args).protected_paths()])
        suffixes = benchmark_inputs.plot_output_suffixes(
            getattr(args, 'benchmark_plot_format', 'pdf'), getattr(args, 'output_manifest', True),
        )
        paths = [runtime.output_path(layout, suffix) for suffix in suffixes]
        output_safety.check_report_destinations(paths, layout['log_file'], protected)
        return
    elif command == 'simulate':
        suffixes.append('expected_omega.tsv')
        if getattr(args, 'foreground', None) or getattr(args, 'simulate_scenario', '').startswith('epistasis_'):
            suffixes.append('foreground_branch.txt')
    elif command in ('search', 'analyze'):
        suffixes.extend(['search_run.json', 'cb_stats.tsv', 'cb_max_k.tsv', 'site_index.json', 'b.tsv', 'bs.tsv',
                         's.tsv', 'cs.tsv', 'cbs.tsv'])
        pattern = re.compile(re.escape(layout['output_prefix']) + r'_cb_[0-9]+\.tsv$')
        candidates = [path for _, path in protected]
        if os.path.isdir(layout['outdir']):
            candidates.extend(os.path.join(layout['outdir'], name) for name in os.listdir(layout['outdir']))
        for candidate in candidates:
            name = os.path.basename(candidate)
            if pattern.fullmatch(name):
                output_safety.check_destination(os.path.join(layout['outdir'], name), protected)
    for suffix in suffixes:
        output_safety.check_destination(runtime.output_path(layout, suffix), protected)
