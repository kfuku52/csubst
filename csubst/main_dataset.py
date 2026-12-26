import gzip
import os
import shutil
import stat
from pathlib import Path

from csubst import runtime
from csubst import output_safety


_FASTA_SUFFIXES = ('.fa', '.fasta', '.faa', '.fna')
_IQTREE_INTERMEDIATE_SUFFIXES = ('.iqtree', '.log', '.rate', '.state', '.treefile')


def _is_plain_fasta_file_name(file_name):
    return str(file_name).lower().endswith(_FASTA_SUFFIXES)


def _is_iqtree_intermediate_file_name(file_name):
    lower_name = str(file_name).lower()
    return lower_name.startswith('alignment.fa') and lower_name.endswith(_IQTREE_INTERMEDIATE_SUFFIXES)


def _build_dataset_copy_plan(name, dir_dataset, output_dir, iqtree_prefix):
    """Resolve ordered destinations and operations without writing dataset files."""
    files = sorted([f for f in os.listdir(dir_dataset) if f.startswith(name + '.')])
    copy_plan = []
    for file in files:
        new_file_name = file.replace(name + '.', '', 1)
        path_from = os.path.join(dir_dataset, file)
        if _is_plain_fasta_file_name(new_file_name):
            output_file_name = new_file_name + '.gz'
            path_to = os.path.join(output_dir, output_file_name)
            operation = 'gzip'
        elif _is_iqtree_intermediate_file_name(new_file_name):
            suffix = next(
                suffix
                for suffix in _IQTREE_INTERMEDIATE_SUFFIXES
                if new_file_name.lower().endswith(suffix)
            )
            path_to = iqtree_prefix + suffix
            operation = 'copy'
        else:
            path_to = os.path.join(output_dir, new_file_name)
            operation = 'copy'
        copy_plan.append((path_from, path_to, operation))
    return copy_plan


def _dataset_destinations(copy_plan, output_dir, iqtree_prefix):
    destinations = [path_to for _, path_to, _ in copy_plan]
    state_target = iqtree_prefix + '.state'
    if all(path in destinations or os.path.isfile(path) for path in (
        os.path.join(output_dir, 'alignment.fa.gz'), os.path.join(output_dir, 'tree.nwk'),
        iqtree_prefix + '.iqtree', state_target,
    )):
        destinations.append(state_target + '.csubst-manifest.json')
    return destinations


def dataset_output_paths(name, output_dir='.', iqtree_outdir=None):
    """Plan bundled outputs for CLI preflight, without numerical imports or writes."""
    output_dir = os.path.abspath(str(output_dir))
    if iqtree_outdir is None:
        iqtree_outdir = os.path.join(output_dir, 'csubst_iqtree')
    iqtree_prefix = runtime.infer_iqtree_output_prefix(
        os.path.join(output_dir, 'alignment.fa.gz'), iqtree_outdir, base_dir=output_dir,
    )
    dir_dataset = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
    copy_plan = _build_dataset_copy_plan(str(name), dir_dataset, output_dir, iqtree_prefix)
    return _dataset_destinations(copy_plan, output_dir, iqtree_prefix)


def _validate_dataset_directories(destinations, iqtree_outdir, *, log_path=None):
    """Check the directories needed by the copy and log before creating either."""
    directory = Path(iqtree_outdir)
    iqtree_path = directory.resolve()
    if log_path is not None and iqtree_path.is_relative_to(log_path):
        raise ValueError(f'--log_file must not be a directory required by --iqtree_outdir: {log_path}')
    for path in destinations:
        destination = Path(path).resolve()
        if iqtree_path.is_relative_to(destination):
            raise ValueError(f'--iqtree_outdir must not be at or below a dataset destination: {path}')
        if log_path is not None and destination in log_path.parents:
            raise ValueError(f'--log_file must not be inside a dataset destination: {path}')

    # Check the original path too: resolving a dangling symlink hides the blocker.
    for parent in (directory, *directory.parents):
        if parent.is_dir():
            break
        if os.path.lexists(parent):
            raise NotADirectoryError(f'--iqtree_outdir path is not a directory: {parent}')


def _validate_existing_destinations(destinations, *, force, output_dir='.', copy_paths=None):
    for path in destinations:
        output_safety.validate_destination(path)
    existing = [path for path in destinations if os.path.lexists(path)]
    unsafe_existing = [
        path for path in existing if os.path.islink(path) or not os.path.isfile(path)
    ]
    if unsafe_existing:
        raise FileExistsError(
            'Dataset destination exists but is not a regular file: {}'.format(
                unsafe_existing[0]
            )
        )
    if existing and not bool(force):
        examples = ', '.join(os.path.relpath(path, start=output_dir) for path in existing[:10])
        raise FileExistsError(
            'Dataset output already exists ({}). Use --force yes to overwrite.'.format(examples)
        )
    for path in existing:
        if os.stat(path).st_nlink > 1:
            raise FileExistsError(f'Refusing to overwrite hard-linked dataset destination: {path}')
    # CLI preflight has only the output names. The copy plan identifies
    # actual copies even when a bundled file has a manifest-like name.
    if copy_paths is None:
        copy_paths = {p for p in existing if not os.fspath(p).endswith('.state.csubst-manifest.json')}
    # Replacement only requires directory access. Check the file itself
    # as a direct copy would, without creating or truncating it.
    flags = os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    for path in existing:
        if path in copy_paths:
            os.close(os.open(path, flags))


def _copy_dataset_file(path_from, path_to, operation, *, force, output_dir):
    # gzip.open creates files under the umask and retains permissions on
    # overwrite. Plain shutil.copy instead applies the source permissions.
    if operation == 'gzip':
        try:
            mode = os.lstat(path_to).st_mode & 0o777
        except FileNotFoundError:
            mode = None
    else:
        mode = stat.S_IMODE(os.stat(path_from).st_mode)

    creation_mode = 0o666 if mode is None else None
    with runtime.atomic_output_file(path_to, creation_mode=creation_mode) as (fd, staged):
        with open(path_from, 'rb') as src, os.fdopen(fd, 'wb', closefd=False) as dst:
            if operation == 'gzip':
                with gzip.GzipFile(filename=path_to, mode='wb', fileobj=dst, mtime=0) as gz:
                    shutil.copyfileobj(src, gz)
            else:
                shutil.copyfileobj(src, dst)
        if mode is not None:
            runtime._set_staged_metadata(fd, staged, mode)
        os.fsync(fd)
        _validate_existing_destinations([path_to], force=force, output_dir=output_dir, copy_paths={path_to})


def _copy_dataset_files(name, dir_dataset, output_dir='.', iqtree_outdir=None, force=False):
    name = str(name)
    output_dir = os.path.abspath(str(output_dir))
    if iqtree_outdir is None:
        iqtree_outdir = os.path.join(output_dir, 'csubst_iqtree')
    layout = runtime.ensure_iqtree_layout({'iqtree_outdir': iqtree_outdir}, create_dir=False)
    iqtree_outdir = layout['iqtree_outdir']
    alignment_target = os.path.join(output_dir, 'alignment.fa.gz')
    iqtree_prefix = runtime.infer_iqtree_output_prefix(
        alignment_file=alignment_target,
        iqtree_outdir=iqtree_outdir,
        base_dir=output_dir,
    )
    copy_plan = _build_dataset_copy_plan(name, dir_dataset, output_dir, iqtree_prefix)
    rooted_tree_target = os.path.join(output_dir, 'tree.nwk')
    iqtree_report_target = iqtree_prefix + '.iqtree'
    state_target = iqtree_prefix + '.state'
    # The generated provenance file is an output too. Check it before copying
    # anything, including when only an earlier manifest remains in the folder.
    destinations = _dataset_destinations(copy_plan, output_dir, iqtree_prefix)
    _validate_existing_destinations(
        destinations, force=force, output_dir=output_dir, copy_paths={path for _, path, _ in copy_plan},
    )
    _validate_dataset_directories(destinations, iqtree_outdir)
    runtime.ensure_iqtree_layout(layout, create_dir=True)
    for path_from, path_to, operation in copy_plan:
        relative = os.path.relpath(path_to, start=output_dir)
        print(f"Copying {name} file: {relative}")
        _copy_dataset_file(path_from, path_to, operation, force=force, output_dir=output_dir)
    if all(
        os.path.isfile(path)
        for path in [alignment_target, rooted_tree_target, iqtree_report_target, state_target]
    ):
        from csubst import parser_iqtree

        _validate_existing_destinations(
            [state_target + '.csubst-manifest.json'], force=force, output_dir=output_dir, copy_paths=(),
        )
        manifest_path = parser_iqtree.write_dataset_iqtree_manifest(
            alignment_path=alignment_target,
            rooted_tree_path=rooted_tree_target,
            iqtree_report_path=iqtree_report_target,
            state_path=state_target,
        )
        print(
            'Writing {} IQ-TREE provenance manifest: {}'.format(
                name,
                os.path.relpath(manifest_path, start=output_dir),
            )
        )


def main_dataset(g):
    dir_csubst = os.path.dirname(os.path.abspath(__file__))
    dir_dataset = os.path.join(dir_csubst, 'dataset')
    _copy_dataset_files(
        name=g['name'],
        dir_dataset=dir_dataset,
        output_dir='.',
        iqtree_outdir=g.get('iqtree_outdir', None),
        force=bool(g.get('force', False)),
    )
