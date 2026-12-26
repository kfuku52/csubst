"""Output directory names shared by CSUBST sites and its consumers."""

from hashlib import sha256


def _bounded_job_dirname(basename: str, short_prefix: str) -> str:
    """Use the same byte limit and digest across runtimes and filesystems."""
    encoded = basename.encode('utf-8')
    if len(encoded) <= 255:
        return basename
    return short_prefix + '.sha256-' + sha256(encoded).hexdigest()[:32]


def intersection_job_dirname(branch_ids: str, output_prefix: str = 'csubst') -> str:
    """Return the directory name for an ordered, comma-separated list of integer IDs."""
    return _bounded_job_dirname(output_prefix + '.branch_id' + branch_ids, 'csubst.branch_id')


def set_job_dirname(set_stat_type: str, expression_label: str, output_prefix: str = 'csubst') -> str:
    """Return the directory name for a set statistic and canonical expression label."""
    basename = f'{output_prefix}.set.{set_stat_type}.expr{expression_label}'
    return _bounded_job_dirname(basename, 'csubst.set')
