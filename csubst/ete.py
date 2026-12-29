"""ETE compatibility helpers.

This module provides a small compatibility layer so CSUBST can run with either
ete4 (preferred) or ete3 (fallback for older environments).
"""

from __future__ import annotations

import gzip
import os
import stat
import types
from contextlib import ExitStack

from csubst import output_safety, runtime, sequence_io

_ete4_import_error = None
_ete3_import_error = None
_backend = None

try:
    from ete4.core.tree import Tree as _ete4_tree  # type: ignore[import-not-found]
    from ete4.parser import newick as _newick
    _ete_mod = types.SimpleNamespace(Tree=_ete4_tree)
    _backend = "ete4"
except Exception as exc:  # pragma: no cover - backend-specific
    _ete4_import_error = exc
    _ete_mod = None

if _backend is None:
    try:
        import ete3 as _ete_mod  # type: ignore[import-not-found]
        from ete3.parser import newick as _newick
        _backend = "ete3"
    except Exception as exc:  # pragma: no cover - backend-specific
        _ete3_import_error = exc

if _backend is None:  # pragma: no cover - backend-specific
    raise ImportError(
        "Failed to import both ete4 and ete3. "
        f"ete4 error={_ete4_import_error!r}, ete3 error={_ete3_import_error!r}"
    )

NewickError = _newick.NewickError


def backend_name():
    return _backend


def open_nonblocking(filename, flags):
    # A Newick path could be replaced by a FIFO between stat and open.
    return os.open(filename, flags | getattr(os, "O_NONBLOCK", 0))


def PhyloNode(source, format=1):
    if isinstance(source, (str, bytes, os.PathLike)) and (
        os.fsdecode(source).lower().endswith(".gz") or os.path.exists(source)
    ):
        from csubst.tree import read_newick_text

        # Never let ETE interpret the contents as a second path.
        return parse_newick_text(read_newick_text(source, option="Newick file"), format=format)
    if _backend == "ete4":
        return _ete_mod.Tree(source, parser=format)
    return _ete_mod.PhyloNode(source, format=format)


def parse_newick_text(text, format=1):
    """Parse Newick text without probing the filesystem for a matching path."""
    text = text.strip()
    if not text:
        raise NewickError("empty Newick input")
    if _backend == "ete4":
        return _newick.loads(text, parser=format)
    # ETE3's read_newick always checks for a filename. Use its string
    # parser directly, retaining the terminator check from read_newick.
    if not text.endswith(";"):
        raise NewickError("expected a final ';'")
    return _newick._read_newick_from_string(
        text, _ete_mod.PhyloNode(), _newick.compile_matchers(format), format, False
    )


def is_root(node):
    value = getattr(node, "is_root")
    return value() if callable(value) else bool(value)


def is_leaf(node):
    value = getattr(node, "is_leaf")
    return value() if callable(value) else bool(value)


def get_leaf_names(node):
    if hasattr(node, "leaf_names"):
        return list(node.leaf_names())
    return node.get_leaf_names()


def get_leaves(node):
    if hasattr(node, "leaves"):
        return list(node.leaves())
    return node.get_leaves()


def get_children(node):
    if hasattr(node, "children"):
        return list(node.children)
    return node.get_children()


def get_sisters(node):
    if hasattr(node, "sisters"):
        return list(node.sisters())
    return node.get_sisters()


def get_descendants(node):
    if hasattr(node, "descendants"):
        return list(node.descendants())
    return node.get_descendants()


def iter_leaves(node):
    if hasattr(node, "leaves"):
        return node.leaves()
    return node.iter_leaves()


def iter_ancestors(node):
    if hasattr(node, "ancestors"):
        return node.ancestors()
    return node.iter_ancestors()


def get_common_ancestor(tree, targets):
    if hasattr(tree, "common_ancestor"):
        return tree.common_ancestor(targets)
    return tree.get_common_ancestor(targets)


def get_distance(node, target, topology_only=False):
    if _backend == "ete4":
        return node.get_distance(node, target, topological=topology_only)
    return node.get_distance(target=target, topology_only=topology_only)


def get_tree_root(tree):
    if hasattr(tree, "root"):
        return tree.root
    return tree.get_tree_root()


def node_has_state(node, state_has_mass=None):
    if state_has_mass is None:
        return True
    nl = get_prop(node, "numerical_label", None)
    try:
        nl = int(nl)
    except (TypeError, ValueError):
        return False
    if (nl < 0) or (nl >= len(state_has_mass)):
        return False
    return bool(state_has_mass[nl])


def get_effective_state_parent(node, state_has_mass=None, accumulate_distance=False):
    parent = getattr(node, "up", None)
    if accumulate_distance:
        distance = max(float(getattr(node, "dist", 0.0) or 0.0), 0.0)
    while parent is not None:
        if node_has_state(parent, state_has_mass=state_has_mass):
            if accumulate_distance:
                return parent, distance
            return parent
        if accumulate_distance:
            distance += max(float(getattr(parent, "dist", 0.0) or 0.0), 0.0)
        parent = getattr(parent, "up", None)
    if accumulate_distance:
        return None, distance
    return None


def add_features(node, **kwargs):
    if hasattr(node, "add_props"):
        node.add_props(**kwargs)
        return None
    return node.add_features(**kwargs)


def set_prop(node, key, value):
    if (_backend == "ete4") and hasattr(node, "add_props"):
        node.add_props(**{key: value})
        return value
    setattr(node, key, value)
    return value


def get_prop(node, key, default=None):
    if (_backend == "ete4") and hasattr(node, "props"):
        return node.props.get(key, default)
    return getattr(node, key, default)


def has_prop(node, key):
    if (_backend == "ete4") and hasattr(node, "props"):
        return key in node.props
    return hasattr(node, key)


def del_prop(node, key):
    if (_backend == "ete4") and hasattr(node, "props"):
        if key in node.props:
            del node.props[key]
        return None
    if hasattr(node, key):
        delattr(node, key)
    return None


def link_to_alignment(tree, alignment, alg_format="fasta"):
    if alg_format.lower() != "fasta":
        if _backend != "ete4":
            tree.link_to_alignment(alignment=alignment, alg_format=alg_format)
            return None
        raise ValueError(f"Unsupported alignment format for ete4 compatibility: {alg_format}")
    seq_dict = sequence_io.read_fasta_with_aliases(alignment)
    for leaf in iter_leaves(tree):
        seq = seq_dict.get(leaf.name)
        if seq is None:
            # Common fallback: FASTA headers may contain extra description fields.
            seq = seq_dict.get(leaf.name.split(" ", 1)[0], "")
        set_prop(leaf, "sequence", seq)
    return None


def _newick_destination(path):
    output_safety.validate_destination(path)
    try:
        info = os.stat(path)
    except FileNotFoundError:
        # Only the final name may be missing. Follow any leaf symlinks without
        # normalizing away an unresolved component such as "missing/..".
        target = path
        while os.path.islink(target):
            target = os.path.join(os.path.dirname(target), os.readlink(target))
        parent, name = os.path.split(target)
        if not name:
            raise
        destination = os.path.join(os.path.realpath(parent or ".", strict=True), name)
        output_safety.validate_destination(destination)
        if os.path.lexists(destination):
            raise ValueError(f"Newick output changed while resolving: {path}")
        return destination, None

    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Newick output is not a regular file: {path}")
    output_safety.validate_file_identity(info)
    destination = os.path.realpath(path, strict=True)
    output_safety.validate_destination(destination)
    # Replacement requires only directory access. Require write access to the
    # checked file itself as well, without truncating it or blocking on a FIFO.
    fd = open_nonblocking(destination, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not os.path.samestat(info, os.fstat(fd)):
            raise ValueError(f"Newick output changed while opening: {path}")
    finally:
        os.close(fd)
    return destination, (info.st_dev, info.st_ino)


def write_tree(tree, format=1, outfile=None):
    """Return Newick text or atomically write UTF-8, compressing .gz paths."""
    def serialize():
        if _backend == "ete4":
            return tree.write(parser=format, format_root_node=True)
        return tree.write(format=format, outfile=None)

    return write_newick(outfile, serialize)


def write_newick(outfile, serialize):
    """Check the destination before preparing the tree and again before publication."""
    if outfile is None:
        return serialize()
    outfile = os.fsdecode(outfile)
    destination, identity = _newick_destination(outfile)
    data = serialize().encode("utf-8")
    with ExitStack() as publication:
        with runtime.stage_report(publication, destination, "wb") as handle:
            if outfile.lower().endswith(".gz"):
                with gzip.GzipFile(filename=outfile, fileobj=handle, mode="wb") as compressed:
                    compressed.write(data)
            else:
                handle.write(data)
        if _newick_destination(outfile) != (destination, identity):
            raise ValueError(f"Newick output changed while writing: {outfile}")
    return None


def get_treeview_module():
    # Tree plotting is matplotlib-based in CSUBST; keep this compatibility
    # function as a stable no-op for callers that still import it.
    return None
