import errno
import io
import os
import subprocess
import sys

import pytest

from csubst import output_manifest, resource_cache, runtime


def test_run_tempdir_cleanup_uses_original_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    borrowed = tmp_path / "caller"
    borrowed.mkdir()
    with runtime.run_tempdir_context(base_dir=tmp_path) as owned:
        os.environ["CSUBST_RUN_TMPDIR"] = str(borrowed)
    assert not os.path.exists(owned)
    assert borrowed.is_dir()
    runtime.cleanup_run_tempdir()
    assert borrowed.is_dir()


@pytest.mark.parametrize("alias_kind", ["directory_symlink", "file_symlink", "hardlink"])
def test_replace_file_preserves_same_file_aliases(tmp_path, alias_kind):
    source = tmp_path / "source.txt"
    source.write_text("simulation output")
    destination = tmp_path / "alias.txt"
    if alias_kind == "directory_symlink":
        alias_dir = tmp_path / "alias"
        alias_dir.symlink_to(tmp_path, target_is_directory=True)
        destination = alias_dir / source.name
    elif alias_kind == "file_symlink":
        destination.symlink_to(source)
    else:
        os.link(source, destination)
    assert runtime.replace_file_cross_device(source, destination) == str(destination)
    assert source.read_text() == "simulation output"
    assert destination.read_text() == "simulation output"


@pytest.mark.parametrize("name", ["destination.txt", "x" * 249], ids=["ordinary", "long"])
def test_replace_file_replaces_distinct_destination(tmp_path, name):
    source = tmp_path / "source.txt"
    destination = tmp_path / name
    source.write_text("new")
    destination.write_text("old")
    runtime.replace_file_cross_device(source, destination)
    assert not source.exists()
    assert destination.read_text() == "new"
    assert set(tmp_path.iterdir()) == {destination}


@pytest.mark.parametrize("write", [resource_cache.atomic_write_text, output_manifest._write_text_atomic])
def test_atomic_text_write_accepts_long_destination(tmp_path, write):
    destination = tmp_path / ("x" * 249)
    destination.write_text("old")
    write(destination, "café\n")
    assert destination.read_text(encoding="utf-8") == "café\n"
    assert set(tmp_path.iterdir()) == {destination}


@pytest.mark.parametrize("write", [
    runtime.replace_file_cross_device,
    resource_cache.atomic_write_text,
    output_manifest._write_text_atomic,
])
def test_atomic_write_cleans_up_interrupted_fsync(tmp_path, monkeypatch, write):
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("new")
    destination.write_text("old")
    descriptors = []

    def interrupt(fd):
        descriptors.append(fd)
        raise KeyboardInterrupt("fsync interrupted")

    monkeypatch.setattr(os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt, match="fsync interrupted"):
        if write is runtime.replace_file_cross_device:
            write(source, destination)
        else:
            write(destination, "new")

    fd, = descriptors
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF
    assert source.read_text() == "new"
    assert destination.read_text() == "old"
    assert set(tmp_path.iterdir()) == {source, destination}


@pytest.mark.parametrize("error_type", [BrokenPipeError, KeyboardInterrupt])
@pytest.mark.parametrize("requires_kill", [False, True])
def test_subprocess_tee_reaps_child_on_output_failure(monkeypatch, error_type, requires_kill):
    class Child:
        stdout = io.StringIO("child output\n")
        terminated = False
        killed = False
        reaped = False

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            if requires_kill and not self.killed:
                raise subprocess.TimeoutExpired("child", timeout)
            self.reaped = True
            return -9 if self.killed else -15

    child = Child()
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: child)

    def fail_output(*args, **kwargs):
        raise error_type("output interrupted")

    monkeypatch.setattr("builtins.print", fail_output)
    with pytest.raises(error_type, match="output interrupted"):
        runtime.run_subprocess_tee(["child"])
    assert child.terminated
    assert child.killed == requires_kill
    assert child.reaped
    assert child.stdout.closed


def test_subprocess_tee_reaps_real_child_on_output_failure(monkeypatch):
    popen = subprocess.Popen
    children = []

    def start(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    def fail_output(*args, **kwargs):
        raise BrokenPipeError("closed output")

    monkeypatch.setattr(runtime.subprocess, "Popen", start)
    monkeypatch.setattr("builtins.print", fail_output)
    try:
        with pytest.raises(BrokenPipeError, match="closed output"):
            runtime.run_subprocess_tee([
                sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)",
            ])
        assert children[0].poll() is not None
        assert children[0].stdout.closed
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()


@pytest.mark.parametrize("exit_code", [0, 7])
def test_subprocess_tee_forwards_output_and_exit_status(exit_code, capsys):
    result = runtime.run_subprocess_tee([
        sys.executable, "-c",
        "import os,sys; os.write(1,b'out\\n'); os.write(2,b'err\\xff\\n'); sys.exit({})".format(exit_code),
    ])
    assert result == exit_code
    assert capsys.readouterr().out == "out\nerr\ufffd\n"
