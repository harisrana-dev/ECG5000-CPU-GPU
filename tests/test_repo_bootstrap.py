"""Tests for the notebook repository bootstrap and source provenance."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from src import benchmark
from src.repo_bootstrap import RepositoryBootstrapError, ensure_repository

NOTEBOOK_PATH = (Path(__file__).resolve().parents[1]
                 / "notebooks" / "ECG5000_CPU_GPU_Comparison.ipynb")


def _git(args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          text=True, check=True).stdout.strip()


def _commit(seed, message):
    _git(["-c", "user.name=Test", "-c", "user.email=test@example.com",
          "add", "."], seed)
    _git(["-c", "user.name=Test", "-c", "user.email=test@example.com",
          "commit", "-m", message], seed)


def _make_origin(tmp_path, name="origin"):
    root = tmp_path / name
    root.mkdir()
    origin = root / "remote.git"
    seed = root / "seed"
    _git(["init", "--bare", "--initial-branch=main", str(origin)], root)
    _git(["init", "--initial-branch=main", str(seed)], root)
    (seed / "src").mkdir()
    (seed / "src" / "experiment.py").write_text("# experiment v1\n", encoding="utf-8")
    (seed / "src" / "data_loader.py").write_text("# loader v1\n", encoding="utf-8")
    _commit(seed, "initial")
    _git(["remote", "add", "origin", str(origin)], seed)
    _git(["push", "-u", "origin", "main"], seed)
    return origin, seed


def _head(path):
    return _git(["rev-parse", "HEAD"], path)


def test_fresh_clone_checks_out_main_and_records_provenance(tmp_path):
    origin, _ = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"

    provenance = ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert (checkout / "src" / "experiment.py").is_file()
    assert provenance["branch"] == "main"
    assert provenance["commit"] == _git(["rev-parse", "main"], origin)
    assert provenance["worktree_clean"] is True
    assert provenance["url"] == str(origin)
    assert provenance["experiment_py_sha256"] == hashlib.sha256(
        (checkout / "src" / "experiment.py").read_bytes()).hexdigest()


def test_clean_checkout_fast_forwards_to_origin_main(tmp_path):
    origin, seed = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    first = ensure_repository(str(origin), checkout, log=lambda *_: None)

    (seed / "src" / "experiment.py").write_text("# experiment v2\n", encoding="utf-8")
    _commit(seed, "second")
    _git(["push", "origin", "main"], seed)

    updated = ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert updated["commit"] != first["commit"]
    assert updated["commit"] == _git(["rev-parse", "main"], origin)
    assert updated["worktree_clean"] is True
    assert (checkout / "src" / "experiment.py").read_text(encoding="utf-8") == "# experiment v2\n"


def test_shallow_checkout_is_unshallowed_before_update(tmp_path):
    origin, seed = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    _git(["clone", "--depth", "1", "--branch", "main", origin.as_uri(),
          str(checkout)], tmp_path)
    _git(["remote", "set-url", "origin", str(origin)], checkout)
    assert _git(["rev-parse", "--is-shallow-repository"], checkout) == "true"

    (seed / "src" / "experiment.py").write_text("# experiment v2\n", encoding="utf-8")
    _commit(seed, "second")
    _git(["push", "origin", "main"], seed)

    updated = ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert updated["commit"] == _git(["rev-parse", "main"], origin)
    assert _git(["rev-parse", "--is-shallow-repository"], checkout) == "false"


def test_dirty_checkout_stops_without_modifying_files(tmp_path):
    origin, _ = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    ensure_repository(str(origin), checkout, log=lambda *_: None)
    before = _head(checkout)
    target = checkout / "src" / "experiment.py"
    target.write_text(target.read_text(encoding="utf-8") + "# local edit\n", encoding="utf-8")

    with pytest.raises(RepositoryBootstrapError, match="local changes"):
        ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert _head(checkout) == before
    assert target.read_text(encoding="utf-8").endswith("# local edit\n")


def test_incorrect_origin_remote_is_rejected(tmp_path):
    origin, _ = _make_origin(tmp_path, "a")
    other, _ = _make_origin(tmp_path, "b")
    checkout = tmp_path / "checkout"
    ensure_repository(str(origin), checkout, log=lambda *_: None)
    before = _head(checkout)

    with pytest.raises(RepositoryBootstrapError, match="expected"):
        ensure_repository(str(other), checkout, log=lambda *_: None)

    assert _head(checkout) == before


def test_diverged_history_is_rejected_without_rewriting(tmp_path):
    origin, seed = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    ensure_repository(str(origin), checkout, log=lambda *_: None)
    (checkout / "local.txt").write_text("local\n", encoding="utf-8")
    _commit(checkout, "local only")
    before = _head(checkout)

    (seed / "remote.txt").write_text("remote\n", encoding="utf-8")
    _commit(seed, "remote only")
    _git(["push", "origin", "main"], seed)

    with pytest.raises(RepositoryBootstrapError, match="diverged"):
        ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert _head(checkout) == before


def test_failed_fetch_does_not_continue_with_stale_code(tmp_path):
    origin, _ = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    ensure_repository(str(origin), checkout, log=lambda *_: None)
    before = _head(checkout)
    origin.rename(origin.with_name("moved-remote.git"))

    with pytest.raises(RepositoryBootstrapError, match="git fetch"):
        ensure_repository(str(origin), checkout, log=lambda *_: None)

    assert _head(checkout) == before


def test_environment_records_repository_provenance(tmp_path):
    origin, _ = _make_origin(tmp_path)
    checkout = tmp_path / "checkout"
    provenance = ensure_repository(str(origin), checkout, log=lambda *_: None)

    environment = benchmark.collect_environment(provenance=provenance)

    assert environment["repository"] == provenance
    for key in ("url", "commit", "branch", "worktree_clean",
                "experiment_py_sha256"):
        assert key in environment["repository"]
    assert environment["repository"]["commit"] == _head(checkout)


def test_notebook_prints_source_revision_before_cuda_validation():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = ["".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code"]
    setup = next(i for i, text in enumerate(code_cells)
                 if "from src.repo_bootstrap import ensure_repository" in text)
    gate = next(i for i, text in enumerate(code_cells)
                if "cuda_check = validate_cuda(" in text)

    assert setup < gate
    assert "provenance = ensure_repository(REPO_URL, root)" in code_cells[setup]
    assert "Git commit" in code_cells[setup]
    assert "src/experiment.py SHA-256:" in code_cells[setup]
