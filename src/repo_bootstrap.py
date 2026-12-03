"""Ensure the notebook runs the published source, and record which source it ran.

The notebook setup cell calls :func:`ensure_repository` before importing any
project module.  A stale checkout is the failure mode this module exists to
prevent: an existing clone is fetched and fast-forwarded, never silently
reused, and any dirty tree or divergent history stops the notebook.
"""

import hashlib
import subprocess
from pathlib import Path


class RepositoryBootstrapError(RuntimeError):
    """Raised when the checkout cannot be proven to match ``origin/<branch>``."""


def _normalize_remote(url):
    """Normalise a Git remote URL for a strict identity comparison."""
    value = str(url).strip().replace("\\", "/").rstrip("/")
    if value.lower().endswith(".git"):
        value = value[:-4]
    return value.lower()


# Generated benchmark outputs under results/ are allowed to differ from HEAD.
_CLEAN_PATHSPEC = (".", ":(exclude)results")


def _run_git(repo, *args):
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RepositoryBootstrapError(
            f"git {' '.join(args)} failed in {repo}: {detail}"
        )
    return result.stdout.strip()


def _source_status(repo):
    """Return status entries outside results/, the only generated output tree."""
    return _run_git(repo, "status", "--porcelain", "--", *_CLEAN_PATHSPEC)


def repository_provenance(root, repo_url=None):
    """Return the commit, branch, cleanliness and source hash for ``root``."""
    root = Path(root)
    commit = _run_git(root, "rev-parse", "HEAD")
    branch = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise RepositoryBootstrapError(
            f"{root} is in detached HEAD state; check out the intended branch first"
        )
    if repo_url is None:
        repo_url = _run_git(root, "config", "--get", "remote.origin.url")
    source = root / "src" / "experiment.py"
    if not source.is_file():
        raise RepositoryBootstrapError(f"missing source file: {source}")
    return {
        "url": str(repo_url),
        "commit": commit,
        "branch": branch,
        "worktree_clean_at_bootstrap": not bool(_source_status(root)),
        "experiment_py_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def ensure_repository(repo_url, target, branch="main", log=print):
    """Clone or safely fast-forward ``target`` so HEAD equals ``origin/<branch>``.

    ``target`` must be the repository root.  Existing checkouts are updated only
    when the remote is the expected one, the branch is the intended branch, and
    the working tree is clean.  Any failure raises instead of returning stale
    code to the caller.
    """
    target = Path(target)

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        log(f"Cloning {repo_url} -> {target}")
        result = subprocess.run(
            ["git", "clone", "--branch", branch, str(repo_url), str(target)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RepositoryBootstrapError(f"git clone failed: {detail}")
    elif not (target / ".git").exists():
        raise RepositoryBootstrapError(
            f"{target} exists but is not a Git repository; refusing to modify it"
        )

    # Read the configured URL rather than ``remote get-url``, which applies
    # any ``url.*.insteadOf`` transport rewrite and would hide the real origin.
    actual_remote = _run_git(target, "config", "--get", "remote.origin.url")
    if _normalize_remote(actual_remote) != _normalize_remote(repo_url):
        raise RepositoryBootstrapError(
            f"origin is {actual_remote!r}, expected {repo_url!r}; refusing to update"
        )

    current_branch = _run_git(target, "rev-parse", "--abbrev-ref", "HEAD")
    if current_branch != branch:
        raise RepositoryBootstrapError(
            f"checkout is on branch {current_branch!r}, expected {branch!r}; "
            "refusing to switch or rewrite branches automatically"
        )

    dirty = _source_status(target)
    if dirty:
        listed = "\n".join(dirty.splitlines()[:10])
        raise RepositoryBootstrapError(
            "source checkout has local changes outside results/; commit or move "
            f"them aside before rerunning (nothing was modified):\n{listed}"
        )

    shallow = _run_git(target, "rev-parse", "--is-shallow-repository") == "true"
    if shallow:
        _run_git(target, "fetch", "--unshallow", "origin")
    else:
        _run_git(target, "fetch", "origin", branch)

    remote_sha = _run_git(target, "rev-parse", f"origin/{branch}")
    head_sha = _run_git(target, "rev-parse", "HEAD")

    if head_sha != remote_sha:
        ancestor = subprocess.run(
            ["git", "-C", str(target), "merge-base", "--is-ancestor",
             head_sha, remote_sha],
            capture_output=True,
            text=True,
        )
        if ancestor.returncode != 0:
            raise RepositoryBootstrapError(
                f"local HEAD {head_sha[:12]} has diverged from origin/{branch} "
                f"{remote_sha[:12]}; refusing to rewrite history"
            )
        log(f"Fast-forwarding {head_sha[:12]} -> {remote_sha[:12]}")
        _run_git(target, "merge", "--ff-only", remote_sha)

    provenance = repository_provenance(target, repo_url)
    expected = _run_git(target, "rev-parse", f"origin/{branch}")
    if provenance["commit"] != expected:
        raise RepositoryBootstrapError(
            f"HEAD {provenance['commit'][:12]} does not match origin/{branch} "
            f"{expected[:12]} after update"
        )
    if provenance["branch"] != branch:
        raise RepositoryBootstrapError(
            f"branch {provenance['branch']!r} does not match {branch!r}"
        )
    if not provenance["worktree_clean_at_bootstrap"]:
        raise RepositoryBootstrapError(
            "source checkout has local changes after update; refusing to run"
        )
    return provenance
