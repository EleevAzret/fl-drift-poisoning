import argparse
import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

from fl_drift_poisoning.reproducibility import sha256_tree, write_json


def load_script(name: str) -> ModuleType:
    path = Path("scripts") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_release_builder_accepts_commit_bound_artifacts(tmp_path: Path, monkeypatch) -> None:
    script = load_script("build_release_bundle")
    repo = tmp_path / "repository"
    source = repo / "src" / "example"
    source.mkdir(parents=True)
    (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("artifacts/\ndist/\n", encoding="utf-8")
    git(repo, "init", "--quiet")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "fixture")

    commit = git(repo, "rev-parse", "HEAD")
    environment = {
        "git_commit": commit,
        "source_tree_sha256": sha256_tree(repo / "src"),
    }
    files = [
        Path("artifacts/training/candidates.json"),
        Path("artifacts/selected_bundle.json"),
        Path("artifacts/test_results.json"),
        Path("artifacts/report/report_manifest.json"),
    ]
    write_json(repo / files[0], {"environment": environment})
    write_json(repo / files[1], {"provenance": {"environment": environment}})
    write_json(repo / files[2], {"environment": environment})
    write_json(repo / files[3], {"environment": environment})

    monkeypatch.setattr(script, "REQUIRED_FILES", files)
    monkeypatch.setattr(
        script,
        "arguments",
        lambda: argparse.Namespace(
            repository=repo,
            output_dir=Path("dist/research-artifacts"),
            archive=Path("dist/research-artifacts.zip"),
        ),
    )

    script.main()

    assert (repo / "dist/research-artifacts/release_manifest.json").is_file()
    assert (repo / "dist/research-artifacts.zip").is_file()


def test_release_outputs_cannot_escape_dist(tmp_path: Path) -> None:
    script = load_script("build_release_bundle")

    with pytest.raises(ValueError, match="repository dist directory"):
        script.release_output_path(tmp_path, Path("../outside"), "output-dir")
    with pytest.raises(ValueError, match="repository dist directory"):
        script.release_output_path(tmp_path, Path("dist"), "output-dir")
