import argparse
import importlib.util
import json
import subprocess
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

from fl_drift_poisoning.reproducibility import (
    execution_tree_sha256,
    sha256_file,
    write_json,
)


def load_script() -> ModuleType:
    path = Path("scripts/build_extension_release_bundle.py")
    spec = importlib.util.spec_from_file_location("script_build_extension_release_bundle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_release_policy_lists_only_approved_artifacts() -> None:
    script = load_script()
    paths = {path.as_posix() for path in script.APPROVED_ARTIFACT_FILES}

    assert "artifacts/v0.3/report/report_summary.json" in paths
    assert "artifacts/v0.4/report/report_summary.json" in paths
    assert "artifacts/v0.4/training/training_manifest.json" in paths
    assert "artifacts/v0.3/selection/fixed_validation_traces.jsonl" not in paths
    assert "artifacts/v0.4/selection/fixed_validation_traces.jsonl" not in paths
    assert "artifacts/v0.4/training/training_features.npz" not in paths
    assert "artifacts/v0.4/training/raw_feature_records.jsonl" not in paths


def test_release_plan_rejects_missing_approved_artifact(tmp_path: Path, monkeypatch) -> None:
    script = load_script()
    monkeypatch.setattr(script, "COMMON_FILES", [Path("protocol.md")])
    monkeypatch.setattr(script, "APPROVED_ARTIFACT_FILES", [Path("artifacts/v0.3/report.csv")])
    (tmp_path / "protocol.md").write_text("locked\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="artifacts/v0.3/report.csv"):
        script.collect_release_plan(tmp_path)


def test_release_bundle_preserves_both_run_revisions_and_excludes_data(
    tmp_path: Path, monkeypatch
) -> None:
    script = load_script()
    repo = tmp_path / "repo"
    source = repo / "src" / "example"
    source.mkdir(parents=True)
    (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "protocol.md").write_text("locked protocol\n", encoding="utf-8")
    (repo / ".gitignore").write_text("artifacts/\ndata/\ndist/\n", encoding="utf-8")
    git(repo, "init", "--quiet")
    git(repo, "config", "user.name", "Bundle Test")
    git(repo, "config", "user.email", "bundle-test@example.invalid")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "v0.3 source")
    v03_commit = git(repo, "rev-parse", "HEAD")
    v03_tree = execution_tree_sha256(repo)
    (source / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "v0.4 source")
    v04_commit = git(repo, "rev-parse", "HEAD")
    v04_tree = execution_tree_sha256(repo)

    artifact_paths = [
        Path("artifacts/v0.3/test_results.json"),
        Path("artifacts/v0.4/test_results.json"),
    ]
    for path, commit, tree in (
        (artifact_paths[0], v03_commit, v03_tree),
        (artifact_paths[1], v04_commit, v04_tree),
    ):
        destination = repo / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, {"environment": {"git_commit": commit, "source_tree_sha256": tree}})

    (repo / "data/raw/sensor.csv").parent.mkdir(parents=True)
    (repo / "data/raw/sensor.csv").write_text("must not be released\n", encoding="utf-8")
    monkeypatch.setattr(script, "COMMON_FILES", [Path("protocol.md")])
    monkeypatch.setattr(script, "APPROVED_ARTIFACT_FILES", artifact_paths)
    monkeypatch.setattr(
        script,
        "EXPERIMENTS",
        {
            "v0.3": {
                "commit": v03_commit,
                "source_tree_sha256": v03_tree,
                "tree_kind": "execution",
            },
            "v0.4": {
                "commit": v04_commit,
                "source_tree_sha256": v04_tree,
                "tree_kind": "execution",
            },
        },
    )
    monkeypatch.setattr(
        script,
        "arguments",
        lambda: argparse.Namespace(
            repository=repo,
            output_dir=Path("dist/extension-bundle"),
            archive=Path("dist/extension-bundle.zip"),
            plan=False,
        ),
    )

    script.main()

    bundle = repo / "dist/extension-bundle"
    manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiments"]["v0.3"]["git_commit"] == v03_commit
    assert manifest["experiments"]["v0.4"]["git_commit"] == v04_commit
    assert (bundle / "source/v0.3/source.tar").is_file()
    assert (bundle / "source/v0.4/source.tar").is_file()
    with tarfile.open(bundle / "source/v0.3/source.tar") as archive:
        assert archive.extractfile("src/example/module.py").read() == b"VALUE = 1\n"
    with tarfile.open(bundle / "source/v0.4/source.tar") as archive:
        assert archive.extractfile("src/example/module.py").read() == b"VALUE = 2\n"
    assert not (bundle / "data/raw/sensor.csv").exists()
    assert b"must not be released" not in (repo / "dist/extension-bundle.zip").read_bytes()
    assert len(manifest["files"]["source/v0.3/source.tar"]["sha256"]) == 64
    assert len(sha256_file(repo / "dist/extension-bundle.zip")) == 64
