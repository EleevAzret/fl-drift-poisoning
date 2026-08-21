from pathlib import Path

import pytest

from fl_drift_poisoning.release import (
    release_file_manifest,
    validate_artifact_environment,
    write_deterministic_zip,
)
from fl_drift_poisoning.reproducibility import sha256_file


def test_release_manifest_hashes_only_repository_relative_files(tmp_path: Path) -> None:
    (tmp_path / "result.json").write_text('{"ok": true}\n', encoding="utf-8")

    manifest = release_file_manifest(tmp_path, [Path("result.json")])

    assert manifest["result.json"]["bytes"] > 0
    assert len(str(manifest["result.json"]["sha256"])) == 64
    with pytest.raises(ValueError, match="repository-relative"):
        release_file_manifest(tmp_path, [Path("../private.json")])


def test_artifact_environment_must_match_release_revision() -> None:
    environment = {"git_commit": "abc", "source_tree_sha256": "tree"}
    validate_artifact_environment(
        environment,
        expected_commit="abc",
        expected_source_tree="tree",
        artifact_name="test",
    )

    with pytest.raises(ValueError, match="Git commit"):
        validate_artifact_environment(
            environment,
            expected_commit="other",
            expected_source_tree="tree",
            artifact_name="test",
        )


def test_release_zip_is_byte_stable(tmp_path: Path) -> None:
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "b.txt").write_text("second\n", encoding="utf-8")
    (source / "a.txt").write_text("first\n", encoding="utf-8")
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"

    write_deterministic_zip(source, first)
    write_deterministic_zip(source, second)

    assert sha256_file(first) == sha256_file(second)
