from pathlib import Path

import pytest

from fl_drift_poisoning.reproducibility import (
    build_processed_manifest,
    processed_data_identity,
    verify_processed_identity,
    write_json,
    write_processed_manifest,
)


def prepared_directory(tmp_path: Path) -> Path:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "metadata.json").write_text('{"dataset": "fixture"}\n', encoding="utf-8")
    (processed / "normalization.npz").write_bytes(b"normalization")
    (processed / "subject_1600.npz").write_bytes(b"subject-1600")
    (processed / "subject_1601.npz").write_bytes(b"subject-1601")
    return processed


def test_processed_manifest_binds_metadata_and_every_npz(tmp_path: Path) -> None:
    processed = prepared_directory(tmp_path)

    manifest = build_processed_manifest(processed)

    assert manifest["schema_version"] == 1
    assert manifest["subject_count"] == 2
    assert set(manifest["files_sha256"]) == {
        "normalization.npz",
        "subject_1600.npz",
        "subject_1601.npz",
    }
    assert len(str(manifest["metadata_sha256"])) == 64


def test_processed_identity_rejects_tampered_or_unlisted_npz(tmp_path: Path) -> None:
    processed = prepared_directory(tmp_path)
    write_processed_manifest(processed)
    identity = processed_data_identity(processed)
    verify_processed_identity(processed, identity)

    (processed / "subject_1600.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_processed_identity(processed, identity)

    (processed / "subject_1600.npz").write_bytes(b"subject-1600")
    (processed / "subject_1602.npz").write_bytes(b"unlisted")
    with pytest.raises(ValueError, match="file set"):
        verify_processed_identity(processed, identity)


def test_processed_identity_rejects_artifact_from_another_dataset(tmp_path: Path) -> None:
    processed = prepared_directory(tmp_path)
    write_processed_manifest(processed)
    identity = processed_data_identity(processed)
    incompatible = dict(identity, manifest_sha256="0" * 64)

    with pytest.raises(ValueError, match="does not match"):
        verify_processed_identity(processed, incompatible)


def test_json_publication_replaces_existing_file_without_temp_residue(tmp_path: Path) -> None:
    output = tmp_path / "artifact.json"
    output.write_text('{"old": true}\n', encoding="utf-8")

    write_json(output, {"new": True})

    assert output.read_text(encoding="utf-8") == '{\n  "new": true\n}\n'
    assert list(tmp_path.iterdir()) == [output]


def test_json_publication_rejects_nonfinite_values_without_replacing_file(
    tmp_path: Path,
) -> None:
    output = tmp_path / "artifact.json"
    original = '{"valid": true}\n'
    output.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="JSON compliant"):
        write_json(output, {"invalid": float("inf")})

    assert output.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [output]
