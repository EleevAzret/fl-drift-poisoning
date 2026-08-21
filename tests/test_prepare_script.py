from pathlib import Path

from fl_drift_poisoning.reproducibility import replace_directory_atomically


def test_atomic_directory_replacement_removes_previous_partial_output(tmp_path: Path) -> None:
    destination = tmp_path / "processed"
    destination.mkdir()
    (destination / "partial.txt").write_text("partial", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "metadata.json").write_text("{}", encoding="utf-8")

    replace_directory_atomically(staging, destination)

    assert not (destination / "partial.txt").exists()
    assert (destination / "metadata.json").read_text(encoding="utf-8") == "{}"
    assert not staging.exists()
