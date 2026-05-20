import json
from pathlib import Path

import paths


def test_paths_return_path_objects():
    vals = [
        paths.dataset_dir("x"),
        paths.dataset_runs_dir("x"),
        paths.dataset_logs_dir("x"),
        paths.run_dir("x", "y"),
        paths.dataset_manifest_path(),
        paths.registry_manifest_path(),
        paths.production_model_path("image_classification"),
        paths.production_classes_path("image_classification"),
    ]
    for v in vals:
        assert isinstance(v, Path)


def test_paths_repeatability():
    assert paths.dataset_dir("abc") == paths.dataset_dir("abc")
    assert paths.run_dir("a", "b") == paths.run_dir("a", "b")


def test_atomic_write_json(tmp_path):
    test_file = tmp_path / "test.json"
    test_data = {"key": "value", "number": 42}

    # Write JSON atomically
    paths.atomic_write_json(test_file, test_data)

    # Verify file exists
    assert test_file.exists()

    # Verify no .tmp file remains
    assert not test_file.with_suffix(".json.tmp").exists()

    # Verify content is correct
    with open(test_file, "r") as f:
        loaded = json.load(f)
    assert loaded == test_data

