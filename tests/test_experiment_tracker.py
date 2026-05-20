from experiment_tracker import ExperimentTracker


def test_experiment_tracker_record_and_query(tmp_path, monkeypatch):
    tr = ExperimentTracker()
    dataset_id = "ds_test_tracker"
    run_id = "run_1"
    tr.record_run(
        dataset_id=dataset_id,
        run_id=run_id,
        task_type="image_classification",
        config={"model": "x"},
        epoch_metrics=[{"epoch": 1, "val_accuracy": 0.7}],
        llm_reasoning="ok",
        status="completed",
        duration_seconds=1.0,
    )
    runs = tr.get_runs_for_dataset(dataset_id)
    assert any(r["run_id"] == run_id for r in runs)
    best = tr.get_best_run(dataset_id)
    assert best is not None
