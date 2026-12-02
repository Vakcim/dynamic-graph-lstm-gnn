"""Protocol tests: holdout isolation, reproducible search and scored masks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast_data import load_data
from forecast_experiment import Persistence, evaluate_model
from hpo_fixtures import SPACE, TRAINING, make_prepared_panel


def make_session(data, output, **kwargs):
    from forecast_lstm_search import LSTMSearch
    return LSTMSearch(data, kwargs.pop("dataset", "synthetic"), output,
                      run_tag="protocol_test", training=TRAINING, space=SPACE,
                      sampler_seed=123, train_seed=0, n_startup_trials=2, **kwargs)


def trial_records(session):
    """Read the public Optuna trial history in its original attempt order."""
    return [(trial.number, trial.state.name, trial.params, trial.value)
            for trial in session.study.trials]


def report_checkpoint(report):
    path = Path(report["output_dir"]) / "best_model.pt"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_saved_metrics(directory, split, dataset):
    directory = Path(directory)
    summary = json.loads((directory / f"{split}_metrics.json").read_text())
    with np.load(directory / f"{split}_predictions.npz") as prediction:
        mask = prediction["mask"]
        error = prediction["prediction_raw"][mask] - prediction["target_raw"][mask]
        assert int(mask.sum()) == summary["n_observed"]
        np.testing.assert_allclose(np.mean(np.abs(error)), summary["mae"], rtol=2e-12)
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), summary["rmse"], rtol=2e-12)
        if dataset == "moex":
            qlike = prediction["prediction_feature"][mask] + prediction["target_raw"][mask] / prediction["prediction_raw"][mask]
            np.testing.assert_allclose(np.mean(qlike), summary["qlike"], rtol=2e-12)
        if split == "test":
            assert not mask[:, 2].any()
        return {key: prediction[key].copy() for key in ("mask", "origin_row", "target_row", "node_order")}


def test_search_resume_matches_continuous_and_reuses_completed_runs(tmp_path):
    data = load_data(make_prepared_panel(tmp_path / "data"))
    continuous = make_session(data, tmp_path / "continuous")
    continuous.search(n_trials=6)
    resumed = make_session(data, tmp_path / "resumed")
    resumed.search(n_trials=3)
    resumed = make_session(data, tmp_path / "resumed")
    resumed.search(n_trials=6)
    assert trial_records(continuous) == trial_records(resumed)
    assert len(trial_records(resumed)) == 6
    best = resumed.top_configs(1)[0]
    report = resumed.fit(best["params"], seed=0)
    checkpoint = Path(report["output_dir"]) / "best_model.pt"
    old_mtime, old_hash = checkpoint.stat().st_mtime_ns, report_checkpoint(report)
    resumed.search(n_trials=6)
    second_report = resumed.fit(best["params"], seed=0)
    assert checkpoint.stat().st_mtime_ns == old_mtime
    assert report_checkpoint(second_report) == old_hash
    for trial in resumed.study.trials:
        resolved = next(item["params"] for item in resumed.top_configs(6)
                        if item["trial_number"] == trial.number)
        if resolved["num_layers"] == 1:
            assert resolved["dropout"] == 0.0
            assert "dropout" not in trial.params


def test_test_values_cannot_change_search_or_selected_validation_models(tmp_path):
    original = load_data(make_prepared_panel(tmp_path / "original"))
    changed = load_data(make_prepared_panel(tmp_path / "changed", test_shift=5.0))
    np.testing.assert_array_equal(original.mean, changed.mean)
    np.testing.assert_array_equal(original.std, changed.std)
    sessions = [make_session(data, tmp_path / f"out_{i}") for i, data in enumerate((original, changed))]
    for session in sessions:
        session.search(n_trials=4)
        assert not list(session.study_dir.rglob("test_metrics.json"))
        assert not list(session.study_dir.rglob("test_predictions.npz"))
    assert trial_records(sessions[0]) == trial_records(sessions[1])
    left = sessions[0].top_configs(1)[0]
    right = sessions[1].top_configs(1)[0]
    assert left["params"] == right["params"]
    for seed in (0, 1):
        reports = [session.fit(config["params"], seed=seed)
                   for session, config in zip(sessions, (left, right))]
        assert reports[0]["metrics"]["val"] == reports[1]["metrics"]["val"]
        # Compare tensor state rather than a serialization header or path.
        import torch
        states = [torch.load(Path(report["output_dir"]) / "best_model.pt", weights_only=True)
                  for report in reports]
        states = [state.get("model_state", state) for state in states]
        assert states[0].keys() == states[1].keys()
        for name in states[0]:
            torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)


@pytest.mark.parametrize("dataset", ["synthetic", "metr_la", "moex"])
def test_saved_metrics_and_coverage_match_persistence(tmp_path, dataset):
    data = load_data(make_prepared_panel(tmp_path / "data", dataset=dataset))
    session = make_session(data, tmp_path / "results", dataset=dataset)
    session.search(n_trials=2)
    report = session.fit(session.top_configs(1)[0]["params"], seed=0)
    baseline_dir = tmp_path / "persistence"
    baseline_dir.mkdir()
    import torch
    for split in ("val", "test"):
        session.evaluate(report, split)
        metrics = evaluate_model(Persistence(), data, dataset, split, {"batch_size": 4}, torch.device("cpu"), baseline_dir)
        original_rows = assert_saved_metrics(report["output_dir"], split, dataset)
        baseline_rows = assert_saved_metrics(baseline_dir, split, dataset)
        for key in original_rows:
            np.testing.assert_array_equal(original_rows[key], baseline_rows[key])
        assert report["metrics"][split]["n_observed"] == metrics["n_observed"]
    per_node = pd.read_csv(Path(report["output_dir"]) / "test_per_node.csv")
    missing = per_node.loc[per_node["node"].eq("node_2")].iloc[0]
    assert int(missing["observed_pairs"]) == 0
    assert pd.isna(missing["mae"])


def test_completed_run_checksum_tampering_is_rejected(tmp_path):
    data = load_data(make_prepared_panel(tmp_path / "data"))
    session = make_session(data, tmp_path / "results")
    session.search(n_trials=1)
    best = session.top_configs(1)[0]
    report = session.fit(best["params"], seed=0)
    path = Path(report["output_dir"]) / "history.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises((ValueError, RuntimeError), match="(?i)(checksum|hash|integrity)"):
        session.fit(best["params"], seed=0)


def test_common_inputs_use_training_scaling_and_causal_missing_values(tmp_path, monkeypatch):
    import torch
    from forecast_models import MultivariateLSTM
    root = make_prepared_panel(tmp_path / "data")
    data = load_data(root)
    training = pd.read_csv(root / "train/series.csv")[data.nodes].to_numpy()
    np.testing.assert_allclose(data.mean, np.nanmean(training, axis=0))
    np.testing.assert_allclose(data.std, np.nanstd(training, axis=0, ddof=0))
    first = data.dataset("train")[0]
    original = training[:4].astype(np.float32).astype(float)
    original[0, 0] = data.mean[0]  # No earlier observed value exists in this window.
    original[2, 1] = original[1, 1]  # Forward fill uses the preceding value only.
    unscaled = data.inverse_target(first["X"][..., 0])
    np.testing.assert_allclose(unscaled, original, rtol=2e-6, atol=2e-8)
    assert not first["X_mask"][0, 0, 0]
    assert not first["X_mask"][2, 1, 0]
    assert np.isfinite(first["X"]).all()

    session = make_session(data, tmp_path / "results")
    session.search(n_trials=1)
    report = session.fit(session.top_configs(1)[0]["params"], seed=0)
    neural_inputs, persistence_inputs = [], []
    old_lstm = MultivariateLSTM.forward
    old_persistence = Persistence.forward

    def neural_forward(model, inputs):
        neural_inputs.append(inputs.detach().cpu().numpy().copy())
        return old_lstm(model, inputs)

    def persistence_forward(model, inputs):
        persistence_inputs.append(inputs.detach().cpu().numpy().copy())
        return old_persistence(model, inputs)

    monkeypatch.setattr(MultivariateLSTM, "forward", neural_forward)
    monkeypatch.setattr(Persistence, "forward", persistence_forward)
    session.evaluate(report, "val")
    evaluate_model(Persistence(), data, "synthetic", "val", report["params"], torch.device("cpu"))
    np.testing.assert_array_equal(np.concatenate(neural_inputs), np.concatenate(persistence_inputs))


def test_nonfinite_trial_is_recorded_and_later_trials_continue(tmp_path, monkeypatch):
    import torch
    from forecast_models import MultivariateLSTM
    data = load_data(make_prepared_panel(tmp_path / "data"))
    session = make_session(data, tmp_path / "results")
    original_forward = MultivariateLSTM.forward
    calls = 0

    def fail_once(model, inputs):
        nonlocal calls
        calls += 1
        result = original_forward(model, inputs)
        return torch.full_like(result, float("nan")) if calls == 1 else result

    monkeypatch.setattr(MultivariateLSTM, "forward", fail_once)
    table = session.search(n_trials=3)
    assert [trial.state.name for trial in session.study.trials] == ["FAIL", "COMPLETE", "COMPLETE"]
    assert len(table) == 3
    failed = session.study.trials[0]
    assert "nonfinite" in failed.user_attrs["error"].lower()


def test_interrupted_attempt_remains_recorded_and_incomplete_fit_can_retry(tmp_path, monkeypatch):
    from forecast_models import MultivariateLSTM
    data = load_data(make_prepared_panel(tmp_path / "data"))
    session = make_session(data, tmp_path / "results")
    original_forward = MultivariateLSTM.forward
    calls = 0

    def interrupt_once(model, inputs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt()
        return original_forward(model, inputs)

    monkeypatch.setattr(MultivariateLSTM, "forward", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        session.search(n_trials=3)
    assert session.study.trials[0].state.name == "FAIL"
    original_params = session.study.trials[0].user_attrs["resolved_params"]
    session = make_session(data, tmp_path / "results")
    session.search(n_trials=3)
    assert len(session.study.trials) == 3
    assert session.study.trials[0].state.name == "FAIL"
    retried = session.fit(original_params, seed=0)
    assert retried["status"] == "completed"
    assert list(Path(retried["output_dir"]).parent.glob("seed_000.incomplete_*"))


def test_benchmark_selects_mean_validation_and_scores_only_selected_configuration(tmp_path, monkeypatch):
    from forecast_lstm_benchmark import run_lstm_benchmark
    from forecast_lstm_search import LSTMSearch
    data = load_data(make_prepared_panel(tmp_path / "data"))
    calls = []
    original_evaluate = LSTMSearch.evaluate

    def tracked_evaluate(session, report, split):
        if split == "test":
            decisions = list(session.study_dir.glob("selections/*/selection.json"))
            assert decisions, "The validation-only choice must be saved before test scoring"
            decision = json.loads(decisions[0].read_text())
            assert decision["test_used_for_selection"] is False
            assert decision["best_params"] == report["params"]
        calls.append((json.dumps(report["params"], sort_keys=True), int(report["seed"]), split))
        return original_evaluate(session, report, split)

    monkeypatch.setattr(LSTMSearch, "evaluate", tracked_evaluate)
    result = run_lstm_benchmark(
        data, "synthetic", tmp_path / "results", run_tag="protocol_test",
        n_trials=3, n_finalists=2, final_seeds=(0, 1), training=TRAINING,
        space=SPACE, sampler_seed=123, train_seed=0, n_startup_trials=2,
        evaluate_test=True,
    )
    session = make_session(data, tmp_path / "results")
    candidates = session.top_configs(2)
    means = []
    for candidate in candidates:
        values = [session.fit(candidate["params"], seed)["metrics"]["val"][session.primary]
                  for seed in (0, 1)]
        means.append((float(np.mean(values)), json.dumps(candidate["params"], sort_keys=True)))
    expected = min(means)[1]
    assert json.dumps(result["best_params"], sort_keys=True) == expected
    test_calls = [call for call in calls if call[2] == "test"]
    assert len(test_calls) == 2
    assert {call[0] for call in test_calls} == {expected}
    assert {call[1] for call in test_calls} == {0, 1}
    summary = result["summary"]
    assert set(summary["split"]) == {"val", "test"}
    assert len(summary) == 6


def test_adding_test_evaluation_does_not_repeat_training(tmp_path):
    from forecast_lstm_benchmark import run_lstm_benchmark
    data = load_data(make_prepared_panel(tmp_path / "data"))
    settings = dict(run_tag="protocol_test", n_trials=2, n_finalists=1,
                    final_seeds=(0, 1), training=TRAINING, space=SPACE,
                    sampler_seed=123, train_seed=0, n_startup_trials=2)
    first = run_lstm_benchmark(data, "synthetic", tmp_path / "results", evaluate_test=False, **settings)
    checkpoints = {path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                   for path in Path(first["study_dir"]).rglob("best_model.pt")}
    assert not list(Path(first["study_dir"]).rglob("test_metrics.json"))
    second = run_lstm_benchmark(data, "synthetic", tmp_path / "results", evaluate_test=True, **settings)
    assert first["best_params"] == second["best_params"]
    for path, state in checkpoints.items():
        assert (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()) == state
    assert list(Path(second["study_dir"]).rglob("test_metrics.json"))


def test_batch_processes_three_datasets_and_saves_combined_summary(tmp_path):
    from forecast_lstm_benchmark import run_lstm_batch
    for dataset in ("synthetic", "moex", "metr_la"):
        make_prepared_panel(tmp_path / "data/processed" / dataset, dataset=dataset)
    result = run_lstm_batch(
        tmp_path, run_tag="protocol_test", n_trials=2, n_finalists=1,
        final_seeds=(0,), training=TRAINING, space=SPACE, sampler_seed=123,
        train_seed=0, n_startup_trials=2, evaluate_test=True,
    )
    assert len(result["summary"]) == 12
    assert set(result["summary"]["dataset"]) == {"synthetic", "moex", "metr_la"}
    assert result["status"]["status"].eq("completed").all()
    summary_path = Path(result["summary_dir"]) / "summary.csv"
    assert summary_path.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(summary_path), result["summary"], check_dtype=False)


def test_batch_records_one_failure_and_continues_to_later_dataset(tmp_path):
    from forecast_lstm_benchmark import run_lstm_batch
    # MOEX is deliberately absent between two valid datasets.
    for dataset in ("synthetic", "metr_la"):
        make_prepared_panel(tmp_path / "data/processed" / dataset, dataset=dataset)
    result = run_lstm_batch(
        tmp_path, run_tag="protocol_test", n_trials=1, n_finalists=1,
        final_seeds=(0,), training=TRAINING, space=SPACE, sampler_seed=123,
        train_seed=0, n_startup_trials=2, evaluate_test=False,
    )
    status = result["status"].set_index("dataset")
    assert status.loc["synthetic", "status"] == "completed"
    assert status.loc["moex", "status"] == "failed"
    assert "FileNotFoundError" in status.loc["moex", "error"]
    assert status.loc["metr_la", "status"] == "completed"
    assert set(result["summary"]["dataset"]) == {"synthetic", "metr_la"}
    errors = pd.read_csv(Path(result["summary_dir"]) / "errors.csv")
    assert errors["dataset"].tolist() == ["moex"]
