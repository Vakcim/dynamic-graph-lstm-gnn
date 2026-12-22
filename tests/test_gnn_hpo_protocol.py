"""Behavioral checks for matched, validation-selected LSTM-GNN experiments."""

import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast_data import ForecastData, load_data
import forecast_gnn_training as training


def prepared_fixture(root, dataset="synthetic", *, change=0):
    """Write a small real CSV contract, retaining missing inputs and targets."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    nodes = [f"node_{i}" for i in range(4)]
    history, n_rows = 6, 80
    times = np.arange(n_rows)
    values = rng.normal(0, 0.3, (n_rows, 4))
    values[:, 1] = values[:, 0] + rng.normal(0, 0.05, n_rows)
    values[[10, 52, 70], 2] = np.nan
    values[64:, 3] = np.nan
    labels = np.repeat(["train", "val", "test"], [48, 16, 16])
    raw = np.exp(values) if dataset == "moex" else values.copy()
    for split in ("train", "val", "test"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        selected = labels == split
        for name, array in (("series.csv", values), ("raw_values.csv", raw),
                            ("observed_mask.csv", np.isfinite(values).astype(np.uint8))):
            frame = pd.DataFrame(array[selected], columns=nodes)
            frame.insert(0, "time", times[selected])
            frame.to_csv(folder / name, index=False)
    pd.DataFrame({"time": times, "segment_id": 0, "split": labels}).to_csv(root / "calendar.csv", index=False)
    targets = np.arange(history, n_rows)
    pd.DataFrame({"origin_row": targets - 1, "target_row": targets,
                  "split": labels[targets], "kept": True, "reason": "kept"}).to_csv(root / "samples.csv", index=False)
    (root / "schema.json").write_text(json.dumps({
        "node_order": nodes, "history": history, "horizon": 1,
        "n_features": 1, "time_kind": "integer"}), encoding="utf-8")
    means = dict(zip(nodes, np.nanmean(values[:48], axis=0)))
    (root / "train_input_mean.json").write_text(json.dumps(means), encoding="utf-8")
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(root.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    (root / "manifest.json").write_text(json.dumps({
        "source_data_sha256": f"artificial-hpo-test-fixture-{change}", "file_sha256": hashes}), encoding="utf-8")
    return root


@pytest.fixture
def prepared(tmp_path):
    return load_data(prepared_fixture(tmp_path / "prepared"))


PARAMS = {
    "hidden_size": 4, "num_layers": 2, "dropout": 0.1,
    "learning_rate": 0.003, "weight_decay": 0.0001,
    "batch_size": 8, "top_k": 2,
}
TRAINING = {
    "max_epochs": 2, "min_epochs": 2, "patience": 5,
    "cpu_threads": 2, "device": "cpu",
}


def test_full_fit_uses_all_train_val_samples_with_matched_initialization(prepared, tmp_path, monkeypatch):
    original_dataset = ForecastData.dataset
    original_model = training._make_model
    created = []

    def forbid_test(self, split):
        assert split != "test", "Fitting and validation must not construct test samples"
        return original_dataset(self, split)

    def inspect_model(*args, **kwargs):
        model = original_model(*args, **kwargs)
        created.append(model)
        assert model.temporal.hidden_size == PARAMS["hidden_size"]
        assert model.temporal.num_layers == PARAMS["num_layers"]
        assert model.dropout.p == PARAMS["dropout"]
        assert model.top_k == PARAMS["top_k"]
        return model

    monkeypatch.setattr(ForecastData, "dataset", forbid_test)
    monkeypatch.setattr(training, "_make_model", inspect_model)
    reports = [training.fit_gnn(prepared, "synthetic", mode, PARAMS, tmp_path,
                                seed=7, training=TRAINING) for mode in training.MODES]
    assert all(report["status"] == "completed" for report in reports)
    assert len(created) == 4
    assert len({report["initial_parameter_sha256"] for report in reports}) == 1
    assert len({report["first_epoch_order_sha256"] for report in reports}) == 1
    assert len({report["parameters"] for report in reports}) == 1
    for report in reports:
        assert report["epochs_completed"] == 2
        assert report["params"]["num_layers"] == 2
        assert report["params"]["dropout"] == 0.1
        assert set(report["metrics"]) == {"val"}
        assert report["metrics"]["val"]["n_origins"] == 16
        assert report["metrics"]["val"]["n_observed"] == 63
        assert np.isfinite(report["metrics"]["val"]["mae"])
        output = Path(report["output_dir"])
        assert (output / "best_model.pt").is_file()
        assert len(pd.read_csv(output / "history.csv")) == 2
        assert not list(output.glob("test_*"))
        with np.load(output / "val_predictions.npz") as saved:
            assert saved["prediction_feature"].shape == (16, 4)
            assert int(saved["mask"].sum()) == 63
            assert saved["target_row"].tolist() == list(range(48, 64))
            assert np.isnan(saved["target_raw"][~saved["mask"]]).all()
            assert np.isfinite(saved["prediction_feature"]).all()


def test_cached_complete_fit_is_verified_and_does_not_train_again(prepared, tmp_path, monkeypatch):
    report = training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path, training=TRAINING)

    def no_training(*args, **kwargs):
        raise AssertionError("A verified completed run must not run Adam again")

    monkeypatch.setattr(torch.optim.Adam, "step", no_training)
    reused = training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path, training=TRAINING)
    assert reused["run_id"] == report["run_id"]
    output = Path(report["output_dir"])
    (output / "history.csv").write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path, training=TRAINING)


def test_epoch_boundary_resume_matches_uninterrupted_training(prepared, tmp_path, monkeypatch):
    controls = {**TRAINING, "max_epochs": 3, "min_epochs": 3}
    whole = training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path / "whole",
                             seed=19, training=controls)
    original_commit = training._commit_epoch
    interrupted = {"done": False}

    def stop_after_epoch(output, report, state):
        original_commit(output, report, state)
        if state["epoch"] == 1 and not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt("controlled epoch-boundary test")

    monkeypatch.setattr(training, "_commit_epoch", stop_after_epoch)
    with pytest.raises(KeyboardInterrupt):
        training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path / "resume",
                          seed=19, training=controls)
    monkeypatch.setattr(training, "_commit_epoch", original_commit)
    resumed = training.fit_gnn(prepared, "synthetic", "M3", PARAMS, tmp_path / "resume",
                               seed=19, training=controls)
    assert resumed["epochs_completed"] == whole["epochs_completed"] == 3
    assert resumed["best_epoch"] == whole["best_epoch"]
    assert resumed["first_epoch_order_sha256"] == whole["first_epoch_order_sha256"]
    assert resumed["metrics"]["val"] == whole["metrics"]["val"]
    with np.load(Path(whole["output_dir"]) / "val_predictions.npz") as first, \
            np.load(Path(resumed["output_dir"]) / "val_predictions.npz") as second:
        assert np.array_equal(first["prediction_feature"], second["prediction_feature"])


def test_changed_training_budget_and_data_provenance_get_new_run_id(prepared, tmp_path):
    first = training.fit_gnn(prepared, "synthetic", "M1", PARAMS, tmp_path / "runs", training=TRAINING)
    more = training.fit_gnn(prepared, "synthetic", "M1", PARAMS, tmp_path / "runs",
                            training={**TRAINING, "max_epochs": 3})
    assert more["run_id"] != first["run_id"]
    modified = load_data(prepared_fixture(tmp_path / "modified", change=1))
    changed = training.fit_gnn(modified, "synthetic", "M1", PARAMS, tmp_path / "runs", training=TRAINING)
    assert changed["run_id"] not in {first["run_id"], more["run_id"]}


def test_moex_validation_and_selected_test_use_raw_positive_variance(tmp_path):
    data = load_data(prepared_fixture(tmp_path / "moex", "moex"))
    report = training.fit_gnn(data, "moex", "M2", PARAMS, tmp_path / "runs", training=TRAINING)
    assert report["primary_metric"] == "qlike"
    assert "test" not in report["metrics"]
    final = training.evaluate_selected(data, report, split="test")
    assert final["metrics"]["test"]["n_origins"] == 16
    assert final["metrics"]["test"]["n_observed"] == 47
    output = Path(final["output_dir"])
    with np.load(output / "test_predictions.npz") as saved:
        assert np.all(saved["prediction_raw"] > 0)
        assert np.allclose(saved["prediction_raw"], np.exp(saved["prediction_feature"]))
        observed = saved["mask"]
        expected = np.mean(saved["prediction_feature"][observed] +
                           saved["target_raw"][observed] / saved["prediction_raw"][observed])
        assert final["metrics"]["test"]["qlike"] == pytest.approx(expected)
        assert saved["target_row"].tolist() == list(range(64, 80))


def test_persistence_uses_the_same_target_dates_and_masks_without_training(prepared, tmp_path, monkeypatch):
    def no_training(*args, **kwargs):
        raise AssertionError("Persistence must not optimize any neural parameters")

    monkeypatch.setattr(torch.optim.Adam, "step", no_training)
    report = training.fit_persistence(prepared, "synthetic", tmp_path, training=TRAINING)
    assert report["parameters"] == 0
    assert set(report["metrics"]) == {"val"}
    report = training.evaluate_selected(prepared, report, split="test")
    assert report["metrics"]["test"]["n_observed"] == 47
    with np.load(Path(report["output_dir"]) / "test_predictions.npz") as saved:
        expected = np.stack([prepared.inverse_target(prepared.input_window(int(row) - 1)[0][-1, :, 0])
                             for row in saved["target_row"]])
        assert np.allclose(saved["prediction_feature"], expected, rtol=0, atol=1e-7)
        assert saved["target_row"].tolist() == list(range(64, 80))


@pytest.mark.parametrize("params", [{"hidden_size": 0}, {"batch_size": True},
                                    {"dropout": 1}, {"learning_rate": 0},
                                    {"top_k": -1}, {"extra": 1}])
def test_invalid_hyperparameters_are_rejected(params):
    with pytest.raises(ValueError):
        training.normalize_parameters({**PARAMS, **params})


SPACE = {
    "hidden_size": [4], "num_layers": [1], "dropout": [0.1],
    "learning_rate": {"low": 0.001, "high": 0.004, "log": True},
    "weight_decay": [0.0], "batch_size": [8], "top_k": [1, 2],
}
ONE_EPOCH = {**TRAINING, "max_epochs": 1, "min_epochs": 1}


def test_search_and_multiseed_selection_never_evaluate_test(prepared, tmp_path, monkeypatch):
    import forecast_gnn_search as search
    original = ForecastData.dataset

    def forbid_test(self, split):
        assert split != "test", "Hyperparameter selection must not request test samples"
        return original(self, split)

    monkeypatch.setattr(ForecastData, "dataset", forbid_test)
    study = search.GNNStudy(prepared, "synthetic", tmp_path, space=SPACE,
                            training=ONE_EPOCH, startup_trials=2)
    report = study.search(n_trials=3)
    assert report["completed_trials"] == 3
    assert report["test_evaluated"] is False
    selection = study.select_finalists(top_k=2, seeds=(0, 1, 2))
    assert selection["status"] == "selected"
    assert selection["test_used_for_selection"] is False
    assert selection["weights_ensembled"] is False
    assert selection["refit_train_plus_val"] is False
    assert len(selection["selected_runs"]) == 12
    assert {item["mode"] for item in selection["selected_runs"]} == set(training.MODES)
    assert {item["seed"] for item in selection["selected_runs"]} == {0, 1, 2}
    assert all(item["params"] == selection["params"] for item in selection["selected_runs"])
    assert {item["config_id"] for item in selection["selected_runs"]} == {selection["config_id"]}
    for candidate in selection["candidates"]:
        runs = [item for item in selection["candidate_runs"] if item["params"] == candidate["params"]]
        assert len(runs) == 12
        assert candidate["mean_val_score"] == pytest.approx(np.mean([
            item["metrics"]["val"]["mae"] for item in runs]))
        assert {item["config_id"] for item in runs} == {candidate["config_id"]}
        assert all(set(item["metrics"]) == {"val"} for item in runs)
    best = min(selection["candidates"], key=lambda item: (item["mean_val_score"], item["trial_number"]))
    assert selection["params"] == best["params"]
    assert (Path(selection["output_dir"]) / "selection.json").is_file()
    assert not list(Path(tmp_path).rglob("test_predictions.npz"))
    before = len(study.study.trials)
    study.search(n_trials=3)
    assert len(study.study.trials) == before


def test_interrupted_tpe_resume_matches_uninterrupted_proposals(prepared, tmp_path, monkeypatch):
    import forecast_gnn_search as search
    whole = search.GNNStudy(prepared, "synthetic", tmp_path / "whole", space=SPACE,
                            training=ONE_EPOCH, seed=41, startup_trials=2)
    whole.search(n_trials=4)
    partial = search.GNNStudy(prepared, "synthetic", tmp_path / "resume", space=SPACE,
                              training=ONE_EPOCH, seed=41, startup_trials=2)
    original = search.fit_gnn
    interrupted = {"done": False}

    def stop_after_first_fit(*args, **kwargs):
        result = original(*args, **kwargs)
        if not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt("controlled partial-trial interruption")
        return result

    monkeypatch.setattr(search, "fit_gnn", stop_after_first_fit)
    with pytest.raises(KeyboardInterrupt):
        partial.search(n_trials=4)
    monkeypatch.setattr(search, "fit_gnn", original)
    resumed = search.GNNStudy(prepared, "synthetic", tmp_path / "resume", space=SPACE,
                              training=ONE_EPOCH, seed=41, startup_trials=2)
    resumed.search(n_trials=2)
    extended = search.GNNStudy(prepared, "synthetic", tmp_path / "resume", space=SPACE,
                               training=ONE_EPOCH, seed=41, startup_trials=2)
    extended.search(n_trials=4)
    assert extended.study_id == resumed.study_id
    first = [(item.params, item.value, item.state.name) for item in whole.study.trials]
    second = [(item.params, item.value, item.state.name) for item in extended.study.trials]
    assert first == second


def test_selection_publish_interruption_recovers_without_retraining(prepared, tmp_path, monkeypatch):
    import forecast_gnn_search as search
    study = search.GNNStudy(prepared, "synthetic", tmp_path, space=SPACE,
                            training=ONE_EPOCH, startup_trials=2)
    study.search(n_trials=2)
    original_replace = Path.replace
    intercepted = []

    def interrupt_publish(path, destination):
        if path.name == "selection.pending.json" and Path(destination).name == "selection.json":
            assert (path.parent / "selection_sha256.txt").is_file()
            assert not Path(destination).exists()
            intercepted.append(path.parent)
            raise KeyboardInterrupt("controlled selection publication interruption")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", interrupt_publish)
    with pytest.raises(KeyboardInterrupt):
        study.select_finalists(top_k=2, seeds=(0,))
    assert len(intercepted) == 1
    monkeypatch.setattr(Path, "replace", original_replace)

    def forbid_retraining(*args, **kwargs):
        raise AssertionError("Selection recovery must reuse completed fits")

    monkeypatch.setattr(torch.optim.Adam, "step", forbid_retraining)
    selected = study.select_finalists(top_k=2, seeds=(0,))
    output = Path(selected["output_dir"])
    assert selected["status"] == "selected"
    assert (output / "selection_sha256.txt").read_text().strip() == hashlib.sha256(
        (output / "selection.json").read_bytes()).hexdigest()
    assert not (output / "selection.pending.json").exists()


def test_failed_trial_is_logged_and_excluded_from_finalists(prepared, tmp_path, monkeypatch):
    import forecast_gnn_search as search
    original = search.fit_gnn
    failed_params = []

    def fail_one_candidate(data, dataset_name, mode, params, *args, **kwargs):
        if not failed_params:
            failed_params.append(copy.deepcopy(params))
            raise FloatingPointError("controlled invalid candidate")
        return original(data, dataset_name, mode, params, *args, **kwargs)

    monkeypatch.setattr(search, "fit_gnn", fail_one_candidate)
    study = search.GNNStudy(prepared, "synthetic", tmp_path, space=SPACE,
                            training=ONE_EPOCH, startup_trials=2)
    report = study.search(n_trials=3)
    assert report["terminal_trials"] == 3
    assert report["completed_trials"] == 2
    table = pd.read_csv(report["trials_csv"])
    assert table.state.tolist().count("FAIL") == 1
    assert table.loc[table.state.eq("FAIL"), "error"].str.contains("controlled invalid candidate").all()
    selection = study.select_finalists(top_k=2, seeds=(0,))
    assert all(item["params"] != failed_params[0] for item in selection["candidates"])
    assert selection["params"] != failed_params[0]


def test_selection_uses_all_modes_and_seeds_instead_of_best_dynamic_or_seed(prepared, tmp_path, monkeypatch):
    import forecast_gnn_search as search
    space = {**SPACE, "learning_rate": [0.001, 0.003]}
    study = search.GNNStudy(prepared, "synthetic", tmp_path, space=space,
                            training=ONE_EPOCH, startup_trials=2)
    first = training.normalize_parameters({key: value[0] for key, value in space.items()})
    second = {**first, "learning_rate": 0.003}
    study.study.enqueue_trial(first)
    study.study.enqueue_trial(second)

    def artificial_scores(data, dataset_name, mode, params, results_root, *, seed, training, run_tag):
        if params["learning_rate"] == 0.001:
            score = (0.0 if mode == "M3" else 2.0) if seed == 0 else 8.0
        else:
            score = 3.0
        config_id = hashlib.sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]
        return {"mode": mode, "seed": seed, "params": params, "config_id": config_id,
                "metrics": {"val": {"mae": score}}, "hit_epoch_cap": False,
                "fit_seconds": 0.0, "initial_parameter_sha256": f"initial-{seed}",
                "first_epoch_order_sha256": f"order-{seed}",
                "output_dir": str(tmp_path / "artificial" / config_id / mode / str(seed))}

    monkeypatch.setattr(search, "fit_gnn", artificial_scores)
    study.search(n_trials=2)
    assert study.study.best_trial.params["learning_rate"] == 0.001
    selection = study.select_finalists(top_k=2, seeds=(0, 1))
    assert selection["params"]["learning_rate"] == 0.003
    scores = {item["params"]["learning_rate"]: item["mean_val_score"] for item in selection["candidates"]}
    assert scores == {0.001: 4.75, 0.003: 3.0}


def test_batch_locks_selection_before_test_continues_after_failure_and_reuses_fits(tmp_path, monkeypatch):
    import forecast_gnn_benchmark as benchmark
    root = tmp_path / "project"
    prepared_fixture(root / "data" / "processed" / "moex", "moex")
    results = root / "results"
    original = benchmark.evaluate_selected
    checks = []

    def check_locked(data, report, *, split):
        receipts = list((results / "summaries" / "gnn_hpo").glob("*/moex_selection_lock.json"))
        assert receipts, "The validation selection must be persisted before test evaluation"
        receipt = json.loads(receipts[-1].read_text())
        selection_path = Path(receipt["selection_file"])
        assert selection_path.is_file()
        assert hashlib.sha256(selection_path.read_bytes()).hexdigest() == receipt["selection_sha256"]
        checks.append((report["mode"], split))
        return original(data, report, split=split)

    monkeypatch.setattr(benchmark, "evaluate_selected", check_locked)
    plans = {name: {"n_trials": 2, "training": ONE_EPOCH, "space": SPACE}
             for name in ("synthetic", "moex")}
    kwargs = {"datasets": ("synthetic", "moex"), "results_root": results,
              "plans": plans, "seeds": (0, 1), "top_k": 1,
              "startup_trials": 1, "evaluate_test": True}
    first = benchmark.run_gnn_benchmark_batch(root, **kwargs)
    assert first["status"].status.tolist() == ["failed", "completed"]
    assert len(first["summary"]) == 18
    assert len(first["aggregate"]) == 10
    assert len(first["paired_differences"]) == 16
    assert len(checks) == 9
    assert first["summary"].groupby("split")["evaluation_fingerprint_sha256"].nunique().eq(1).all()
    for row in first["paired_differences"].itertuples():
        assert row.difference == pytest.approx(row.candidate_score - row.reference_score)

    def no_training(*args, **kwargs):
        raise AssertionError("Repeating the batch must reuse trained checkpoints")

    monkeypatch.setattr(torch.optim.Adam, "step", no_training)
    second = benchmark.run_gnn_benchmark_batch(root, **kwargs)
    assert second["status"].status.tolist() == ["failed", "completed"]
    assert second["summary_dir"] != first["summary_dir"]
    columns = ["dataset", "mode", "seed", "split", "primary_score"]
    pd.testing.assert_frame_equal(first["summary"][columns], second["summary"][columns])
    persisted = pd.read_csv(second["summary_dir"] / "status.csv")
    assert persisted.status.tolist() == ["failed", "completed"]
