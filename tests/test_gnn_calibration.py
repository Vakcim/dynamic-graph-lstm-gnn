"""Behavioral checks for the short, train/validation-only GNN calibration."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import forecast_gnn_calibration as calibration
from forecast_data import ForecastData, ForecastDataset, load_data
from forecast_models import build_adjacency


def _prepared_fixture(root):
    """Write the actual prepared-CSV contract, including a few missing inputs."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    nodes = [f"node_{i}" for i in range(4)]
    history = 8
    time = np.arange(96)
    values = rng.normal(0, 0.3, (96, 4))
    values[:, 1] = values[:, 0] + rng.normal(0, 0.05, 96)
    values[[10, 72], 2] = np.nan
    labels = np.repeat(["train", "val", "test"], [64, 16, 16])
    for split in ("train", "val", "test"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        selected = labels == split
        for name, array in (("series.csv", values), ("raw_values.csv", np.exp(values)),
                            ("observed_mask.csv", np.isfinite(values).astype(np.uint8))):
            frame = pd.DataFrame(array[selected], columns=nodes)
            frame.insert(0, "time", time[selected])
            frame.to_csv(folder / name, index=False)
    pd.DataFrame({"time": time, "segment_id": 0, "split": labels}).to_csv(root / "calendar.csv", index=False)
    targets = np.arange(history, len(time))
    pd.DataFrame({"origin_row": targets - 1, "target_row": targets,
                  "split": labels[targets], "kept": True, "reason": "kept"}).to_csv(root / "samples.csv", index=False)
    (root / "schema.json").write_text(json.dumps({
        "node_order": nodes, "history": history, "horizon": 1,
        "n_features": 1, "time_kind": "integer"}), encoding="utf-8")
    (root / "train_input_mean.json").write_text(json.dumps(dict(zip(nodes, np.nanmean(values[:64], axis=0)))), encoding="utf-8")
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(root.rglob("*")) if path.is_file()}
    (root / "manifest.json").write_text(json.dumps({
        "source_data_sha256": "artificial-test-fixture", "file_sha256": hashes}), encoding="utf-8")
    return root


@pytest.fixture
def prepared(tmp_path):
    return load_data(_prepared_fixture(tmp_path / "prepared"))


SMALL = {"hidden_size": 4, "num_layers": 2, "dropout": 0.1,
         "batch_size": 8, "top_k": 2, "cpu_threads": 2}


def test_identical_neural_initialization_and_no_neighbors_means_no_cross_node_input(prepared):
    models = {mode: calibration.make_gnn_variant(prepared, mode, SMALL, seed=7)
              for mode in calibration.MODES}
    reference = dict(models["M0"].named_parameters())
    for model in models.values():
        assert model.temporal.num_layers == 2
        assert model.dropout.p == 0.1
        assert all(torch.equal(value, reference[name]) for name, value in model.named_parameters())
    x = torch.from_numpy(prepared.input_window(40)[0]).unsqueeze(0)
    changed = x.clone()
    changed[:, :, 1:, :] = 100 * changed[:, :, 1:, :] + 25
    model = models["M0"].eval()
    with torch.no_grad():
        assert torch.equal(model(x)[:, 0], model(changed)[:, 0])
    assert torch.count_nonzero(model.graph_adjacency(x)) == 0


def test_graph_modes_freeze_or_update_the_declared_components(prepared):
    generator = torch.Generator().manual_seed(33)
    u, v, w = torch.randn(3, 32, generator=generator)
    first = torch.stack((u, u + 0.1 * v, v, w), dim=1)[None, ..., None]
    second = first[:, :, [0, 2, 1, 3], :].clone()
    initial = build_adjacency(first, top_k=2)[0]
    matrices = {}
    for mode in calibration.MODES:
        model = calibration.make_gnn_variant(prepared, mode, SMALL, static_adjacency=initial)
        matrices[mode] = (model.graph_adjacency(first), model.graph_adjacency(second))
    assert torch.equal(*matrices["M1"])
    fixed_weights_before, fixed_weights_after = matrices["M2"]
    assert not torch.allclose(fixed_weights_before, fixed_weights_after)
    assert not fixed_weights_after.masked_select((initial == 0)[None]).any()
    assert not torch.equal(matrices["M3"][0] > 0, matrices["M3"][1] > 0)
    for pair in matrices.values():
        for adjacency in pair:
            assert not adjacency.diagonal(dim1=-2, dim2=-1).any()
            sums = adjacency.sum(-1)
            assert torch.allclose(sums, (sums > 0).to(sums.dtype))


def test_prefixes_match_across_modes_and_never_request_test(prepared, tmp_path, monkeypatch):
    current = {"mode": None}
    accessed = {mode: [] for mode in calibration.MODES}
    original_model = calibration.make_gnn_variant
    original_dataset = ForecastData.dataset
    original_item = ForecastDataset.__getitem__

    def create(*args, **kwargs):
        current["mode"] = args[1]
        return original_model(*args, **kwargs)

    def dataset(self, split):
        assert split != "test", "Calibration must not construct a test dataset"
        return original_dataset(self, split)

    def item(self, index):
        value = original_item(self, index)
        accessed[current["mode"]].append((self.split, int(value["target_row"])))
        return value

    monkeypatch.setattr(calibration, "make_gnn_variant", create)
    monkeypatch.setattr(ForecastData, "dataset", dataset)
    monkeypatch.setattr(ForecastDataset, "__getitem__", item)
    result = calibration.calibrate_gnn_dataset(
        prepared, "synthetic", tmp_path, config=SMALL, seed=5,
        warmup_batches=1, measured_batches=2, val_batches=1)
    summary = result["summary"]
    assert result["dataset_status"] == "completed"
    assert summary.initial_parameter_sha256.nunique() == 1
    assert all(accessed[mode] == accessed["M0"] for mode in calibration.MODES)
    assert len(accessed["M0"]) == 32
    assert {split for split, _ in accessed["M0"]} == {"train", "val"}
    assert np.isfinite(summary.train_prefix_normalized_mse).all()
    assert np.isfinite(summary.val_prefix_normalized_mse).all()
    assert np.allclose(summary.estimated_train_epoch_seconds,
                       summary.train_step_median_seconds * summary.train_batches_per_epoch)
    output = result["output_dir"]
    protocol = json.loads((output / "calibration_protocol.json").read_text())
    assert protocol["test_evaluated"] is False
    assert protocol["weights_saved"] is False
    assert not list(output.rglob("*.pt"))
    assert not list(output.rglob("*.pth"))
    for mode in calibration.MODES:
        steps = pd.read_csv(output / f"{mode}_steps.csv")
        assert steps.phase.tolist() == ["warmup", "measured", "measured", "val_prefix"]
        assert np.allclose(steps.total_seconds, steps.data_seconds + steps.compute_seconds)
        assert (steps.graph_seconds <= steps.compute_seconds).all()


def test_batch_runs_all_three_and_keeps_progress_after_a_dataset_failure(tmp_path):
    root = tmp_path / "project"
    for name in ("synthetic", "moex", "metr_la"):
        _prepared_fixture(root / "data" / "processed" / name)
    kwargs = dict(config=SMALL, warmup_batches=0, measured_batches=1, val_batches=1)
    first = calibration.run_gnn_calibration_batch(root, **kwargs)
    assert first["status"].status.tolist() == ["completed"] * 3
    assert len(first["summary"]) == 12
    assert (first["summary_dir"] / "summary.csv").is_file()
    (root / "data" / "processed" / "synthetic" / "manifest.json").unlink()
    second = calibration.run_gnn_calibration_batch(root, datasets=("synthetic", "moex"), **kwargs)
    assert second["status"].status.tolist() == ["failed", "completed"]
    assert len(second["summary"]) == 4
    saved = pd.read_csv(second["summary_dir"] / "status.csv")
    assert saved.status.tolist() == ["failed", "completed"]
    assert first["summary_dir"] != second["summary_dir"]


@pytest.mark.parametrize("settings", [{"hidden_size": 0}, {"batch_size": True},
                                     {"dropout": 1}, {"learning_rate": 0},
                                     {"top_k": -1}, {"unexpected": 1}])
def test_invalid_model_configuration_is_rejected(prepared, settings):
    with pytest.raises(ValueError):
        calibration.make_gnn_variant(prepared, "M0", settings)
