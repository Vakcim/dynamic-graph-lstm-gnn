"""Short CPU calibration of four matched LSTM-GNN modes, without test scoring.

The small batch prefix estimates computational cost and checks finite gradients.
Its normalized MSE is a numerical diagnostic, not a forecasting benchmark.
Models are discarded; no trained weights or candidate selection are exported.
"""

from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import threading
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from forecast_data import load_data
from forecast_experiment import fixed_graph, seed_everything
from forecast_models import LSTMGNN


MODES = ("M0", "M1", "M2", "M3")
DEFAULT_CONFIG = {
    "hidden_size": 16, "num_layers": 1, "dropout": 0.0, "top_k": 3,
    "batch_size": 16, "learning_rate": 0.001, "weight_decay": 0.0001,
    "gradient_clip": 1.0, "cpu_threads": 2,
}


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _config(config):
    result = dict(DEFAULT_CONFIG)
    if config is not None:
        if set(config) - set(result):
            raise ValueError("Unknown calibration settings: " + str(set(config) - set(result)))
        result.update(config)
    for name in ("hidden_size", "num_layers", "batch_size", "cpu_threads", "top_k"):
        result[name] = _integer(result[name], name, 0 if name == "top_k" else 1)
    for name in ("dropout", "learning_rate", "weight_decay", "gradient_clip"):
        value = float(result[name])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Expected a finite nonnegative value: " + name)
        result[name] = value
    if result["dropout"] >= 1 or result["learning_rate"] == 0 or result["gradient_clip"] == 0:
        raise ValueError("Require dropout < 1 and positive learning_rate/gradient_clip")
    return result


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _parameter_sha(model):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _csv(path, rows):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


class _ProcessRSS:
    """Sample process RSS; allocator caches and the loaded panel are included."""

    def __init__(self):
        self.baseline = self._read()
        self.peak = self.baseline
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    @staticmethod
    def _read():
        try:
            match = re.search(r"^VmRSS:\s+(\d+)\s+kB", Path("/proc/self/status").read_text(), re.MULTILINE)
            return int(match.group(1)) * 1024 if match else None
        except OSError:
            return None

    def _sample(self):
        while not self.stop_event.wait(0.02):
            value = self._read()
            if value is not None:
                self.peak = max(value, self.peak or value)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        value = self._read()
        if value is not None:
            self.peak = max(value, self.peak or value)
        self.stop_event.set()
        self.thread.join()


def make_gnn_variant(data, mode, config=None, seed=0, device="cpu", static_adjacency=None):
    """Create one mode with the same neural architecture and seeded parameters.

    M0 disables neighbor messages; M1 freezes graph weights and support; M2
    refreshes weights inside the fixed allowed support; M3 rebuilds top-k.
    A fixed-graph buffer is not part of the learned-parameter fingerprint.
    """
    if mode not in MODES:
        raise ValueError("mode must be M0, M1, M2 or M3")
    if str(device) != "cpu":
        raise ValueError("This calibration intentionally supports CPU only")
    settings = _config(config)
    seed = _integer(seed, "seed", 0)
    seed_everything(seed, settings["cpu_threads"])
    if static_adjacency is None:
        static_adjacency, _ = fixed_graph(data, settings["top_k"])
    static_adjacency = torch.as_tensor(static_adjacency, dtype=torch.float32)
    adjacency = torch.zeros_like(static_adjacency) if mode == "M0" else static_adjacency
    graph_mode = {"M0": "static", "M1": "static", "M2": "fixed_edges_dynamic_weights", "M3": "dynamic"}[mode]
    return LSTMGNN(
        len(data.nodes), hidden=settings["hidden_size"], layers=settings["num_layers"],
        dropout=settings["dropout"], top_k=settings["top_k"],
        graph_mode=graph_mode, static_adjacency=adjacency,
    ).to(torch.device("cpu"))


def _measure_mode(data, mode, settings, seed, adjacency, warmup_batches, measured_batches, val_batches):
    model = optimizer = None
    original_graph = None
    steps = []
    graph_times = []
    train_order = hashlib.sha256()
    started = time.perf_counter()
    with _ProcessRSS() as memory:
        try:
            model = make_gnn_variant(data, mode, settings, seed, static_adjacency=adjacency)
            initial_sha = _parameter_sha(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
            generator = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(data.dataset("train"), batch_size=settings["batch_size"],
                                      shuffle=True, drop_last=False, num_workers=0, generator=generator)
            val_loader = DataLoader(data.dataset("val"), batch_size=settings["batch_size"],
                                    shuffle=False, drop_last=False, num_workers=0)
            if len(train_loader) < warmup_batches + measured_batches or len(val_loader) < val_batches:
                raise ValueError("Not enough batches for the declared prefix; reduce the calibration counts or batch size")

            original_graph = model.graph_adjacency

            def timed_graph(x):
                graph_started = time.perf_counter()
                value = original_graph(x)
                graph_times.append(time.perf_counter() - graph_started)
                return value

            model.graph_adjacency = timed_graph
            measured_loss, measured_count = 0.0, 0
            model.train()
            iterator = iter(train_loader)
            for index in range(warmup_batches + measured_batches):
                step_started = time.perf_counter()
                batch = next(iterator)
                loaded = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                predicted = model(batch["X"])
                mask = batch["y_mask"]
                if not torch.isfinite(predicted).all() or not int(mask.sum()):
                    raise FloatingPointError("Invalid prediction or empty training target mask")
                squared = (predicted - batch["y_norm"]).square().masked_select(mask).sum()
                loss = squared / mask.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite calibration loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                finished = time.perf_counter()
                phase = "warmup" if index < warmup_batches else "measured"
                count = int(mask.sum())
                train_order.update(batch["target_row"].numpy().tobytes())
                steps.append({"phase": phase, "batch_index": index, "n_examples": len(predicted),
                              "n_observed": count, "normalized_mse": float(loss.detach()),
                              "data_seconds": loaded - step_started, "compute_seconds": finished - loaded,
                              "total_seconds": finished - step_started, "graph_seconds": graph_times[-1],
                              "gradient_norm_before_clip": float(norm)})
                if phase == "measured":
                    measured_loss += float(squared.detach())
                    measured_count += count
            model.eval()
            val_loss, val_count = 0.0, 0
            iterator = iter(val_loader)
            with torch.no_grad():
                for index in range(val_batches):
                    step_started = time.perf_counter()
                    batch = next(iterator)
                    loaded = time.perf_counter()
                    predicted = model(batch["X"])
                    mask = batch["y_mask"]
                    if not torch.isfinite(predicted).all() or not int(mask.sum()):
                        raise FloatingPointError("Invalid validation prefix prediction/mask")
                    squared = (predicted - batch["y_norm"]).square().masked_select(mask).sum()
                    finished = time.perf_counter()
                    count = int(mask.sum())
                    val_loss += float(squared)
                    val_count += count
                    steps.append({"phase": "val_prefix", "batch_index": index, "n_examples": len(predicted),
                                  "n_observed": count, "normalized_mse": float(squared) / count,
                                  "data_seconds": loaded - step_started, "compute_seconds": finished - loaded,
                                  "total_seconds": finished - step_started, "graph_seconds": graph_times[-1],
                                  "gradient_norm_before_clip": None})
            if not math.isfinite(val_loss):
                raise FloatingPointError("Nonfinite validation prefix loss")
            measured = [row for row in steps if row["phase"] == "measured"]
            values = np.asarray([row["total_seconds"] for row in measured])
            result = {
                "status": "completed", "error": "", "mode": mode, "seed": seed,
                "initial_parameter_sha256": initial_sha,
                "train_prefix_order_sha256": train_order.hexdigest(),
                "parameters": sum(value.numel() for value in model.parameters() if value.requires_grad),
                "train_samples": len(data.dataset("train")), "train_batches_per_epoch": len(train_loader),
                "warmup_batches": warmup_batches, "measured_batches": measured_batches, "val_batches": val_batches,
                "train_step_median_seconds": float(np.median(values)),
                "train_step_p90_seconds": float(np.quantile(values, 0.9)),
                "train_data_median_seconds": float(np.median([row["data_seconds"] for row in measured])),
                "train_compute_median_seconds": float(np.median([row["compute_seconds"] for row in measured])),
                "train_graph_median_seconds": float(np.median([row["graph_seconds"] for row in measured])),
                "estimated_train_epoch_seconds": float(np.median(values)) * len(train_loader),
                "train_prefix_observed_targets": measured_count,
                "train_prefix_normalized_mse": measured_loss / measured_count,
                "val_prefix_observed_targets": val_count, "val_prefix_normalized_mse": val_loss / val_count,
            }
        finally:
            if model is not None and "graph_adjacency" in model.__dict__:
                del model.graph_adjacency
            original_graph = None
            del optimizer, model
            gc.collect()
    result.update(wall_seconds=time.perf_counter() - started,
                  process_rss_baseline_bytes=memory.baseline, process_rss_peak_bytes=memory.peak,
                  process_rss_increase_bytes=max(0, memory.peak - memory.baseline)
                  if memory.peak is not None and memory.baseline is not None else None)
    return result, steps


def calibrate_gnn_dataset(data, dataset_name, results_root, *, config=None, seed=0,
                          warmup_batches=2, measured_batches=8, val_batches=3):
    """Measure four freshly initialized modes using only train/val prefixes."""
    if dataset_name not in ("synthetic", "moex", "metr_la"):
        raise ValueError("Unknown dataset")
    settings = _config(config)
    seed = _integer(seed, "seed", 0)
    warmup_batches = _integer(warmup_batches, "warmup_batches", 0)
    measured_batches = _integer(measured_batches, "measured_batches")
    val_batches = _integer(val_batches, "val_batches")
    output = Path(results_root).resolve() / "gnn_calibration" / _stamp() / dataset_name
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    adjacency, graph_info = fixed_graph(data, settings["top_k"])
    protocol = {
        "purpose": "short-prefix computational calibration; not a forecasting benchmark",
        "dataset": dataset_name, "config": settings, "seed": seed,
        "warmup_batches": warmup_batches, "measured_batches": measured_batches, "val_batches": val_batches,
        "data": data.provenance, "fixed_graph": graph_info,
        "code_sha256": {name: _sha_file(source / name) for name in (
            "forecast_data.py", "forecast_models.py", "forecast_metrics.py", "forecast_experiment.py", "forecast_gnn_calibration.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": str(torch.__version__)},
        "test_evaluated": False, "weights_saved": False,
        "timing": "train step includes batch loading and forward/backward/Adam; graph wrapper is included",
        "epoch_estimate": "median measured training step times number of training batches; excludes full validation/checkpoints",
        "memory": "sampled process RSS every 20 ms, including loaded panel and allocator caches; not isolated model peak RAM",
    }
    _json(output / "calibration_protocol.json", protocol)
    reports = [{"dataset": dataset_name, "mode": mode, "status": "pending", "error": ""} for mode in MODES]
    _csv(output / "summary.csv", reports)
    try:
        for item in reports:
            item["status"] = "running"
            _csv(output / "summary.csv", reports)
            try:
                print(f"Calibrating {dataset_name} {item['mode']}: prefixes only, no test", flush=True)
                report, steps = _measure_mode(data, item["mode"], settings, seed, adjacency,
                                              warmup_batches, measured_batches, val_batches)
                item.update(report)
                _csv(output / f"{item['mode']}_steps.csv", steps)
            except KeyboardInterrupt:
                item.update(status="interrupted", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                _json(output / f"{item['mode']}.json", item)
                _csv(output / "summary.csv", reports)
    finally:
        _csv(output / "summary.csv", reports)
    completed = [item for item in reports if item["status"] == "completed"]
    if len({item["initial_parameter_sha256"] for item in completed}) > 1:
        raise RuntimeError("The four modes did not share the same initial neural parameters")
    if len({item["train_prefix_order_sha256"] for item in completed}) > 1:
        raise RuntimeError("The four modes did not consume the same training rows in the same order")
    status = pd.DataFrame(reports)[["dataset", "mode", "status", "error"]]
    return {"dataset": dataset_name, "dataset_status": "completed" if len(completed) == 4 else "failed",
            "status": status, "summary": pd.DataFrame(reports), "output_dir": output}


def run_gnn_calibration_batch(project_root, *, datasets=("synthetic", "moex", "metr_la"),
                              results_root=None, config=None, seed=0, warmup_batches=2,
                              measured_batches=8, val_batches=3):
    """Run one loaded dataset at a time and persist batch progress after failures."""
    project_root = Path(project_root).resolve()
    datasets = tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or any(name not in ("synthetic", "moex", "metr_la") for name in datasets):
        raise ValueError("Choose distinct known datasets")
    settings = _config(config)
    seed = _integer(seed, "seed", 0)
    warmup_batches = _integer(warmup_batches, "warmup_batches", 0)
    measured_batches = _integer(measured_batches, "measured_batches")
    val_batches = _integer(val_batches, "val_batches")
    results_root = Path(results_root).resolve() if results_root is not None else project_root / "results"
    output = results_root / "summaries" / "gnn_calibration" / _stamp()
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "request.json", {"datasets": list(datasets), "config": settings, "seed": seed,
          "warmup_batches": warmup_batches, "measured_batches": measured_batches, "val_batches": val_batches,
          "purpose": "calibration only; no HPO, no test evaluation, no saved trained weights"})
    states = [{"dataset": name, "status": "pending", "error": "", "output_dir": ""} for name in datasets]
    results, parts = [], []

    def save():
        _csv(output / "status.csv", states)
        _csv(output / "summary.csv", pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["dataset", "mode", "status"]))

    save()
    try:
        for item in states:
            data = None
            item["status"] = "running"
            save()
            try:
                data = load_data(project_root / "data" / "processed" / item["dataset"], verify_hashes=True)
                result = calibrate_gnn_dataset(data, item["dataset"], results_root, config=settings, seed=seed,
                                               warmup_batches=warmup_batches, measured_batches=measured_batches,
                                               val_batches=val_batches)
                results.append(result)
                parts.append(result["summary"])
                item.update(status=result["dataset_status"], output_dir=str(result["output_dir"]))
                if item["status"] != "completed":
                    item["error"] = "At least one calibration mode failed; inspect the per-mode summary"
            except KeyboardInterrupt:
                item.update(status="interrupted", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                del data
                gc.collect()
                save()
    finally:
        save()
    return {"results": results, "status": pd.DataFrame(states), "summary_dir": output,
            "summary": pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()}
