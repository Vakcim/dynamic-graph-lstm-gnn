"""Matched full-epoch LSTM-GNN training with validation selection and safe resume.

Fitting never evaluates test. The separate ``evaluate_selected`` entry point
scores a saved best-validation checkpoint without changing its learned weights.
Resume checkpoints are local, hash-verified files produced by this module.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from forecast_experiment import Persistence, evaluate_model, fixed_graph, seed_everything
from forecast_models import LSTMGNN


MODES = ("M0", "M1", "M2", "M3")
PROTOCOL_VERSION = "matched-lstm-gnn-training-v1"
DEFAULT_PARAMETERS = {
    "hidden_size": 16, "num_layers": 1, "dropout": 0.0,
    "learning_rate": 0.001, "weight_decay": 0.0001,
    "batch_size": 32, "top_k": 3,
}
DEFAULT_TRAINING = {
    "max_epochs": 40, "min_epochs": 10, "patience": 8,
    "min_delta": 0.0, "gradient_clip": 1.0, "cpu_threads": 2,
    "device": "cpu",
}


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def normalize_parameters(params=None):
    """Validate all model/optimizer parameters without changing the supplied map."""
    settings = dict(DEFAULT_PARAMETERS)
    if params is not None:
        unknown = set(params) - set(settings)
        if unknown:
            raise ValueError("Unknown model parameters: " + str(sorted(unknown)))
        settings.update(params)
    for name in ("hidden_size", "num_layers", "batch_size", "top_k"):
        settings[name] = _integer(settings[name], name, 0 if name == "top_k" else 1)
    for name in ("dropout", "learning_rate", "weight_decay"):
        value = float(settings[name])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Expected finite nonnegative " + name)
        settings[name] = value
    if settings["dropout"] >= 1 or settings["learning_rate"] == 0:
        raise ValueError("Require dropout < 1 and learning_rate > 0")
    return settings


def normalize_training(training=None):
    """Validate controls; changing any control creates a different run identity."""
    settings = dict(DEFAULT_TRAINING)
    if training is not None:
        unknown = set(training) - set(settings)
        if unknown:
            raise ValueError("Unknown training controls: " + str(sorted(unknown)))
        settings.update(training)
    for name in ("max_epochs", "min_epochs", "patience", "cpu_threads"):
        settings[name] = _integer(settings[name], name)
    if settings["min_epochs"] > settings["max_epochs"]:
        raise ValueError("min_epochs cannot exceed max_epochs")
    for name in ("min_delta", "gradient_clip"):
        settings[name] = float(settings[name])
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError("Expected finite nonnegative " + name)
    if settings["gradient_clip"] == 0:
        raise ValueError("gradient_clip must be positive")
    if settings["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")
    return settings


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _save_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _parameter_sha(model):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _code_hashes():
    folder = Path(__file__).resolve().parent
    names = ("forecast_data.py", "forecast_models.py", "forecast_metrics.py",
             "forecast_experiment.py", "forecast_gnn_training.py")
    return {name: _sha_file(folder / name) for name in names}


def _device(settings):
    requested = settings["device"]
    chosen = "cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested
    if chosen == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use device='cpu'")
    return torch.device(chosen)


def _identity(data, dataset_name, mode, params, training, seed, run_tag):
    return {
        "protocol": PROTOCOL_VERSION, "dataset": dataset_name, "mode": mode,
        "params": params, "training": training, "seed": seed, "run_tag": str(run_tag),
        "data": data.provenance, "code_sha256": _code_hashes(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "torch": str(torch.__version__)},
    }


def _verify_files(output, report):
    for relative, expected in report.get("file_sha256", {}).items():
        path = (output / relative).resolve()
        if output not in path.parents or not path.is_file() or _sha_file(path) != expected:
            raise RuntimeError("Saved run checksum mismatch: " + relative)


def _artifact_hashes(output):
    return {str(path.relative_to(output)): _sha_file(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name not in ("run.json", ".run.lock")
            and not path.name.endswith(".tmp")}


@contextmanager
def _run_lock(output):
    """Reject simultaneous writers of the same identity on Linux/macOS."""
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This run is already active in another process: " + str(output)) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _make_model(data, mode, params, adjacency):
    if mode == "persistence":
        return Persistence()
    modes = {"M0": "static", "M1": "static",
             "M2": "fixed_edges_dynamic_weights", "M3": "dynamic"}
    graph = torch.zeros_like(adjacency) if mode == "M0" else adjacency
    return LSTMGNN(
        len(data.nodes), hidden=params["hidden_size"], layers=params["num_layers"],
        dropout=params["dropout"], top_k=params["top_k"],
        graph_mode=modes[mode], static_adjacency=graph,
    )


def _eval_config(params, training):
    return {**params, **training}


def _rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Cannot resume a CUDA RNG state without CUDA")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _commit_epoch(output, report, state):
    """Atomically publish a complete epoch; the report is the commit pointer.

    Test code can wrap this hook to interrupt after a committed epoch. An
    interruption before publication leaves the preceding checkpoint valid.
    """
    path = output / f"resume_epoch_{state['epoch']:05d}.pt"
    _save_torch(path, state)
    report["resume_checkpoint"] = path.name
    report["file_sha256"] = {path.name: _sha_file(path)}
    report["epochs_completed"] = state["epoch"]
    report["best_epoch"] = state["best_epoch"]
    report["epoch_order_sha256"] = [row["train_order_sha256"] for row in state["history"]]
    report["first_epoch_order_sha256"] = report["epoch_order_sha256"][0] if state["history"] else None
    report["hit_epoch_cap"] = state["epoch"] >= report["training"]["max_epochs"]
    report["stop_reason"] = "epoch_cap" if report["hit_epoch_cap"] else "early_stopping" if state["stop_training"] else None
    _write_json(output / "run.json", report)
    for previous in output.glob("resume_epoch_*.pt"):
        if previous != path:
            previous.unlink()


def _initial_report(identity, output):
    params, training = identity["params"], identity["training"]
    return {
        "identity": identity, "status": "running", "error": "",
        "dataset": identity["dataset"], "mode": identity["mode"], "seed": identity["seed"],
        "params": params, "training": training,
        "config_id": _json_hash(params)[:12], "run_id": _json_hash(identity)[:16],
        "output_dir": str(output), "primary_metric": "qlike" if identity["dataset"] == "moex" else "mae",
        "metrics": {}, "best_epoch": None, "epochs_completed": 0,
        "hit_epoch_cap": False, "fit_seconds": 0.0,
        "file_sha256": {}, "resume_count": 0,
        "test_evaluated": False,
    }


def fit_gnn(data, dataset_name, mode, params, results_root, *, seed=0,
            training=None, run_tag="gnn_hpo_v1"):
    """Train whole epochs, select by full validation, and save its best checkpoint.

    Completed runs are reused only after checking their complete artifact list.
    Interrupted epochs are repeated from the last committed epoch boundary.
    """
    if dataset_name not in ("synthetic", "moex", "metr_la") or mode not in MODES:
        raise ValueError("Unknown dataset or LSTM-GNN mode")
    params = normalize_parameters(params)
    training = normalize_training(training)
    seed = _integer(seed, "seed", 0)
    if not len(data.dataset("train")) or not len(data.dataset("val")):
        raise ValueError("Full training and validation require usable samples")
    identity = _identity(data, dataset_name, mode, params, training, seed, run_tag)
    run_id = _json_hash(identity)[:16]
    output = Path(results_root).resolve() / dataset_name / "gnn_hpo_runs" / run_id
    with _run_lock(output):
        run_file = output / "run.json"
        existing = json.loads(run_file.read_text()) if run_file.is_file() else None
        if existing is not None:
            if existing.get("identity") != identity:
                raise RuntimeError("Saved run identity mismatch")
            _verify_files(output, existing)
            if existing.get("status") == "completed":
                print(f"Reusing completed {dataset_name} {mode} seed={seed}: {run_id}", flush=True)
                return existing
            if existing.get("status") not in ("running", "interrupted", "failed"):
                raise RuntimeError("Unknown saved run status")
        elif any(path.name != ".run.lock" for path in output.iterdir()):
            raise FileExistsError("Unidentified run artifacts already exist: " + str(output))
        report = existing or _initial_report(identity, output)
        report.update(status="running", error="")
        if existing is not None:
            report["resume_count"] = report.get("resume_count", 0) + 1
        seed_everything(seed, training["cpu_threads"])
        device = _device(training)
        adjacency, graph_info = fixed_graph(data, params["top_k"])
        model = _make_model(data, mode, params, adjacency).to(device)
        initial_sha = _parameter_sha(model)
        if report.get("initial_parameter_sha256", initial_sha) != initial_sha:
            raise RuntimeError("Seeded initialization no longer matches the saved run")
        report.update(initial_parameter_sha256=initial_sha,
                      parameters=sum(value.numel() for value in model.parameters() if value.requires_grad),
                      device=str(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(data.dataset("train"), batch_size=params["batch_size"],
                            shuffle=True, drop_last=False, num_workers=0, generator=generator)
        state = None
        if report.get("resume_checkpoint"):
            # Only hash-verified, locally generated resume checkpoints are unpickled.
            state = torch.load(output / report["resume_checkpoint"], map_location=device, weights_only=False)
            if state.get("identity_sha256") != _json_hash(identity):
                raise RuntimeError("Resume checkpoint identity mismatch")
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            _restore_rng(state["rng_state"], generator)
        if state is None:
            state = {"identity_sha256": _json_hash(identity), "epoch": 0,
                     "model_state": deepcopy(model.state_dict()), "optimizer_state": optimizer.state_dict(),
                     "rng_state": _rng_state(generator), "best_score": None, "best_epoch": None,
                     "best_model_state": None, "stale": 0, "history": [], "stop_training": False}
        _write_json(output / "normalization.json", data.normalization)
        graph_roles = {
            "M0": "zero matrix; all neighbor messages are disabled",
            "M1": "fixed effective adjacency used for every forecast",
            "M2": "train anchor defining the fixed allowed support; weights are rebuilt",
            "M3": "unused train anchor; each forecast rebuilds its own adjacency",
        }
        _write_json(output / "graph.json", {**graph_info, "mode": mode,
                                           "saved_matrix_role": graph_roles[mode]})
        saved_graph = torch.zeros_like(adjacency) if mode == "M0" else adjacency
        np.save(output / "static_graph.npy", saved_graph.numpy())
        _write_json(run_file, report)
        cost_before = float(report.get("fit_seconds", 0.0))
        started = time.perf_counter()
        try:
            if state["epoch"] == 0 and not report.get("resume_checkpoint"):
                _commit_epoch(output, report, state)
            for epoch in range(state["epoch"] + 1, training["max_epochs"] + 1):
                if state["stop_training"]:
                    break
                model.train()
                total_squared, total_count = 0.0, 0
                order = hashlib.sha256()
                for batch in loader:
                    optimizer.zero_grad(set_to_none=True)
                    predicted = model(batch["X"].to(device))
                    mask = batch["y_mask"].to(device)
                    if not torch.isfinite(predicted).all() or not int(mask.sum()):
                        raise FloatingPointError("Invalid training prediction or empty target mask")
                    squared = (predicted - batch["y_norm"].to(device)).square().masked_select(mask).sum()
                    loss = squared / mask.sum()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"], error_if_nonfinite=True)
                    optimizer.step()
                    total_squared += float(squared.detach().item())
                    total_count += int(mask.sum().item())
                    order.update(batch["target_row"].numpy().tobytes())
                validation = evaluate_model(model, data, dataset_name, "val", _eval_config(params, training), device)
                score = float(validation[report["primary_metric"]])
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite validation selection score")
                if state["best_score"] is None or score < state["best_score"] - training["min_delta"]:
                    state.update(best_score=score, best_epoch=epoch, stale=0,
                                 best_model_state=deepcopy(model.state_dict()))
                else:
                    state["stale"] += 1
                report["fit_seconds"] = cost_before + time.perf_counter() - started
                row = {"epoch": epoch, "train_normalized_mse": total_squared / total_count,
                       "val_normalized_mse": validation["normalized_mse"], "val_primary": score,
                       "train_order_sha256": order.hexdigest(), "elapsed_seconds": report["fit_seconds"]}
                state["history"].append(row)
                state.update(epoch=epoch, model_state=deepcopy(model.state_dict()),
                             optimizer_state=optimizer.state_dict(), rng_state=_rng_state(generator),
                             stop_training=epoch >= training["min_epochs"] and state["stale"] >= training["patience"])
                _commit_epoch(output, report, state)
                pd.DataFrame(state["history"]).to_csv(output / "history.csv", index=False)
                print(f"{dataset_name} {mode} seed={seed} epoch={epoch}/{training['max_epochs']}: val {report['primary_metric']}={score:.7g}", flush=True)
            if state["best_model_state"] is None:
                raise RuntimeError("Training produced no validation-selected checkpoint")
            model.load_state_dict(state["best_model_state"])
            _save_torch(output / "best_model.pt", {"model_state": model.state_dict(), "best_epoch": state["best_epoch"],
                                                   "identity_sha256": _json_hash(identity)})
            pd.DataFrame(state["history"]).to_csv(output / "history.csv", index=False)
            validation = evaluate_model(model, data, dataset_name, "val", _eval_config(params, training), device, output)
            report.update(status="completed", error="", metrics={"val": validation},
                          best_epoch=state["best_epoch"], epochs_completed=state["epoch"],
                          val_primary=float(validation[report["primary_metric"]]),
                          test_evaluated=False)
            report["file_sha256"] = _artifact_hashes(output)
            _write_json(run_file, report)
            return report
        except BaseException as exc:
            # Reload the last atomic report if a checkpoint commit was interrupted.
            committed = json.loads(run_file.read_text()) if run_file.is_file() else report
            committed.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                             error=f"{type(exc).__name__}: {exc}",
                             fit_seconds=cost_before + time.perf_counter() - started)
            _write_json(run_file, committed)
            raise


def fit_persistence(data, dataset_name, results_root, *, training=None, run_tag="gnn_hpo_v1"):
    """Save full validation predictions for the parameter-free common baseline."""
    if dataset_name not in ("synthetic", "moex", "metr_la"):
        raise ValueError("Unknown dataset")
    controls = normalize_training(training)
    params = normalize_parameters()
    identity = _identity(data, dataset_name, "persistence", params, controls, 0, run_tag)
    output = Path(results_root).resolve() / dataset_name / "gnn_hpo_runs" / _json_hash(identity)[:16]
    with _run_lock(output):
        path = output / "run.json"
        if path.is_file():
            report = json.loads(path.read_text())
            if report.get("identity") != identity:
                raise RuntimeError("Persistence run identity mismatch")
            _verify_files(output, report)
            if report.get("status") == "completed":
                return report
        else:
            report = _initial_report(identity, output)
        seed_everything(0, controls["cpu_threads"])
        model = Persistence().to(_device(controls))
        report.update(parameters=0, initial_parameter_sha256=_parameter_sha(model),
                      first_epoch_order_sha256=None, epoch_order_sha256=[], device=str(_device(controls)))
        _write_json(path, report)
        validation = evaluate_model(model, data, dataset_name, "val", _eval_config(params, controls), _device(controls), output)
        report.update(status="completed", metrics={"val": validation}, val_primary=float(validation[report["primary_metric"]]))
        report["file_sha256"] = _artifact_hashes(output)
        _write_json(path, report)
        return report


def evaluate_selected(data, report, *, split="test"):
    """Score an immutable selected checkpoint, never train or tune on the split."""
    if split not in ("val", "test"):
        raise ValueError("Selected-run evaluation supports val or test")
    output = Path(report["output_dir"]).resolve()
    with _run_lock(output):
        stored = json.loads((output / "run.json").read_text())
        if stored.get("identity") != report.get("identity") or stored.get("status") != "completed":
            raise RuntimeError("A completed, matching validation run is required")
        _verify_files(output, stored)
        identity = stored["identity"]
        current = _identity(data, stored["dataset"], stored["mode"], stored["params"], stored["training"], stored["seed"], identity["run_tag"])
        if current != identity:
            raise RuntimeError("Data, source, versions or controls differ from the selected run")
        if split in stored["metrics"]:
            return stored
        seed_everything(stored["seed"], stored["training"]["cpu_threads"])
        device = _device(stored["training"])
        if stored["mode"] == "persistence":
            model = Persistence().to(device)
        else:
            adjacency = torch.from_numpy(np.load(output / "static_graph.npy", allow_pickle=False))
            model = _make_model(data, stored["mode"], stored["params"], adjacency).to(device)
            checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=True)
            if checkpoint.get("identity_sha256") != _json_hash(identity):
                raise RuntimeError("Selected checkpoint identity mismatch")
            model.load_state_dict(checkpoint["model_state"])
        started = time.perf_counter()
        score = evaluate_model(model, data, stored["dataset"], split,
                               _eval_config(stored["params"], stored["training"]), device, output)
        stored["metrics"][split] = score
        stored[split + "_evaluation_seconds"] = time.perf_counter() - started
        stored["test_evaluated"] = "test" in stored["metrics"]
        stored["file_sha256"] = _artifact_hashes(output)
        _write_json(output / "run.json", stored)
        return stored
