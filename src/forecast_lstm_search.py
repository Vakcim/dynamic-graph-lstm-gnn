"""Persistent validation-only TPE search for the existing multivariate LSTM.

The four original forecasting modules are deliberately unchanged. Search uses
one fixed training seed; additional seeds and final test evaluation are owned
by the benchmark coordinator. No method in ``search`` evaluates the test split.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

import numpy as np
import optuna
from optuna.trial import TrialState
import pandas as pd
import torch
from torch.utils.data import DataLoader

from forecast_experiment import evaluate_model, seed_everything
from forecast_models import MultivariateLSTM


DEFAULT_TRAINING = {
    "max_epochs": 40,
    "min_epochs": 10,
    "patience": 8,
    "gradient_clip": 1.0,
    "cpu_threads": 2,
    "device": "cpu",
    "min_delta": 0.0,
}
DEFAULT_SPACE = {
    "hidden_size": [16, 32, 64, 128],
    "num_layers": [1, 2],
    "dropout": [0.0, 0.4],
    "learning_rate": [1e-4, 3e-3],
    "weight_decay": [0.0, 1e-6, 1e-4, 1e-2],
    "batch_size": [16, 32, 64],
}
PILOT_ANCHOR = {
    "hidden_size": 16, "num_layers": 1, "dropout": 0.0,
    "learning_rate": 0.001, "weight_decay": 0.0001, "batch_size": 32,
}
PARAMETER_NAMES = tuple(DEFAULT_SPACE)
PROTOCOL_VERSION = "multivariate-lstm-tpe-1.0"


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(path, frame):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


@contextmanager
def _file_lock(path):
    """Use a process-scoped advisory lock on the student's Linux workstation."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this LSTM search/run: " + str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_space(space):
    if set(space) != set(DEFAULT_SPACE):
        raise ValueError("Search space must contain exactly: " + ", ".join(DEFAULT_SPACE))
    result = copy.deepcopy(space)
    for name in ("hidden_size", "num_layers", "batch_size"):
        values = list(result[name])
        if not values or len(set(values)) != len(values):
            raise ValueError("Search choices must be nonempty and distinct: " + name)
        result[name] = [_positive_integer(value, name) for value in values]
    values = list(result["weight_decay"])
    if (not values or len(set(values)) != len(values) or
            any(not np.isfinite(value) or value < 0 for value in values)):
        raise ValueError("weight_decay choices must be distinct finite nonnegative numbers")
    result["weight_decay"] = [float(value) for value in values]
    for name in ("dropout", "learning_rate"):
        bounds = list(result[name])
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError("Expected finite [low, high] bounds for " + name)
        result[name] = [float(value) for value in bounds]
    if not 0 <= result["dropout"][0] <= result["dropout"][1] < 1:
        raise ValueError("Require 0 <= dropout low <= high < 1")
    if result["learning_rate"][0] <= 0:
        raise ValueError("Log-scale learning_rate bounds must be positive")
    return result


def _is_expected_trial_failure(exc):
    if isinstance(exc, (FloatingPointError, MemoryError)):
        return True
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(text in message for text in (
        "out of memory", "can't allocate memory", "cannot allocate memory", "not enough memory"))


class LSTMSearch:
    """Search one dataset without changing its preprocessing or the baseline.

    ``n_trials`` is a total attempt budget, including failed attempts. A fresh
    seeded TPE sampler is loaded for each trial, with a seed derived from its
    number. This makes continuation between completed trials reproducible
    without serializing Python sampler objects. Interrupted RUNNING attempts
    become FAIL on the next search; incomplete fits are archived before retry.
    """

    def __init__(self, data, dataset_name, results_root, *, run_tag="lstm_tpe_v1",
                 training=None, space=None, sampler_seed=2026, train_seed=0,
                 n_startup_trials=4):
        if dataset_name not in ("synthetic", "moex", "metr_la"):
            raise ValueError("Unknown dataset name")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", str(run_tag)):
            raise ValueError("run_tag must be a short ASCII filename component")
        self.data, self.dataset_name = data, dataset_name
        self.primary = "qlike" if dataset_name == "moex" else "mae"
        self.sampler_seed = _positive_integer(sampler_seed, "sampler_seed", 0)
        self.train_seed = _positive_integer(train_seed, "train_seed", 0)
        self.n_startup_trials = _positive_integer(n_startup_trials, "n_startup_trials")
        self.training = copy.deepcopy(DEFAULT_TRAINING)
        if training:
            if set(training) - set(DEFAULT_TRAINING):
                raise ValueError("Unknown training settings: " + str(set(training) - set(DEFAULT_TRAINING)))
            self.training.update(training)
        for name in ("max_epochs", "min_epochs", "patience", "cpu_threads"):
            self.training[name] = _positive_integer(self.training[name], name)
        if self.training["min_epochs"] > self.training["max_epochs"]:
            raise ValueError("min_epochs must not exceed max_epochs")
        for name in ("gradient_clip", "min_delta"):
            value = float(self.training[name])
            if not np.isfinite(value) or value < 0 or (name == "gradient_clip" and value == 0):
                raise ValueError("Invalid training setting: " + name)
            self.training[name] = value
        self.training["device"] = str(self.training["device"])
        if self.training["device"] not in ("cpu", "cuda", "auto") and not re.fullmatch(r"cuda:\d+", self.training["device"]):
            raise ValueError("device must be cpu, auto, cuda or cuda:<index>")
        requested = self.training["device"]
        self.device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                                   else "cpu" if requested == "auto" else requested)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; choose training['device']='cpu'")
        self.space = _validate_space(DEFAULT_SPACE if space is None else space)
        if any(not len(data.dataset(split)) for split in ("train", "val")):
            raise ValueError("Search requires nonempty training and validation samples")
        folder = Path(__file__).resolve().parent
        code = {name: _sha_file(folder / name) for name in (
            "forecast_data.py", "forecast_models.py", "forecast_metrics.py",
            "forecast_experiment.py", "forecast_lstm_search.py")}
        self.protocol = {
            "protocol": PROTOCOL_VERSION, "model": "lstm", "dataset": dataset_name,
            "data": data.provenance, "training": self.training, "space": self.space,
            "primary_metric": self.primary, "sampler_seed": self.sampler_seed,
            "search_train_seed": self.train_seed, "n_startup_trials": self.n_startup_trials,
            "sampler": "independent TPE; deterministic fresh seed per trial number",
            "pruner": "NopPruner; early stopping uses validation only",
            "optimizer": "Adam", "training_loss": "masked normalized MSE",
            "run_tag": str(run_tag), "code_sha256": code,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "torch": str(torch.__version__),
                         "optuna": optuna.__version__},
            "test_used_in_search": False,
        }
        self.protocol_id = _hash(self.protocol)[:16]
        self.study_dir = (Path(results_root).resolve() / dataset_name / "lstm_search" /
                          str(run_tag) / self.protocol_id)
        self.study_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.study_dir / "study.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved.get("protocol") != self.protocol:
                raise RuntimeError("Stored search protocol does not match the requested protocol")
        else:
            _atomic_json(manifest_path, {"protocol_id": self.protocol_id, "protocol": self.protocol,
                                        "created_utc": datetime.now(timezone.utc).isoformat()})
        self.storage = "sqlite:///" + str(self.study_dir / "study.sqlite3")
        self.study_name = "lstm_" + self.protocol_id
        self.study = None

    def _trial_seed(self, number):
        digest = hashlib.sha256(f"{self.sampler_seed}:{int(number)}".encode()).digest()
        return int.from_bytes(digest[:4], "little")

    def _open_study(self, trial_number=0):
        sampler = optuna.samplers.TPESampler(
            seed=self._trial_seed(trial_number), n_startup_trials=self.n_startup_trials,
            multivariate=False, constant_liar=False)
        if (self.study_dir / "study.sqlite3").is_file():
            study = optuna.load_study(study_name=self.study_name, storage=self.storage,
                                      sampler=sampler, pruner=optuna.pruners.NopPruner())
        else:
            study = optuna.create_study(study_name=self.study_name, storage=self.storage,
                                        direction="minimize", sampler=sampler,
                                        pruner=optuna.pruners.NopPruner())
        self.study = study
        return study

    def _resolve_params(self, params):
        if set(params) != set(PARAMETER_NAMES):
            raise ValueError("LSTM parameters must contain exactly: " + ", ".join(PARAMETER_NAMES))
        result = dict(params)
        for name in ("hidden_size", "num_layers", "batch_size"):
            result[name] = _positive_integer(result[name], name)
            if result[name] not in self.space[name]:
                raise ValueError("Parameter lies outside the declared search space: " + name)
        for name in ("dropout", "learning_rate", "weight_decay"):
            result[name] = float(result[name])
            if not np.isfinite(result[name]):
                raise ValueError("Parameters must be finite")
        if result["num_layers"] == 1:
            if result["dropout"] != 0:
                raise ValueError("A one-layer LSTM must use resolved dropout=0")
        elif not self.space["dropout"][0] <= result["dropout"] <= self.space["dropout"][1]:
            raise ValueError("dropout is outside the declared search space")
        if not self.space["learning_rate"][0] <= result["learning_rate"] <= self.space["learning_rate"][1]:
            raise ValueError("learning_rate is outside the declared search space")
        if result["weight_decay"] not in self.space["weight_decay"]:
            raise ValueError("weight_decay is outside the declared search space")
        return result

    def _suggest(self, trial):
        layers = trial.suggest_categorical("num_layers", self.space["num_layers"])
        params = {
            "hidden_size": trial.suggest_categorical("hidden_size", self.space["hidden_size"]),
            "num_layers": layers,
            "dropout": trial.suggest_float("dropout", *self.space["dropout"]) if layers > 1 else 0.0,
            "learning_rate": trial.suggest_float("learning_rate", *self.space["learning_rate"], log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", self.space["weight_decay"]),
            "batch_size": trial.suggest_categorical("batch_size", self.space["batch_size"]),
        }
        return self._resolve_params(params)

    def _model(self, params):
        return MultivariateLSTM(len(self.data.nodes), hidden=params["hidden_size"],
                                layers=params["num_layers"], dropout=params["dropout"]).to(self.device)

    def _run_directory(self, params, seed):
        identity = {"protocol_id": self.protocol_id, "params": params, "seed": int(seed)}
        config_id = _hash(params)[:12]
        run_id = _hash(identity)[:16]
        return self.study_dir / "runs" / config_id / f"seed_{seed:03d}", identity, config_id, run_id

    def _save_report(self, folder, report):
        report["file_sha256"] = {
            path.name: _sha_file(path) for path in sorted(folder.iterdir())
            if path.is_file() and path.name != "run.json" and not path.name.endswith(".tmp")}
        _atomic_json(folder / "run.json", report)

    def _read_report(self, folder, identity):
        path = folder / "run.json"
        if not path.is_file():
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("identity") != identity:
            raise RuntimeError("Stored LSTM run identity mismatch: " + str(folder))
        if report.get("status") != "completed":
            return None
        for name, expected in report["file_sha256"].items():
            if Path(name).name != name or not (folder / name).is_file() or _sha_file(folder / name) != expected:
                raise RuntimeError("Stored LSTM run checksum mismatch: " + str(folder / name))
        return report

    def fit(self, params, seed, trial=None):
        """Fit on train and select the checkpoint on val; never evaluate test."""
        params = self._resolve_params(params)
        seed = _positive_integer(seed, "seed", 0)
        folder, identity, config_id, run_id = self._run_directory(params, seed)
        with _file_lock(self.study_dir / "locks" / (run_id + ".lock")):
            if folder.exists():
                previous = self._read_report(folder, identity)
                if previous is not None:
                    print(f"Reusing LSTM config={config_id} seed={seed}", flush=True)
                    return previous
                if any(folder.iterdir()):
                    archived = folder.with_name(folder.name + ".incomplete_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
                    folder.rename(archived)
            folder.mkdir(parents=True, exist_ok=True)
            report = {
                "status": "running", "identity": identity, "protocol_id": self.protocol_id,
                "dataset": self.dataset_name, "model": "lstm_tpe", "params": params,
                "seed": seed, "config_id": config_id, "run_id": run_id,
                "output_dir": str(folder), "primary_metric": self.primary,
                "metrics": {}, "best_epoch": None, "fit_seconds": 0.0,
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_json(folder / "run.json", report)
            model, optimizer = None, None
            started = time.perf_counter()
            history = []
            try:
                seed_everything(seed, self.training["cpu_threads"])
                model = self._model(params)
                parameter_digest = hashlib.sha256()
                for name, value in model.named_parameters():
                    parameter_digest.update(name.encode())
                    parameter_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                report["initial_parameter_sha256"] = parameter_digest.hexdigest()
                report["trainable_parameters"] = sum(value.numel() for value in model.parameters() if value.requires_grad)
                report["device"] = str(self.device)
                optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                              weight_decay=params["weight_decay"])
                generator = torch.Generator().manual_seed(seed)
                loader = DataLoader(self.data.dataset("train"), batch_size=params["batch_size"],
                                    shuffle=True, num_workers=0, drop_last=False, generator=generator)
                best, stale = math.inf, 0
                for epoch in range(1, self.training["max_epochs"] + 1):
                    model.train()
                    squared_sum, count_sum = 0.0, 0
                    for batch in loader:
                        optimizer.zero_grad(set_to_none=True)
                        predicted = model(batch["X"].to(self.device))
                        target = batch["y_norm"].to(self.device)
                        mask = batch["y_mask"].to(self.device)
                        if not torch.isfinite(predicted).all():
                            raise FloatingPointError("The LSTM produced a nonfinite prediction")
                        count = mask.sum()
                        if not int(count):
                            raise ValueError("A training batch contains no observed target")
                        squared = (predicted - target).square().masked_select(mask).sum()
                        loss = squared / count
                        if not torch.isfinite(loss):
                            raise FloatingPointError("The LSTM training loss is not finite")
                        loss.backward()
                        try:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), self.training["gradient_clip"], error_if_nonfinite=True)
                        except RuntimeError as exc:
                            if "non-finite" in str(exc).lower() or "nonfinite" in str(exc).lower():
                                raise FloatingPointError("The gradient norm is not finite") from exc
                            raise
                        optimizer.step()
                        squared_sum += float(squared.detach().item())
                        count_sum += int(count.item())
                    validation = evaluate_model(model, self.data, self.dataset_name, "val", params, self.device)
                    score = float(validation[self.primary])
                    if not math.isfinite(score):
                        raise FloatingPointError("Validation primary metric is not finite")
                    history.append({"epoch": epoch, "train_normalized_mse": squared_sum / count_sum,
                                    "val_primary": score, "val_mae": validation["mae"],
                                    "val_rmse": validation["rmse"], "val_qlike": validation.get("qlike"),
                                    "elapsed_seconds": time.perf_counter() - started})
                    _atomic_csv(folder / "history.csv", pd.DataFrame(history))
                    if score < best - self.training["min_delta"]:
                        best, stale = score, 0
                        report["best_epoch"] = epoch
                        temporary = folder / "best_model.pt.tmp"
                        torch.save({"model_state": model.state_dict(), "best_epoch": epoch}, temporary)
                        temporary.replace(folder / "best_model.pt")
                    else:
                        stale += 1
                    print(f"{self.dataset_name} LSTM config={config_id} seed={seed} epoch={epoch}: val {self.primary}={score:.6g}", flush=True)
                    if trial is not None:
                        trial.report(score, step=epoch)
                        if trial.should_prune():
                            raise optuna.TrialPruned("Pruned after validation epoch " + str(epoch))
                    if epoch >= self.training["min_epochs"] and stale >= self.training["patience"]:
                        break
                checkpoint = torch.load(folder / "best_model.pt", map_location=self.device, weights_only=True)
                model.load_state_dict(checkpoint["model_state"])
                metrics = evaluate_model(model, self.data, self.dataset_name, "val", params, self.device)
                _atomic_json(folder / "val_metrics.json", metrics)
                _atomic_json(folder / "normalization.json", self.data.normalization)
                _atomic_csv(folder / "target_coverage.csv", self.data.quality())
                report.update(status="completed", metrics={"val": metrics},
                              fit_seconds=time.perf_counter() - started, epochs_completed=len(history),
                              training_budget_reached=len(history) == self.training["max_epochs"],
                              best_epoch_near_cap=report["best_epoch"] >= math.ceil(0.9 * self.training["max_epochs"]))
                self._save_report(folder, report)
                return report
            except (Exception, KeyboardInterrupt) as exc:
                report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "pruned" if isinstance(exc, optuna.TrialPruned) else "failed",
                              fit_seconds=time.perf_counter() - started, epochs_completed=len(history),
                              error=f"{type(exc).__name__}: {exc}")
                self._save_report(folder, report)
                raise
            finally:
                del optimizer, model
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def evaluate(self, report, split):
        """Score a saved checkpoint only when explicitly called by the coordinator."""
        if split not in ("val", "test"):
            raise ValueError("Only val/test evaluation is supported")
        params = self._resolve_params(report["params"])
        folder, identity, _, run_id = self._run_directory(params, report["seed"])
        with _file_lock(self.study_dir / "locks" / (run_id + ".lock")):
            saved = self._read_report(folder, identity)
            if saved is None:
                raise RuntimeError("Evaluation requires a completed, verified training run")
            if split in saved["metrics"] and (folder / f"{split}_predictions.npz").is_file():
                report.clear()
                report.update(saved)
                return saved["metrics"][split]
            seed_everything(int(saved["seed"]), self.training["cpu_threads"])
            model = self._model(params)
            try:
                checkpoint = torch.load(folder / "best_model.pt", map_location=self.device, weights_only=True)
                model.load_state_dict(checkpoint["model_state"])
                metrics = evaluate_model(model, self.data, self.dataset_name, split, params, self.device, output=folder)
                saved["metrics"][split] = metrics
                self._save_report(folder, saved)
                report.clear()
                report.update(saved)
                return metrics
            finally:
                del model
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def trials_table(self):
        """Return every attempt, including failures and resolved conditional values."""
        study = self.study if self.study is not None else self._open_study()
        recovered = study.user_attrs.get("recovered_interrupted_trials", {})
        rows = []
        for trial in study.get_trials(deepcopy=False):
            attrs = trial.user_attrs
            params = attrs.get("resolved_params", trial.params)
            row = {"number": trial.number, "state": trial.state.name, "value": trial.value,
                   "params_json": json.dumps(params, sort_keys=True),
                   "config_id": attrs.get("config_id"), "best_epoch": attrs.get("best_epoch"),
                   "fit_seconds": attrs.get("fit_seconds"), "output_dir": attrs.get("output_dir"),
                   "training_budget_reached": attrs.get("training_budget_reached"),
                   "best_epoch_near_cap": attrs.get("best_epoch_near_cap"),
                   "anchor": attrs.get("anchor", False),
                   "error": attrs.get("error", recovered.get(str(trial.number), ""))}
            row.update({"param_" + name: params.get(name) for name in PARAMETER_NAMES})
            rows.append(row)
        columns = ["number", "state", "value", "params_json", "config_id", "best_epoch", "fit_seconds",
                   "output_dir", "training_budget_reached", "best_epoch_near_cap", "anchor", "error",
                   *["param_" + name for name in PARAMETER_NAMES]]
        return pd.DataFrame(rows, columns=columns)

    def _export_trials(self):
        table = self.trials_table()
        _atomic_csv(self.study_dir / "trials.csv", table)
        return table

    def search(self, n_trials=12):
        """Run up to the requested total number of sequential train/val attempts."""
        n_trials = _positive_integer(n_trials, "n_trials")
        with _file_lock(self.study_dir / "search.lock"):
            study = self._open_study()
            for old in study.get_trials(deepcopy=False):
                if old.state == TrialState.RUNNING:
                    recovered = study.user_attrs.get("recovered_interrupted_trials", {})
                    recovered[str(old.number)] = "Interrupted RUNNING attempt recovered as FAIL; fitting will not resume mid-epoch"
                    study.set_user_attr("recovered_interrupted_trials", recovered)
                    study.tell(old.number, state=TrialState.FAIL)
            if not study.get_trials(deepcopy=False):
                try:
                    anchor = self._resolve_params(PILOT_ANCHOR)
                except ValueError:
                    anchor = None
                if anchor is not None:
                    queued = {name: value for name, value in anchor.items() if name != "dropout"}
                    study.enqueue_trial(queued, user_attrs={"anchor": True, "anchor_note": "Original pilot configuration, now trained under the declared search budget"})
            self._export_trials()
            while True:
                trials = study.get_trials(deepcopy=False)
                existing = len([trial for trial in trials if trial.state != TrialState.WAITING])
                if existing >= n_trials:
                    break
                waiting = [trial for trial in trials if trial.state == TrialState.WAITING]
                next_number = waiting[0].number if waiting else max((trial.number for trial in trials), default=-1) + 1
                study = self._open_study(next_number)
                trial = study.ask()
                try:
                    params = self._suggest(trial)
                    trial.set_user_attr("resolved_params", params)
                    trial.set_user_attr("sampler_trial_seed", self._trial_seed(trial.number))
                    print(f"{self.dataset_name}: TPE attempt {trial.number + 1}/{n_trials}: {params}", flush=True)
                    report = self.fit(params, self.train_seed, trial=trial)
                    for name in ("config_id", "best_epoch", "fit_seconds", "output_dir", "training_budget_reached", "best_epoch_near_cap"):
                        trial.set_user_attr(name, report.get(name))
                    study.tell(trial, float(report["metrics"]["val"][self.primary]))
                except optuna.TrialPruned as exc:
                    trial.set_user_attr("error", str(exc))
                    study.tell(trial, state=TrialState.PRUNED)
                except KeyboardInterrupt:
                    trial.set_user_attr("error", "KeyboardInterrupt: interrupted attempt")
                    study.tell(trial, state=TrialState.FAIL)
                    self._export_trials()
                    raise
                except Exception as exc:
                    trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
                    study.tell(trial, state=TrialState.FAIL)
                    self._export_trials()
                    if not _is_expected_trial_failure(exc):
                        raise
                    print("Recorded failed trial:", type(exc).__name__, str(exc), flush=True)
                self._export_trials()
            return self._export_trials()

    def top_configs(self, k):
        """Rank distinct completed configurations by validation loss only."""
        k = _positive_integer(k, "k")
        study = self.study if self.study is not None else self._open_study()
        candidates, seen = [], set()
        completed = [trial for trial in study.get_trials(deepcopy=False)
                     if trial.state == TrialState.COMPLETE and trial.value is not None and math.isfinite(trial.value)]
        for trial in sorted(completed, key=lambda item: (item.value, item.number)):
            params = self._resolve_params(trial.user_attrs["resolved_params"])
            config_id = _hash(params)[:12]
            if config_id in seen:
                continue
            seen.add(config_id)
            candidates.append({"params": params, "score": float(trial.value),
                               "trial_number": trial.number, "config_id": config_id})
            if len(candidates) >= k:
                break
        if not candidates:
            raise RuntimeError("No completed finite LSTM search trials; inspect trials.csv")
        return candidates
