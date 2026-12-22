"""Validation-only TPE search shared by four controlled LSTM-GNN modes.

A trial is one parameter configuration, trained in all four modes. Its score
is the equally weighted mean of their full-validation primary metrics. The
test split is never requested here. Trial budgets count terminal attempts,
including failed fits and duplicate configurations pruned before training.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import traceback

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError as exc:
    raise ImportError("GNN search requires Optuna. Install it in the notebook kernel with: %pip install optuna") from exc

from forecast_gnn_training import MODES, fit_gnn, normalize_parameters, normalize_training


PROTOCOL_VERSION = "gnn-shared-tpe-v1"
PARAMETER_NAMES = ("hidden_size", "num_layers", "dropout", "learning_rate",
                   "weight_decay", "batch_size", "top_k")
DEFAULT_SPACE = {
    "hidden_size": [16, 32], "num_layers": [1, 2], "dropout": [0.0, 0.1, 0.3],
    "learning_rate": {"low": 1e-4, "high": 3e-3, "log": True},
    "weight_decay": [0.0, 1e-6, 1e-4, 1e-2], "batch_size": [32, 64],
    "top_k": [1, 3, 5],
}


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _config_id(params):
    # Match the training module's public report identity exactly.
    return hashlib.sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _csv(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


@contextmanager
def _exclusive(path):
    """Prevent two processes from resuming the same trial or selection."""
    with Path(path).open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this GNN study; wait for it to finish") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def normalize_space(space=None, *, n_nodes):
    """Use categorical lists, or a low/high/log range for learning_rate."""
    n_nodes = _integer(n_nodes, "n_nodes", 1)
    supplied = dict(space or {})
    if set(supplied) - set(PARAMETER_NAMES):
        raise ValueError("Unknown search parameters: " + str(set(supplied) - set(PARAMETER_NAMES)))
    result = {}
    for name in PARAMETER_NAMES:
        value = supplied.get(name, DEFAULT_SPACE[name])
        if name == "top_k" and name not in supplied:
            value = [item for item in value if item < n_nodes] or [0]
        if isinstance(value, dict):
            if name != "learning_rate" or set(value) - {"low", "high", "log"}:
                raise ValueError("Only learning_rate supports a low/high/log range")
            low, high = float(value["low"]), float(value["high"])
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
                raise ValueError("Require finite 0 < learning_rate.low < learning_rate.high")
            if not isinstance(value.get("log", True), bool):
                raise ValueError("learning_rate.log must be boolean")
            result[name] = {"low": low, "high": high, "log": value.get("log", True)}
            continue
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("Search choices must be nonempty lists: " + name)
        choices = []
        for choice in value:
            if isinstance(choice, (bool, np.bool_)) or not isinstance(choice, (int, float, np.integer, np.floating)):
                raise ValueError("Search choices must be finite numbers: " + name)
            if name in ("hidden_size", "num_layers", "batch_size", "top_k"):
                choice = _integer(choice, name, 0 if name == "top_k" else 1)
            else:
                choice = float(choice)
            if not math.isfinite(choice) or (name == "dropout" and not 0 <= choice < 1):
                raise ValueError("Invalid search choice: " + name)
            if name == "learning_rate" and choice <= 0 or name == "weight_decay" and choice < 0:
                raise ValueError("Invalid optimizer choice: " + name)
            if name == "top_k" and choice > n_nodes - 1:
                raise ValueError("top_k choices cannot exceed n_nodes - 1")
            if choice in choices:
                raise ValueError("Duplicate search choice: " + name)
            choices.append(choice)
        result[name] = choices
    return result


def _paired(reports):
    if len(reports) != len(MODES) or {item["mode"] for item in reports} != set(MODES):
        raise RuntimeError("A candidate needs successful reports from all four modes")
    for field in ("initial_parameter_sha256", "first_epoch_order_sha256"):
        if len({item[field] for item in reports}) != 1:
            raise RuntimeError("Unmatched GNN modes: " + field)


class GNNStudy:
    """Persistent, sequential TPE search and symmetric multi-seed selection.

    TPE is reset with a deterministic seed for each trial, using the completed
    study history. On recovery of a partially suggested RUNNING trial, already
    consumed independent samples are replayed. Thus restarting Python does not
    reset the search's suggestion sequence. Parallel study workers are blocked.
    """

    def __init__(self, data, dataset_name, results_root, *, space=None, training=None,
                 seed=2026, fit_seed=0, startup_trials=2, run_tag="gnn_hpo_v1"):
        if dataset_name not in ("synthetic", "moex", "metr_la"):
            raise ValueError("Unknown dataset")
        if not isinstance(run_tag, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", run_tag):
            raise ValueError("run_tag must use letters, digits, dot, underscore or hyphen")
        self.data, self.dataset_name = data, dataset_name
        self.results_root = Path(results_root).resolve()
        self.space = normalize_space(space, n_nodes=len(data.nodes))
        self.training = normalize_training(training)
        self.seed = _integer(seed, "seed")
        self.fit_seed = _integer(fit_seed, "fit_seed")
        self.startup_trials = _integer(startup_trials, "startup_trials", 1)
        self.run_tag = run_tag
        self.primary_metric = "qlike" if dataset_name == "moex" else "mae"
        folder = Path(__file__).resolve().parent
        files = ("forecast_data.py", "forecast_models.py", "forecast_metrics.py",
                 "forecast_experiment.py", "forecast_gnn_training.py", "forecast_gnn_search.py")
        self.identity = {
            "protocol": PROTOCOL_VERSION, "dataset": dataset_name, "data": data.provenance,
            "space": self.space, "training": self.training, "seed": self.seed,
            "fit_seed": self.fit_seed, "startup_trials": self.startup_trials,
            "run_tag": run_tag, "modes": list(MODES), "primary_metric": self.primary_metric,
            "objective": "equal mean of all four full-validation primary scores; minimize",
            "sampler": "independent TPE; deterministic fresh seed per trial; completed history retained",
            "code_sha256": {name: _sha(folder / name) for name in files},
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "torch", "optuna")},
            "python": platform.python_version(),
        }
        self.study_id = _digest(self.identity)[:16]
        self.output_dir = self.results_root / dataset_name / "gnn_search" / run_tag / self.study_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        protocol_path = self.output_dir / "study_protocol.json"
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding="utf-8")) != self.identity:
                raise RuntimeError("Stored study identity mismatch")
        else:
            _json(protocol_path, self.identity)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = optuna.storages.RDBStorage(
            url="sqlite:///" + str(self.output_dir / "study.sqlite3"),
            engine_kwargs={"connect_args": {"timeout": 60}},
        )
        self.study = optuna.create_study(study_name=self.study_id, storage=storage,
                                         direction="minimize", load_if_exists=True)
        with _exclusive(self.output_dir / "study.lock"):
            if not self.study.get_trials():
                anchor = self._anchor()
                if anchor is not None:
                    self.study.enqueue_trial(anchor, user_attrs={"proposal": "small reference configuration, not an optimum"})

    def _anchor(self):
        anchor = {"hidden_size": 16, "num_layers": 1, "dropout": 0.0,
                  "learning_rate": 0.001, "weight_decay": 0.0001,
                  "batch_size": 32, "top_k": min(3, len(self.data.nodes) - 1)}
        for name, value in anchor.items():
            specification = self.space[name]
            if isinstance(specification, list) and value not in specification:
                return None
            if isinstance(specification, dict) and not specification["low"] <= value <= specification["high"]:
                return None
        return anchor

    def _suggest(self, trial):
        sampler_seed = int(_digest({"seed": self.seed, "trial": trial.number})[:8], 16)
        sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=self.startup_trials,
                                             multivariate=False, constant_liar=False)
        self.study.sampler = sampler
        frozen = next(item for item in self.study.get_trials() if item.number == trial.number)
        fixed = frozen.system_attrs.get("fixed_params", {})
        params = {}
        for name in PARAMETER_NAMES:
            specification = self.space[name]
            distribution = (optuna.distributions.CategoricalDistribution(specification)
                            if isinstance(specification, list) else
                            optuna.distributions.FloatDistribution(**specification))
            if name in frozen.params and name not in fixed and not distribution.single():
                replayed = sampler.sample_independent(self.study, frozen, name, distribution)
                if replayed != frozen.params[name]:
                    raise RuntimeError("Stored partial-trial suggestion cannot be reproduced: " + name)
            if isinstance(specification, list):
                params[name] = trial.suggest_categorical(name, specification)
            else:
                params[name] = trial.suggest_float(name, **specification)
        return normalize_parameters(params)

    def _export_trials(self):
        rows = []
        for trial in self.study.get_trials():
            attrs = trial.user_attrs
            row = {"trial_number": trial.number, "state": trial.state.name,
                   "value": trial.value, "config_id": attrs.get("config_id", ""),
                   "params_json": _canonical(trial.params), "error": attrs.get("error", ""),
                   "duplicate_of": attrs.get("duplicate_of", ""),
                   "hit_epoch_cap_runs": attrs.get("hit_epoch_cap_runs", 0),
                   "reported_fit_seconds": attrs.get("reported_fit_seconds", 0.0)}
            scores = attrs.get("mode_scores", {})
            for mode in MODES:
                row[mode + "_val_primary"] = scores.get(mode)
            row["run_paths_json"] = _canonical(attrs.get("run_paths", {}))
            rows.append(row)
        _csv(self.output_dir / "trials.csv", rows)

    def search(self, n_trials=8):
        """Reach a total number of terminal trial attempts, extending on resume."""
        n_trials = _integer(n_trials, "n_trials", 1)
        with _exclusive(self.output_dir / "study.lock"):
            while True:
                trials = self.study.get_trials()
                running = [item for item in trials if item.state == optuna.trial.TrialState.RUNNING]
                terminal = [item for item in trials if item.state.is_finished()]
                if not running and len(terminal) >= n_trials:
                    break
                if len(running) > 1:
                    raise RuntimeError("Multiple unfinished trials found; concurrent search is unsupported")
                # Optuna's Trial constructor reattaches to the persistent storage identifier.
                trial = (optuna.trial.Trial(self.study, running[0]._trial_id)
                         if running else self.study.ask())
                try:
                    params = self._suggest(trial)
                    config_id = _config_id(params)
                    trial.set_user_attr("config_id", config_id)
                    duplicates = [item for item in trials if item.number != trial.number
                                  and item.state == optuna.trial.TrialState.COMPLETE
                                  and normalize_parameters(item.params) == params]
                    if duplicates:
                        trial.set_user_attr("duplicate_of", duplicates[0].number)
                        self.study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                        continue
                    print(f"GNN shared search {self.dataset_name}: trial {trial.number + 1}/{n_trials}, params={params}", flush=True)
                    reports = []
                    for mode in MODES:
                        report = fit_gnn(self.data, self.dataset_name, mode, params, self.results_root,
                                         seed=self.fit_seed, training=self.training, run_tag=self.run_tag)
                        reports.append(report)
                        trial.set_user_attr("run_paths", {item["mode"]: item["output_dir"] for item in reports})
                        trial.set_user_attr("mode_scores", {item["mode"]: item["metrics"]["val"][self.primary_metric]
                                                            for item in reports})
                        self._export_trials()
                    _paired(reports)
                    scores = [float(item["metrics"]["val"][self.primary_metric]) for item in reports]
                    if not np.isfinite(scores).all():
                        raise FloatingPointError("A full-validation primary score is nonfinite")
                    trial.set_user_attr("hit_epoch_cap_runs", sum(bool(item["hit_epoch_cap"]) for item in reports))
                    trial.set_user_attr("reported_fit_seconds", sum(float(item["fit_seconds"]) for item in reports))
                    self.study.tell(trial, float(np.mean(scores)))
                except KeyboardInterrupt:
                    trial.set_user_attr("last_interruption", "KeyboardInterrupt; resume the same study to continue")
                    raise
                except Exception as exc:
                    trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
                    self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    traceback.print_exc()
                finally:
                    self._export_trials()
            completed = [item for item in self.study.get_trials() if item.state == optuna.trial.TrialState.COMPLETE]
            report = {"status": "completed" if completed else "failed", "dataset": self.dataset_name,
                      "study_id": self.study_id, "output_dir": str(self.output_dir),
                      "trials_csv": str(self.output_dir / "trials.csv"),
                      "requested_terminal_trials": n_trials,
                      "terminal_trials": sum(item.state.is_finished() for item in self.study.get_trials()),
                      "completed_trials": len(completed),
                      "best_shared_val_score": min((item.value for item in completed), default=None),
                      "test_evaluated": False}
            _json(self.output_dir / "search_report.json", report)
            return report

    def _candidate_trials(self, top_k):
        complete = [item for item in self.study.get_trials() if item.state == optuna.trial.TrialState.COMPLETE]
        ordered, seen = [], set()
        for trial in sorted(complete, key=lambda item: (item.value, item.number)):
            key = _digest(normalize_parameters(trial.params))
            if key not in seen:
                seen.add(key)
                ordered.append(trial)
        if len(ordered) < top_k:
            raise ValueError(f"Need {top_k} distinct complete configurations, found {len(ordered)}; inspect failures or extend n_trials")
        return ordered[:top_k]

    def select_finalists(self, top_k=2, seeds=(0, 1, 2)):
        """Select a shared configuration by mean validation score over modes/seeds."""
        top_k = _integer(top_k, "top_k", 1)
        seeds = tuple(_integer(seed, "selection seed") for seed in seeds)
        if not seeds or len(set(seeds)) != len(seeds) or self.fit_seed not in seeds:
            raise ValueError("Selection needs distinct seeds including the study fit_seed")
        with _exclusive(self.output_dir / "study.lock"):
            if any(item.state == optuna.trial.TrialState.RUNNING for item in self.study.get_trials()):
                raise RuntimeError("Finish the interrupted search before selecting finalists")
            finalists = self._candidate_trials(top_k)
            snapshot = [{"trial_number": item.number, "params": normalize_parameters(item.params), "score": item.value}
                        for item in self.study.get_trials() if item.state == optuna.trial.TrialState.COMPLETE]
            selection_identity = {"study_id": self.study_id, "completed_trials": snapshot,
                                  "top_k": top_k, "seeds": list(seeds),
                                  "criterion": "minimum equal mean full-validation primary score across modes and seeds"}
            selection_id = _digest(selection_identity)[:12]
            output = self.output_dir / "selections" / selection_id
            output.mkdir(parents=True, exist_ok=True)
            selection_path = output / "selection.json"
            checksum_path = output / "selection_sha256.txt"
            if selection_path.exists():
                if not checksum_path.exists() or checksum_path.read_text().strip() != _sha(selection_path):
                    raise RuntimeError("Stored selection checksum mismatch")
                stored = json.loads(selection_path.read_text(encoding="utf-8"))
                if stored["identity"] != selection_identity:
                    raise RuntimeError("Stored selection identity mismatch")
                # Re-enter the fit cache to verify all artifacts, without retraining or test access.
                for item in stored["candidate_runs"]:
                    fit_gnn(self.data, self.dataset_name, item["mode"], item["params"], self.results_root,
                            seed=item["seed"], training=self.training, run_tag=self.run_tag)
                return stored
            all_runs, candidates = [], []
            for trial in finalists:
                params = normalize_parameters(trial.params)
                record = {"trial_number": trial.number, "config_id": _config_id(params), "params": params,
                          "screening_val_score": trial.value, "status": "running", "error": ""}
                candidates.append(record)
                runs = []
                try:
                    for seed in seeds:
                        paired = []
                        for mode in MODES:
                            item = fit_gnn(self.data, self.dataset_name, mode, params, self.results_root,
                                           seed=seed, training=self.training, run_tag=self.run_tag)
                            paired.append(item)
                            runs.append(item)
                            all_runs.append(item)
                            _json(output / "selection_progress.json", {"identity": selection_identity,
                                  "status": "running", "candidates": candidates, "candidate_runs": all_runs})
                        _paired(paired)
                    scores = [float(item["metrics"]["val"][self.primary_metric]) for item in runs]
                    if not np.isfinite(scores).all():
                        raise FloatingPointError("A finalist validation score is nonfinite")
                    per_seed = [np.mean([item["metrics"]["val"][self.primary_metric] for item in runs if item["seed"] == seed])
                                for seed in seeds]
                    record.update(status="completed", mean_val_score=float(np.mean(scores)),
                                  seed_mean_std=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None,
                                  hit_epoch_cap_runs=sum(bool(item["hit_epoch_cap"]) for item in runs),
                                  reported_fit_seconds=sum(float(item["fit_seconds"]) for item in runs))
                    for mode in MODES:
                        record[mode + "_mean_val_score"] = float(np.mean([
                            item["metrics"]["val"][self.primary_metric] for item in runs if item["mode"] == mode]))
                except KeyboardInterrupt:
                    record.update(status="interrupted", error="KeyboardInterrupt")
                    _json(output / "selection_progress.json", {"identity": selection_identity,
                          "status": "interrupted", "candidates": candidates, "candidate_runs": all_runs})
                    raise
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
                finally:
                    _csv(output / "candidates.csv", [{**item, "params": _canonical(item["params"])} for item in candidates])
                    _json(output / "selection_progress.json", {"identity": selection_identity,
                          "status": "interrupted" if record["status"] == "interrupted" else "running",
                          "candidates": candidates, "candidate_runs": all_runs})
            eligible = [item for item in candidates if item["status"] == "completed"]
            if not eligible:
                raise RuntimeError("All finalist configurations failed; inspect candidates.csv")
            chosen = min(eligible, key=lambda item: (item["mean_val_score"], item["trial_number"]))
            selected = [item for item in all_runs if item["params"] == chosen["params"]]
            if len(selected) != len(MODES) * len(seeds):
                raise RuntimeError("The selected configuration lacks a complete mode-by-seed panel")
            result = {"status": "selected", "identity": selection_identity, "dataset": self.dataset_name,
                      "study_id": self.study_id, "selection_id": selection_id, "output_dir": str(output),
                      "params": chosen["params"], "config_id": selected[0]["config_id"],
                      "primary_metric": self.primary_metric, "mean_val_score": chosen["mean_val_score"],
                      "seeds": list(seeds), "modes": list(MODES), "candidates": candidates,
                      "candidate_runs": all_runs, "selected_runs": selected,
                      "test_used_for_selection": False, "weights_ensembled": False,
                      "refit_train_plus_val": False}
            # Publish the selection last: it is the commit point. If interrupted
            # earlier, a later call rebuilds it from the verified fit cache.
            pending = output / "selection.pending.json"
            _json(pending, result)
            checksum_pending = output / "selection_sha256.txt.tmp"
            checksum_pending.write_text(_sha(pending) + "\n", encoding="utf-8")
            checksum_pending.replace(checksum_path)
            pending.replace(selection_path)
            _json(output / "selection_progress.json", {"identity": selection_identity,
                  "status": "selected", "selected_config_id": result["config_id"],
                  "candidates": candidates, "candidate_runs": all_runs})
            return result
