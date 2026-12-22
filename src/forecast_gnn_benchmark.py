"""Run matched four-mode GNN searches and evaluate locked selections in batches.

Search and finalist selection use validation only. Test evaluation, when enabled,
starts only after a complete selection has been written and checked. Existing
multivariate-LSTM experiments are not retrained by this module.
"""

from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from forecast_data import load_data
from forecast_gnn_search import GNNStudy
from forecast_gnn_training import (
    MODES, evaluate_selected, fit_persistence, normalize_training,
)


DATASETS = ("synthetic", "moex", "metr_la")
DEFAULT_PLANS = {
    name: {
        "n_trials": 4 if name == "metr_la" else 8,
        "training": {"max_epochs": 40, "min_epochs": 10, "patience": 8},
    }
    for name in DATASETS
}
CONTRASTS = (("M3", "M2"), ("M2", "M1"), ("M1", "M0"), ("M3", "M1"))


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def _plans(plans):
    result = deepcopy(DEFAULT_PLANS)
    if plans is not None:
        if not isinstance(plans, dict) or set(plans) - set(DATASETS):
            raise ValueError("plans must map known dataset names to settings")
        for name, changes in plans.items():
            if not isinstance(changes, dict) or set(changes) - {"n_trials", "training", "space"}:
                raise ValueError("Each plan accepts n_trials, training and space only")
            result[name].update(deepcopy(changes))
    for name, plan in result.items():
        plan["n_trials"] = _integer(plan["n_trials"], name + ".n_trials", 1)
        plan["training"] = normalize_training(plan.get("training"))
        if plan.get("space") is not None and not isinstance(plan["space"], dict):
            raise ValueError("A custom search space must be a dictionary")
    return result


def _locked_selection(selection, dataset, seeds):
    """Verify the persisted validation decision before accessing test examples."""
    path = Path(selection["output_dir"]) / "selection.json"
    if not path.is_file():
        raise RuntimeError("Finalist selection must be persisted before evaluation")
    stored = json.loads(path.read_text(encoding="utf-8"))
    for key in ("selection_id", "params", "config_id"):
        if stored.get(key) != selection.get(key):
            raise RuntimeError("Returned selection differs from the frozen selection file: " + key)
    runs = list(selection["selected_runs"])
    expected = {(mode, seed) for mode in MODES for seed in seeds}
    actual = [(run["mode"], run["seed"]) for run in runs]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError("Selection must contain each mode/seed exactly once")
    for run in runs:
        if run["status"] != "completed" or run["dataset"] != dataset:
            raise RuntimeError("Selected run is incomplete or belongs to another dataset")
        if run["params"] != selection["params"]:
            raise RuntimeError("Selected modes do not share the chosen parameters")
    for seed in seeds:
        paired = [run for run in runs if run["seed"] == seed]
        for key in ("initial_parameter_sha256", "first_epoch_order_sha256"):
            values = [run.get(key) for run in paired]
            if not all(isinstance(value, str) and len(value) == 64 for value in values) or len(set(values)) != 1:
                raise RuntimeError("Matched-run fingerprint differs: " + key)
    return path, _sha_file(path), runs


def _evaluation_fingerprint(run, split):
    """Compare exact target rows, order, values and masks, not just their counts."""
    path = Path(run["output_dir"]) / f"{split}_predictions.npz"
    digest = hashlib.sha256()
    names = ("origin_row", "target_row", "node_order", "mask", "target_feature", "target_raw")
    with np.load(path, allow_pickle=False) as arrays:
        for name in names:
            value = np.ascontiguousarray(arrays[name])
            digest.update(name.encode())
            digest.update(value.dtype.str.encode())
            digest.update(json.dumps(value.shape).encode())
            digest.update(value.tobytes())
        count = int(arrays["mask"].sum())
        origins = len(arrays["target_row"])
    metrics = run["metrics"][split]
    if count != metrics["n_observed"] or origins != metrics["n_origins"]:
        raise RuntimeError("Saved prediction coverage differs from reported metrics")
    return digest.hexdigest()


def _summary_row(run, split, selection_id, fingerprint):
    metrics = run["metrics"][split]
    primary = run["primary_metric"]
    score = float(metrics[primary])
    if not np.isfinite(score):
        raise FloatingPointError("The selected primary metric is nonfinite")
    return {
        "dataset": run["dataset"], "model": "persistence" if run["mode"] == "persistence" else "lstm_gnn_" + run["mode"],
        "mode": run["mode"], "seed": run.get("seed"), "split": split,
        "primary_metric": primary, "primary_score": score,
        "mae": metrics.get("mae"), "rmse": metrics.get("rmse"), "qlike": metrics.get("qlike"),
        "n_observed": metrics["n_observed"], "n_origins": metrics["n_origins"],
        "parameters": run["parameters"], "config_id": run["config_id"],
        "best_epoch": run.get("best_epoch"), "epochs_completed": run.get("epochs_completed"),
        "hit_epoch_cap": run.get("hit_epoch_cap"), "fit_seconds": run.get("fit_seconds"),
        "selection_id": selection_id, "evaluation_fingerprint_sha256": fingerprint,
        "output_dir": run["output_dir"],
        "params_json": json.dumps(run.get("params", {}), sort_keys=True),
    }


def _aggregate(summary):
    columns = ["dataset", "model", "mode", "split", "primary_metric", "n_runs",
               "primary_mean", "primary_std", "mae_mean", "mae_std", "rmse_mean", "rmse_std",
               "qlike_mean", "qlike_std", "n_observed", "n_origins", "runs_at_epoch_cap"]
    if summary.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, group in summary.groupby(["dataset", "model", "mode", "split", "primary_metric"], sort=False):
        if group.n_observed.nunique() != 1 or group.n_origins.nunique() != 1:
            raise RuntimeError("Run coverage differs inside an aggregate")
        record = dict(zip(columns[:5], key))
        record.update(n_runs=len(group), n_observed=int(group.n_observed.iloc[0]),
                      n_origins=int(group.n_origins.iloc[0]),
                      runs_at_epoch_cap=int(group.hit_epoch_cap.fillna(False).astype(bool).sum()))
        for source, target in (("primary_score", "primary"), ("mae", "mae"), ("rmse", "rmse"), ("qlike", "qlike")):
            values = pd.to_numeric(group[source], errors="coerce").dropna()
            record[target + "_mean"] = float(values.mean()) if len(values) else None
            record[target + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def _paired(summary):
    columns = ["dataset", "split", "seed", "contrast", "primary_metric",
               "candidate_mode", "reference_mode", "candidate_score", "reference_score", "difference"]
    if summary.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    family = summary.loc[summary["mode"].isin(MODES)]
    for (dataset, split, seed), group in family.groupby(["dataset", "split", "seed"], sort=False):
        if group["mode"].duplicated().any():
            raise RuntimeError("Duplicate mode in a paired comparison")
        if set(group["mode"]) != set(MODES):
            continue
        if group.evaluation_fingerprint_sha256.nunique() != 1:
            raise RuntimeError("Paired modes have different target rows or masks")
        indexed = group.set_index("mode")
        for candidate, reference in CONTRASTS:
            one, other = indexed.loc[candidate], indexed.loc[reference]
            if one.primary_metric != other.primary_metric:
                raise RuntimeError("Different primary metrics in a paired comparison")
            rows.append({"dataset": dataset, "split": split, "seed": int(seed),
                         "contrast": candidate + "-" + reference, "primary_metric": one.primary_metric,
                         "candidate_mode": candidate, "reference_mode": reference,
                         "candidate_score": one.primary_score, "reference_score": other.primary_score,
                         "difference": one.primary_score - other.primary_score})
    return pd.DataFrame(rows, columns=columns)


def run_gnn_benchmark_batch(project_root, *, datasets=DATASETS, results_root=None,
                            plans=None, search_seed=2026, fit_seed=0, seeds=(0, 1, 2),
                            top_k=2, startup_trials=2, run_tag="gnn_hpo_v1", evaluate_test=True):
    """Search, select and optionally evaluate each dataset, preserving progress.

    n_trials is the total desired study budget, not the number of additional
    trials. Validation and test summary rows refer to the same fitted models;
    fit_seconds must not be summed across those two splits. Confidence intervals
    and inference about temporal uncertainty are intentionally left to analysis.
    """
    project_root = Path(project_root).resolve()
    datasets = tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        raise ValueError("Choose distinct known dataset names")
    settings = _plans(plans)
    seeds = tuple(_integer(seed, "seed") for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct finalist seeds")
    fit_seed, search_seed = _integer(fit_seed, "fit_seed"), _integer(search_seed, "search_seed")
    if fit_seed not in seeds:
        raise ValueError("Finalist seeds must include fit_seed for matched reuse")
    top_k, startup_trials = _integer(top_k, "top_k", 1), _integer(startup_trials, "startup_trials", 1)
    if any(settings[name]["n_trials"] < top_k for name in datasets):
        raise ValueError("Each study needs at least top_k attempted configurations")
    if not isinstance(run_tag, str) or not run_tag.strip():
        raise ValueError("run_tag must be a nonempty string")
    if not isinstance(evaluate_test, bool):
        raise ValueError("evaluate_test must be boolean")
    results_root = Path(results_root).resolve() if results_root is not None else project_root / "results"
    output = results_root / "summaries" / "gnn_hpo" / _stamp()
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "request.json", {
        "datasets": list(datasets), "plans": {name: settings[name] for name in datasets},
        "search_seed": search_seed, "fit_seed": fit_seed, "seeds": list(seeds),
        "top_k": top_k, "startup_trials": startup_trials, "run_tag": run_tag,
        "evaluate_test": evaluate_test,
        "selection_rule": "mean validation primary score across all four modes and finalist seeds",
        "test_status": "exploratory; evaluation only after a persisted validation selection",
    })
    states = [{"dataset": name, "status": "pending", "stage": "pending", "error": "",
               "study_dir": "", "selection_dir": ""} for name in datasets]
    rows, results = [], []

    def save():
        summary = pd.DataFrame(rows)
        _csv(output / "status.csv", pd.DataFrame(states))
        _csv(output / "summary.csv", summary if len(rows) else pd.DataFrame(columns=["dataset", "mode", "seed", "split"]))
        _csv(output / "aggregate.csv", _aggregate(summary))
        _csv(output / "paired_differences.csv", _paired(summary))

    save()
    try:
        for state in states:
            data = None
            name, plan = state["dataset"], settings[state["dataset"]]
            state.update(status="running", stage="loading")
            save()
            try:
                data = load_data(project_root / "data" / "processed" / name, verify_hashes=True)
                study = GNNStudy(data, name, results_root, space=plan.get("space"), training=plan["training"],
                                 seed=search_seed, fit_seed=fit_seed, startup_trials=startup_trials, run_tag=run_tag)
                state.update(stage="search")
                save()
                print(f"GNN search: {name}; {plan['n_trials']} configurations, all four modes", flush=True)
                search = study.search(n_trials=plan["n_trials"])
                state["study_dir"] = str(search["output_dir"])
                state["stage"] = "finalist_selection"
                save()
                selection = study.select_finalists(top_k=top_k, seeds=seeds)
                state["selection_dir"] = str(selection["output_dir"])
                lock_path, lock_sha, selected = _locked_selection(selection, name, seeds)
                _json(output / f"{name}_selection_lock.json", {
                    "selection_id": selection["selection_id"], "selection_file": str(lock_path),
                    "selection_sha256": lock_sha, "params": selection["params"],
                })
                state["stage"] = "validation_exports"
                save()
                baseline = fit_persistence(data, name, results_root, training=plan["training"], run_tag=run_tag)
                reports = [baseline, *selected]
                fingerprints = [_evaluation_fingerprint(run, "val") for run in reports]
                if len(set(fingerprints)) != 1:
                    raise RuntimeError("Validation target rows, masks or values differ between models")
                rows.extend(_summary_row(run, "val", selection["selection_id"], fingerprint)
                            for run, fingerprint in zip(reports, fingerprints))
                save()
                evaluated = []
                if evaluate_test:
                    state["stage"] = "selected_test_evaluation"
                    save()
                    reference = None
                    for run in reports:
                        if _sha_file(lock_path) != lock_sha:
                            raise RuntimeError("Validation selection changed before test evaluation")
                        report = evaluate_selected(data, run, split="test")
                        fingerprint = _evaluation_fingerprint(report, "test")
                        if reference is None:
                            reference = fingerprint
                        if fingerprint != reference:
                            raise RuntimeError("Test target rows, masks or values differ between models")
                        if _sha_file(lock_path) != lock_sha:
                            raise RuntimeError("Validation selection changed during test evaluation")
                        rows.append(_summary_row(report, "test", selection["selection_id"], fingerprint))
                        evaluated.append(report)
                        save()
                results.append({"dataset": name, "search": search, "selection": selection,
                                "baseline": baseline, "evaluated_runs": evaluated})
                state.update(status="completed", stage="completed")
            except KeyboardInterrupt:
                state.update(status="interrupted", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                (output / f"{name}_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                del data
                gc.collect()
                save()
    finally:
        save()
    summary = pd.DataFrame(rows)
    return {"status": pd.DataFrame(states), "summary": summary, "aggregate": _aggregate(summary),
            "paired_differences": _paired(summary), "summary_dir": output, "results": results}
