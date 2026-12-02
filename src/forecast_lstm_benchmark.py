"""Validation-only LSTM selection, fixed persistence comparison and batch export."""

import gc
import hashlib
import json
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from forecast_data import load_data
from forecast_experiment import Persistence, evaluate_model
from forecast_lstm_search import LSTMSearch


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


def _write_csv(path, frame):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


@contextmanager
def _one_writer(path):
    """Use a separate Linux lock for the complete search/selection workflow."""
    import fcntl

    with Path(path).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another notebook is already running this LSTM study") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _config_id(params):
    return _json_hash(params)[:12]


def _std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def _verify_files(folder, report):
    for name, checksum in report["file_sha256"].items():
        path = folder / name
        if not path.is_file() or _sha_file(path) != checksum:
            raise RuntimeError("Saved baseline checksum mismatch: " + str(path))


def _baseline(session, splits):
    """Score the unchanged baseline once, on exactly the loader's saved masks."""
    folder = session.study_dir / "persistence"
    folder.mkdir(exist_ok=True)
    run_file = folder / "run.json"
    identity = {"model": "persistence", "protocol": session.protocol,
                "batch_size": 32, "device": "cpu", "trainable_parameters": 0}
    if run_file.is_file():
        report = json.loads(run_file.read_text(encoding="utf-8"))
        if report["identity"] != identity:
            raise RuntimeError("Saved baseline identity does not match the current data")
        _verify_files(folder, report)
    else:
        report = {"identity": identity, "model": "persistence", "dataset": session.dataset_name,
                  "metrics": {}, "fit_seconds": 0.0, "trainable_parameters": 0,
                  "output_dir": str(folder), "status": "completed"}
    torch.set_num_threads(int(session.training["cpu_threads"]))
    for split in splits:
        if split not in report["metrics"]:
            report["metrics"][split] = evaluate_model(
                Persistence(), session.data, session.dataset_name, split,
                {"batch_size": 32}, torch.device("cpu"), output=folder,
            )
    report["file_sha256"] = {
        path.name: _sha_file(path) for path in sorted(folder.iterdir())
        if path.is_file() and path.name != "run.json"
    }
    _write_json(run_file, report)
    return report


def _score_row(dataset, model, split, metrics, primary, *, seed=None, params=None,
               config_id=None, report=None):
    report = report or {}
    return {"dataset": dataset, "model": model, "seed": seed, "split": split,
            "primary_metric": primary, "primary_score": metrics[primary],
            "mae": metrics["mae"], "rmse": metrics["rmse"], "qlike": metrics.get("qlike"),
            "n_observed": metrics["n_observed"], "n_origins": metrics["n_origins"],
            "config_id": config_id, "best_epoch": report.get("best_epoch"),
            "parameters": report.get("trainable_parameters", 0),
            "fit_seconds": report.get("fit_seconds", 0.0),
            "output_dir": report["output_dir"], "params_json": json.dumps(params or {}, sort_keys=True)}


def _aggregate(summary):
    rows = []
    for (dataset, model, split), part in summary.groupby(["dataset", "model", "split"], sort=False):
        if part["n_observed"].nunique() != 1 or part["n_origins"].nunique() != 1:
            raise RuntimeError("Seed runs did not evaluate identical target coverage")
        row = {"dataset": dataset, "model": model, "split": split,
               "primary_metric": part["primary_metric"].iloc[0], "n_runs": len(part),
               "n_observed_per_run": int(part["n_observed"].iloc[0]),
               "n_origins_per_run": int(part["n_origins"].iloc[0])}
        for metric in ("primary_score", "mae", "rmse", "qlike"):
            values = part[metric].dropna().to_numpy(dtype=float)
            row[metric + "_mean"] = float(values.mean()) if len(values) else None
            row[metric + "_std"] = _std(values) if len(values) else None
        rows.append(row)
    return pd.DataFrame(rows)


def run_lstm_benchmark(data, dataset_name, results_root, *, run_tag="lstm_tpe_v1",
                       n_trials=12, n_finalists=2, final_seeds=(0, 1, 2),
                       training=None, space=None, sampler_seed=2026, train_seed=0,
                       n_startup_trials=4, evaluate_test=True):
    """Select a configuration by mean validation error, then score its seed runs.

    No ensemble is formed, and a lucky training seed is never selected.
    The validation period is reused for early stopping and model selection;
    the existing test period is an exploratory evaluation after the prior pilot.
    """
    if isinstance(n_finalists, bool) or int(n_finalists) != n_finalists or n_finalists < 1:
        raise ValueError("n_finalists must be a positive integer")
    final_seeds = tuple(final_seeds)
    if (not final_seeds or len(set(final_seeds)) != len(final_seeds) or
            any(isinstance(seed, bool) or int(seed) != seed or seed < 0 for seed in final_seeds)):
        raise ValueError("final_seeds must contain distinct nonnegative integers")
    final_seeds = tuple(int(seed) for seed in final_seeds)
    session = LSTMSearch(data, dataset_name, results_root, run_tag=run_tag,
                         training=training, space=space, sampler_seed=sampler_seed,
                         train_seed=train_seed, n_startup_trials=n_startup_trials)
    with _one_writer(session.study_dir / "benchmark.lock"):
        trials = session.search(n_trials=n_trials)
        configs = session.top_configs(int(n_finalists))
        if not configs:
            raise RuntimeError("No completed finite LSTM trial is available for selection")
        refit_rows, candidates, candidate_runs = [], [], {}
        for candidate in configs:
            params = candidate["params"]
            config_id = _config_id(params)
            print(f"Validation refits: {dataset_name} config={config_id}", flush=True)
            reports = [session.fit(params, seed) for seed in final_seeds]
            candidate_runs[config_id] = reports
            scores = [report["metrics"]["val"][session.primary] for report in reports]
            candidates.append({"config_id": config_id, "search_trial": candidate["trial_number"],
                               "search_val_primary": candidate["score"],
                               "val_primary_mean": float(np.mean(scores)),
                               "val_primary_std": _std(scores), "n_seeds": len(scores),
                               **params, "params_json": json.dumps(params, sort_keys=True)})
            for seed, report in zip(final_seeds, reports):
                row = _score_row(dataset_name, "lstm_tpe", "val", report["metrics"]["val"],
                                 session.primary, seed=seed, params=params,
                                 config_id=config_id, report=report)
                refit_rows.append(row)
        candidates = pd.DataFrame(candidates).sort_values(
            ["val_primary_mean", "params_json"], kind="stable").reset_index(drop=True)
        best_id = candidates.iloc[0]["config_id"]
        best_params = json.loads(candidates.iloc[0]["params_json"])
        selected_reports = candidate_runs[best_id]
        selection = {
            "rule": "minimum mean validation primary score across the declared training seeds",
            "test_used_for_selection": False, "refit_on": "train only; early stopping uses val",
            "primary_metric": session.primary, "final_seeds": list(final_seeds),
            "n_finalists_requested": int(n_finalists),
            "best_config_id": best_id, "best_params": best_params,
            "candidate_scores": [{"config_id": row["config_id"],
                                  "val_primary_mean": row["val_primary_mean"],
                                  "params_json": row["params_json"]}
                                 for row in candidates.to_dict("records")],
            "study_protocol_sha256": _json_hash(session.protocol),
            "selection_code_sha256": _sha_file(__file__),
        }
        selection_id = _json_hash(selection)[:12]
        selection_dir = session.study_dir / "selections" / selection_id
        selection_dir.mkdir(parents=True, exist_ok=True)
        # Freeze the decision on disk before requesting any test score.
        _write_json(selection_dir / "selection.json", selection)
        _write_json(selection_dir / "best_params.json", best_params)
        _write_csv(selection_dir / "candidates.csv", candidates)
        _write_csv(selection_dir / "refit_scores.csv", pd.DataFrame(refit_rows))
        splits = ("val", "test") if evaluate_test else ("val",)
        score_rows = []
        for report in selected_reports:
            for split in splits:
                metrics = session.evaluate(report, split)
                score_rows.append(_score_row(
                    dataset_name, "lstm_tpe", split, metrics, session.primary,
                    seed=report["seed"], params=best_params, config_id=best_id, report=report,
                ))
        baseline = _baseline(session, splits)
        for split in splits:
            score_rows.append(_score_row(dataset_name, "persistence", split,
                                         baseline["metrics"][split], session.primary, report=baseline))
        summary = pd.DataFrame(score_rows)
        comparison = _aggregate(summary)
        _write_csv(selection_dir / "summary.csv", summary)
        _write_csv(selection_dir / "comparison.csv", comparison)
        _write_json(selection_dir / "evaluation.json", {
            "selection_id": selection_id, "evaluate_test": bool(evaluate_test),
            "test_role": "exploratory; the test period was already examined in the initial pilot",
            "aggregation": "mean and sample standard deviation over individual seed models; no ensemble",
            "n_search_trials_requested": int(n_trials), "n_trials_recorded": len(trials),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        print("Selected:", dataset_name, best_params, flush=True)
        print("Reports:", selection_dir, flush=True)
        return {"dataset": dataset_name, "study_dir": session.study_dir,
                "selection_dir": selection_dir, "summary": summary, "comparison": comparison,
                "trials": trials, "candidates": candidates, "best_params": best_params,
                "best_config_id": best_id, "reports": selected_reports, "baseline": baseline}


def run_lstm_batch(project_root, *, datasets=("synthetic", "moex", "metr_la"),
                    results_root=None, **settings):
    """Load one panel at a time; save progress even if another dataset fails."""
    project_root = Path(project_root).resolve()
    datasets = tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or any(
            name not in ("synthetic", "moex", "metr_la") for name in datasets):
        raise ValueError("Choose distinct datasets: synthetic, moex, metr_la")
    results_root = Path(results_root).resolve() if results_root is not None else project_root / "results"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = results_root / "summaries" / "lstm_tpe" / stamp
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "request.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root), "results_root": str(results_root),
        "datasets": list(datasets), "settings": settings,
    })
    results, parts, comparisons = [], [], []
    status = [{"dataset": name, "status": "pending", "error": "", "selection_dir": ""} for name in datasets]

    def save():
        statuses = pd.DataFrame(status)
        _write_csv(output / "status.csv", statuses)
        _write_csv(output / "errors.csv", statuses.loc[statuses["status"].eq("failed")])
        _write_csv(output / "summary.csv", pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["dataset", "model", "seed", "split", "primary_metric", "primary_score"]))
        _write_csv(output / "comparison.csv", pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame(
            columns=["dataset", "model", "split", "primary_metric", "primary_score_mean"]))

    save()
    try:
        for item in status:
            data = None
            item["status"] = "running"
            save()
            try:
                print("\n=== LSTM TPE:", item["dataset"], "===", flush=True)
                data = load_data(project_root / "data" / "processed" / item["dataset"], verify_hashes=True)
                print("Nodes:", len(data.nodes), "history:", data.history,
                      "samples:", {split: len(data.dataset(split)) for split in ("train", "val", "test")}, flush=True)
                result = run_lstm_benchmark(data, item["dataset"], results_root, **settings)
                results.append(result)
                parts.append(result["summary"])
                comparisons.append(result["comparison"])
                item.update(status="completed", selection_dir=str(result["selection_dir"]))
            except Exception as exc:
                item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                del data
                gc.collect()
                save()
    finally:
        for item in status:
            if item["status"] == "running":
                item["status"] = "interrupted"
        save()
    return {"results": results, "status": pd.DataFrame(status), "summary_dir": output,
            "summary": pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(),
            "comparison": pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()}
