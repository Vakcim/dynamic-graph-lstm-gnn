#!/usr/bin/env python3
"""Inspect saved graph rules on prepared windows; never train or edit results.

Run with the same Python environment used for the experiments. The executable
imports the project's hash-verified ForecastData and LSTMGNN implementations.
It loads no checkpoints and calculates no new forecasting scores.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sampled_positions(length, count, use_all=False):
    if length <= 0:
        return np.empty(0, dtype=np.int64)
    if use_all or count >= length:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, num=count, dtype=np.int64)


def support_distance(left, right):
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left ^ right) / union) if union else 0.0


def graph_stats(adjacency, prefix):
    positive = adjacency > 0
    counts = positive.sum(axis=1)
    sums = adjacency.sum(axis=1)
    return {
        prefix + "_edges": int(positive.sum()),
        prefix + "_zero_rows": int(np.count_nonzero(counts == 0)),
        prefix + "_row_sum_min": float(sums.min()),
        prefix + "_row_sum_max": float(sums.max()),
        prefix + "_nonzero_row_sum_max_error": float(
            np.max(np.abs(sums[counts > 0] - 1))
        ) if np.any(counts > 0) else 0.0,
        prefix + "_zero_row_indices": json.dumps(np.flatnonzero(counts == 0).tolist()),
        prefix + "_row_sums": json.dumps(sums.tolist(), separators=(",", ":")),
    }


def choose_summary(project):
    candidates = sorted((project / "results" / "summaries" / "gnn_hpo").glob("*/summary.csv"))
    if not candidates:
        raise FileNotFoundError("No results/summaries/gnn_hpo/*/summary.csv found")
    return candidates[-1]


def selected_inputs(project, summary, dataset):
    with summary.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["dataset"] == dataset
                and r["mode"] == "M1" and r["split"] == "val"
                and int(float(r["seed"])) == 0]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one selected {dataset}/M1/seed0/val row, got {len(rows)}")
    row = rows[0]
    selection_id = row["selection_id"]
    selection_files = [p for p in (project / "results" / dataset / "gnn_search").rglob("selection.json")
                       if p.parent.name == selection_id]
    if len(selection_files) != 1:
        raise ValueError(f"Cannot uniquely resolve selection {selection_id} for {dataset}")
    selection_file = selection_files[0]
    protocol_file = selection_file.parents[2] / "study_protocol.json"
    protocol = read_json(protocol_file)
    selection = read_json(selection_file)
    run_dir = project / "results" / dataset / "gnn_hpo_runs" / Path(row["output_dir"]).name
    run = read_json(run_dir / "run.json")
    params = selection["params"]
    if (run["dataset"] != dataset or run["mode"] != "M1" or run["seed"] != 0
            or run["params"] != params or run["config_id"] != row["config_id"]):
        raise ValueError("Selected summary, selection and saved M1 run are inconsistent")
    mismatches = {}
    for name, expected in protocol["code_sha256"].items():
        source = project / "src" / name
        actual = sha256(source) if source.is_file() else None
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    if mismatches:
        raise ValueError("Project source differs from the selected study: " + json.dumps(mismatches))
    for name, expected in run["identity"]["code_sha256"].items():
        if sha256(project / "src" / name) != expected:
            raise ValueError("Saved M1 run source differs from project: " + name)
    graph_file = run_dir / "static_graph.npy"
    if sha256(graph_file) != run["file_sha256"]["static_graph.npy"]:
        raise ValueError("Saved static_graph.npy checksum mismatch")
    return row, params, protocol, run, graph_file, selection_file


def diagnose_dataset(args, project, data_root, output, summary, dataset):
    row, params, protocol, run, graph_file, selection_file = selected_inputs(project, summary, dataset)
    # Import only after validating the exact experiment source files.
    import torch
    from forecast_data import ForecastData
    from forecast_models import LSTMGNN, build_adjacency

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = ForecastData(data_root / dataset, verify_hashes=True)
    if data.provenance != protocol["data"] or data.provenance != run["identity"]["data"]:
        raise ValueError("Prepared data, normalization or node order differs from selected study/run")
    anchor = np.load(graph_file, allow_pickle=False)
    common = dict(n_nodes=len(data.nodes), hidden=params["hidden_size"],
                  top_k=params["top_k"], static_adjacency=anchor,
                  layers=params["num_layers"], dropout=params["dropout"])
    # These untrained objects are used solely for graph_adjacency(); learned
    # temporal and projection weights are not accessed and no forward() runs.
    fixed = LSTMGNN(graph_mode="static", **common).eval()
    weighted = LSTMGNN(graph_mode="fixed_edges_dynamic_weights", **common).eval()
    fixed_effective = fixed.static_adjacency.cpu().numpy()
    anchor_support = fixed_effective > 0
    rows = []
    split_summaries = {}
    limit = {"train": args.train_windows, "val": args.val_windows, "test": args.test_windows}
    for split in ("train", "val", "test"):
        targets = data.target_rows[split]
        positions = sampled_positions(len(targets), limit[split], args.all_windows)
        previous_support, previous_origin = None, None
        split_records = []
        for start in range(0, len(positions), args.batch_size):
            batch_positions = positions[start:start + args.batch_size]
            batch_targets = targets[batch_positions]
            windows = [data.input_window(int(t) - 1)[0] for t in batch_targets]
            tensor = torch.from_numpy(np.stack(windows))
            with torch.no_grad():
                a1 = fixed.graph_adjacency(tensor).cpu().numpy()
                a2 = weighted.graph_adjacency(tensor).cpu().numpy()
                a3 = build_adjacency(tensor, top_k=params["top_k"]).cpu().numpy()
            for offset, target in enumerate(batch_targets):
                origin = int(target) - 1
                window = windows[offset][..., 0]
                varying = window.max(axis=0) > window.min(axis=0)
                valid_allowed = anchor_support & varying[:, None] & varying[None, :]
                diff = np.abs(a1[offset] - a2[offset])
                support3 = a3[offset] > 0
                record = {
                    "dataset": dataset, "split": split,
                    "sample_position": int(batch_positions[offset]),
                    "target_row": int(target), "origin_row": origin,
                    "origin_time": str(data.times[origin]),
                    "top_k": params["top_k"],
                    "constant_nodes": int(np.count_nonzero(~varying)),
                    "constant_node_names": json.dumps([data.nodes[i] for i in np.flatnonzero(~varying)]),
                    "M1_M2_exact_equal": bool(np.array_equal(a1[offset], a2[offset])),
                    "M1_M2_max_abs_difference": float(diff.max()),
                    "M1_M2_mean_abs_difference": float(diff.mean()),
                    "M1_M2_rows_different": int(np.count_nonzero(np.any(diff > 0, axis=1))),
                    "M2_zero_rows_with_varying_allowed_pair": int(np.count_nonzero(
                        (np.sum(a2[offset], axis=1) == 0) & np.any(valid_allowed, axis=1))),
                    "M3_support_jaccard_distance_vs_M1": support_distance(support3, anchor_support),
                    "M3_rows_changed_vs_M1": int(np.count_nonzero(np.any(support3 != anchor_support, axis=1))),
                    "previous_sampled_origin_gap_rows": (origin - previous_origin) if previous_origin is not None else None,
                    "M3_support_jaccard_distance_vs_previous_sampled_window": (
                        support_distance(support3, previous_support) if previous_support is not None else None),
                }
                for mode, adjacency in (("M1", a1[offset]), ("M2", a2[offset]), ("M3", a3[offset])):
                    record.update(graph_stats(adjacency, mode))
                rows.append(record)
                split_records.append(record)
                previous_support, previous_origin = support3.copy(), origin
        if split_records:
            split_summaries[split] = {
                "available_windows": len(targets), "checked_windows": len(split_records),
                "sample_policy": "all kept windows" if args.all_windows else "evenly spaced kept windows",
                "M1_M2_exact_equal_windows": sum(r["M1_M2_exact_equal"] for r in split_records),
                "M1_M2_max_abs_difference": max(r["M1_M2_max_abs_difference"] for r in split_records),
                "M2_windows_with_zero_rows": sum(r["M2_zero_rows"] > 0 for r in split_records),
                "M3_windows_with_zero_rows": sum(r["M3_zero_rows"] > 0 for r in split_records),
                "constant_nodes_mean": float(np.mean([r["constant_nodes"] for r in split_records])),
                "M3_support_jaccard_distance_vs_M1_mean": float(np.mean([
                    r["M3_support_jaccard_distance_vs_M1"] for r in split_records])),
            }
    csv_path = output / f"{dataset}_windows.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {
        "dataset": dataset, "status": "completed", "nodes": data.nodes,
        "selected_config_id": row["config_id"], "selected_params": params,
        "selection_file": str(selection_file), "static_graph_file": str(graph_file),
        "static_graph_sha256": sha256(graph_file), "source_hashes_checked": protocol["code_sha256"],
        "prepared_data_provenance_matches": True,
        "splits": split_summaries, "windows_csv": csv_path.name,
        "notes": [
            "No training, checkpoint loading, prediction scoring or model selection was performed.",
            "M1/M2 use the project's exact LSTMGNN.graph_adjacency; M3 uses exact build_adjacency.",
            "A sampled-window transition may skip origins; inspect previous_sampled_origin_gap_rows.",
            "Constant nodes are detected on the exact filled/normalized float32 graph input.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["moex", "metr_la"])
    parser.add_argument("--summary", type=Path, help="Defaults to latest results/summaries/gnn_hpo/*/summary.csv")
    parser.add_argument("--all", action="store_true", dest="all_windows", help="Check every kept window")
    parser.add_argument("--train-windows", type=int, default=256)
    parser.add_argument("--val-windows", type=int, default=128)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.train_windows, args.val_windows, args.test_windows, args.batch_size) < 1:
        parser.error("Window counts and batch size must be positive")
    project = args.project_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve() if args.data_root else project / "data" / "processed"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output.expanduser().resolve() if args.output else project / "artifacts/diagnostics" / f"graph_diagnostics_{timestamp}"
    # Preserve all existing experiment results and previous diagnostic files.
    results_root = (project / "results").resolve()
    if output == results_root or results_root in output.parents:
        parser.error("Choose an output outside results/ to preserve experiment files")
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    summary = args.summary.expanduser().resolve() if args.summary else choose_summary(project)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project / "src"))
    report = {
        "protocol": "read-only-graph-window-diagnostics-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project), "data_root": str(data_root), "summary_file": str(summary),
        "script_sha256": sha256(Path(__file__).resolve()),
        "summary_sha256": sha256(summary),
        "settings": {"datasets": args.datasets, "all_windows": args.all_windows,
                     "train_windows": args.train_windows, "val_windows": args.val_windows,
                     "test_windows": args.test_windows, "batch_size": args.batch_size},
        "datasets": [],
    }
    failed = False
    for dataset in args.datasets:
        print(f"Checking {dataset}...", flush=True)
        try:
            report["datasets"].append(diagnose_dataset(args, project, data_root, output, summary, dataset))
        except Exception as exc:
            failed = True
            report["datasets"].append({"dataset": dataset, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"{dataset}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    (output / "graph_diagnostics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = output.with_name(output.name + ".zip")
    if archive.exists():
        raise FileExistsError(f"Archive already exists; choose a different --output: {archive}")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        handle.write(Path(__file__).resolve(), "audit_graph_windows.py")
        for path in sorted(output.iterdir()):
            if path.is_file():
                handle.write(path, path.name)
    print(f"Report: {output / 'graph_diagnostics.json'}")
    print(f"Archive: {archive}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
