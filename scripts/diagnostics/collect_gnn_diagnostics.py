#!/usr/bin/env python3
"""Export existing experiment artifacts; Python 3.9+, no training or dependencies."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime
import zipfile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--batch", default="20261205T201437_620500Z")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    root = args.project_root.resolve()
    summary_dir = root / "results" / "summaries" / "gnn_hpo" / args.batch
    summary = summary_dir / "summary.csv"
    if not summary.is_file():
        ap.error("Не найдена сводка: " + str(summary))

    def read_rows(path):
        with path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def relocated(value):
        parts = Path(value).parts
        if "results" not in parts:
            raise ValueError("В output_dir нет компонента results: " + value)
        p = root.joinpath(*parts[parts.index("results"):]).resolve()
        if not p.is_relative_to(root / "results"):
            raise ValueError("Недопустимый output_dir: " + value)
        return p

    rows = [x for x in read_rows(summary) if x["split"] == "test"]
    expected = {(ds, mode, seed) for ds in ("synthetic", "moex", "metr_la")
                for mode in ("M0", "M1", "M2", "M3") for seed in range(3)}
    gnn = [x for x in rows if x["mode"] in {"M0", "M1", "M2", "M3"}]
    keys = [(x["dataset"], x["mode"], int(x["seed"])) for x in gnn]
    if set(keys) != expected or len(keys) != 36:
        ap.error("В сводке ожидаются ровно 36 выбранных GNN runs.")
    persistence = [x for x in rows if x["mode"] == "persistence"]
    if len(persistence) != 3 or {x["dataset"] for x in persistence} != {"synthetic", "moex", "metr_la"}:
        ap.error("В сводке ожидаются три persistence runs.")

    files = {}
    missing = []
    mismatches = []
    selected = []
    checked = 0

    def add(path, arcname=None, required=False, expected_sha=None):
        nonlocal checked
        if arcname is None:
            arcname = path.relative_to(root).as_posix()
        if not path.is_file():
            if required:
                missing.append(arcname)
            return
        if path.is_symlink():
            # Retain bytes under the artifact's declared archive path.
            path = path.resolve()
        if expected_sha:
            checked += 1
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected_sha:
                mismatches.append({"path": arcname, "expected": expected_sha, "actual": actual})
        if arcname in files and files[arcname] != path:
            raise ValueError("Коллизия пути в архиве: " + arcname)
        files[arcname] = path

    def collect_run(row, role):
        directory = relocated(row["output_dir"])
        run_path = directory / "run.json"
        if not run_path.is_file():
            raise ValueError("Нет актуального run.json: " + str(run_path))
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("status") != "completed" or run["dataset"] != row["dataset"] or int(run["seed"]) != int(float(row["seed"])):
            raise ValueError("Несогласованные метаданные: " + str(run_path))
        if run.get("config_id") != row.get("config_id"):
            raise ValueError("Несогласованная конфигурация: " + str(run_path))
        if role == "gnn" and run["mode"] != row["mode"]:
            raise ValueError("Несогласованная конфигурация: " + str(run_path))
        names = {"run.json"}
        for split in ("val", "test"):
            names.update({split + "_losses.csv", split + "_per_node.csv", split + "_metrics.json"})
            if row["dataset"] == "moex":
                names.add(split + "_predictions.npz")
        if role != "persistence":
            names.update({"history.csv", "normalization.json"})
        if role == "gnn":
            names.update({"graph.json", "static_graph.npy"})
        for name in sorted(names):
            add(directory / name, required=True, expected_sha=run.get("file_sha256", {}).get(name))
        add(directory / "target_coverage.csv",
            required="target_coverage.csv" in run.get("file_sha256", {}),
            expected_sha=run.get("file_sha256", {}).get("target_coverage.csv"))
        for path in sorted(directory.glob("*graph_diagnostics*")):
            if path.is_file() and path.suffix in {".json", ".csv", ".npz"}:
                add(path)
        selected.append({"dataset": row["dataset"], "role": role,
                         "mode": row.get("mode", "lstm_tpe"), "seed": int(float(row["seed"])),
                         "directory": directory.relative_to(root).as_posix()})

    for row in gnn:
        collect_run(row, "gnn")
    for row in persistence:
        collect_run(row, "persistence")

    # Match the exact LSTM experiment already used in the comparison.
    lstm_dir = root / "results/summaries/lstm_tpe/20261202T105511_582946Z"
    lstm_summary = lstm_dir / "summary.csv"
    lstm_rows = []
    if lstm_summary.is_file():
        lstm_rows = [x for x in read_rows(lstm_summary)
                     if x["dataset"] == "moex" and x["model"] == "lstm_tpe" and x["split"] == "test"]
    if len(lstm_rows) != 3 or {int(float(x["seed"])) for x in lstm_rows} != {0, 1, 2}:
        raise ValueError("Не найдены три выбранных MOEX LSTM seed в " + str(lstm_summary))
    for row in lstm_rows:
        collect_run(row, "lstm_tpe")

    for folder in (summary_dir, lstm_dir):
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix in {".json", ".csv"}:
                add(p)
    for ds in ("synthetic", "moex", "metr_la"):
        for tag in ("gnn_search/gnn_hpo_v1", "lstm_search/lstm_tpe_v1"):
            for p in sorted((root / "results" / ds / tag).rglob("*")):
                if p.is_file() and p.name in {"study_protocol.json", "study.json", "selection.json", "candidates.csv", "evaluation.json", "trials.csv"}:
                    add(p)

    # Small metadata files only; input panels and checkpoints stay untouched.
    data_roots = {root / "data"}
    for p in (root / "results/summaries").rglob("batch.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        if j.get("data_root"):
            data_roots.add(Path(j["data_root"]).expanduser())
    data_names = {"schema.json", "manifest.json", "calendar.csv", "samples.csv", "target_coverage.csv"}
    data_root_report = []
    for index, folder in enumerate(sorted(data_roots)):
        found = []
        if folder.is_dir():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.name in data_names:
                    arcname = (p.relative_to(root).as_posix() if p.is_relative_to(root)
                               else "external_data/root_" + str(index) + "/" + p.relative_to(folder).as_posix())
                    add(p, arcname=arcname)
                    found.append(arcname)
        data_root_report.append({"root": str(folder), "exists": folder.is_dir(), "included": found})

    for p in sorted(root.glob("forecast_*.py")):
        add(p)
    for p in sorted((root / "src").rglob("forecast_*.py")):
        add(p)

    git_info = {}
    for key, command in (("commit", ["git", "rev-parse", "HEAD"]),
                         ("status", ["git", "status", "--porcelain"])):
        try:
            result = subprocess.run(command, cwd=root, text=True, capture_output=True, timeout=15)
            git_info[key] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            git_info[key] = None

    report = {"purpose": "posthoc diagnostics export; no training or result changes",
              "project_root": str(root), "batch": args.batch,
              "selected_runs": selected, "included_files": len(files),
              "missing_required": sorted(set(missing)), "sha256_checked": checked,
              "sha256_mismatches": mismatches, "data_roots": data_root_report, "git": git_info}
    if args.output is None:
        (root / "artifacts/diagnostics").mkdir(parents=True, exist_ok=True)
    archive = (args.output or root / "artifacts/diagnostics" / ("gnn_diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".zip")).resolve()
    if archive.exists():
        raise ValueError("Архив уже существует: " + str(archive))
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("collection_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("Готово:", archive)
    print("Запуски: 36 GNN + 3 persistence + 3 MOEX LSTM.")
    print("Файлов:", len(files), "; размер:", round(archive.stat().st_size / 1024**2, 2), "МБ")
    print("Недостающих файлов:", len(set(missing)), "; несовпадений SHA256:", len(mismatches))
    if missing or mismatches:
        print("Приложи архив как есть: подробности записаны в collection_report.json.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit("Ошибка: " + str(error))
