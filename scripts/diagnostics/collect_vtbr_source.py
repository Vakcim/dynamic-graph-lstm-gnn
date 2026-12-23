#!/usr/bin/env python3
"""Collect existing MOEX/VTBR source artifacts without modifying data or networking.

Run with Python 3.9+ from the repository root. Only the standard library is used.
Raw files are copied verbatim into ZIP; no price adjustment or RV calculation occurs.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile


VERSION = "vtbr-source-export-v1"
RAW_EXTENSIONS = {".csv", ".json", ".jsonl", ".gz", ".parquet", ".npz"}
RAW_METADATA = {
    "configuration.json", "candle_plan.json", "universe.json", "summary.json",
    "checkpoint.json",
}
REPORTS = (
    "daily_panel.csv", "source_requests.csv", "stocks.csv", "selection_audit.csv",
    "quality_by_split.csv",
)
PATH_COLUMNS = {
    "file", "path", "file_path", "output_path", "output_file", "cache_file",
    "cache_path", "local_path", "raw_path", "filename",
}
SECID_COLUMNS = {"secid", "ticker", "symbol", "security", "security_id", "instrument"}


def safe_arcname(name):
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(
        part in {"", ".", ".."} or "\\" in part or ":" in part or "\0" in part
        for part in p.parts
    ):
        raise ValueError("Unsafe archive path: " + name)
    return p.as_posix()


def inside(path, folder):
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except (OSError, RuntimeError):
        return False


def ordinary_file(path):
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (OSError, RuntimeError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--output", type=Path)
    ap.add_argument("--raw-budget-mb", type=float, default=100.0,
                    help="Maximum total uncompressed raw bytes, decimal MB (default: 100).")
    args = ap.parse_args()
    if not math.isfinite(args.raw_budget_mb) or args.raw_budget_mb <= 0:
        ap.error("--raw-budget-mb must be finite and positive")
    root = args.project_root.expanduser().resolve()
    if not root.is_dir():
        ap.error("Project directory does not exist: " + str(root))
    raw_budget = int(args.raw_budget_mb * 1_000_000)
    if raw_budget < 1:
        ap.error("Raw budget must permit at least one byte")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if args.output is None:
        (root / "artifacts/diagnostics").mkdir(parents=True, exist_ok=True)
    archive = (args.output or root / "artifacts/diagnostics" / ("vtbr_source_" + timestamp + ".zip")).expanduser().resolve()
    if archive.exists():
        ap.error("Refusing to overwrite an existing archive: " + str(archive))
    if not archive.parent.is_dir():
        ap.error("Output directory does not exist: " + str(archive.parent))

    report = {
        "collector_version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root), "target": {"secid": "VTBR", "date": "2025-04-28"},
        "scope": "Existing files only; no downloads, training, price adjustment or RV recomputation.",
        "raw_budget_bytes": raw_budget, "raw_bytes_included": 0,
        "prepared_roots": [], "raw_roots": [], "included": [], "duplicates": [],
        "missing": [], "skipped": [], "metadata_errors": [],
        "source_request_vtbr_rows": [], "source_request_path_hints": [],
        "sha256_mismatches": [], "raw_candles_status": "not_found",
    }
    expected_hashes = {}
    entries = {}
    physical_files = {}
    prepared_sources = []
    raw_root_candidates = set()

    def log_skip(path, reason, **details):
        report["skipped"].append({"source": str(path), "reason": reason, **details})

    def read_json(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object")
            return data
        except (OSError, ValueError, UnicodeError) as error:
            report["metadata_errors"].append({"source": str(path), "error": str(error)})
            return {}

    def declare_hash(path, value, origin):
        if isinstance(value, str) and len(value) == 64:
            expected_hashes.setdefault(str(path.resolve()), {})[origin] = value.lower()

    # These are explicit project locations and previously recorded project data roots.
    prepared_parents = {root / "data" / "processed"}
    for batch in sorted((root / "results" / "summaries").rglob("batch.json")):
        data_root = read_json(batch).get("data_root")
        if isinstance(data_root, str) and data_root and "://" not in data_root:
            p = Path(data_root).expanduser()
            prepared_parents.add((p if p.is_absolute() else root / p).resolve())

    # Include the exact old acquisition root, its project-local relocation, and data/raw.
    raw_root_candidates.add(root / "data" / "raw")
    for parent_index, parent in enumerate(sorted(prepared_parents)):
        for dataset in ("moex", "moex_rv_v1"):
            folder = parent / dataset
            manifest_path = folder / "manifest.json"
            manifest = read_json(manifest_path) if manifest_path.is_file() else {}
            info = {"root": str(folder), "exists": folder.is_dir(), "dataset": dataset}
            report["prepared_roots"].append(info)
            if not folder.is_dir():
                report["missing"].append({"kind": "prepared_root", "source": str(folder)})
                continue
            prefix = "prepared/root_" + str(parent_index) + "/" + dataset
            if dataset == "moex":
                names = ["schema.json", "manifest.json", "calendar.csv", "samples.csv"]
                names += ["reports/" + name for name in REPORTS]
            else:
                names = ["schema.json", "manifest.json", "calendar.csv"] + list(REPORTS)
                # Small context panels; deliberately exclude train/validation/test window tables.
                names += ["rv_wide.csv", "log_rv_wide.csv", "observed_mask.csv", "window_audit.csv"]
            required = {"schema.json", "manifest.json", "calendar.csv"}
            if dataset == "moex":
                required |= {"samples.csv"} | {"reports/" + name for name in REPORTS}
            for name in names:
                p = folder / name
                if not inside(p, folder):
                    log_skip(p, "prepared_path_outside_declared_root")
                    continue
                if ordinary_file(p):
                    prepared_sources.append((p, prefix + "/" + name, "prepared"))
                elif name in required:
                    report["missing"].append({"kind": "prepared_file", "source": str(p)})
            hashes = manifest.get("file_sha256", {}) if dataset == "moex" else manifest.get("output_sha256", {})
            if isinstance(hashes, dict):
                for name, value in hashes.items():
                    target = folder / str(name)
                    if inside(target, folder):
                        declare_hash(target, value, str(manifest_path))
            raw_value = manifest.get("configuration", {}).get("raw") if isinstance(manifest.get("configuration"), dict) else None
            if isinstance(raw_value, str) and raw_value and "://" not in raw_value:
                p = Path(raw_value).expanduser()
                old_raw = (p if p.is_absolute() else root / p).resolve()
                raw_root_candidates.add(old_raw)
                indices = [i for i, part in enumerate(p.parts) if part == "data"]
                if indices:
                    raw_root_candidates.add(root.joinpath(*p.parts[indices[-1]:]).resolve())

    raw_roots = sorted({p.resolve() for p in raw_root_candidates})
    for folder in raw_roots:
        report["raw_roots"].append({"root": str(folder), "exists": folder.is_dir()})

    # CSVs are only read as data; URLs, expressions and download instructions are never executed.
    hinted_files = set()
    explicitly_vtbr_hints = set()
    for path, _, _ in prepared_sources:
        if path.name != "source_requests.csv":
            continue
        try:
            with path.open(newline="", encoding="utf-8-sig") as f:
                sample = f.read(4096)
                f.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                except csv.Error:
                    dialect = csv.excel
                for number, row in enumerate(csv.DictReader(f, dialect=dialect), 2):
                    values = [str(value) for value in row.values() if value is not None]
                    if not any("VTBR" in value.upper() for value in values):
                        continue
                    explicit_vtbr = any(
                        column is not None and column.casefold().strip() in SECID_COLUMNS
                        and isinstance(value, str) and value.strip().upper() == "VTBR"
                        for column, value in row.items()
                    )
                    report["source_request_vtbr_rows"].append({"source": str(path), "line": number, "row": row})
                    for column, value in row.items():
                        if column is None or column.casefold().strip() not in PATH_COLUMNS or not isinstance(value, str) or not value.strip():
                            continue
                        value = value.strip()
                        if "://" in value:
                            report["source_request_path_hints"].append({"value": value, "status": "URL_not_followed"})
                            continue
                        p = Path(value).expanduser()
                        candidates = [p] if p.is_absolute() else [root / p] + [folder / p for folder in raw_roots]
                        followed = False
                        for candidate in candidates:
                            if any(inside(candidate, folder) for folder in raw_roots):
                                canonical = candidate.resolve()
                                hinted_files.add(canonical)
                                if explicit_vtbr:
                                    explicitly_vtbr_hints.add(canonical)
                                followed = True
                        report["source_request_path_hints"].append({"value": value, "explicit_VTBR_identifier": explicit_vtbr,
                            "status": "local_candidate" if followed else "outside_declared_raw_roots_not_followed"})
        except (OSError, UnicodeError, csv.Error) as error:
            report["metadata_errors"].append({"source": str(path), "error": str(error)})

    raw_sources = {}
    for index, folder in enumerate(raw_roots):
        if not folder.is_dir():
            continue
        candidates = set(folder.rglob("*")) | {p for p in hinted_files if inside(p, folder)}
        for path in sorted(candidates):
            if not ordinary_file(path):
                continue
            if not inside(path, folder):
                log_skip(path, "raw_symlink_outside_declared_root")
                continue
            relative = path.relative_to(folder)
            is_metadata = path.name in RAW_METADATA
            vtbr_named = any("VTBR" in part.upper() for part in relative.parts) or "VTBR" in folder.name.upper()
            verified_vtbr_hint = path.resolve() in explicitly_vtbr_hints
            is_candles = (vtbr_named or verified_vtbr_hint) and path.suffix.casefold() in RAW_EXTENSIONS and not is_metadata
            if not is_metadata and not is_candles:
                continue
            kind = "raw_metadata" if is_metadata else "raw_vtbr_candidate"
            arcname = "raw/root_" + str(index) + "/" + relative.as_posix()
            raw_sources[(str(path), arcname)] = (path, arcname, kind)

    raw_candidates = [item for item in raw_sources.values() if item[2] == "raw_vtbr_candidate"]
    report["raw_candidates_found"] = len({str(p.resolve()) for p, _, _ in raw_candidates})
    report["raw_files_included"] = 0
    report["raw_candle_candidates_included"] = 0

    archive_created = False
    try:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            archive_created = True
            sources = sorted(prepared_sources, key=lambda x: x[1])
            sources += sorted(raw_sources.values(), key=lambda x: (x[2] != "raw_metadata", x[1]))
            for path, candidate_name, kind in sources:
                try:
                    arcname = safe_arcname(candidate_name)
                except ValueError as error:
                    log_skip(path, "unsafe_archive_path", detail=str(error))
                    continue
                if path.resolve() == archive:
                    log_skip(path, "output_archive_excluded")
                    continue
                try:
                    st = path.stat()
                    physical_key = (st.st_dev, st.st_ino)
                    if physical_key in physical_files:
                        report["duplicates"].append({"source": str(path), "requested_archive_path": arcname, "included_as": physical_files[physical_key]})
                        continue
                    if arcname in entries:
                        raise ValueError("Archive path collision: " + arcname)
                    raw = kind.startswith("raw_")
                    remaining = raw_budget - report["raw_bytes_included"]
                    if raw and st.st_size > remaining:
                        log_skip(path, "raw_byte_budget", size_bytes=st.st_size, remaining_bytes=remaining)
                        continue
                    with path.open("rb") as f:
                        payload = f.read(remaining + 1) if raw else f.read()
                    if raw and len(payload) > remaining:
                        log_skip(path, "raw_byte_budget_file_grew", size_bytes=len(payload), remaining_bytes=remaining)
                        continue
                    digest = hashlib.sha256(payload).hexdigest()
                    z.writestr(arcname, payload)
                    entries[arcname] = str(path.resolve())
                    physical_files[physical_key] = arcname
                    saved = {"source": str(path), "archive_path": arcname, "kind": kind,
                             "size_bytes": len(payload), "sha256": digest}
                    expected = expected_hashes.get(str(path.resolve()), {})
                    if expected:
                        saved["expected_sha256"] = expected
                        for origin, value in expected.items():
                            if value != digest:
                                report["sha256_mismatches"].append({"source": str(path), "manifest": origin, "expected": value, "actual": digest})
                    report["included"].append(saved)
                    if raw:
                        report["raw_bytes_included"] += len(payload)
                        report["raw_files_included"] += 1
                        if kind == "raw_vtbr_candidate":
                            report["raw_candle_candidates_included"] += 1
                except OSError as error:
                    log_skip(path, "read_error", detail=str(error))
            if report["raw_candle_candidates_included"]:
                report["raw_candles_status"] = "VTBR_named_raw_candidates_included_content_not_yet_verified"
            elif report["raw_candidates_found"]:
                report["raw_candles_status"] = "candidates_found_but_none_included_see_skipped"
            else:
                report["raw_candles_status"] = "not_found_in_declared_project_raw_roots"
            report["included_file_count"] = len(entries)
            report["limitations"] = [
                "Filename/path matching identifies candidates; candle contents and the cause of VTBR RV on 2025-04-28 are not inferred.",
                "Missing old paths are recorded; no replacement data is downloaded or guessed.",
                "Original raw bytes are preserved. Other securities' raw candle files are not selected.",
            ]
            z.writestr("collection_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    except Exception:
        # Only this newly created output is removed; all source files remain untouched.
        if archive_created and archive.exists():
            archive.unlink()
        raise
    print("Готово:", archive)
    print("Файлов:", len(entries), "; ZIP:", round(archive.stat().st_size / 1_000_000, 2), "МБ")
    print("Сырые данные:", report["raw_bytes_included"], "/", raw_budget, "байт")
    print("VTBR raw status:", report["raw_candles_status"])
    print("Пропущено:", len(report["skipped"]), "; отсутствует:", len(report["missing"]))
    print("Приложи ZIP как есть: подробности записаны в collection_report.json.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit("Ошибка: " + str(error))
