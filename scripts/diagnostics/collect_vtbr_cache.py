#!/usr/bin/env python3
"""Collect existing hashed-cache files for VTBR April 2025, using Python 3.9+.

No networking, installation, price modification, or training. Cache bodies are not
reconstructed from JSON wrappers. ZIP members preserve original source bytes.
"""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import parse_qs, urlsplit
import zipfile
import zlib


VERSION = "vtbr-april-cache-export-v1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in {"", ".", ".."} or "\\" in x or ":" in x for x in p.parts):
        raise ValueError("Unsafe ZIP path: " + name)
    return p.as_posix()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--source-requests", type=Path,
                    help="Optional local source_requests.csv; no URL is downloaded.")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--raw-budget-mb", type=float, default=100.0)
    ap.add_argument("--max-body-mb", type=float, default=100.0)
    ap.add_argument("--max-scan-entries", type=int, default=250000)
    args = ap.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.raw_budget_mb, args.max_body_mb)) or args.max_scan_entries < 1:
        ap.error("Budgets and scan limit must be finite and positive")
    root = args.project_root.expanduser().resolve()
    if not root.is_dir():
        ap.error("Project root does not exist: " + str(root))
    raw_budget = int(args.raw_budget_mb * 1_000_000)
    body_budget = int(args.max_body_mb * 1_000_000)
    if min(raw_budget, body_budget) < 1:
        ap.error("Budgets must permit at least one byte")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if args.output is None:
        (root / "artifacts/diagnostics").mkdir(parents=True, exist_ok=True)
    output = (args.output or root / "artifacts/diagnostics" / ("vtbr_cache_" + stamp + ".zip")).expanduser().resolve()
    if output.exists() or not output.parent.is_dir():
        ap.error("Output already exists or its directory is missing: " + str(output))
    report = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root), "target": {"secid": "VTBR", "month": "2025-04", "interval": "10"},
        "source_requests": [], "requests": [], "raw_roots": [], "included": [],
        "missing": [], "skipped": [], "errors": [], "duplicates": [],
        "raw_budget_bytes": raw_budget, "raw_bytes_included": 0,
        "max_decompressed_body_bytes": body_budget, "max_scan_entries_per_root": args.max_scan_entries,
    }

    def read_json(path):
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError, UnicodeError) as error:
            report["errors"].append({"source": str(path), "error": str(error)})
            return {}

    parents = {root / "data/processed"}
    for path in sorted((root / "results/summaries").rglob("batch.json")):
        value = read_json(path).get("data_root")
        if isinstance(value, str) and value and "://" not in value:
            p = Path(value).expanduser()
            parents.add((p if p.is_absolute() else root / p).resolve())
    sources = set()
    if args.source_requests:
        p = args.source_requests.expanduser().resolve()
        sources.add(p)
        # A supplied conventional report path also identifies the sibling manifest.
        dataset = p.parent.parent if p.parent.name == "reports" else p.parent
        if dataset.name in {"moex", "moex_rv_v1"}:
            parents.add(dataset.parent)
    raw_roots = {root / "data/raw"}
    context = set()
    for parent in sorted(parents):
        for relative in ("moex/reports/source_requests.csv", "moex_rv_v1/source_requests.csv"):
            if not args.source_requests and (parent / relative).is_file():
                sources.add((parent / relative).resolve())
        for ds in ("moex", "moex_rv_v1"):
            manifest = parent / ds / "manifest.json"
            if manifest.is_file():
                context.add(manifest.resolve())
            if ds != "moex_rv_v1" or not manifest.is_file():
                continue
            data = read_json(manifest)
            config = data.get("configuration", {})
            raw = config.get("raw") if isinstance(config, dict) else None
            if isinstance(raw, str) and raw and "://" not in raw:
                p = Path(raw).expanduser()
                raw_roots.add((p if p.is_absolute() else root / p).resolve())
                indices = [i for i, part in enumerate(p.parts) if part == "data"]
                if indices:
                    raw_roots.add(root.joinpath(*p.parts[indices[-1]:]).resolve())

    requests = {}
    for source in sorted(sources):
        if not source.is_file():
            report["missing"].append({"kind": "source_requests", "path": str(source)})
            continue
        report["source_requests"].append(str(source))
        try:
            with source.open(newline="", encoding="utf-8-sig") as f:
                for line, row in enumerate(csv.DictReader(f), 2):
                    url = row.get("url") or ""
                    parsed = urlsplit(url)
                    q = parse_qs(parsed.query)
                    if not parsed.path.endswith("/securities/VTBR/candles.json"):
                        continue
                    if q.get("from", [""])[0][:10] != "2025-04-01" or q.get("till", [""])[0][:10] != "2025-04-30" or q.get("interval", [""])[0] != "10":
                        continue
                    try:
                        start = int(q.get("start", ["0"])[0])
                    except ValueError:
                        report["errors"].append({"source": str(source), "line": line, "error": "Invalid start parameter"})
                        continue
                    fields = {name: (row.get(name) or "").strip().lower() for name in ("request_key", "body_sha256", "gzip_sha256")}
                    if start < 0 or any(not HEX64.fullmatch(value) for value in fields.values()):
                        report["errors"].append({"source": str(source), "line": line, "error": "Invalid request key, hashes or start"})
                        continue
                    identity = (fields["request_key"], fields["body_sha256"], fields["gzip_sha256"], url)
                    record = requests.setdefault(identity, {**fields, "url": url, "start": start, "received_utc": row.get("received_utc"), "source_rows": []})
                    record["source_rows"].append({"source": str(source), "line": line})
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            report["errors"].append({"source": str(source), "error": str(error)})
    ordered = sorted(requests.values(), key=lambda x: (x["start"], x["request_key"]))
    report["requests"] = ordered
    target_hashes = {r[k] for r in ordered for k in ("request_key", "body_sha256", "gzip_sha256")}
    report["selected_request_count"] = len(ordered)
    if not sources:
        report["missing"].append({"kind": "source_requests", "path": "No source_requests.csv at declared project locations"})

    roots = sorted({p.resolve() for p in raw_roots})
    scan_roots = []
    for folder in roots:
        exists = folder.is_dir()
        covering = next((p for p in scan_roots if folder.is_relative_to(p)), None)
        info = {"root": str(folder), "exists": exists, "covered_by": str(covering) if covering else None,
                "entries_scanned": 0, "scan_truncated": False, "inventory": []}
        report["raw_roots"].append(info)
        if exists and not covering:
            scan_roots.append(folder)
    candidates = []
    for index, info in enumerate(report["raw_roots"]):
        folder = Path(info["root"])
        if not info["exists"] or info["covered_by"]:
            continue
        stop = False
        def walk_error(error):
            report["errors"].append({"source": str(error.filename), "error": str(error)})
        for directory, dirs, filenames in os.walk(folder, followlinks=False, onerror=walk_error):
            dirs.sort()
            for name in sorted(filenames):
                if info["entries_scanned"] >= args.max_scan_entries:
                    info["scan_truncated"] = True
                    stop = True
                    break
                info["entries_scanned"] += 1
                path = Path(directory) / name
                rel = path.relative_to(folder)
                info["inventory"].append(rel.as_posix())
                try:
                    real = path.resolve()
                    if not real.is_relative_to(folder) or not path.is_file():
                        if path.is_symlink():
                            report["skipped"].append({"source": str(path), "reason": "symlink_outside_declared_raw_root"})
                        continue
                    # Support a full digest filename and a sharded digest split across directories.
                    relative_text = rel.as_posix().lower()
                    compact_text = relative_text.replace("/", "")
                    matched = sorted(h for h in target_hashes if h in relative_text or h in compact_text)
                    if matched:
                        candidates.append((path, "cache/root_" + str(index) + "/" + rel.as_posix(), matched))
                except (OSError, RuntimeError) as error:
                    report["errors"].append({"source": str(path), "error": str(error)})
            if stop:
                break

    # Generic adjacent JSON is included only when its explicit request_key matches.
    candidate_paths = {p.resolve() for p, _, _ in candidates}
    known_keys = {r["request_key"] for r in ordered}
    inspected_sidecar_dirs = set()
    for path, arcname, _ in list(candidates):
        if path.parent.resolve() in inspected_sidecar_dirs:
            continue
        inspected_sidecar_dirs.add(path.parent.resolve())
        for sidecar in sorted(path.parent.glob("*.json")):
            try:
                is_small_file = sidecar.is_file() and sidecar.stat().st_size <= 1_000_000
            except OSError as error:
                report["errors"].append({"source": str(sidecar), "error": str(error)})
                continue
            if sidecar.resolve() in candidate_paths or not is_small_file:
                continue
            if not any(sidecar.resolve().is_relative_to(p) for p in scan_roots):
                continue
            value = read_json(sidecar)
            key = value.get("request_key")
            if isinstance(key, str) and key.lower() in known_keys:
                name = str(PurePosixPath(arcname).parent / sidecar.name)
                candidates.append((sidecar, name, [key.lower()]))
                candidate_paths.add(sidecar.resolve())

    def inspect_body(payload, matching_rows):
        result = {"source_sha256": sha256(payload), "encoding": "plain"}
        body = payload
        if payload.startswith(b"\x1f\x8b"):
            result["encoding"] = "gzip"
            result["gzip_sha256"] = result["source_sha256"]
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(payload)) as f:
                    body = f.read(body_budget + 1)
                if len(body) > body_budget:
                    result["body_status"] = "decompressed_body_exceeds_verification_limit"
                    return result
            except (OSError, EOFError, zlib.error) as error:
                result["body_status"] = "gzip_decode_error"
                result["error"] = str(error)
                return result
        if len(body) > body_budget:
            result["body_status"] = "body_exceeds_verification_limit"
            return result
        result["body_sha256"] = sha256(body)
        result["body_bytes"] = len(body)
        result["checks"] = [{"request_key": r["request_key"], "body_sha256_matches": result["body_sha256"] == r["body_sha256"],
                             "gzip_sha256_matches": (result["source_sha256"] == r["gzip_sha256"]) if result["encoding"] == "gzip" else None}
                            for r in matching_rows]
        verified = [x["request_key"] for x in result["checks"] if x["body_sha256_matches"]]
        result["verified_body_request_keys"] = verified
        result["body_status"] = "exact_body_hash_verified" if verified else "body_hash_not_verified_no_wrapper_reconstruction"
        if not verified and len(body) <= 1_000_000:
            try:
                value = json.loads(body)
                if isinstance(value, dict):
                    result["json_object_keys"] = sorted(str(k) for k in value)
            except (ValueError, UnicodeError):
                pass
        return result

    created = False
    verified_keys = set()
    seen = {}
    entries = set()
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            created = True
            for index, source in enumerate(sorted(set(sources) | context)):
                if source.is_file():
                    payload = source.read_bytes()
                    name = safe_name("context/" + str(index) + "_" + source.name)
                    z.writestr(name, payload)
                    entries.add(name)
                    report["included"].append({"source": str(source), "archive_path": name, "kind": "context", "size_bytes": len(payload), "sha256": sha256(payload)})
            for path, name, hashes in sorted(candidates, key=lambda x: x[1]):
                try:
                    name = safe_name(name)
                    st = path.stat()
                    physical = (st.st_dev, st.st_ino)
                    if physical in seen:
                        report["duplicates"].append({"source": str(path), "included_as": seen[physical]})
                        continue
                    if name in entries:
                        raise ValueError("ZIP path collision: " + name)
                    remaining = raw_budget - report["raw_bytes_included"]
                    if st.st_size > remaining:
                        report["skipped"].append({"source": str(path), "reason": "raw_byte_budget", "size_bytes": st.st_size})
                        continue
                    with path.open("rb") as f:
                        payload = f.read(remaining + 1)
                    if len(payload) > remaining:
                        report["skipped"].append({"source": str(path), "reason": "raw_file_grew_over_budget"})
                        continue
                    associated = [r for r in ordered if any(r[k] in hashes for k in ("request_key", "body_sha256", "gzip_sha256"))]
                    verification = inspect_body(payload, associated)
                    verified_keys.update(verification.get("verified_body_request_keys", []))
                    z.writestr(name, payload)
                    entries.add(name)
                    seen[physical] = name
                    report["raw_bytes_included"] += len(payload)
                    report["included"].append({"source": str(path), "archive_path": name, "kind": "cache_candidate", "size_bytes": len(payload), "filename_hash_matches": hashes, **verification})
                except (OSError, RuntimeError) as error:
                    report["errors"].append({"source": str(path), "error": str(error)})
            report["candidate_file_count"] = len(candidate_paths)
            report["verified_body_request_keys"] = sorted(verified_keys)
            report["missing_verified_request_keys"] = sorted(known_keys - verified_keys)
            if not ordered:
                report["status"] = "no_matching_VTBR_April_2025_source_requests"
            elif not candidates:
                report["status"] = "no_hash_matched_cache_files_in_declared_roots"
            elif verified_keys == known_keys:
                report["status"] = "all_selected_request_bodies_hash_verified"
            elif verified_keys:
                report["status"] = "some_bodies_verified_other_requests_missing_or_unverified"
            else:
                report["status"] = "cache_candidates_preserved_exact_bodies_not_verified"
            # Inventory contains relative names only and is needed when matching found nothing.
            if candidates:
                for info in report["raw_roots"]:
                    info.pop("inventory", None)
            report["limitations"] = ["No MOEX API requests were made.",
                "A matching filename/key is not proof of a matching response body; inspect per-file checks.",
                "JSON wrapper contents are preserved, never interpreted as an exact reconstructed body.",
                "This packet does not diagnose the origin of the RV value or alter any prices."]
            z.writestr("collection_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    except Exception:
        if created and output.exists():
            output.unlink()
        raise
    print("Готово:", output)
    print("Запросов VTBR April 2025:", len(ordered), "; проверенных body:", len(verified_keys))
    print("Статус:", report["status"])
    print("Приложи ZIP как есть: проверки и пропуски записаны в collection_report.json.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        raise SystemExit("Ошибка: " + str(error))
