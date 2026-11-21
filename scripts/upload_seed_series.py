#!/usr/bin/env python3
"""Upload local videos to Ark (Volcengine) and write a video_id -> file_id manifest.

The Doubao-Seed models accept video only as a pre-uploaded file_id rather than
an inline URL, so media has to be uploaded once before evaluation can run.

This script uploads every ``.mp4`` file found in ``--src`` via the Ark Files
API::

    client.files.create(file=path, purpose="user_data",
                        preprocess_configs={"video": {"model": MODEL_ID, "fps": FPS}})

A file is bound to the model it was preprocessed for, so ``--model-id`` must
match the model used later for evaluation.  Files persist on the server as long
as they are "active"; expiry is stored in the manifest so a stale entry can be
detected.

Resuming is automatic: ``--force`` aside, any entry already in the state file
whose metadata still matches is re-checked on the server instead of re-uploaded,
so an interrupted run picks up where it left off.

Outputs (all written atomically and incrementally):

* ``<out-dir>/ark_upload_state.json`` -- raw per-file state, kept between runs;
* ``<out-dir>/ark_file_id_mapping.jsonl`` -- active files only, one JSON object
  per line;
* ``<out-dir>/seed_urls.json`` -- ``{video_id: {file_id, url, expire_at, ...}}``;
* ``<out-dir>/seed_urls.txt`` -- ``video_id<TAB>file_id<TAB>url`` with a header.

Usage::

    export ARK_API_KEY=<your-ark-api-key>
    python scripts/upload_seed_series.py \\
        --model-id doubao-seed-2-1-lite-260915 \\
        --src data/resized_video \\
        --out-dir outputs/seed/seed_2_1_lite

Then evaluate with::

    python scripts/eval_seed.py \\
        --model-id doubao-seed-2-1-lite-260915 \\
        --file-id-mapping outputs/seed/seed_2_1_lite/ark_file_id_mapping.jsonl \\
        --annotation data/test_file.json \\
        --results-dir outputs/seed/seed_2_1_lite
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_SRC = Path("data/resized_video")
DEFAULT_OUT_DIR = Path("outputs/seed")
DEFAULT_MODEL_ID = "doubao-seed-2-1-lite-260915"
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

SUPPORTED_MODELS = (
    "doubao-seed-2-1-lite-260915",
    "doubao-seed-2-0-lite-260428",
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def atomic_write(path: Path, text: str) -> None:
    """Write a file by renaming a sibling temp file, so readers see the old or
    new version but never a partial write."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def file_metadata(obj) -> dict:
    """Extract the serialisable fields from an Ark Files API response object."""
    data = obj.model_dump(mode="json")
    return {
        "file_id": data["id"],
        "status": data["status"],
        "url": data.get("download_url") or "",
        "created_at": data.get("created_at"),
        "expire_at": data.get("expire_at"),
        "error": data.get("error"),
    }


def is_active(record: dict) -> bool:
    """Return True if the record describes a file that is currently usable."""
    expiry = record.get("expire_at")
    return bool(
        record.get("file_id")
        and record.get("status") == "active"
        and (expiry == -1 or (isinstance(expiry, (int, float)) and expiry > time.time()))
    )


def save_outputs(state_path: Path, mapping_path: Path, urls_path: Path,
                 txt_path: Path, state: dict, sources: dict) -> None:
    """Write all four output files atomically, exporting only active entries."""
    atomic_write(state_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    ready = {
        vid: state[vid]
        for vid, source in sources.items()
        if vid in state and _metadata_matches(state[vid], source) and is_active(state[vid])
    }
    atomic_write(mapping_path,
                 "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in ready.values()))
    atomic_write(urls_path, json.dumps(ready, ensure_ascii=False, indent=2) + "\n")
    atomic_write(txt_path,
                 "video_id\tfile_id\turl\n"
                 + "".join(f"{vid}\t{rec['file_id']}\t{rec.get('url', '')}\n"
                            for vid, rec in ready.items()))


def _metadata_matches(record: dict, source: dict) -> bool:
    """Check that all source metadata keys are present and equal in the record."""
    return all(record.get(k) == v for k, v in source.items())


def upload_one(client, path: Path, source: dict, state: dict,
               *, force: bool, wait_timeout: float) -> str:
    """Upload or verify one file; return ``"reused"`` or ``"uploaded"``."""
    vid = path.stem
    old = state.get(vid, {}).copy()
    record = dict(source)

    reusable = (
        not force
        and _metadata_matches(old, source)
        and old.get("file_id")
        and old.get("status") != "failed"
    )
    if reusable:
        record = old
        try:
            remote = client.files.retrieve(old["file_id"])
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise
            remote = None
        if remote is not None:
            record.update(file_metadata(remote))
        if remote is None or record.get("status") in {"failed", "expired"}:
            reusable = False
        elif record.get("expire_at", -1) not in (None, -1) and record["expire_at"] <= time.time():
            reusable = False

    if not reusable:
        record = {**source, "status": "uploading"}
        state[vid] = record.copy()
        uploaded = client.files.create(
            file=path,
            purpose="user_data",
            preprocess_configs={
                "video": {"model": source["model_id"], "fps": source["fps"]}
            },
        )
        record.update(file_metadata(uploaded))
        state[vid] = record.copy()

    if record.get("status") != "active":
        processed = client.files.wait_for_processing(
            record["file_id"], max_wait_seconds=wait_timeout,
        )
        record.update(file_metadata(processed))
        state[vid] = record.copy()

    if not is_active(record):
        raise RuntimeError(
            f"file not usable: status={record.get('status')}, error={record.get('error')}"
        )
    record.pop("last_error", None)
    state[vid] = record.copy()
    return "reused" if reusable else "uploaded"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload videos to Ark and write a video_id -> file_id manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="Directory containing the .mp4 files to upload")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Where the manifest and state files are written")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help="Model the upload is bound to; it must match the model "
                             "used for evaluation, one of: " + ", ".join(SUPPORTED_MODELS))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help="Ark API base URL")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Frame rate for video preprocessing (must match evaluation)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent uploads")
    parser.add_argument("--retries", type=int, default=2,
                        help="SDK-level retries per request")
    parser.add_argument("--wait-timeout", type=float, default=600,
                        help="Seconds to wait for server-side preprocessing per file")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only the first N files (0 means all)")
    parser.add_argument("--force", action="store_true",
                        help="Re-upload even files that are already active")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would happen without calling the API")
    args = parser.parse_args()

    if args.workers < 1 or args.retries < 0 or args.limit < 0:
        parser.error("workers >= 1, retries >= 0, limit >= 0")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("fps must be a positive number")
    if not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
        parser.error("wait-timeout must be positive")
    args.src = args.src.resolve()
    args.out_dir = args.out_dir.resolve()

    if args.model_id not in SUPPORTED_MODELS:
        print(f"[warn] {args.model_id} is not one of the documented models: "
              f"{', '.join(SUPPORTED_MODELS)}", file=sys.stderr)
    if not args.src.is_dir():
        parser.error(f"source directory not found: {args.src}")

    videos = sorted(
        p for p in args.src.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        parser.error(f"no video files in {args.src}")

    stems = [p.stem for p in videos]
    if len(stems) != len(set(stems)):
        duplicates = {s for s in stems if stems.count(s) > 1}
        parser.error(f"duplicate video_id stems (must be unique): {', '.join(sorted(duplicates))}")

    sources: dict[str, dict] = {
        path.stem: {
            "video_id": path.stem,
            "local_path": str(path),
            "media_type": "video",
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "model_id": args.model_id,
            "fps": args.fps,
            "base_url": args.base_url,
        }
        for path in videos
    }
    selected = videos[: args.limit] if args.limit else videos

    state_path = args.out_dir / "ark_upload_state.json"
    mapping_path = args.out_dir / "ark_file_id_mapping.jsonl"
    urls_path = args.out_dir / "seed_urls.json"
    txt_path = args.out_dir / "seed_urls.txt"

    state: dict = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                state = {}
        except Exception:  # noqa: BLE001
            state = {}

    total_mb = sum(s["bytes"] for s in sources.values()) / 1e6
    print(f"source: {args.src}", flush=True)
    print(f"model: {args.model_id} | {len(videos)} files, {total_mb:.1f} MB", flush=True)
    print(f"selected: {len(selected)}, fps: {args.fps}", flush=True)

    if args.dry_run:
        for path in selected:
            old = state.get(path.stem, {})
            reusable = (
                not args.force
                and _metadata_matches(old, sources[path.stem])
                and old.get("file_id")
                and old.get("status") != "failed"
            )
            print(f"{path.stem}\t{'verify / resume' if reusable else 'upload'}\t{path}")
        print(f"mapping: {mapping_path}")
        return 0

    api_key = os.getenv("ARK_API_KEY", "").strip()
    if not api_key:
        sys.exit("set ARK_API_KEY first")
    from arkruntime import Ark

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def checkpoint() -> None:
        with lock:
            save_outputs(state_path, mapping_path, urls_path, txt_path, state, sources)

    checkpoint()

    failures: dict[str, str] = {}
    started = time.monotonic()
    with Ark(base_url=args.base_url, api_key=api_key, max_retries=args.retries) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(upload_one, client, path, sources[path.stem], state,
                            force=args.force, wait_timeout=args.wait_timeout): path
                for path in selected
            }
            for index, future in enumerate(as_completed(futures), 1):
                path = futures[future]
                try:
                    action = future.result()
                    print(f"[{index}/{len(selected)}] {path.stem}: {action}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failures[path.stem] = f"{type(exc).__name__}: {exc}"
                    print(f"[{index}/{len(selected)}] {path.stem}: FAILED {exc}",
                          file=sys.stderr, flush=True)
                    with lock:
                        if path.stem in state:
                            state[path.stem]["last_error"] = failures[path.stem]
                checkpoint()

    checkpoint()
    elapsed = time.monotonic() - started
    print(f"done: {len(selected) - len(failures)}/{len(selected)} uploaded, "
          f"{len(failures)} failed, {elapsed:.1f}s", flush=True)
    print(f"mapping : {mapping_path}")
    print(f"state   : {state_path}")
    for name, error in failures.items():
        print(f"  [fail] {name}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
