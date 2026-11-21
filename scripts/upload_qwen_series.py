#!/usr/bin/env python3
"""Upload local videos to DashScope (Bailian) temporary storage.

The Qwen3-Omni API models accept video only as a remote URL, so the media has
to be uploaded before ``scripts/eval_qwen3_omni_api.py`` can run. This script
performs the two-step upload documented at
https://docs.bailian.console.aliyun.com/zh/model-studio/get-temporary-file-url:

1. ``GET https://dashscope.aliyuncs.com/api/v1/uploads?action=getPolicy&model=<model>``
   with ``Authorization: Bearer $DASHSCOPE_API_KEY`` returns a short-lived
   policy (``policy``, ``signature``, ``upload_dir``, ``upload_host``, ...).
2. ``POST`` the file as ``multipart/form-data`` to ``upload_host`` with the
   fields in the documented order and ``file`` last. The object key becomes the
   URL: ``oss://<upload_dir>/<filename>``.

Three constraints drive the implementation:

* a policy expires in a few hundred seconds, so one is fetched per file;
* an object is bound to the model it was uploaded for, so ``--model`` must match
  the model used later by the evaluation;
* an ``oss://`` URL is valid for 48 hours and cannot be listed or downloaded,
  so a stale manifest has to be uploaded again.

Outputs, all written incrementally so an interrupted run loses nothing:

* ``<out-dir>/<tag>_urls.txt`` -- ``<video_id>`` TAB ``<url>`` per line;
* ``<out-dir>/<tag>_urls.json`` -- ``{video_id: {"url", "bytes", "file"}}``;
* ``<out-dir>/<tag>_upload_report.json`` -- counts, failures, elapsed time.

Usage::

    export DASHSCOPE_API_KEY=sk-...
    python scripts/upload_qwen_series.py \
        --model qwen3.5-omni-plus \
        --src data/resized_video \
        --out-dir outputs/uploads \
        --tag videos
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

UPLOAD_POLICY_URL = "https://dashscope.aliyuncs.com/api/v1/uploads"
TIMEOUT = (15, 600)  # (connect, read); a long video needs the read budget
_LOCK = threading.Lock()

DEFAULT_SRC = Path("data/resized_video")
DEFAULT_OUT_DIR = Path("outputs/uploads")

SUPPORTED_MODELS = ("qwen3.8-omni-flash", "qwen3.5-omni-flash", "qwen3.5-omni-plus")


def log(message: str) -> None:
    with _LOCK:
        print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def get_policy(api_key: str, model: str, retries: int = 3) -> dict:
    """Fetch one upload policy; it is short-lived, so call this per file."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                UPLOAD_POLICY_URL,
                params={"action": "getPolicy", "model": model},
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
                timeout=TIMEOUT,
            )
            if response.status_code == 200:
                data = response.json().get("data") or {}
                if not data.get("upload_host"):
                    raise RuntimeError(f"policy response has no upload_host: "
                                       f"{response.text[:300]}")
                return data
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code == 429:
                time.sleep(2 * attempt)
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * attempt)
        log(f"[warn] getPolicy attempt {attempt}/{retries} failed: {last_error}")
    raise RuntimeError(f"getPolicy failed: {last_error}")


def upload_one(api_key: str, model: str, path: Path, retries: int = 3) -> str:
    """Upload one file and return its ``oss://`` URL.

    An expired policy (403) is retried with a fresh one; other 4xx responses
    are terminal, while 5xx responses are retried.
    """
    size_mb = path.stat().st_size / 1e6
    last_error = None
    for attempt in range(1, retries + 1):
        policy = get_policy(api_key, model)
        max_mb = float(policy.get("max_file_size_mb") or 0)
        if max_mb and size_mb > max_mb:
            raise RuntimeError(f"{size_mb:.1f}MB exceeds the {max_mb}MB limit for {model}")

        key = f"{policy['upload_dir'].rstrip('/')}/{path.name}"
        # Field order follows the documentation: file must come last.
        fields = [
            ("OSSAccessKeyId", policy["oss_access_key_id"]),
            ("policy", policy["policy"]),
            ("Signature", policy["signature"]),
            ("key", key),
            ("x-oss-object-acl", policy.get("x_oss_object_acl", "private")),
            ("x-oss-forbid-overwrite", policy.get("x_oss_forbid_overwrite", "true")),
            ("success_action_status", "200"),
        ]
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as handle:
                files = [("file", (path.name, handle, content_type))]
                # No explicit Content-Type: requests must add the boundary.
                response = requests.post(policy["upload_host"], data=fields,
                                         files=files, timeout=TIMEOUT)
            if response.status_code == 200:
                return f"oss://{key}"
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            retryable = response.status_code == 403 or response.status_code >= 500
            if not retryable:
                raise RuntimeError(f"upload failed: {last_error}")
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
        log(f"[warn] {path.name} attempt {attempt}/{retries} failed: {last_error}")
        time.sleep(1.5 * attempt)
    raise RuntimeError(f"upload failed: {last_error}")


def load_mapping(json_path: Path) -> dict[str, dict]:
    """Read a previous manifest so ``--resume`` can skip finished uploads."""
    if not json_path.exists():
        return {}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def write_outputs(txt_path: Path, json_path: Path, mapping: dict,
                  videos: list[Path]) -> None:
    """Write both manifests in video order, so the files diff cleanly."""
    order = [path.stem for path in videos if path.stem in mapping]
    lines = [f"{stem}\t{mapping[stem]['url']}" for stem in order]
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    ordered = {stem: mapping[stem] for stem in order}
    json_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload videos to DashScope temporary storage and write a "
                    "video_id -> oss:// URL manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="Directory holding the .mp4 files to upload")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Where the manifests and report are written")
    parser.add_argument("--model", required=True,
                        help="Model the upload is bound to; it must match the model "
                             "used for evaluation, one of: " + ", ".join(SUPPORTED_MODELS))
    parser.add_argument("--tag", default="videos",
                        help="Prefix for the output filenames (default: videos)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent uploads")
    parser.add_argument("--limit", type=int, default=0,
                        help="Upload only the first N files (0 means all)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip files already present in the manifest "
                             "(URLs stay valid for 48 hours)")
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        sys.exit("set DASHSCOPE_API_KEY first")
    if args.model not in SUPPORTED_MODELS:
        print(f"[warn] {args.model} is not one of the documented models: "
              f"{', '.join(SUPPORTED_MODELS)}", file=sys.stderr)
    if args.workers < 1 or args.limit < 0:
        sys.exit("--workers must be positive and --limit non-negative")
    if not args.src.is_dir():
        sys.exit(f"source directory not found: {args.src}")

    videos = sorted(p for p in args.src.iterdir() if p.is_file() and p.suffix == ".mp4")
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        sys.exit(f"no .mp4 files in {args.src}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = args.out_dir / f"{args.tag}_urls.txt"
    json_path = args.out_dir / f"{args.tag}_urls.json"
    report_path = args.out_dir / f"{args.tag}_upload_report.json"

    mapping = load_mapping(json_path) if args.resume else {}
    todo = [p for p in videos if p.stem not in mapping or not mapping[p.stem].get("url")]

    total_mb = sum(p.stat().st_size for p in videos) / 1e6
    log(f"source: {args.src}")
    log(f"model: {args.model} | {len(videos)} files, {total_mb:.1f} MB")
    if len(todo) < len(videos):
        log(f"resume: {len(videos) - len(todo)} already uploaded, {len(todo)} to go")

    failures: dict[str, str] = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(upload_one, api_key, args.model, path): path for path in todo}
        for index, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            try:
                url = future.result()
                mapping[path.stem] = {"url": url,
                                      "bytes": path.stat().st_size,
                                      "file": str(path)}
                log(f"({index}/{len(todo)}) [ok] {path.stem} {path.stat().st_size/1e6:.1f}MB")
            except Exception as exc:  # noqa: BLE001
                failures[path.stem] = str(exc)
                log(f"({index}/{len(todo)}) [fail] {path.stem}: {exc}")
            # Persist after every file so an interrupted run keeps its progress.
            with _LOCK:
                write_outputs(txt_path, json_path, mapping, videos)

    write_outputs(txt_path, json_path, mapping, videos)
    report = {
        "src": str(args.src), "model": args.model, "tag": args.tag,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total": len(videos), "uploaded": len(mapping), "failed": failures,
        "elapsed_s": round(time.time() - started, 1),
        "note": "oss:// URLs expire after 48 hours; requests must send "
                "X-DashScope-OssResourceResolve: enable",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    log("=" * 60)
    log(f"done: {len(mapping)}/{len(videos)} uploaded, {len(failures)} failed, "
        f"{time.time() - started:.0f}s")
    log(f"manifest (tsv) : {txt_path}")
    log(f"manifest (json): {json_path}")
    for name, error in failures.items():
        log(f"  [fail] {name}: {error}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
