"""Batch-evaluate an annotation file with Doubao-Seed on the Ark API.

The Ark API uses a file-id-based media protocol: a video must be uploaded once
with ``scripts/upload_seed_series.py``, which writes an ``ark_file_id_mapping.jsonl``
manifest; point ``--file-id-mapping`` at that manifest and run this adapter.

Supported models:

* ``doubao-seed-2-1-lite-260915``
* ``doubao-seed-2-0-lite-260428``

The video ``file_id`` is sent to ``client.responses.create`` as an
``input_video`` block; audio does not need a separate upload since it is
included in the video upload. Set ``ARK_API_KEY`` (or pass ``--api-key``)
before running. The ``--base-url`` default points to the Beijing Ark endpoint;
override it for a different region or private gateway.

The prompt, result fields, and resumable checkpoint format match the other
adapters. Rerunning the same command resumes: successful questions are skipped
and failed ones are retried.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from tqdm import tqdm as _tqdm
except Exception:  # noqa: BLE001
    _tqdm = None  # type: ignore[assignment]

DEFAULT_ANNOTATION = Path("data/test_file.json")
DEFAULT_FILE_ID_MAPPING = Path("outputs/seed/ark_file_id_mapping.jsonl")
DEFAULT_RESULTS_DIR = Path("outputs/seed")
DEFAULT_MODEL_ID = "doubao-seed-2-1-lite-260915"
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

SUPPORTED_MODELS = (
    "doubao-seed-2-1-lite-260915",
    "doubao-seed-2-0-lite-260428",
)

PROMPT_TEMPLATE = """You are answering a multiple-choice question based on the Video and Audio provided.
Answer the multiple-choice question and identify the evidence that directly supports your answer.

Question:
{question}
Options:
{options}

Evidence requirements:
* Each evidence item MUST contain a precise timestamp range in the format "[mm:ss,mm:ss]".
* Include only evidence that directly supports the answer.
* Keep each timestamp range as precise and minimal as possible.

Strict output format:
Return ONLY a valid JSON object with the following fields:
{{
  "answer": "<single option letter>",
  "visual_evidence": [
    {{"time": "[mm:ss,mm:ss]"}}
  ],
  "audio_evidence": [
    {{"time": "[mm:ss,mm:ss]"}}
  ]
}}
"""


def result_tag(tag: str, model_id: str) -> str:
    """Suffix for result filenames: ``--tag``, else the model id."""
    raw = tag or model_id or "doubao_seed"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip("_")
    return cleaned or "doubao_seed"


def load_file_id_mapping(path: Path) -> dict[str, str]:
    """Read the JSONL manifest from ``scripts/upload_seed_series.py``.

    Each line is a JSON object with at least ``video_id`` and ``file_id``
    fields (the ``video_id`` key) or a ``local_path`` stem used as the key.
    Returns ``{video_id: file_id}``.
    """
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            file_id = rec.get("file_id", "")
            if not file_id:
                continue
            # Prefer the explicit video_id key; fall back to the local_path stem.
            video_id = rec.get("video_id") or Path(rec.get("local_path", "")).stem
            if video_id:
                mapping[str(video_id)] = file_id
    return mapping


# -------- Parsing --------

_LETTER_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
_ANSWER_PATTERNS = [
    re.compile(r'"answer"\s*:\s*"?\s*([A-H])\b', re.I),
    re.compile(r"\b(?:answer|option|choice)\b\s*(?:is|:|=)?\s*\**\s*\(?([A-H])\)?\b", re.I),
    re.compile(r"^\s*\(?([A-H])\)?\s*[\.\):]?\s*$", re.M),
]


def _strip_markdown_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def iter_json_objects(text: str):
    """Yield top-level ``{...}`` fragments, last first."""
    spans = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append((start, index + 1))
    for begin, end in reversed(spans):
        yield text[begin:end]


def extract_letter(text: str) -> str:
    for pattern in _ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return ""


def _prediction_from_object(obj: dict) -> dict:
    """Normalize an ``answer``/evidence object into the benchmark prediction shape."""

    def _norm_evidence(x):
        if not isinstance(x, list):
            return []
        out = []
        for it in x:
            if isinstance(it, dict):
                t = str(it.get("time", "")).strip()
                d = str(it.get("description", "")).strip()
            elif isinstance(it, str):
                t, d = "", it.strip()
            else:
                continue
            if t or d:
                out.append({"time": t, "description": d})
        return out

    ans = str(obj.get("answer", "")).strip()
    match = _LETTER_RE.search(ans)
    letter = match.group(1).upper() if match else ans[:1].upper() if ans else ""
    if letter and letter not in "ABCDEFGH":
        letter = ""

    return {
        "answer": letter,
        "visual_evidence": _norm_evidence(obj.get("visual_evidence", [])),
        "audio_evidence": _norm_evidence(obj.get("audio_evidence", [])),
    }


def parse_model_output(content: str) -> tuple[dict, str | None]:
    """Parse a reply into ``(prediction, error)``.

    The answer must be a JSON object carrying an ``answer`` key; the last such
    object in the reply wins, so prompt echoes and nested fragments are ignored.
    """
    if not content:
        return ({}, "empty content")
    s = _strip_markdown_fence(content)

    obj = None
    if s:
        try:
            candidate = json.loads(s)
        except Exception:
            candidate = None
        if isinstance(candidate, dict) and "answer" in candidate:
            obj = candidate
        else:
            for fragment in iter_json_objects(s):
                try:
                    candidate = json.loads(fragment)
                except Exception:
                    continue
                if isinstance(candidate, dict) and "answer" in candidate:
                    obj = candidate
                    break

    if not isinstance(obj, dict):
        letter = extract_letter(s)
        if letter:
            return ({"answer": letter, "visual_evidence": [], "audio_evidence": []},
                    "non-JSON output, only letter extracted")
        return ({}, f"cannot parse JSON: {s[:200]}")

    prediction = _prediction_from_object(obj)
    if not prediction["answer"]:
        ans = str(obj.get("answer", "")).strip()
        return {}, f"JSON without valid answer letter: {ans[:60]!r}"
    return prediction, None


# -------- Inference --------

def infer_one(client, model_id: str, file_id: str, prompt: str, *,
              fps: float, retries: int) -> tuple[str, str | None]:
    """Call ``client.responses.create`` and return ``(raw_text, error)``."""
    content = [{"type": "input_video", "file_id": file_id, "fps": fps}]
    content.append({"type": "input_text", "text": prompt})

    last_err = None
    for attempt in range(retries + 1):
        try:
            response = client.responses.create(
                model=model_id,
                input=[{"role": "user", "content": content}],
            )
            raw_text = "\n".join(
                c.text
                for item in response.output
                if getattr(item, "type", None) == "message"
                for c in item.content
                if getattr(c, "type", None) == "output_text"
            )
            if not raw_text:
                raise RuntimeError("empty response")
            return raw_text, None
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}".strip()
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
    return "", last_err


# -------- Checkpointing and reporting --------

def load_attempts(jsonl_path: Path) -> dict[str, dict]:
    """Load the latest attempt per qa_id."""
    latest: dict[str, dict] = {}
    if not jsonl_path.exists():
        return latest
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("qa_id") is not None:
                latest[str(rec["qa_id"])] = rec
    return latest


def load_done_qa_ids(jsonl_path: Path) -> set[str]:
    return {qa_id for qa_id, rec in load_attempts(jsonl_path).items()
            if rec.get("status") == "ok"}


def _fmt_evidence(ev) -> str:
    if not isinstance(ev, list):
        return ""
    parts = []
    for it in ev:
        if isinstance(it, dict):
            t = str(it.get("time", "")).strip()
            d = str(it.get("description", "")).strip()
            if t or d:
                parts.append(f"[{t}] {d}" if t else d)
        elif isinstance(it, str) and it.strip():
            parts.append(it.strip())
    return "; ".join(parts)


_TIME_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d+)?,\d{1,2}:\d{2}(?:\.\d+)?\]")


def _ev_times(ev) -> str:
    if isinstance(ev, str):
        return " ".join(_TIME_RE.findall(ev))
    if not isinstance(ev, list):
        return ""
    out = []
    for it in ev:
        if isinstance(it, dict):
            t = str(it.get("time", "")).strip()
            if t:
                out.append(t)
        elif isinstance(it, str):
            out.extend(_TIME_RE.findall(it))
    return " ".join(out)


def _gt_block(rec: dict) -> dict:
    ev = rec.get("evidence") or {}
    return {
        "qa_id": rec["qa_id"],
        "level": rec["level"],
        "video_id": rec["video_id"],
        "capability": rec.get("capability", ""),
        "question": rec["question"],
        "options": rec["options"],
        "gt_answer": rec.get("answer", ""),
        "gt_visual_evidence": _fmt_evidence(ev.get("visual", [])),
        "gt_audio_evidence": _fmt_evidence(ev.get("audio", [])),
    }


def _append_result(out_jsonl: Path, out_txt: Path, result: dict) -> str:
    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    if result["status"] == "ok":
        correct = "✓" if result["pred_answer"] and result["pred_answer"] == result["gt_answer"] else "✗"
    else:
        correct = "?"
    block = (
        "=" * 100 + "\n"
        f"{result['qa_id']} | level={result['level']} | {result['video_id']} | {result['capability']}\n"
        f"Question: {result['question']}\n"
        + "-" * 100 + "\n"
        f"Options:\n{result['options']}\n"
        + "-" * 100 + "\n"
        f"GT answer: {result['gt_answer']}    Pred answer: {result['pred_answer']}    [{correct}]\n"
        f"Status: {result['status']}  Error: {result['error']}  Latency: {result['latency_s']}s\n"
        + "-" * 100 + "\n"
        f"GT visual evidence  : {result.get('gt_visual_evidence', '')}\n"
        f"GT audio evidence   : {result.get('gt_audio_evidence', '')}\n"
        f"Pred visual evidence: {json.dumps(result['pred_visual_evidence'], ensure_ascii=False)}\n"
        f"Pred audio evidence : {json.dumps(result['pred_audio_evidence'], ensure_ascii=False)}\n"
        + "-" * 100 + "\n"
        f"Raw output:\n{result['pred_raw']}\n"
        + "=" * 100 + "\n\n"
    )
    with out_txt.open("a", encoding="utf-8") as f:
        f.write(block)
    return correct


def _record(out_jsonl: Path, out_txt: Path, rec: dict, *, status: str,
            error: str, raw: str = "", parsed: dict | None = None,
            latency: float = 0.0) -> str:
    parsed = parsed or {}
    result = {
        **_gt_block(rec),
        "pred_raw": raw,
        "pred_answer": parsed.get("answer", ""),
        "pred_visual_evidence": parsed.get("visual_evidence", []),
        "pred_audio_evidence": parsed.get("audio_evidence", []),
        "status": status,
        "error": error,
        "latency_s": latency,
    }
    return _append_result(out_jsonl, out_txt, result)


def _progress_line(done: int, total: int, t_start: float, ok: int, correct: int,
                   infer_err: int, parse_err: int, last_item: str):
    elapsed = max(time.time() - t_start, 1e-6)
    eta = elapsed / done * (total - done)
    pct = done / total * 100
    width = 30
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    acc = correct / ok * 100 if ok else 0.0
    line = (
        f"[{bar}] {done}/{total} ({pct:.1f}%)"
        f" | ok={ok} acc={correct}/{ok}={acc:.1f}%"
        f" | infer_err={infer_err} parse_err={parse_err}"
        f" | {elapsed / 60:.1f}min elapsed, ETA {eta / 60:.1f}min"
        f" | last: {last_item}"
    )
    sys.stdout.write("\r\033[K" + line[:250])
    sys.stdout.flush()


def _print_summary(out_jsonl: Path, total_questions: int | None = None):
    if not out_jsonl.exists():
        return
    rows = list(load_attempts(out_jsonl).values())
    ok = correct = infer_err = parse_err = 0
    by_level: dict = {}
    for r in rows:
        lv = r.get("level", 0)
        by_level.setdefault(lv, [0, 0])
        by_level[lv][1] += 1
        if r.get("status") == "ok":
            ok += 1
            if r.get("pred_answer") and r["pred_answer"] == r.get("gt_answer"):
                correct += 1
                by_level[lv][0] += 1
        elif r.get("status") == "infer_error":
            infer_err += 1
        elif r.get("status") == "parse_error":
            parse_err += 1
    total = total_questions if total_questions is not None else len(rows)
    print("\n========== Summary ==========")
    print(f"Total       : {total}")
    print(f"OK          : {ok}")
    print(f"Infer errors: {infer_err}")
    print(f"Parse errors: {parse_err}")
    if ok:
        print(f"Accuracy (over ok)    : {correct}/{ok} = {correct/ok*100:.1f}%")
    if total:
        print(f"Accuracy (over total) : {correct}/{total} = {correct/total*100:.1f}%")
    for lv in sorted(by_level, key=str):
        c, t = by_level[lv]
        acc = (c / t * 100) if t else 0.0
        print(f"  Level{lv}: {c}/{t} = {acc:.1f}%")
    print(f"Results: {out_jsonl}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate annotation.json with Doubao-Seed on the Ark API."
    )
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--file-id-mapping", type=Path, default=DEFAULT_FILE_ID_MAPPING,
                        help="JSONL manifest from scripts/upload_seed_series.py")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix used for result filenames (default: the model id)")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID,
                        help="One of: " + ", ".join(SUPPORTED_MODELS))
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL,
                        help="Ark API base URL")
    parser.add_argument("--api-key", type=str, default="",
                        help="Ark API key; default reads ARK_API_KEY from the environment")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Frame rate passed with the video input; "
                             "must match --fps used during upload")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of concurrent API requests")
    parser.add_argument("--retries", type=int, default=2,
                        help="Retry attempts per question")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N records (0 means all)")
    parser.add_argument("--qa-ids", type=str, default="",
                        help="Only run these comma-separated qa_id values")
    parser.add_argument("--levels", type=str, default="",
                        help="Only run these comma-separated levels, for example 1,2")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("ARK_API_KEY", "")
    if not api_key:
        print("[ERROR] Set ARK_API_KEY or pass --api-key", file=sys.stderr)
        sys.exit(1)
    if args.workers < 1 or args.retries < 0 or args.limit < 0:
        parser.error("workers >= 1, retries >= 0, limit >= 0")
    if args.model_id not in SUPPORTED_MODELS:
        print(f"[warn] {args.model_id} is not one of the documented models: "
              f"{', '.join(SUPPORTED_MODELS)}", file=sys.stderr)
    if not args.annotation.exists():
        print(f"[ERROR] annotation not found: {args.annotation}", file=sys.stderr)
        sys.exit(1)
    if not args.file_id_mapping.exists():
        print(f"[ERROR] file-id mapping not found: {args.file_id_mapping}\n"
              f"        run scripts/upload_seed_series.py first", file=sys.stderr)
        sys.exit(1)

    from arkruntime import Ark

    tag = result_tag(args.tag, args.model_id)
    out_jsonl = args.results_dir / f"seed_eval_{tag}.jsonl"
    out_txt = args.results_dir / f"seed_eval_{tag}.txt"
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with args.annotation.open("r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    if args.qa_ids:
        keep = {x.strip() for x in args.qa_ids.split(",") if x.strip()}
        records = [r for r in records if str(r["qa_id"]) in keep]
    if args.levels:
        keep_lv = {x.strip() for x in args.levels.split(",") if x.strip()}
        records = [r for r in records if str(r["level"]) in keep_lv]
    if args.limit > 0:
        records = records[: args.limit]

    file_id_map = load_file_id_mapping(args.file_id_mapping)
    print(f"File-id map: {len(file_id_map)} videos from {args.file_id_mapping}")

    done_ids = set() if args.rerun else load_done_qa_ids(out_jsonl)
    todo = [r for r in records if str(r["qa_id"]) not in done_ids]

    print(f"Annotation total: {len(records)}, already done: {len(done_ids)}, to run: {len(todo)}")
    print(f"Model: {args.model_id} @ {args.base_url}")
    print(f"Output jsonl: {out_jsonl}")
    print(f"Output txt  : {out_txt}")
    if not todo:
        _print_summary(out_jsonl, len(records))
        return

    if args.rerun:
        for path in (out_jsonl, out_txt):
            if path.exists():
                path.unlink()

    if not out_txt.exists():
        with out_txt.open("w", encoding="utf-8") as f:
            f.write(f"Model: {args.model_id}\nAnnotation: {args.annotation}\n")
            f.write("=" * 100 + "\n\n")

    client = Ark(base_url=args.base_url, api_key=api_key)
    write_lock = threading.Lock()

    runnable: list[tuple[dict, str, str]] = []  # (rec, file_id, prompt)
    for rec in todo:
        vid = str(rec["video_id"])
        fid = file_id_map.get(vid)
        if not fid:
            print(f"[skip] {rec['qa_id']} | {vid}: no file_id in {args.file_id_mapping}")
            with write_lock:
                _record(out_jsonl, out_txt, rec, status="infer_error",
                        error=f"no file_id for video_id {vid}")
            continue
        prompt = PROMPT_TEMPLATE.format(
            question=rec["question"].strip(), options=rec["options"].strip()
        )
        runnable.append((rec, fid, prompt))

    if not runnable:
        print("No runnable samples.")
        _print_summary(out_jsonl, len(records))
        return

    print(f"\nRunnable: {len(runnable)}, workers: {args.workers}, retries: {args.retries}")

    done_cnt = 0
    ok_cnt = correct_cnt = infer_cnt = parse_cnt = 0
    t_start = time.time()

    pbar = _tqdm(total=len(runnable), desc="seed", ncols=100) if _tqdm else None

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(infer_one, client, args.model_id, fid, prompt,
                            fps=args.fps, retries=args.retries): rec
            for rec, fid, prompt in runnable
        }
        for future in as_completed(futures):
            rec = futures[future]
            t0 = time.time()
            try:
                raw, err = future.result()
            except Exception as exc:  # noqa: BLE001
                raw, err = "", f"unexpected: {type(exc).__name__}: {exc}"
            latency = round(time.time() - t0, 2)

            parsed: dict = {}
            if err is not None:
                with write_lock:
                    _record(out_jsonl, out_txt, rec, status="infer_error",
                            error=err, latency=latency)
                infer_cnt += 1
                last_item = f"{rec['qa_id']} INFER_ERR"
            else:
                parsed, parse_err = parse_model_output(raw)
                with write_lock:
                    mark = _record(out_jsonl, out_txt, rec,
                                   status="parse_error" if parse_err else "ok",
                                   error=parse_err or "", raw=raw, parsed=parsed,
                                   latency=latency)
                if parse_err:
                    parse_cnt += 1
                    last_item = f"{rec['qa_id']} PARSE_ERR {parse_err[:60]}"
                else:
                    ok_cnt += 1
                    if mark == "✓":
                        correct_cnt += 1
                    last_item = f"{rec['qa_id']} {mark}"
            done_cnt += 1

            gt = _gt_block(rec)
            if pbar:
                acc = correct_cnt / ok_cnt * 100 if ok_cnt else 0.0
                pbar.set_postfix(ok=ok_cnt, acc=f"{acc:.1f}%", infer_err=infer_cnt)
                pbar.update(1)
            else:
                print(f"[{rec['qa_id']}] {last_item}")
                print(f"  Pred: {parsed.get('answer', '')}"
                      f" | vis: {_ev_times(parsed.get('visual_evidence', []))}"
                      f" | aud: {_ev_times(parsed.get('audio_evidence', []))}")
                print(f"  GT  : {gt['gt_answer']}"
                      f" | vis: {_ev_times(gt['gt_visual_evidence'])}"
                      f" | aud: {_ev_times(gt['gt_audio_evidence'])}", flush=True)
                _progress_line(done_cnt, len(runnable), t_start, ok_cnt, correct_cnt,
                               infer_cnt, parse_cnt, last_item)

    if pbar:
        pbar.close()
    else:
        sys.stdout.write("\n")
        sys.stdout.flush()
    _print_summary(out_jsonl, len(records))


if __name__ == "__main__":
    main()
