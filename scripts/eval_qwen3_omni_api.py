"""Batch-evaluate an annotation file with the Qwen3-Omni API models.

Alibaba Cloud's DashScope (Bailian) serves the omni models over an
OpenAI-compatible endpoint, but it accepts video only as a remote URL rather
than an inline upload. Media is therefore uploaded once with
``scripts/upload_qwen_series.py``, which writes a ``video_id -> oss://`` map;
point ``--urls`` at that manifest and run this adapter against it.

Supported models:

* ``qwen3.8-omni-flash``
* ``qwen3.5-omni-flash``
* ``qwen3.5-omni-plus``

Set ``DASHSCOPE_API_KEY`` (``API_KEY`` is accepted as an alias) and, for a
private gateway, ``--base-url`` or ``DASHSCOPE_BASE_URL``. The uploaded URLs
expire after 48 hours, so re-upload rather than reusing a stale manifest.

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
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

DEFAULT_ANNOTATION = Path("data/test_file.json")
DEFAULT_URLS = Path("outputs/uploads/videos_urls.txt")
DEFAULT_RESULTS_DIR = Path("outputs/qwen3omni_api")
DEFAULT_MODEL = "qwen3.5-omni-plus"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

SUPPORTED_MODELS = ("qwen3.8-omni-flash", "qwen3.5-omni-flash", "qwen3.5-omni-plus")

API_KEY_ENVS = ("DASHSCOPE_API_KEY", "API_KEY")
BASE_URL_ENVS = ("DASHSCOPE_BASE_URL", "BASE_URL")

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


def _environment_value(names: tuple[str, ...]) -> str:
    """Read the first non-empty variable, allowing namespaced aliases."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


def result_tag(tag: str, model: str) -> str:
    """Suffix for result filenames: ``--tag``, else the model identifier.

    Deriving the default from the model keeps the three endpoints in separate
    checkpoints when they share a results directory.
    """
    raw = tag or model or "qwen3omni"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip("_")
    return cleaned or "qwen3omni"


def _video_id_from(token: str) -> str:
    """Accept both ``hxx_001`` and ``/path/to/hxx_001.mp4`` as identifiers."""
    name = Path(token.strip()).name
    return name[:-4] if name.lower().endswith(".mp4") else name


def load_video_url_map(path: Path) -> dict[str, str]:
    """Read the upload manifest into ``{video_id: url}``.

    Both files written by ``scripts/upload_qwen_series.py`` are accepted: the
    TSV (``<video_id or path>`` TAB ``<url>``) and the JSON map.
    """
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        urls: dict[str, str] = {}
        for key, value in data.items():
            url = value.get("url") if isinstance(value, dict) else value
            if url:
                urls[_video_id_from(str(key))] = str(url)
        return urls

    urls = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            token, _, url = line.partition("\t")
            if not url:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                token, url = parts
            url = url.strip()
            if url and url.startswith(("oss://", "http://", "https://")):
                urls[_video_id_from(token)] = url
    return urls


# -------- Parsing --------

_LETTER_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
# Letter extraction is a last resort, so it only fires on an explicit answer
# phrase; a reasoning trace is full of stray capital letters.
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
    """Yield top-level ``{...}`` fragments, last first.

    A greedy ``\\{.*\\}`` would span from one brace to an unrelated one and fail
    to parse, so braces are matched by hand, honouring strings and escapes.
    """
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

    The answer must be a JSON object carrying an ``answer`` key, so a reasoning
    trace that quotes the prompt's format example is not accepted as the
    prediction; the last such object wins.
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


# -------- Requests --------

def run_one(client: OpenAI, model: str, video_url: str, prompt: str, *,
            max_tokens: int, retries: int, fps: float = 0.0,
            reasoning_effort: str = "") -> tuple[str, str | None]:
    """Call the endpoint once per attempt and return ``(text, error)``."""
    media: dict = {"url": video_url}
    if fps and fps > 0:
        media["fps"] = fps
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": media},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    headers = {}
    if video_url.startswith("oss://"):
        # Required by DashScope before it will resolve a temporary OSS object.
        headers["X-DashScope-OssResourceResolve"] = "enable"
    extra_body = {"reasoning_effort": reasoning_effort} if reasoning_effort else None

    last_err = None
    for attempt in range(retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                # Omni models can answer with speech; the benchmark scores text.
                modalities=["text"],
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=max_tokens,
                extra_headers=headers or None,
                extra_body=extra_body,
            )
            full_text = ""
            for chunk in completion:
                if chunk.choices:
                    full_text += chunk.choices[0].delta.content or ""
            if not full_text.strip():
                raise RuntimeError("empty response")
            return full_text, None
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}".strip()
            if attempt + 1 < retries:
                wait = min(2 ** attempt * 5, 60)
                print(f"    [retry {attempt + 1}/{retries}] {last_err} -> sleep {wait}s", flush=True)
                time.sleep(wait)
            else:
                print(f"    [retry {attempt + 1}/{retries}] {last_err} -> giving up", flush=True)
    return "", last_err


# -------- Checkpointing and reporting --------

def load_attempts(jsonl_path: Path) -> dict[str, dict]:
    """Load the latest attempt per qa_id.

    Failed records are retried on every run, so the same qa_id can appear more
    than once. Keeping the last attempt prevents double counting and gives
    summary statistics one row per question.
    """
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
    """Format evidence items for the human-readable report."""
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
    """Extract timestamp ranges from evidence items or formatted text."""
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
    """Write one attempt for ``rec`` and return its correctness mark."""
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
    # Count each question once; repeated attempts for failed records are not
    # separate questions.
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
        description="Evaluate annotation.json with the Qwen3-Omni models on "
                    "DashScope's OpenAI-compatible endpoint."
    )
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--urls", type=Path, default=DEFAULT_URLS,
                        help="Upload manifest from scripts/upload_qwen_series.py "
                             "(the TSV or the JSON file)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix used for result filenames (default: the model id)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="One of: " + ", ".join(SUPPORTED_MODELS))
    parser.add_argument("--base-url", type=str, default="",
                        help=f"Override the endpoint (default: {DEFAULT_BASE_URL} or "
                             f"DASHSCOPE_BASE_URL)")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="",
                        help="Sent only when given; qwen3.8-omni-flash reasons before "
                             "answering, so low is a reasonable choice there")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent requests")
    parser.add_argument("--retries", type=int, default=3,
                        help="Retry attempts per question")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--fps", type=float, default=0.0,
                        help="Video sampling rate sent to the provider; "
                             "<=0 uses the server default")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N records (0 means all)")
    parser.add_argument("--qa-ids", type=str, default="",
                        help="Only run these comma-separated qa_id values")
    parser.add_argument("--levels", type=str, default="",
                        help="Only run these comma-separated levels, for example 1,2")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    api_key = _environment_value(API_KEY_ENVS)
    if not api_key:
        print(f"[ERROR] Set {' or '.join(API_KEY_ENVS)}", file=sys.stderr)
        sys.exit(1)
    base_url = (args.base_url or _environment_value(BASE_URL_ENVS) or DEFAULT_BASE_URL).rstrip("/")

    if args.workers < 1 or args.retries < 1 or args.limit < 0:
        parser.error("workers and retries must be positive; limit must be non-negative")
    if args.model not in SUPPORTED_MODELS:
        print(f"[warn] {args.model} is not one of the documented models: "
              f"{', '.join(SUPPORTED_MODELS)}", file=sys.stderr)
    if not args.annotation.exists():
        print(f"[ERROR] annotation not found: {args.annotation}", file=sys.stderr)
        sys.exit(1)
    if not args.urls.exists():
        print(f"[ERROR] upload manifest not found: {args.urls}\n"
              f"        run scripts/upload_qwen_series.py first", file=sys.stderr)
        sys.exit(1)

    tag = result_tag(args.tag, args.model)
    out_jsonl = args.results_dir / f"qwen3omni_eval_{tag}.jsonl"
    out_txt = args.results_dir / f"qwen3omni_eval_{tag}.txt"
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

    url_map = load_video_url_map(args.urls)
    print(f"URL map: {len(url_map)} videos from {args.urls}")

    done_ids = set() if args.rerun else load_done_qa_ids(out_jsonl)
    todo = [r for r in records if str(r["qa_id"]) not in done_ids]

    print(f"Annotation total: {len(records)}, already done: {len(done_ids)}, to run: {len(todo)}")
    print(f"Model: {args.model} @ {base_url}")
    if args.reasoning_effort:
        print(f"Reasoning effort: {args.reasoning_effort}")
    print(f"Output jsonl: {out_jsonl}")
    print(f"Output txt  : {out_txt}")
    if not todo:
        _print_summary(out_jsonl, len(records))
        return

    if args.rerun:
        if out_jsonl.exists():
            out_jsonl.unlink()
        if out_txt.exists():
            out_txt.unlink()

    if not out_txt.exists():
        with out_txt.open("w", encoding="utf-8") as f:
            f.write(f"Model: {args.model}\nAnnotation: {args.annotation}\n")
            f.write(f"URLs: {args.urls}\n")
            f.write("=" * 100 + "\n\n")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=1800)

    # Separate records that have a media URL from those that do not.
    runnable: list[tuple[dict, str, str]] = []  # (rec, video_url, prompt)
    for rec in todo:
        vid = rec["video_id"]
        url = url_map.get(str(vid))
        if not url:
            print(f"[skip] {rec['qa_id']} | {vid}: no URL in {args.urls}")
            _record(out_jsonl, out_txt, rec, status="infer_error",
                    error=f"no uploaded URL for video_id {vid}")
            continue
        prompt = PROMPT_TEMPLATE.format(
            question=rec["question"].strip(), options=rec["options"].strip()
        )
        runnable.append((rec, url, prompt))

    if not runnable:
        print("No runnable samples.")
        _print_summary(out_jsonl, len(records))
        return

    print(f"\nRunnable: {len(runnable)}, workers: {args.workers}, retries: {args.retries}")

    done_cnt = 0
    ok_cnt = correct_cnt = infer_cnt = parse_cnt = 0
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_one, client, args.model, url, prompt,
                            max_tokens=args.max_tokens, retries=args.retries,
                            fps=args.fps, reasoning_effort=args.reasoning_effort):
                (rec, url)
            for rec, url, prompt in runnable
        }
        for future in as_completed(futures):
            rec, _ = futures[future]
            t0 = time.time()
            try:
                text, err = future.result()
            except Exception as exc:  # noqa: BLE001
                text, err = "", f"unexpected: {type(exc).__name__}: {exc}"
            latency = round(time.time() - t0, 2)

            parsed: dict = {}
            if err is not None:
                _record(out_jsonl, out_txt, rec, status="infer_error",
                        error=err, latency=latency)
                infer_cnt += 1
                last_item = f"{rec['qa_id']} INFER_ERR"
            else:
                parsed, parse_err = parse_model_output(text)
                mark = _record(out_jsonl, out_txt, rec,
                               status="parse_error" if parse_err else "ok",
                               error=parse_err or "", raw=text, parsed=parsed,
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

            # Print a compact live view; complete records remain in JSONL and TXT.
            gt = _gt_block(rec)
            print(f"[{rec['qa_id']}] {last_item}")
            print(f"  Pred: {parsed.get('answer', '')}"
                  f" | vis: {_ev_times(parsed.get('visual_evidence', []))}"
                  f" | aud: {_ev_times(parsed.get('audio_evidence', []))}")
            print(f"  GT  : {gt['gt_answer']}"
                  f" | vis: {_ev_times(gt['gt_visual_evidence'])}"
                  f" | aud: {_ev_times(gt['gt_audio_evidence'])}", flush=True)
            _progress_line(done_cnt, len(runnable), t_start, ok_cnt, correct_cnt,
                           infer_cnt, parse_cnt, last_item)

    sys.stdout.write("\n")
    sys.stdout.flush()
    _print_summary(out_jsonl, len(records))


if __name__ == "__main__":
    main()
