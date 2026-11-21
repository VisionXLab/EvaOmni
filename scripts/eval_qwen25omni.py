"""Batch-evaluate an annotation file with Qwen2.5-Omni on local transformers.

This checkpoint is loaded with ``transformers`` instead of vLLM and generates
one question at a time, so throughput comes from parallelism across GPUs:
``--num-gpus N`` splits the questions into N shards, runs one worker process per
shard with its own GPU, and merges the shards into a single result file when
they finish. A single GPU needs no sharding and writes the final files directly.

The prompt, result fields, and resumable checkpoint format match the other
adapters. Weights are read from ``--model-path``, so there is no endpoint and
no API key. Videos are sampled with their audio track retained, unless
``--no-audio`` is passed. Rerunning the same command resumes: successful
questions are skipped and failures are retried.

Qwen2.5-Omni is an instruction-tuned model that expects its own system prompt,
which is sent with every request. Install the dependencies in the environment
that owns the GPUs, for example::

    pip install torch transformers accelerate qwen-omni-utils flash-attn
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

DEFAULT_ANNOTATION = Path("data/test_file.json")
DEFAULT_VIDEO_ROOT = Path("data/resized_video")
DEFAULT_RESULTS_DIR = Path("outputs/qwen25omni")
DEFAULT_TAG = "qwen25omni"

# Part of the checkpoint's expected conversation format, not benchmark wording.
SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                 "capable of perceiving auditory and visual inputs, as well as generating "
                 "text and speech.")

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


def resolve_video_path(video_root: Path, video_id: str) -> Path | None:
    """Find a video in any supported directory layout.

    1. Flat: <root>/<video_id>.mp4
    2. Prefix: <root>/<prefix>/<video_id>.mp4
    3. Recursive fallback: any <root>/**/<video_id>.mp4
    """
    root = Path(video_root)
    candidates = [root / f"{video_id}.mp4"]
    if "_" in video_id:
        candidates.append(root / video_id.rsplit("_", 1)[0] / f"{video_id}.mp4")
    for p in candidates:
        if p.exists():
            return p
    matches = sorted(root.rglob(f"{video_id}.mp4"))
    return matches[0] if matches else None


def result_tag(tag: str, model_path: str) -> str:
    """Suffix for result filenames: ``--tag``, else the model directory name."""
    raw = tag or Path(model_path).name or DEFAULT_TAG
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip("_")
    return cleaned or DEFAULT_TAG


# -------- Parsing --------

_LETTER_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
# Letter extraction is a last resort, so it only fires on an explicit answer
# phrase; a reply is full of stray capital letters and option letters.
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

    The answer must be a JSON object carrying an ``answer`` key, so the format
    example echoed back from the prompt is not accepted as a prediction. A
    single letter is only read from an explicit answer phrase.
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


# -------- Inference engine --------

class Qwen25OmniEngine:
    """Qwen2.5-Omni through transformers, generating one question per call."""

    def __init__(self, model_path: str, *, fps: float = 1.0,
                 use_audio_in_video: bool = True, max_new_tokens: int = 2048,
                 attn_implementation: str = "flash_attention_2"):
        import torch
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self._process_mm_info = process_mm_info
        self.use_audio_in_video = use_audio_in_video
        self.fps = fps
        self.max_new_tokens = max_new_tokens

        print(f"[engine] loading Qwen2.5-Omni from {model_path}", flush=True)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="cuda:0",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        print("[engine] ready.", flush=True)

    def generate(self, video_path: Path, prompt: str) -> str:
        """Run one video plus question and return the generated text."""
        import torch

        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": str(video_path), "fps": self.fps},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        audios, images, videos = self._process_mm_info(
            conversation, use_audio_in_video=self.use_audio_in_video
        )
        inputs = self.processor(
            text=text, audio=audios, images=images, videos=videos,
            return_tensors="pt", padding=True,
            use_audio_in_video=self.use_audio_in_video,
        )
        inputs = inputs.to(self.model.device).to(self.model.dtype)

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                use_audio_in_video=self.use_audio_in_video,
                return_audio=False,
                max_new_tokens=self.max_new_tokens,
            )
        # generate() returns prompt plus completion; keep only the new tokens.
        text_ids = out[0] if isinstance(out, tuple) else out
        generated = text_ids[:, inputs["input_ids"].shape[1]:]
        decoded = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0] if decoded else ""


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


def merge_shard_results(shard_jsonls: list[Path]) -> dict[str, dict]:
    """Combine shard checkpoints into the latest attempt per qa_id.

    Shard files are appended across runs, so a question that failed and later
    succeeded appears twice; the later record is the one that counts.
    """
    merged: dict[str, dict] = {}
    for path in shard_jsonls:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("qa_id") is not None:
                    merged[str(rec["qa_id"])] = rec
    return merged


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


def _print_summary(out_jsonl: Path, total_questions: int | None = None,
                   latest: dict[str, dict] | None = None):
    rows = (list(latest.values()) if latest is not None
            else list(load_attempts(out_jsonl).values()))
    if not rows and not out_jsonl.exists() and latest is None:
        return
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


# -------- Shard execution --------

def select_records(records: list[dict], args) -> list[dict]:
    """Apply --qa-ids, --levels, and --limit in that order."""
    if args.qa_ids:
        keep = {x.strip() for x in args.qa_ids.split(",") if x.strip()}
        records = [r for r in records if str(r["qa_id"]) in keep]
    if args.levels:
        keep_lv = {x.strip() for x in args.levels.split(",") if x.strip()}
        records = [r for r in records if str(r["level"]) in keep_lv]
    if args.limit > 0:
        records = records[: args.limit]
    return records


def shard_records(records: list[dict], shard_id: int, num_shards: int) -> list[dict]:
    """Round-robin split so every shard sees a similar mix of levels."""
    return [r for i, r in enumerate(records) if i % num_shards == shard_id]


def run_shard(args, records: list[dict], out_jsonl: Path, out_txt: Path,
              *, interactive: bool) -> int:
    """Evaluate one shard of records on the GPU this process can see."""
    done_ids = set() if args.rerun else load_done_qa_ids(out_jsonl)
    todo = [r for r in records if str(r["qa_id"]) not in done_ids]

    print(f"[shard {args.shard_id}] shard total: {len(records)}, "
          f"already done: {len(done_ids)}, to run: {len(todo)}", flush=True)
    if not todo:
        return 0

    if args.rerun:
        for path in (out_jsonl, out_txt):
            if path.exists():
                path.unlink()

    engine = Qwen25OmniEngine(
        args.model_path,
        fps=args.fps,
        use_audio_in_video=not args.no_audio,
        max_new_tokens=args.max_new_tokens,
        attn_implementation=args.attn_implementation,
    )

    done_cnt = ok_cnt = correct_cnt = infer_cnt = parse_cnt = 0
    t_start = time.time()
    for rec in todo:
        qa_id = rec["qa_id"]
        video_path = resolve_video_path(args.video_root, rec["video_id"])
        if video_path is None:
            print(f"[skip] {qa_id} | {rec['video_id']}: no local video file")
            _record(out_jsonl, out_txt, rec, status="infer_error",
                    error=f"no local video file for video_id {rec['video_id']}")
            infer_cnt += 1
            done_cnt += 1
            continue

        prompt = PROMPT_TEMPLATE.format(
            question=rec["question"].strip(), options=rec["options"].strip()
        )
        raw = ""
        err = "empty output"
        latency = 0.0
        for attempt in range(args.retries):
            t0 = time.time()
            try:
                raw = engine.generate(video_path, prompt)
                err = "" if raw else "empty output"
                latency = round(time.time() - t0, 2)
                if raw:
                    break
            except Exception as exc:  # noqa: BLE001
                raw = ""
                err = f"{type(exc).__name__}: {exc}".strip()
                latency = round(time.time() - t0, 2)
                print(f"    [retry {attempt + 1}/{args.retries}] {qa_id}: {err}", flush=True)
                if attempt + 1 < args.retries:
                    time.sleep(min(2 ** attempt * 5, 60))

        parsed: dict = {}
        if not raw:
            _record(out_jsonl, out_txt, rec, status="infer_error",
                    error=err or "empty output", latency=latency)
            infer_cnt += 1
            last_item = f"{qa_id} INFER_ERR"
        else:
            parsed, parse_err = parse_model_output(raw)
            mark = _record(out_jsonl, out_txt, rec,
                           status="parse_error" if parse_err else "ok",
                           error=parse_err or "", raw=raw, parsed=parsed,
                           latency=latency)
            if parse_err:
                parse_cnt += 1
                last_item = f"{qa_id} PARSE_ERR {parse_err[:60]}"
            else:
                ok_cnt += 1
                if mark == "✓":
                    correct_cnt += 1
                last_item = f"{qa_id} {mark}"
        done_cnt += 1

        # Print a compact live view; complete records remain in JSONL and TXT.
        gt = _gt_block(rec)
        print(f"[{qa_id}] {last_item}")
        print(f"  Pred: {parsed.get('answer', '')}"
              f" | vis: {_ev_times(parsed.get('visual_evidence', []))}"
              f" | aud: {_ev_times(parsed.get('audio_evidence', []))}")
        print(f"  GT  : {gt['gt_answer']}"
              f" | vis: {_ev_times(gt['gt_visual_evidence'])}"
              f" | aud: {_ev_times(gt['gt_audio_evidence'])}", flush=True)
        if interactive:
            _progress_line(done_cnt, len(todo), t_start, ok_cnt, correct_cnt,
                           infer_cnt, parse_cnt, last_item)
        else:
            # Several workers share one terminal, so a redrawn progress bar
            # would overwrite their lines.
            print(f"  [shard {args.shard_id}] progress: {done_cnt}/{len(todo)}", flush=True)

    if interactive:
        sys.stdout.write("\n")
        sys.stdout.flush()
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate annotation.json with Qwen2.5-Omni on local transformers."
    )
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT,
                        help="Video root: <root>/<video_id>.mp4 or <root>/<prefix>/<video_id>.mp4")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix used for result filenames "
                             "(default: the --model-path directory name)")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Local directory holding the Qwen2.5-Omni checkpoint")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Video sampling rate; 1.0 matches the benchmark protocol")
    parser.add_argument("--no-audio", action="store_true",
                        help="Drop the audio track and run vision-only")
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="Generation budget per question")
    parser.add_argument("--attn-implementation", type=str, default="flash_attention_2",
                        help="Attention kernel; use sdpa or eager if flash-attn is unavailable")
    parser.add_argument("--retries", type=int, default=1,
                        help="Attempts per question")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N records (0 means all)")
    parser.add_argument("--qa-ids", type=str, default="",
                        help="Only run these comma-separated qa_id values")
    parser.add_argument("--levels", type=str, default="",
                        help="Only run these comma-separated levels, for example 1,2")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="Parallel worker processes, one per GPU, splitting the "
                             "questions evenly (default 1)")
    parser.add_argument("--seed", type=int, default=1234)
    # Internal worker flags, set by this script when it spawns shards.
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_shard-id", dest="shard_id", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--_num-shards", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--_shard-jsonl", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_shard-txt", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.video_root = args.video_root.resolve()
    if args.retries < 1 or args.limit < 0 or args.num_gpus < 1:
        parser.error("retries and num-gpus must be positive; limit must be non-negative")
    if not Path(args.model_path).is_dir():
        print(f"[ERROR] model path not found: {args.model_path}", file=sys.stderr)
        sys.exit(1)
    if not args.annotation.exists():
        print(f"[ERROR] annotation not found: {args.annotation}", file=sys.stderr)
        sys.exit(1)
    if not args.video_root.is_dir():
        print(f"[ERROR] video root not found: {args.video_root}", file=sys.stderr)
        sys.exit(1)

    tag = result_tag(args.tag, args.model_path)
    out_jsonl = args.results_dir / f"qwen25omni_eval_{tag}.jsonl"
    out_txt = args.results_dir / f"qwen25omni_eval_{tag}.txt"
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with args.annotation.open("r", encoding="utf-8") as f:
        records = select_records(json.load(f), args)

    # Worker mode: one GPU, one shard, its own checkpoint files.
    if args._worker:
        assert args._shard_jsonl and args._shard_txt
        shard = shard_records(records, args.shard_id, args._num_shards)
        sys.exit(run_shard(args, shard, args._shard_jsonl, args._shard_txt,
                           interactive=False))

    if args.num_gpus == 1:
        print(f"Annotation total: {len(records)}")
        print(f"Model path: {args.model_path}")
        print(f"Output jsonl: {out_jsonl}")
        print(f"Output txt  : {out_txt}")
        args.shard_id = 0
        code = run_shard(args, records, out_jsonl, out_txt, interactive=True)
        if not out_txt.exists():
            with out_txt.open("w", encoding="utf-8") as f:
                f.write(f"Model: {args.model_path}\nAnnotation: {args.annotation}\n")
                f.write(f"fps={args.fps} use_audio_in_video={not args.no_audio}\n")
                f.write("=" * 100 + "\n\n")
        _print_summary(out_jsonl, len(records))
        sys.exit(code)

    # Multi-GPU: one process per GPU, each writing a shard checkpoint.
    shard_jsonls = [args.results_dir / f"qwen25omni_eval_{tag}_shard{i}.jsonl"
                    for i in range(args.num_gpus)]
    shard_txts = [args.results_dir / f"qwen25omni_eval_{tag}_shard{i}.txt"
                  for i in range(args.num_gpus)]
    for path in shard_txts:
        if not path.exists():
            with path.open("w", encoding="utf-8") as f:
                f.write(f"Model: {args.model_path}\nAnnotation: {args.annotation}\n")
                f.write(f"fps={args.fps} use_audio_in_video={not args.no_audio}\n")
                f.write("=" * 100 + "\n\n")

    print(f"Annotation total: {len(records)}, gpus: {args.num_gpus}")
    print(f"Output jsonl: {out_jsonl}")
    print(f"Output txt  : {out_txt}")

    processes = []
    for index in range(args.num_gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(index)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--_worker",
            "--_shard-id", str(index),
            "--_num-shards", str(args.num_gpus),
            "--_shard-jsonl", str(shard_jsonls[index]),
            "--_shard-txt", str(shard_txts[index]),
            "--annotation", str(args.annotation),
            "--video-root", str(args.video_root),
            "--model-path", args.model_path,
            "--fps", str(args.fps),
            "--max-new-tokens", str(args.max_new_tokens),
            "--attn-implementation", args.attn_implementation,
            "--retries", str(args.retries),
            "--limit", str(args.limit),
            "--seed", str(args.seed),
        ]
        for flag, value in (("--no-audio", None), ("--rerun", None),
                            ("--qa-ids", args.qa_ids), ("--levels", args.levels)):
            if value is None:
                if getattr(args, flag[2:].replace("-", "_")):
                    command.append(flag)
            elif value:
                command += [flag, value]
        print(f"[main] worker {index} on GPU {index}: shard {index}/{args.num_gpus}", flush=True)
        processes.append(subprocess.Popen(command, env=env))

    failed = 0
    for index, process in enumerate(processes):
        code = process.wait()
        print(f"[main] worker {index} (GPU {index}) exited with code {code}")
        failed += int(code != 0)
    if failed:
        print(f"[main] {failed}/{args.num_gpus} worker(s) failed; "
              f"finished shards are still merged", file=sys.stderr)

    merged = merge_shard_results(shard_jsonls)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for qa_id in sorted(merged, key=lambda x: (len(x), x)):
            f.write(json.dumps(merged[qa_id], ensure_ascii=False) + "\n")
    with out_txt.open("w", encoding="utf-8") as f:
        f.write(f"Model: {args.model_path}\nAnnotation: {args.annotation}\n")
        f.write(f"fps={args.fps} use_audio_in_video={not args.no_audio} "
                f"num_gpus={args.num_gpus}\n")
        f.write("=" * 100 + "\n\n")
        for path in shard_txts:
            if path.exists():
                f.write(path.read_text(encoding="utf-8"))
    _print_summary(out_jsonl, len(records), latest=merged)


if __name__ == "__main__":
    main()
