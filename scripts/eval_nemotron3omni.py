"""Batch-evaluate an annotation file with Nemotron-3-Nano-Omni on a local vLLM engine.

This checkpoint is a reasoning model, so reasoning is on by default and turned
off with ``--no-thinking``. The reply carries its reasoning before the JSON
answer, which changes three things compared with the instruction-tuned
adapters:

* parsing looks for the JSON object that actually holds an ``answer``, so a
  reasoning trace quoting braces or echoing the prompt's format example cannot
  be mistaken for the reply;
* a reply whose reasoning block never closes was cut off by ``--max-tokens``
  and is recorded as ``truncated`` rather than scored;
* ``--reasoning-budget`` caps the reasoning length below ``--max-tokens``.

Weights are read from ``--model-path``, so there is no endpoint and no API key.
Media decoding is left to the model's own multimodal processor, configured
through ``media_io_kwargs`` (``--fps``, ``--num-frames``) and
``mm_processor_kwargs`` (``--no-audio``). The prompt, result fields, and
resumable checkpoint format match the other adapters. Rerunning the same
command resumes: successful questions are skipped and failures are retried.

Reference: ``usage-cookbook/Nemotron-3-Nano-Omni/vllm_cookbook.ipynb`` in the
NVIDIA-NeMo/Nemotron repository.

vLLM is kept out of requirements.txt because it is platform specific. Install
it in the environment that owns the GPUs, for example::

    pip install vllm transformers torch
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

# DeepGEMM paths are disabled for this checkpoint, matching its reference setup.
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_MOE_USE_DEEP_GEMM", "0")
# vLLM reads this when it spawns tensor-parallel workers; set it before vLLM
# is imported, which happens lazily inside NemotronOmniEngine.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULT_ANNOTATION = Path("data/test_file.json")
DEFAULT_VIDEO_ROOT = Path("data/resized_video")
DEFAULT_RESULTS_DIR = Path("outputs/nemotron3omni")
DEFAULT_TAG = "nemotron3omni"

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


def to_file_uri(path: Path | str) -> str:
    """Turn a local path into a ``file://`` URI; existing URLs pass through."""
    s = str(path)
    if s.startswith(("http://", "https://", "file://")):
        return s
    return f"file://{Path(s).expanduser().resolve()}"


# -------- Parsing --------

_LETTER_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
# Letter extraction is a last resort, so it only fires on an explicit answer
# phrase; reasoning is full of stray capital letters and option letters.
_ANSWER_PATTERNS = [
    re.compile(r'"answer"\s*:\s*"?\s*([A-H])\b', re.I),
    re.compile(r"\b(?:answer|option|choice)\b\s*(?:is|:|=)?\s*\**\s*\(?([A-H])\)?\b", re.I),
    re.compile(r"^\s*\(?([A-H])\)?\s*[\.\):]?\s*$", re.M),
]
# The chat template injects the opening reasoning tag into the prompt, so the
# generated text usually carries only the closing one. The opening tag must
# therefore stay optional.
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.I)


def _strip_markdown_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def strip_think(content: str) -> tuple[str, bool]:
    """Split a reply into ``(answer part, reasoning block closed)``.

    Everything after the last closing tag is the answer, which covers both the
    ``think ...  response`` and the bare ``... <｜end▁of▁thinking｜>`` shapes.
    """
    matches = list(_THINK_CLOSE_RE.finditer(content))
    if matches:
        return content[matches[-1].end():], True
    return content, False


def iter_json_objects(text: str):
    """Yield top-level ``{...}`` fragments, last first.

    A greedy ``\\{.*\\}`` would span from a brace in the reasoning to a brace in
    the reply and fail to parse, so braces are matched by hand, honouring
    strings and escapes.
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


TRUNCATED = "output truncated inside the reasoning block, no answer JSON"


def parse_model_output(content: str) -> tuple[dict, str | None]:
    """Parse a reply into ``(prediction, error)``.

    1. Only the part after the last reasoning tag is searched for the answer.
    2. The answer must be a JSON object carrying an ``answer`` key, so the
       format example echoed from the prompt is not accepted as a prediction.
    3. A reasoning block that never closes was cut off, so no letter is
       extracted from it: the record is marked truncated and retried later.
    """
    if not content:
        return ({}, "empty content")

    tail, think_closed = strip_think(content)
    s = _strip_markdown_fence(tail)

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
        if not think_closed:
            return {}, TRUNCATED
        letter = extract_letter(s)
        if letter:
            return ({"answer": letter, "visual_evidence": [], "audio_evidence": []},
                    "non-JSON output, only letter extracted")
        return ({}, f"cannot parse JSON: {s[:200]}")

    prediction = _prediction_from_object(obj)
    if not prediction["answer"]:
        if not think_closed:
            return {}, TRUNCATED
        ans = str(obj.get("answer", "")).strip()
        return {}, f"JSON without valid answer letter: {ans[:60]!r}"
    return prediction, None


def status_from_parse_error(parse_err: str | None) -> str:
    """Map a parse error to a record status.

    ``truncated`` means generation ran out of tokens inside the reasoning, so
    the question is retried rather than scored; ``parse_error`` means the model
    answered but not in the required shape.
    """
    if not parse_err:
        return "ok"
    if "truncated" in parse_err:
        return "truncated"
    return "parse_error"


# -------- Messages and engine --------

def build_messages(video_path: Path, prompt: str) -> list[dict]:
    """Chat messages for one video; its audio track is a processor option."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": to_file_uri(video_path)}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def smart_chunk(items: list, chunk_size: int) -> list[list]:
    """Split into chunks, folding a small tail chunk into its predecessor."""
    if chunk_size <= 0 or len(items) <= chunk_size:
        return [items]
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) < chunk_size:
        chunks = chunks[:-2] + [chunks[-2] + chunks[-1]]
    return chunks


class NemotronOmniEngine:
    """vLLM chat engine for the Nemotron-3-Nano-Omni reasoning checkpoint."""

    def __init__(self, model_path: str, *, fps: float = 2.0, num_frames: int = 256,
                 use_audio_in_video: bool = True, enable_thinking: bool = True,
                 reasoning_budget: int = 0, gpu_memory_utilization: float = 0.9,
                 max_model_len: int = 131072, max_num_seqs: int = 2,
                 temperature: float = 0.6, top_p: float = 0.95,
                 max_tokens: int = 16384, seed: int = 1234):
        import torch
        from vllm import LLM, SamplingParams

        self.use_audio_in_video = use_audio_in_video
        self.enable_thinking = enable_thinking
        # Caps the reasoning length; it must stay below max_tokens, and 0 means
        # no cap at all.
        self.reasoning_budget = reasoning_budget

        print(f"[engine] loading vLLM model from {model_path} "
              f"(fps={fps}, num_frames={num_frames}, thinking={enable_thinking})", flush=True)
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=torch.cuda.device_count(),
            # Each question carries one video plus its audio track; declaring
            # the limits skips vLLM profiling for inputs it will never see.
            limit_mm_per_prompt={"image": 1, "video": 1, "audio": 1},
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            seed=seed,
            # Frame sampling for the model's own video processor.
            media_io_kwargs={"video": {"fps": fps, "num_frames": num_frames}},
            # Paths are built from --video-root, so reads stay inside the dataset.
            allowed_local_media_path="/",
        )
        self.sampling_params = SamplingParams(
            temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed,
        )
        print("[engine] ready.", flush=True)

    def generate_batch(self, messages_list: list) -> list[str]:
        """Chat-generate one batch; the result list matches the input length."""
        if not messages_list:
            return []
        chat_template_kwargs = {"enable_thinking": self.enable_thinking}
        if self.enable_thinking and self.reasoning_budget > 0:
            chat_template_kwargs["thinking_budget"] = self.reasoning_budget
        outputs = self.llm.chat(
            messages_list,
            sampling_params=self.sampling_params,
            chat_template_kwargs=chat_template_kwargs,
            mm_processor_kwargs={"use_audio_in_video": self.use_audio_in_video},
        )
        return [o.outputs[0].text if o.outputs else "" for o in outputs]


def generate_safely(engine: NemotronOmniEngine, messages_list: list,
                    retries: int) -> tuple[list[str], str | None]:
    """Generate a batch, falling back to per-item calls to isolate bad samples.

    Returns ``(texts, error)``: ``texts`` always matches ``messages_list`` in
    length, with empty strings for failed items. ``error`` is ``None`` when the
    whole batch succeeded, otherwise it reports why the slower path ran.
    """
    last_err = None
    for attempt in range(retries):
        try:
            return engine.generate_batch(messages_list), None
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}".strip()
            print(f"  [batch retry {attempt + 1}/{retries}] {last_err}", flush=True)
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt * 5, 60))
    print(f"  [batch-fail] {last_err}\n{traceback.format_exc()}", flush=True)

    texts: list[str] = []
    for index, messages in enumerate(messages_list):
        text = ""
        for attempt in range(retries):
            try:
                out = engine.generate_batch([messages])
                text = out[0] if out else ""
                break
            except Exception as exc:  # noqa: BLE001
                print(f"    [item {index} retry {attempt + 1}/{retries}] "
                      f"{type(exc).__name__}: {exc}", flush=True)
        texts.append(text)
    return texts, last_err


# -------- Checkpointing and reporting --------

def load_attempts(jsonl_path: Path) -> dict[str, dict]:
    """Load the latest attempt per qa_id.

    Failed and truncated records are retried on every run, so the same qa_id
    can appear more than once. Keeping the last attempt prevents double
    counting and gives summary statistics one row per question.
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
                   infer_err: int, parse_err: int, truncated: int, last_item: str):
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
        f" | infer_err={infer_err} parse_err={parse_err} truncated={truncated}"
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
    ok = correct = infer_err = parse_err = truncated = 0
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
        elif r.get("status") == "truncated":
            truncated += 1
    total = total_questions if total_questions is not None else len(rows)
    print("\n========== Summary ==========")
    print(f"Total       : {total}")
    print(f"OK          : {ok}")
    print(f"Infer errors: {infer_err}")
    print(f"Parse errors: {parse_err}")
    print(f"Truncated   : {truncated}  (reasoning cut off by --max-tokens; "
          f"raise it and rerun to retry)")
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
        description="Evaluate annotation.json with Nemotron-3-Nano-Omni on a local vLLM engine."
    )
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT,
                        help="Video root: <root>/<video_id>.mp4 or <root>/<prefix>/<video_id>.mp4")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix used for result filenames "
                             "(default: the --model-path directory name)")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Local directory holding the Nemotron-3-Nano-Omni checkpoint")
    parser.add_argument("--fps", type=float, default=2.0, help="Video sampling rate")
    parser.add_argument("--num-frames", type=int, default=256,
                        help="Maximum frames per video")
    parser.add_argument("--no-audio", action="store_true",
                        help="Drop the audio track and run vision-only")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Disable reasoning and answer directly")
    parser.add_argument("--chunk-size", type=int, default=8,
                        help="Questions per batch: decoded frames of a whole chunk stay "
                             "in memory, so large chunks can exhaust it; 4-16 is the safe range")
    parser.add_argument("--retries", type=int, default=1,
                        help="Attempts per batch or question")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N records (0 means all)")
    parser.add_argument("--qa-ids", type=str, default="",
                        help="Only run these comma-separated qa_id values")
    parser.add_argument("--levels", type=str, default="",
                        help="Only run these comma-separated levels, for example 1,2")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-budget", type=int, default=-1,
                        help="Token cap for the reasoning block, below --max-tokens; "
                             "-1 takes half of --max-tokens, 0 means no cap. "
                             "Ignored with --no-thinking")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.reasoning_budget < 0:
        args.reasoning_budget = args.max_tokens // 2
    elif args.reasoning_budget > 0 and args.reasoning_budget >= args.max_tokens:
        clamped = max(1, args.max_tokens - 1024)
        print(f"[WARN] reasoning-budget({args.reasoning_budget}) >= max-tokens"
              f"({args.max_tokens}); using {clamped}", file=sys.stderr)
        args.reasoning_budget = clamped

    if args.retries < 1 or args.limit < 0:
        parser.error("retries must be positive; limit must be non-negative")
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
    out_jsonl = args.results_dir / f"nemotron3omni_eval_{tag}.jsonl"
    out_txt = args.results_dir / f"nemotron3omni_eval_{tag}.txt"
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

    done_ids = set() if args.rerun else load_done_qa_ids(out_jsonl)
    todo = [r for r in records if str(r["qa_id"]) not in done_ids]

    use_audio = not args.no_audio
    enable_thinking = not args.no_thinking

    print(f"Annotation total: {len(records)}, already done: {len(done_ids)}, to run: {len(todo)}")
    print(f"Model path: {args.model_path}")
    print(f"fps={args.fps}, num_frames={args.num_frames}, "
          f"use_audio_in_video={use_audio}, enable_thinking={enable_thinking}")
    if enable_thinking:
        budget = args.reasoning_budget
        print(f"reasoning_budget: {budget if budget > 0 else 'unlimited'} "
              f"(max_tokens={args.max_tokens})")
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
            f.write(f"Model: {args.model_path}\n")
            f.write(f"Annotation: {args.annotation}\n")
            f.write(f"fps={args.fps} num_frames={args.num_frames} "
                    f"use_audio_in_video={use_audio} enable_thinking={enable_thinking}\n")
            f.write("=" * 100 + "\n\n")

    # Resolve media and build prompts before loading the model, so a broken
    # dataset fails immediately instead of after a multi-minute weight load.
    runnable: list[dict] = []
    path_map: dict[str, Path | None] = {}
    for rec in todo:
        vid = rec["video_id"]
        if vid not in path_map:
            path_map[vid] = resolve_video_path(args.video_root, vid)
        video_path = path_map[vid]
        if video_path is None:
            print(f"[skip] {rec['qa_id']} | {vid}: no local video file")
            _record(out_jsonl, out_txt, rec, status="infer_error",
                    error=f"no local video file for video_id {vid}")
            continue
        prompt = PROMPT_TEMPLATE.format(
            question=rec["question"].strip(), options=rec["options"].strip()
        )
        runnable.append({"rec": rec, "messages": build_messages(video_path, prompt)})

    if not runnable:
        print("No runnable samples.")
        _print_summary(out_jsonl, len(records))
        return

    engine = NemotronOmniEngine(
        args.model_path,
        fps=args.fps,
        num_frames=args.num_frames,
        use_audio_in_video=use_audio,
        enable_thinking=enable_thinking,
        reasoning_budget=args.reasoning_budget,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    chunks = smart_chunk(runnable, args.chunk_size)
    print(f"\nRunnable: {len(runnable)}, chunk_size: {args.chunk_size}, chunks: {len(chunks)}")

    done_cnt = 0
    ok_cnt = correct_cnt = infer_cnt = parse_cnt = trunc_cnt = 0
    t_start = time.time()
    for ci, chunk in enumerate(chunks, 1):
        print(f"\n===== Chunk {ci}/{len(chunks)} | size={len(chunk)} | generating... =====")
        t0 = time.time()
        raw_texts, batch_err = generate_safely(
            engine, [item["messages"] for item in chunk], args.retries)
        per_latency = round((time.time() - t0) / max(1, len(chunk)), 2)

        # Nothing came back from the batch or the per-item fallback, so the
        # engine itself is gone (usually GPU memory). Writing further chunks
        # would only repeat the failure, so stop; the infer_error records
        # already written are retried by the next run.
        if batch_err and not any(raw_texts):
            print(f"\n[FATAL] chunk {ci} failed for every sample; the vLLM engine "
                  f"probably crashed (often memory pressure).")
            print(f"        Lower --chunk-size / --num-frames / --max-num-seqs and rerun; "
                  f"the checkpoint resumes where it stopped. Error: {batch_err}")
            for item in chunk:
                _record(out_jsonl, out_txt, item["rec"], status="infer_error",
                        error=batch_err or "empty output", latency=per_latency)
            break

        for k, item in enumerate(chunk):
            rec = item["rec"]
            raw = raw_texts[k] if k < len(raw_texts) else ""
            parsed: dict = {}
            if not raw:
                _record(out_jsonl, out_txt, rec, status="infer_error",
                        error=batch_err or "empty output", latency=per_latency)
                infer_cnt += 1
                last_item = f"{rec['qa_id']} INFER_ERR"
            else:
                parsed, parse_err = parse_model_output(raw)
                status = status_from_parse_error(parse_err)
                mark = _record(out_jsonl, out_txt, rec, status=status,
                               error=parse_err or "", raw=raw, parsed=parsed,
                               latency=per_latency)
                if status == "truncated":
                    trunc_cnt += 1
                    last_item = f"{rec['qa_id']} TRUNCATED"
                elif status == "parse_error":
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
                           infer_cnt, parse_cnt, trunc_cnt, last_item)

        print(f"  chunk {ci} done. progress: {done_cnt}/{len(runnable)}")

    sys.stdout.write("\n")
    sys.stdout.flush()
    _print_summary(out_jsonl, len(records))


if __name__ == "__main__":
    main()
