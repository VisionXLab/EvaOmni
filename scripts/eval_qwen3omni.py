"""Batch-evaluate an annotation file with Qwen3-Omni on a local vLLM engine.

Both released 30B-A3B checkpoints are supported and share the prompt, result
schema, and resumable checkpoint format of the API adapters:

* ``--variant instruct``: Qwen3-Omni-30B-A3B-Instruct.
* ``--variant thinking``: Qwen3-Omni-30B-A3B-Thinking. Reasoning is enabled
  through the chat template and removed from the reply before parsing.

Weights are read from ``--model-path``, so there is no endpoint, no API key,
and no upload step. Videos are sampled at ``--fps`` (default 1.0, matching the
benchmark protocol) with their audio track retained, unless ``--no-audio`` is
passed. Rerunning the same command resumes: successful questions are skipped
and failed ones are retried.

vLLM is kept out of requirements.txt because it is platform specific. Install
it in the environment that owns the GPUs, for example::

    pip install vllm transformers qwen-omni-utils torch
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

# vLLM reads this when it spawns tensor-parallel workers; set it before vLLM
# is imported, which happens lazily inside Qwen3OmniEngine.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULT_ANNOTATION = Path("data/test_file.json")
DEFAULT_VIDEO_ROOT = Path("data/resized_video")
DEFAULT_RESULTS_DIR = Path("outputs/qwen3omni")
DEFAULT_TAG = "qwen3omni"

VARIANTS = ("instruct", "thinking")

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
    """Suffix for result filenames: ``--tag``, else the model directory name.

    Deriving the default from ``--model-path`` keeps the Instruct and Thinking
    checkpoints apart when they share a results directory, so one run cannot
    silently resume from the other's checkpoint.
    """
    raw = tag or Path(model_path).name or DEFAULT_TAG
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip("_")
    return cleaned or DEFAULT_TAG


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
_LETTER_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)

_THINKING_CLOSERS = (
    "<｜end▁of▁thinking｜>",  # Qwen3-Omni full-width token
    "\x3c/think\x3e",  # ASCII variant emitted by some builds
    "\x3c|/thinking|\x3e",
    " response",  # Qwen3 space-prefixed token
)
_THINKING_OPENERS = (
    "<｜think｜>",  # Qwen3-Omni full-width token
    "\x3cthink\x3e",
    "\x3c|think|\x3e",
    "\x3c|thinking|\x3e",
    " think",
    " thought",
)


def _strip_markdown_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def strip_thinking(content: str) -> str:
    """Return the final answer of a Thinking-checkpoint reply.

    The Thinking checkpoint wraps its reasoning in a marker pair and emits the
    reply after the closing one. An unterminated trace means generation stopped
    at the token limit before answering, so ``""`` is returned and the caller
    records a parse error instead of hunting for a stray option letter inside
    the reasoning. Content that carries no marker at all is returned unchanged,
    which lets the caller treat it as a plain reply.
    """
    for closer in _THINKING_CLOSERS:
        if closer and closer in content:
            return content.rsplit(closer, 1)[-1].strip()
    for opener in _THINKING_OPENERS:
        if opener and opener in content:
            return ""
    return content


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
    m = _LETTER_RE.search(ans)
    ans_letter = m.group(1).upper() if m else ans[:1].upper() if ans else ""
    if ans_letter and ans_letter not in "ABCDEFGH":
        ans_letter = ""

    return {
        "answer": ans_letter,
        "visual_evidence": _norm_evidence(obj.get("visual_evidence", [])),
        "audio_evidence": _norm_evidence(obj.get("audio_evidence", [])),
    }


def _last_json_object(content: str) -> dict | None:
    """Return the last JSON object in ``content`` that carries an ``answer``.

    Reasoning can quote letters, verdicts, and even braces of its own, and a
    reply nests objects of its own (the evidence intervals). Preferring the
    last object that has an ``answer`` key selects the reply rather than a
    nested fragment; it falls back to the last object of any shape.
    """
    decoder = json.JSONDecoder()
    reply = None
    found = None
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content, index)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        found = value
        if "answer" in value:
            reply = value
    return reply if reply is not None else found


def parse_model_output(content: str) -> tuple[dict, str | None]:
    """Parse a model reply into ``(prediction, error)``.

    Accepts a bare JSON object, a fenced object, or a JSON object embedded in
    prose. Falls back to extracting a single option letter.
    """
    if not content:
        return ({}, "empty content")
    s = _strip_markdown_fence(content)
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        m = _JSON_OBJ_RE.search(s)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        m = _LETTER_RE.search(s)
        if m:
            return ({"answer": m.group(1).upper(), "visual_evidence": [], "audio_evidence": []},
                    "non-JSON output, only letter extracted")
        return ({}, f"cannot parse JSON: {s[:200]}")

    return _prediction_from_object(obj), None


def parse_reply(raw: str, variant: str) -> tuple[dict, str | None]:
    """Parse a reply, dropping any reasoning trace it carries."""
    if variant != "thinking":
        return parse_model_output(raw)
    answer = strip_thinking(raw)
    if answer == raw:
        # No delimiter survived, which happens when the decoder drops the
        # special tokens; fall back to the last JSON object, since reasoning
        # may quote letters or braces of its own.
        obj = _last_json_object(raw)
        if obj is not None:
            return _prediction_from_object(obj), None
    if not answer and raw.strip():
        return {}, "thinking trace did not finish; no answer produced"
    return parse_model_output(answer)


# -------- Qwen3-Omni inputs --------

def build_messages(video_path: Path, prompt: str, fps: float) -> list[dict]:
    """Chat messages carrying one video (with its audio track) and the question."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{video_path.resolve()}",
                    "fps": fps,
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


def apply_chat_template(processor, messages: list[dict], variant: str) -> str:
    """Render messages with thinking switched explicitly on or off.

    Setting ``enable_thinking`` for both variants makes the checkpoint's own
    template default irrelevant. Templates that lack the variable ignore it;
    a processor with a strict signature raises ``TypeError``, in which case
    the template default applies.
    """
    kwargs = {"tokenize": False, "add_generation_prompt": True,
              "enable_thinking": variant == "thinking"}
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        del kwargs["enable_thinking"]
        if variant == "thinking":
            print(f"[warn] processor rejected enable_thinking ({exc}); "
                  f"using the checkpoint's template default", file=sys.stderr)
        return processor.apply_chat_template(messages, **kwargs)


def prepare_omni_input(messages: list[dict], processor, *,
                       variant: str, use_audio_in_video: bool) -> dict:
    """Build a vLLM generate input; frame and audio decoding happen here."""
    from qwen_omni_utils import process_mm_info

    text = apply_chat_template(processor, messages, variant)
    audios, images, videos = process_mm_info(
        messages, use_audio_in_video=use_audio_in_video
    )

    mm_data: dict = {}
    if images is not None:
        mm_data["image"] = images
    if videos is not None:
        mm_data["video"] = videos
    if audios is not None:
        mm_data["audio"] = audios

    return {
        "prompt": text,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": {"use_audio_in_video": use_audio_in_video},
    }


def worker_prepare(messages: list[dict], processor, *,
                   variant: str, use_audio_in_video: bool):
    """Process-pool entry point; returns an error string instead of raising."""
    try:
        return prepare_omni_input(messages, processor, variant=variant,
                                  use_audio_in_video=use_audio_in_video), None
    except Exception as exc:  # noqa: BLE001
        return None, f"preprocess error: {type(exc).__name__}: {exc}"


def smart_chunk(items: list, chunk_size: int) -> list[list]:
    """Split into chunks, folding a small tail chunk into its predecessor."""
    if chunk_size <= 0 or len(items) <= chunk_size:
        return [items]
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) < chunk_size:
        chunks = chunks[:-2] + [chunks[-2] + chunks[-1]]
    return chunks


# -------- Inference engine --------

class Qwen3OmniEngine:
    """vLLM engine and processor for the Qwen3-Omni 30B-A3B checkpoints."""

    def __init__(self, model_path: str, *, variant: str, fps: float = 1.0,
                 use_audio_in_video: bool = True,
                 gpu_memory_utilization: float = 0.8,
                 max_model_len: int = 65536, max_num_seqs: int = 2,
                 temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                 max_tokens: int = 16384, seed: int = 1234):
        # Kept for the vLLM release used to produce the paper numbers; export
        # VLLM_USE_V1=1 to override on a build that requires the V1 engine.
        os.environ.setdefault("VLLM_USE_V1", "0")

        import torch
        from transformers import Qwen3OmniMoeProcessor
        from vllm import LLM, SamplingParams

        self.fps = fps
        self.variant = variant
        self.use_audio_in_video = use_audio_in_video

        print(f"[engine] loading processor from {model_path}", flush=True)
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)

        print(f"[engine] loading vLLM model from {model_path} "
              f"(variant={variant}, fps={fps})", flush=True)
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
        )
        self.sampling_params = SamplingParams(
            temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
        )
        print("[engine] ready.", flush=True)

    def generate_batch(self, inputs_list: list) -> list[str]:
        """Generate one batch; the result list matches the input length."""
        if not inputs_list:
            return []
        outputs = self.llm.generate(inputs_list, sampling_params=self.sampling_params)
        return [o.outputs[0].text if o.outputs else "" for o in outputs]


def generate_safely(engine: Qwen3OmniEngine, inputs: list,
                    retries: int) -> tuple[list[str], str | None]:
    """Generate a batch, falling back to per-item calls to isolate bad samples.

    Returns ``(texts, error)``: ``texts`` always matches ``inputs`` in length,
    with empty strings for failed items. ``error`` is ``None`` when the whole
    batch succeeded, otherwise it reports why the slower per-item path ran.
    """
    last_err = None
    for attempt in range(retries):
        try:
            return engine.generate_batch(inputs), None
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}".strip()
            print(f"  [batch retry {attempt + 1}/{retries}] {last_err}", flush=True)
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt * 5, 60))
    print(f"  [batch-fail] {last_err}\n{traceback.format_exc()}", flush=True)

    texts: list[str] = []
    for index, item in enumerate(inputs):
        text = ""
        for attempt in range(retries):
            try:
                out = engine.generate_batch([item])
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
    for lv in sorted(by_level):
        c, t = by_level[lv]
        acc = (c / t * 100) if t else 0.0
        print(f"  Level{lv}: {c}/{t} = {acc:.1f}%")
    print(f"Results: {out_jsonl}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate annotation.json with Qwen3-Omni on a local vLLM engine."
    )
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT,
                        help="Video root: <root>/<video_id>.mp4 or <root>/<prefix>/<video_id>.mp4")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix used for result filenames "
                             "(default: the --model-path directory name)")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Local directory holding a Qwen3-Omni 30B-A3B checkpoint")
    parser.add_argument("--variant", choices=VARIANTS, default="instruct",
                        help="instruct: Qwen3-Omni-30B-A3B-Instruct; "
                             "thinking: Qwen3-Omni-30B-A3B-Thinking")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Video sampling rate; 1.0 matches the benchmark protocol")
    parser.add_argument("--no-audio", action="store_true",
                        help="Drop the audio track and run vision-only")
    parser.add_argument("--workers", type=int, default=8,
                        help="Parallel processes used to decode frames and audio")
    parser.add_argument("--chunk-size", type=int, default=8,
                        help="Questions per batch: preprocess a chunk, then generate "
                             "it in one call. Long videos at 1 FPS hold many frames, so "
                             "large chunks can exhaust memory; 4-16 is the safe range")
    parser.add_argument("--retries", type=int, default=1,
                        help="Attempts per batch or question")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N records (0 means all)")
    parser.add_argument("--qa-ids", type=str, default="",
                        help="Only run these comma-separated qa_id values")
    parser.add_argument("--levels", type=str, default="",
                        help="Only run these comma-separated levels, for example 1,2")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--gpu-mem-util", type=float, default=0.8)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.workers < 1 or args.retries < 1 or args.limit < 0:
        parser.error("workers and retries must be positive; limit must be non-negative")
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

    done_ids = set() if args.rerun else load_done_qa_ids(out_jsonl)
    todo = [r for r in records if str(r["qa_id"]) not in done_ids]

    print(f"Annotation total: {len(records)}, already done: {len(done_ids)}, to run: {len(todo)}")
    print(f"Model path: {args.model_path} (variant={args.variant})")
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
            f.write(f"Model: {args.model_path} (variant={args.variant})\n")
            f.write(f"Annotation: {args.annotation}\n")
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
        runnable.append({"rec": rec,
                         "messages": build_messages(video_path, prompt, args.fps)})

    if not runnable:
        print("No runnable samples.")
        _print_summary(out_jsonl, len(records))
        return

    use_audio = not args.no_audio
    engine = Qwen3OmniEngine(
        args.model_path,
        variant=args.variant,
        fps=args.fps,
        use_audio_in_video=use_audio,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    chunks = smart_chunk(runnable, args.chunk_size)
    print(f"\nRunnable: {len(runnable)}, chunk_size: {args.chunk_size}, "
          f"chunks: {len(chunks)}, preprocess workers: {args.workers}")

    prepare_fn = partial(worker_prepare, processor=engine.processor,
                         variant=args.variant, use_audio_in_video=use_audio)

    done_cnt = 0
    ok_cnt = correct_cnt = infer_cnt = parse_cnt = 0
    t_start = time.time()
    for ci, chunk in enumerate(chunks, 1):
        print(f"\n===== Chunk {ci}/{len(chunks)} | size={len(chunk)} | preprocessing... =====")
        t_prep = time.time()
        if args.workers > 1 and len(chunk) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                prepped = list(executor.map(prepare_fn, [c["messages"] for c in chunk]))
        else:
            prepped = [prepare_fn(c["messages"]) for c in chunk]
        print(f"  preprocess done in {time.time() - t_prep:.1f}s")

        # Media that cannot be decoded never reaches the model.
        valid_inputs: list[dict] = []
        valid_pos: list[int] = []
        for j, (inp, prep_err) in enumerate(prepped):
            rec = chunk[j]["rec"]
            if inp is not None:
                valid_inputs.append(inp)
                valid_pos.append(j)
                continue
            print(f"  [prep-fail] {rec['qa_id']}: {prep_err}")
            _record(out_jsonl, out_txt, rec, status="infer_error",
                    error=prep_err or "preprocess failed")
            infer_cnt += 1
            done_cnt += 1

        if valid_inputs:
            print(f"  generating {len(valid_inputs)} samples...")
            t0 = time.time()
            raw_texts, batch_err = generate_safely(engine, valid_inputs, args.retries)
            per_latency = round((time.time() - t0) / max(1, len(valid_inputs)), 2)

            # Nothing came back from the batch or the per-item fallback, so the
            # engine itself is gone (usually GPU memory). Writing further chunks
            # would only repeat the failure, so stop; the infer_error records
            # already written are retried by the next run.
            if batch_err and not any(raw_texts):
                print(f"\n[FATAL] chunk {ci} failed for every sample; the vLLM engine "
                      f"probably crashed (often memory pressure).")
                print(f"        Lower --chunk-size / --max-num-seqs and rerun; the "
                      f"checkpoint resumes where it stopped. Error: {batch_err}")
                for j in valid_pos:
                    _record(out_jsonl, out_txt, chunk[j]["rec"], status="infer_error",
                            error=batch_err or "empty output", latency=per_latency)
                break

            for k, j in enumerate(valid_pos):
                rec = chunk[j]["rec"]
                raw = raw_texts[k] if k < len(raw_texts) else ""
                parsed: dict = {}
                if not raw:
                    _record(out_jsonl, out_txt, rec, status="infer_error",
                            error=batch_err or "empty output", latency=per_latency)
                    infer_cnt += 1
                    last_item = f"{rec['qa_id']} INFER_ERR"
                else:
                    parsed, parse_err = parse_reply(raw, args.variant)
                    mark = _record(
                        out_jsonl, out_txt, rec,
                        status="parse_error" if parse_err else "ok",
                        error=parse_err or "", raw=raw, parsed=parsed,
                        latency=per_latency,
                    )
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

        print(f"  chunk {ci} done. progress: {done_cnt}/{len(runnable)}")

    sys.stdout.write("\n")
    sys.stdout.flush()
    _print_summary(out_jsonl, len(records))


if __name__ == "__main__":
    main()
