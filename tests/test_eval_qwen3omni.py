"""Parser, prompt parity, path resolution and checkpoint handling for the Qwen3-Omni adapter."""
import ast
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'

spec = importlib.util.spec_from_file_location('eval_qwen3omni', SCRIPTS / 'eval_qwen3omni.py')
qwen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen)

# Qwen3-Omni spells its reasoning tokens with full-width bars; the ASCII forms
# appear in some builds, so both are exercised below.
THINK_OPEN = '<｜think｜>'
THINK_CLOSE = '<｜end▁of▁thinking｜>'
ASCII_OPEN = ' think'
ASCII_CLOSE = ' response'

REPLY = '{"answer":"E","visual_evidence":[{"time":"[03:50,03:59]"}],"audio_evidence":[]}'


def _string_constant(path: Path, name: str) -> str:
    """Read a module-level string assignment without importing the module."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f'{name} not found in {path}')


class PromptParityTests(unittest.TestCase):
    """The Qwen3-Omni prompt must stay identical to every other adapter's."""

    def test_prompt_matches_other_adapters(self):
        expected = _string_constant(ROOT / 'prompts.py', 'VIDEO_AUDIO_PROMPT')
        for path in (SCRIPTS / 'eval_gemini.py', SCRIPTS / 'eval_mimo.py'):
            self.assertEqual(_string_constant(path, 'PROMPT_TEMPLATE'), expected, path.name)
        self.assertEqual(qwen.PROMPT_TEMPLATE, expected)

    def test_prompt_formats_to_the_requested_fields(self):
        rendered = qwen.PROMPT_TEMPLATE.format(question='Q?', options='A. one\nB. two')
        self.assertIn('Question:\nQ?', rendered)
        self.assertIn('"visual_evidence"', rendered)
        self.assertIn('"audio_evidence"', rendered)


class StripThinkingTests(unittest.TestCase):
    def test_full_width_delimiters_keep_only_the_answer(self):
        self.assertEqual(qwen.strip_thinking(THINK_OPEN + 'compare frames' + THINK_CLOSE + REPLY),
                         REPLY)

    def test_ascii_delimiters_keep_only_the_answer(self):
        self.assertEqual(qwen.strip_thinking(ASCII_OPEN + 'compare audio' + ASCII_CLOSE + REPLY),
                         REPLY)

    def test_reply_without_a_trace_is_unchanged(self):
        self.assertEqual(qwen.strip_thinking(REPLY), REPLY)

    def test_unterminated_trace_yields_nothing(self):
        self.assertEqual(qwen.strip_thinking(THINK_OPEN + 'still reasoning about A'), '')

    def test_last_closing_tag_wins(self):
        raw = THINK_OPEN + 'a' + THINK_CLOSE + 'b' + THINK_CLOSE + ' D'
        self.assertEqual(qwen.strip_thinking(raw), 'D')


class ParseReplyTests(unittest.TestCase):
    def test_instruct_reply_is_parsed_directly(self):
        parsed, err = qwen.parse_reply(REPLY, 'instruct')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_thinking_reply_is_parsed_after_the_trace(self):
        parsed, err = qwen.parse_reply(
            THINK_OPEN + 'option A is tempting, but the audio says E' + THINK_CLOSE
            + '\n{"answer":"e","audio_evidence":[{"time":"[00:02,00:04]"}]}',
            'thinking')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')
        self.assertEqual(parsed['audio_evidence'], [{'time': '[00:02,00:04]', 'description': ''}])
        self.assertEqual(parsed['visual_evidence'], [])

    def test_trace_without_delimiters_falls_back_to_the_last_object(self):
        # A decoder that drops special tokens leaves reasoning glued to the reply.
        raw = ('Looking at 03:50 the man returns, so "B" is wrong and A is plausible. '
               + REPLY)
        parsed, err = qwen.parse_reply(raw, 'thinking')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')
        self.assertEqual(parsed['visual_evidence'], [{'time': '[03:50,03:59]', 'description': ''}])

    def test_trace_quoting_braces_does_not_confuse_the_fallback(self):
        raw = ('The options are {"answer":"A"} or maybe a list, but the frames settle it. '
               + REPLY)
        parsed, err = qwen.parse_reply(raw, 'thinking')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_truncated_thinking_reports_an_error(self):
        parsed, err = qwen.parse_reply(THINK_OPEN + 'option A looks right but', 'thinking')
        self.assertEqual(parsed, {})
        self.assertEqual(err, 'thinking trace did not finish; no answer produced')

    def test_empty_reply_reports_empty_content(self):
        self.assertEqual(qwen.parse_reply('', 'thinking'), ({}, 'empty content'))


class ParseModelOutputTests(unittest.TestCase):
    def test_fenced_json_is_accepted(self):
        parsed, err = qwen.parse_model_output('```json\n' + REPLY + '\n```')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_letter_fallback_is_flagged(self):
        parsed, err = qwen.parse_model_output('The answer is d')
        self.assertEqual(parsed['answer'], 'D')
        self.assertEqual(err, 'non-JSON output, only letter extracted')

    def test_out_of_range_answer_is_dropped(self):
        parsed, _ = qwen.parse_model_output('{"answer":"Z"}')
        self.assertEqual(parsed['answer'], '')

    def test_unparseable_output_reports_error(self):
        parsed, err = qwen.parse_model_output('no answer here')
        self.assertEqual(parsed, {})
        self.assertTrue(err.startswith('cannot parse JSON'))


class ResolveVideoPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_flat_layout(self):
        (self.root / '001.mp4').write_bytes(b'x')
        self.assertEqual(qwen.resolve_video_path(self.root, '001'), self.root / '001.mp4')

    def test_prefix_layout(self):
        (self.root / 'hxx').mkdir()
        (self.root / 'hxx' / 'hxx_001.mp4').write_bytes(b'x')
        self.assertEqual(qwen.resolve_video_path(self.root, 'hxx_001'),
                         self.root / 'hxx' / 'hxx_001.mp4')

    def test_missing_video_returns_none(self):
        self.assertIsNone(qwen.resolve_video_path(self.root, '999'))


class ResultTagTests(unittest.TestCase):
    def test_model_directory_names_the_checkpoint(self):
        self.assertEqual(qwen.result_tag('', '/models/qwen_omni_30B_a3B_ins'),
                         'qwen_omni_30B_a3B_ins')

    def test_explicit_tag_is_sanitized(self):
        self.assertEqual(qwen.result_tag('qwen3 thinking/30b', '/models/x'),
                         'qwen3_thinking_30b')

    def test_trailing_slash_still_yields_a_name(self):
        self.assertEqual(qwen.result_tag('', '/models/think/'), 'think')

    def test_unknown_model_falls_back_to_default(self):
        self.assertEqual(qwen.result_tag('', ''), qwen.DEFAULT_TAG)


class SmartChunkTests(unittest.TestCase):
    def test_small_tail_is_folded_into_previous_chunk(self):
        self.assertEqual([len(c) for c in qwen.smart_chunk(list(range(10)), 4)], [4, 6])

    def test_exact_multiple_is_untouched(self):
        self.assertEqual([len(c) for c in qwen.smart_chunk(list(range(8)), 4)], [4, 4])

    def test_zero_chunk_size_keeps_one_chunk(self):
        self.assertEqual(qwen.smart_chunk([1, 2, 3], 0), [[1, 2, 3]])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'results.jsonl'

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def test_missing_file_has_no_attempts(self):
        self.assertEqual(qwen.load_attempts(self.path), {})
        self.assertEqual(qwen.load_done_qa_ids(self.path), set())

    def test_latest_attempt_wins(self):
        self.write([
            {'qa_id': 1, 'status': 'infer_error'},
            {'qa_id': 1, 'status': 'ok'},
            {'qa_id': 2, 'status': 'infer_error'},
        ])
        self.assertEqual(qwen.load_attempts(self.path)['1']['status'], 'ok')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'1'})

    def test_malformed_lines_are_skipped(self):
        self.path.write_text('{"qa_id": 1, "status": "ok"}\nnot json\n\n', encoding='utf-8')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'1'})

    def test_failed_question_stays_pending(self):
        record = {'qa_id': 7, 'level': 1, 'video_id': '007', 'question': 'q', 'options': 'o',
                  'answer': 'A', 'evidence': {'visual': [], 'audio': []}}
        out_txt = Path(self.tmp.name) / 'results.txt'
        with redirect_stdout(io.StringIO()):
            mark = qwen._record(self.path, out_txt, record, status='infer_error', error='boom')
        self.assertEqual(mark, '?')
        self.assertEqual(qwen.load_done_qa_ids(self.path), set())
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(rows[0]['error'], 'boom')
        self.assertEqual(rows[0]['gt_answer'], 'A')
        self.assertIn('Raw output:', out_txt.read_text())

    def test_successful_question_counts_as_done(self):
        record = {'qa_id': 8, 'level': 2, 'video_id': '008', 'question': 'q', 'options': 'o',
                  'answer': 'B', 'evidence': {'visual': [], 'audio': []}}
        out_txt = Path(self.tmp.name) / 'results.txt'
        parsed = {'answer': 'B', 'visual_evidence': [], 'audio_evidence': []}
        with redirect_stdout(io.StringIO()):
            mark = qwen._record(self.path, out_txt, record, status='ok', error='',
                                raw='{}', parsed=parsed)
        self.assertEqual(mark, '✓')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'8'})


if __name__ == '__main__':
    unittest.main()
