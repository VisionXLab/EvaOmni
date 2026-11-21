"""Parser, prompt parity, path resolution and checkpoint handling for the Nemotron adapter."""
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

spec = importlib.util.spec_from_file_location('eval_nemotron3omni',
                                              SCRIPTS / 'eval_nemotron3omni.py')
nemotron = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nemotron)

THINK_CLOSE = '</think>'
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
    """The Nemotron prompt must stay identical to every other adapter's."""

    def test_prompt_matches_other_adapters(self):
        expected = _string_constant(ROOT / 'prompts.py', 'VIDEO_AUDIO_PROMPT')
        for name in ('eval_gemini.py', 'eval_mimo.py', 'eval_qwen3omni.py'):
            self.assertEqual(_string_constant(SCRIPTS / name, 'PROMPT_TEMPLATE'),
                             expected, name)
        self.assertEqual(nemotron.PROMPT_TEMPLATE, expected)


class StripThinkTests(unittest.TestCase):
    def test_closing_tag_alone_is_enough(self):
        # The chat template injects the opening tag into the prompt, so the
        # generated text usually carries only the closing one.
        tail, closed = nemotron.strip_think('reasoning here' + THINK_CLOSE + REPLY)
        self.assertTrue(closed)
        self.assertEqual(tail, REPLY)

    def test_reply_without_a_trace_is_unchanged(self):
        tail, closed = nemotron.strip_think(REPLY)
        self.assertFalse(closed)
        self.assertEqual(tail, REPLY)

    def test_unterminated_trace_is_reported_as_open(self):
        tail, closed = nemotron.strip_think('still reasoning about option A')
        self.assertFalse(closed)
        self.assertEqual(tail, 'still reasoning about option A')

    def test_last_closing_tag_wins(self):
        tail, closed = nemotron.strip_think('a' + THINK_CLOSE + 'b' + THINK_CLOSE + ' C')
        self.assertTrue(closed)
        self.assertEqual(tail, ' C')


class ParseModelOutputTests(unittest.TestCase):
    def test_json_after_the_reasoning_is_used(self):
        parsed, err = nemotron.parse_model_output('reasoning' + THINK_CLOSE + '\n' + REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')
        self.assertEqual(parsed['visual_evidence'], [{'time': '[03:50,03:59]', 'description': ''}])

    def test_braces_in_the_reasoning_do_not_break_extraction(self):
        raw = ('I first see {a door} then the answer {"answer":"A"} looks right'
               + THINK_CLOSE + REPLY)
        parsed, err = nemotron.parse_model_output(raw)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_prompt_echo_without_answer_is_not_a_prediction(self):
        # The format example from the prompt echoed back must not be taken as
        # the reply; without an answer the output is simply unparseable.
        parsed, err = nemotron.parse_model_output(THINK_CLOSE + '{"time": "[mm:ss,mm:ss]"}')
        self.assertEqual(parsed, {})
        self.assertTrue(err.startswith('cannot parse JSON'))

    def test_truncated_reasoning_is_flagged(self):
        parsed, err = nemotron.parse_model_output('reasoning that never closes, option A')
        self.assertEqual(parsed, {})
        self.assertIn('truncated', err)
        self.assertEqual(nemotron.status_from_parse_error(err), 'truncated')

    def test_lowercase_answer_is_normalized(self):
        parsed, _ = nemotron.parse_model_output(THINK_CLOSE + '{"answer":"c"}')
        self.assertEqual(parsed['answer'], 'C')

    def test_invalid_answer_letter_is_an_error(self):
        parsed, err = nemotron.parse_model_output(THINK_CLOSE + '{"answer":"Z"}')
        self.assertEqual(parsed, {})
        self.assertIn('without valid answer letter', err)

    def test_letter_fallback_needs_an_explicit_phrase(self):
        parsed, err = nemotron.parse_model_output('Done.' + THINK_CLOSE + 'The answer is D')
        self.assertEqual(parsed['answer'], 'D')
        self.assertEqual(err, 'non-JSON output, only letter extracted')

    def test_empty_reply_reports_empty_content(self):
        self.assertEqual(nemotron.parse_model_output(''), ({}, 'empty content'))


class StatusTests(unittest.TestCase):
    def test_clean_parse_is_ok(self):
        self.assertEqual(nemotron.status_from_parse_error(None), 'ok')

    def test_truncation_is_its_own_status(self):
        self.assertEqual(nemotron.status_from_parse_error(nemotron.TRUNCATED), 'truncated')

    def test_other_errors_are_parse_errors(self):
        self.assertEqual(nemotron.status_from_parse_error('cannot parse JSON: x'), 'parse_error')


class ResolveVideoPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_flat_layout(self):
        (self.root / '001.mp4').write_bytes(b'x')
        self.assertEqual(nemotron.resolve_video_path(self.root, '001'), self.root / '001.mp4')

    def test_prefix_layout(self):
        (self.root / 'hxx').mkdir()
        (self.root / 'hxx' / 'hxx_001.mp4').write_bytes(b'x')
        self.assertEqual(nemotron.resolve_video_path(self.root, 'hxx_001'),
                         self.root / 'hxx' / 'hxx_001.mp4')

    def test_missing_video_returns_none(self):
        self.assertIsNone(nemotron.resolve_video_path(self.root, '999'))


class FileUriTests(unittest.TestCase):
    def test_relative_path_becomes_absolute_uri(self):
        uri = nemotron.to_file_uri('data/resized_video/001.mp4')
        self.assertTrue(uri.startswith('file:///'))
        self.assertTrue(uri.endswith('/data/resized_video/001.mp4'))

    def test_existing_urls_pass_through(self):
        self.assertEqual(nemotron.to_file_uri('https://host/v.mp4'), 'https://host/v.mp4')


class ResultTagTests(unittest.TestCase):
    def test_model_directory_names_the_checkpoint(self):
        self.assertEqual(nemotron.result_tag('', '/models/nemotron_omni_30b_a3b_reasoning_bf16'),
                         'nemotron_omni_30b_a3b_reasoning_bf16')

    def test_explicit_tag_is_sanitized(self):
        self.assertEqual(nemotron.result_tag('nemotron/think', '/models/x'), 'nemotron_think')

    def test_unknown_model_falls_back_to_default(self):
        self.assertEqual(nemotron.result_tag('', ''), nemotron.DEFAULT_TAG)


class SmartChunkTests(unittest.TestCase):
    def test_small_tail_is_folded_into_previous_chunk(self):
        self.assertEqual([len(c) for c in nemotron.smart_chunk(list(range(10)), 4)], [4, 6])

    def test_zero_chunk_size_keeps_one_chunk(self):
        self.assertEqual(nemotron.smart_chunk([1, 2, 3], 0), [[1, 2, 3]])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'results.jsonl'
        self.out_txt = Path(self.tmp.name) / 'results.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, status: str) -> dict:
        return {'qa_id': 7, 'level': 1, 'video_id': '007', 'question': 'q', 'options': 'o',
                'answer': 'A', 'evidence': {'visual': [], 'audio': []}}

    def test_latest_attempt_wins_and_only_ok_is_done(self):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in [
            {'qa_id': 1, 'status': 'truncated'},
            {'qa_id': 1, 'status': 'ok'},
            {'qa_id': 2, 'status': 'infer_error'},
        ]), encoding='utf-8')
        self.assertEqual(nemotron.load_attempts(self.path)['1']['status'], 'ok')
        self.assertEqual(nemotron.load_done_qa_ids(self.path), {'1'})

    def test_truncated_question_stays_pending(self):
        with redirect_stdout(io.StringIO()):
            nemotron._record(self.path, self.out_txt, self.record('x'),
                             status='truncated', error=nemotron.TRUNCATED)
        self.assertEqual(nemotron.load_done_qa_ids(self.path), set())

    def test_successful_question_counts_as_done(self):
        parsed = {'answer': 'A', 'visual_evidence': [], 'audio_evidence': []}
        with redirect_stdout(io.StringIO()):
            mark = nemotron._record(self.path, self.out_txt, self.record('x'),
                                    status='ok', error='', raw='{}', parsed=parsed)
        self.assertEqual(mark, '✓')
        self.assertEqual(nemotron.load_done_qa_ids(self.path), {'7'})

    def test_malformed_lines_are_skipped(self):
        self.path.write_text('{"qa_id": 1, "status": "ok"}\nnot json\n\n', encoding='utf-8')
        self.assertEqual(nemotron.load_done_qa_ids(self.path), {'1'})


if __name__ == '__main__':
    unittest.main()
