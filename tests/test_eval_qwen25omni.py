"""Parser, prompt parity, sharding and checkpoint handling for the Qwen2.5-Omni adapter."""
import ast
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'

spec = importlib.util.spec_from_file_location('eval_qwen25omni', SCRIPTS / 'eval_qwen25omni.py')
qwen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen)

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
    """The Qwen2.5-Omni prompt must stay identical to every other adapter's."""

    def test_prompt_matches_other_adapters(self):
        expected = _string_constant(ROOT / 'prompts.py', 'VIDEO_AUDIO_PROMPT')
        for name in ('eval_gemini.py', 'eval_mimo.py',
                     'eval_qwen3omni.py', 'eval_nemotron3omni.py'):
            self.assertEqual(_string_constant(SCRIPTS / name, 'PROMPT_TEMPLATE'),
                             expected, name)
        self.assertEqual(qwen.PROMPT_TEMPLATE, expected)

    def test_system_prompt_is_the_checkpoint_convention(self):
        self.assertTrue(qwen.SYSTEM_PROMPT.startswith('You are Qwen'))


class ParseModelOutputTests(unittest.TestCase):
    def test_plain_json_object(self):
        parsed, err = qwen.parse_model_output(REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')
        self.assertEqual(parsed['visual_evidence'], [{'time': '[03:50,03:59]', 'description': ''}])

    def test_fenced_json_is_accepted(self):
        parsed, err = qwen.parse_model_output('```json\n' + REPLY + '\n```')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_json_embedded_in_prose(self):
        parsed, err = qwen.parse_model_output('Here it is: ' + REPLY + ' done.')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_lowercase_answer_is_normalized(self):
        parsed, _ = qwen.parse_model_output('{"answer":"c"}')
        self.assertEqual(parsed['answer'], 'C')

    def test_prompt_echo_without_answer_is_not_a_prediction(self):
        parsed, err = qwen.parse_model_output('{"time": "[mm:ss,mm:ss]"}')
        self.assertEqual(parsed, {})
        self.assertTrue(err.startswith('cannot parse JSON'))

    def test_invalid_answer_letter_is_an_error(self):
        parsed, err = qwen.parse_model_output('{"answer":"Z"}')
        self.assertEqual(parsed, {})
        self.assertIn('without valid answer letter', err)

    def test_stray_braces_do_not_break_extraction(self):
        parsed, err = qwen.parse_model_output('Some {note} here. ' + REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_letter_fallback_needs_an_explicit_phrase(self):
        parsed, err = qwen.parse_model_output('The answer is D')
        self.assertEqual(parsed['answer'], 'D')
        self.assertEqual(err, 'non-JSON output, only letter extracted')

    def test_empty_output_reports_error(self):
        self.assertEqual(qwen.parse_model_output(''), ({}, 'empty content'))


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
        self.assertEqual(qwen.result_tag('', '/models/qwen2_5_omni_7b'), 'qwen2_5_omni_7b')

    def test_explicit_tag_is_sanitized(self):
        self.assertEqual(qwen.result_tag('qwen2.5/7b', '/models/x'), 'qwen2.5_7b')

    def test_unknown_model_falls_back_to_default(self):
        self.assertEqual(qwen.result_tag('', ''), qwen.DEFAULT_TAG)


def make_records(n: int) -> list[dict]:
    return [{'qa_id': i, 'level': 1 + i % 3, 'video_id': f'{i:03d}',
             'question': 'q', 'options': 'o', 'answer': 'A',
             'evidence': {'visual': [], 'audio': []}} for i in range(1, n + 1)]


class SelectionTests(unittest.TestCase):
    def args(self, **kwargs):
        base = {'qa_ids': '', 'levels': '', 'limit': 0}
        base.update(kwargs)
        return SimpleNamespace(**base)

    def test_levels_and_limit_are_applied(self):
        records = qwen.select_records(make_records(6), self.args(levels='2', limit=2))
        self.assertEqual([r['level'] for r in records], [2, 2])

    def test_qa_ids_filter(self):
        records = qwen.select_records(make_records(5), self.args(qa_ids='2,4'))
        self.assertEqual([r['qa_id'] for r in records], [2, 4])

    def test_zero_limit_means_everything(self):
        self.assertEqual(len(qwen.select_records(make_records(5), self.args())), 5)


class ShardTests(unittest.TestCase):
    def test_round_robin_split_covers_every_record_once(self):
        records = make_records(10)
        shards = [qwen.shard_records(records, i, 3) for i in range(3)]
        ids = sorted(r['qa_id'] for shard in shards for r in shard)
        self.assertEqual(ids, [r['qa_id'] for r in records])
        self.assertEqual([len(s) for s in shards], [4, 3, 3])

    def test_single_shard_keeps_order(self):
        records = make_records(4)
        self.assertEqual(qwen.shard_records(records, 0, 1), records)

    def test_merge_keeps_the_latest_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / 'shard0.jsonl'
            second = Path(tmp) / 'shard1.jsonl'
            first.write_text(json.dumps({'qa_id': 1, 'status': 'infer_error'}) + '\n'
                             + json.dumps({'qa_id': 1, 'status': 'ok'}) + '\n',
                             encoding='utf-8')
            second.write_text(json.dumps({'qa_id': 2, 'status': 'ok'}) + '\n',
                              encoding='utf-8')
            merged = qwen.merge_shard_results([first, second])
            self.assertEqual(merged['1']['status'], 'ok')
            self.assertEqual(sorted(merged), ['1', '2'])

    def test_missing_shard_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(qwen.merge_shard_results([Path(tmp) / 'absent.jsonl']), {})


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'results.jsonl'
        self.out_txt = Path(self.tmp.name) / 'results.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def test_latest_attempt_wins_and_only_ok_is_done(self):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in [
            {'qa_id': 1, 'status': 'infer_error'},
            {'qa_id': 1, 'status': 'ok'},
            {'qa_id': 2, 'status': 'parse_error'},
        ]), encoding='utf-8')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'1'})

    def test_malformed_lines_are_skipped(self):
        self.path.write_text('{"qa_id": 1, "status": "ok"}\nnot json\n\n', encoding='utf-8')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'1'})

    def test_record_writes_gt_and_returns_mark(self):
        parsed = {'answer': 'A', 'visual_evidence': [{'time': '[00:01,00:02]', 'description': ''}],
                  'audio_evidence': []}
        with redirect_stdout(io.StringIO()):
            mark = qwen._record(self.path, self.out_txt, make_records(1)[0],
                                status='ok', error='', raw='{}', parsed=parsed)
        self.assertEqual(mark, '✓')
        row = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual(row['gt_answer'], 'A')
        self.assertEqual(row['pred_visual_evidence'],
                         [{'time': '[00:01,00:02]', 'description': ''}])
        self.assertIn('Raw output:', self.out_txt.read_text())


if __name__ == '__main__':
    unittest.main()
