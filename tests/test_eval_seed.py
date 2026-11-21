"""Parser, file-id mapping and checkpoint handling for the Doubao-Seed adapter."""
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

spec = importlib.util.spec_from_file_location('eval_seed', SCRIPTS / 'eval_seed.py')
seed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed)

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
    """The Seed adapter must send the same prompt as every other adapter."""

    def test_prompt_matches_other_adapters(self):
        expected = _string_constant(ROOT / 'prompts.py', 'VIDEO_AUDIO_PROMPT')
        for name in ('eval_gemini.py', 'eval_mimo.py', 'eval_qwen3omni.py',
                     'eval_qwen25omni.py', 'eval_nemotron3omni.py',
                     'eval_qwen3_omni_api.py'):
            self.assertEqual(_string_constant(SCRIPTS / name, 'PROMPT_TEMPLATE'),
                             expected, name)
        self.assertEqual(seed.PROMPT_TEMPLATE, expected)


class FileIdMappingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_jsonl_with_video_id_key(self):
        path = self.dir / 'mapping.jsonl'
        path.write_text(
            json.dumps({'video_id': '001', 'file_id': 'file-abc', 'status': 'active'}) + '\n'
            + json.dumps({'video_id': '002', 'file_id': 'file-def', 'status': 'active'}) + '\n',
            encoding='utf-8')
        self.assertEqual(seed.load_file_id_mapping(path),
                         {'001': 'file-abc', '002': 'file-def'})

    def test_jsonl_with_local_path_fallback(self):
        path = self.dir / 'mapping.jsonl'
        path.write_text(
            json.dumps({'local_path': '/data/videos/hxx_001.mp4',
                        'file_id': 'file-abc', 'media_type': 'video'}) + '\n',
            encoding='utf-8')
        self.assertEqual(seed.load_file_id_mapping(path), {'hxx_001': 'file-abc'})

    def test_entries_without_file_id_are_skipped(self):
        path = self.dir / 'mapping.jsonl'
        path.write_text(
            json.dumps({'video_id': '001', 'status': 'processing'}) + '\n'
            + json.dumps({'video_id': '002', 'file_id': 'file-def'}) + '\n',
            encoding='utf-8')
        self.assertEqual(seed.load_file_id_mapping(path), {'002': 'file-def'})

    def test_malformed_lines_are_skipped(self):
        path = self.dir / 'mapping.jsonl'
        path.write_text(
            'not json\n'
            + json.dumps({'video_id': '001', 'file_id': 'file-abc'}) + '\n',
            encoding='utf-8')
        self.assertEqual(seed.load_file_id_mapping(path), {'001': 'file-abc'})


class ResultTagTests(unittest.TestCase):
    def test_model_id_names_the_checkpoint(self):
        self.assertEqual(seed.result_tag('', 'doubao-seed-2-1-lite-260915'),
                         'doubao-seed-2-1-lite-260915')

    def test_explicit_tag_is_sanitized(self):
        self.assertEqual(seed.result_tag('seed 2.1/lite', 'doubao-seed-2-1-lite-260915'),
                         'seed_2.1_lite')

    def test_unknown_model_falls_back(self):
        self.assertEqual(seed.result_tag('', ''), 'doubao_seed')


class ParseModelOutputTests(unittest.TestCase):
    def test_plain_json_object(self):
        parsed, err = seed.parse_model_output(REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')
        self.assertEqual(parsed['visual_evidence'], [{'time': '[03:50,03:59]', 'description': ''}])

    def test_fenced_json_is_accepted(self):
        parsed, err = seed.parse_model_output('```json\n' + REPLY + '\n```')
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_prose_before_json(self):
        parsed, err = seed.parse_model_output('Looking at the video, ' + REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_prompt_echo_without_answer_key_is_not_a_prediction(self):
        parsed, err = seed.parse_model_output('{"time": "[mm:ss,mm:ss]"}')
        self.assertEqual(parsed, {})
        self.assertTrue(err.startswith('cannot parse JSON'))

    def test_lowercase_answer_is_normalized(self):
        parsed, _ = seed.parse_model_output('{"answer":"c"}')
        self.assertEqual(parsed['answer'], 'C')

    def test_invalid_answer_letter_is_an_error(self):
        parsed, err = seed.parse_model_output('{"answer":"Z"}')
        self.assertEqual(parsed, {})
        self.assertIn('without valid answer letter', err)

    def test_letter_fallback_needs_an_explicit_phrase(self):
        parsed, err = seed.parse_model_output('The answer is D')
        self.assertEqual(parsed['answer'], 'D')
        self.assertEqual(err, 'non-JSON output, only letter extracted')

    def test_empty_output_reports_error(self):
        self.assertEqual(seed.parse_model_output(''), ({}, 'empty content'))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'results.jsonl'
        self.out_txt = Path(self.tmp.name) / 'results.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def record(self):
        return {'qa_id': 7, 'level': 1, 'video_id': '007', 'question': 'q',
                'options': 'o', 'answer': 'A', 'evidence': {'visual': [], 'audio': []}}

    def test_latest_attempt_wins_and_only_ok_is_done(self):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in [
            {'qa_id': 1, 'status': 'infer_error'},
            {'qa_id': 1, 'status': 'ok'},
            {'qa_id': 2, 'status': 'parse_error'},
        ]), encoding='utf-8')
        self.assertEqual(seed.load_done_qa_ids(self.path), {'1'})

    def test_malformed_lines_are_skipped(self):
        self.path.write_text('{"qa_id": 1, "status": "ok"}\nnot json\n\n', encoding='utf-8')
        self.assertEqual(seed.load_done_qa_ids(self.path), {'1'})

    def test_missing_file_id_is_recorded_as_infer_error(self):
        with redirect_stdout(io.StringIO()):
            mark = seed._record(self.path, self.out_txt, self.record(),
                                status='infer_error',
                                error='no file_id for video_id 007')
        self.assertEqual(mark, '?')
        self.assertEqual(seed.load_done_qa_ids(self.path), set())
        row = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual(row['gt_answer'], 'A')
        self.assertEqual(row['error'], 'no file_id for video_id 007')

    def test_correct_prediction_counts_as_done(self):
        parsed = {'answer': 'A', 'visual_evidence': [], 'audio_evidence': []}
        with redirect_stdout(io.StringIO()):
            mark = seed._record(self.path, self.out_txt, self.record(),
                                status='ok', error='', raw='{}', parsed=parsed)
        self.assertEqual(mark, '✓')
        self.assertEqual(seed.load_done_qa_ids(self.path), {'7'})


if __name__ == '__main__':
    unittest.main()
