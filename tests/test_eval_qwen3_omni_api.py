"""Parser, upload manifest handling and checkpoint handling for the Qwen3-Omni API adapter."""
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

spec = importlib.util.spec_from_file_location('eval_qwen3_omni_api',
                                              SCRIPTS / 'eval_qwen3_omni_api.py')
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
    """The API adapter must send the same prompt as every other adapter."""

    def test_prompt_matches_other_adapters(self):
        expected = _string_constant(ROOT / 'prompts.py', 'VIDEO_AUDIO_PROMPT')
        for name in ('eval_gemini.py', 'eval_mimo.py', 'eval_qwen3omni.py',
                     'eval_qwen25omni.py', 'eval_nemotron3omni.py'):
            self.assertEqual(_string_constant(SCRIPTS / name, 'PROMPT_TEMPLATE'),
                             expected, name)
        self.assertEqual(qwen.PROMPT_TEMPLATE, expected)


class UploadManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_tsv_of_video_ids(self):
        path = self.dir / 'urls.txt'
        path.write_text('001\toss://a/001.mp4\n002\toss://a/002.mp4\n', encoding='utf-8')
        self.assertEqual(qwen.load_video_url_map(path),
                         {'001': 'oss://a/001.mp4', '002': 'oss://a/002.mp4'})

    def test_tsv_of_local_paths_uses_the_filename(self):
        path = self.dir / 'urls.txt'
        path.write_text('/data/videos/hxx_001.mp4\toss://a/hxx_001.mp4\n', encoding='utf-8')
        self.assertEqual(qwen.load_video_url_map(path), {'hxx_001': 'oss://a/hxx_001.mp4'})

    def test_blank_lines_and_comments_are_skipped(self):
        path = self.dir / 'urls.txt'
        path.write_text('# comment\n\n001\toss://a/001.mp4\nbroken line\n', encoding='utf-8')
        self.assertEqual(qwen.load_video_url_map(path), {'001': 'oss://a/001.mp4'})

    def test_json_manifest(self):
        path = self.dir / 'urls.json'
        path.write_text(json.dumps({
            '001': {'url': 'oss://a/001.mp4', 'bytes': 10},
            '002': {'url': 'oss://a/002.mp4'},
            '003': {'bytes': 10},
        }), encoding='utf-8')
        self.assertEqual(qwen.load_video_url_map(path),
                         {'001': 'oss://a/001.mp4', '002': 'oss://a/002.mp4'})


class ResultTagTests(unittest.TestCase):
    def test_model_id_names_the_checkpoint(self):
        self.assertEqual(qwen.result_tag('', 'qwen3.8-omni-flash'), 'qwen3.8-omni-flash')

    def test_explicit_tag_is_sanitized(self):
        self.assertEqual(qwen.result_tag('qwen 3.5/plus', 'qwen3.5-omni-plus'),
                         'qwen_3.5_plus')

    def test_missing_model_falls_back(self):
        self.assertEqual(qwen.result_tag('', ''), 'qwen3omni')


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

    def test_reasoning_before_the_json_is_ignored(self):
        # qwen3.8-omni-flash reasons before answering; the last object with an
        # answer key is the reply, whatever the trace says.
        parsed, err = qwen.parse_model_output(
            'First A looks plausible, but {"answer":"A"} is wrong.\n' + REPLY)
        self.assertIsNone(err)
        self.assertEqual(parsed['answer'], 'E')

    def test_prompt_echo_without_answer_is_not_a_prediction(self):
        parsed, err = qwen.parse_model_output('{"time": "[mm:ss,mm:ss]"}')
        self.assertEqual(parsed, {})
        self.assertTrue(err.startswith('cannot parse JSON'))

    def test_lowercase_answer_is_normalized(self):
        parsed, _ = qwen.parse_model_output('{"answer":"c"}')
        self.assertEqual(parsed['answer'], 'C')

    def test_invalid_answer_letter_is_an_error(self):
        parsed, err = qwen.parse_model_output('{"answer":"Z"}')
        self.assertEqual(parsed, {})
        self.assertIn('without valid answer letter', err)

    def test_letter_fallback_needs_an_explicit_phrase(self):
        parsed, err = qwen.parse_model_output('The answer is D')
        self.assertEqual(parsed['answer'], 'D')
        self.assertEqual(err, 'non-JSON output, only letter extracted')

    def test_empty_output_reports_error(self):
        self.assertEqual(qwen.parse_model_output(''), ({}, 'empty content'))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'results.jsonl'
        self.out_txt = Path(self.tmp.name) / 'results.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def record(self) -> dict:
        return {'qa_id': 7, 'level': 1, 'video_id': '007', 'question': 'q', 'options': 'o',
                'answer': 'A', 'evidence': {'visual': [], 'audio': []}}

    def test_latest_attempt_wins_and_only_ok_is_done(self):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in [
            {'qa_id': 1, 'status': 'infer_error'},
            {'qa_id': 1, 'status': 'ok'},
            {'qa_id': 2, 'status': 'parse_error'},
        ]), encoding='utf-8')
        self.assertEqual(qwen.load_done_qa_ids(self.path), {'1'})

    def test_missing_manifest_url_is_recorded_as_infer_error(self):
        with redirect_stdout(io.StringIO()):
            mark = qwen._record(self.path, self.out_txt, self.record(),
                                status='infer_error',
                                error='no uploaded URL for video_id 007')
        self.assertEqual(mark, '?')
        self.assertEqual(qwen.load_done_qa_ids(self.path), set())
        row = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual(row['status'], 'infer_error')
        self.assertEqual(row['gt_answer'], 'A')


if __name__ == '__main__':
    unittest.main()
