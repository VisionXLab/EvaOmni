"""Manifest writing and resume handling for the DashScope upload helper."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'upload_qwen_series.py'
spec = importlib.util.spec_from_file_location('upload_qwen_series', SCRIPT)
upload = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upload)


class WriteOutputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.txt = self.dir / 'urls.txt'
        self.json = self.dir / 'urls.json'

    def tearDown(self):
        self.tmp.cleanup()

    def videos(self, *names):
        return [self.dir / f'{name}.mp4' for name in names]

    def test_manifests_follow_the_video_order(self):
        videos = self.videos('002', '001')
        mapping = {'001': {'url': 'oss://a/001.mp4', 'bytes': 1},
                   '002': {'url': 'oss://a/002.mp4', 'bytes': 2}}
        upload.write_outputs(self.txt, self.json, mapping, videos)

        self.assertEqual(self.txt.read_text(encoding='utf-8').splitlines(),
                         ['002\toss://a/002.mp4', '001\toss://a/001.mp4'])
        self.assertEqual(list(json.loads(self.json.read_text(encoding='utf-8'))),
                         ['002', '001'])

    def test_files_missing_from_the_mapping_are_left_out(self):
        upload.write_outputs(self.txt, self.json,
                             {'001': {'url': 'oss://a/001.mp4'}}, self.videos('001', '002'))
        self.assertEqual(self.txt.read_text(encoding='utf-8'), '001\toss://a/001.mp4\n')
        self.assertNotIn('002', self.json.read_text(encoding='utf-8'))

    def test_empty_mapping_writes_empty_manifests(self):
        upload.write_outputs(self.txt, self.json, {}, self.videos('001'))
        self.assertEqual(self.txt.read_text(encoding='utf-8'), '')
        self.assertEqual(json.loads(self.json.read_text(encoding='utf-8')), {})


class LoadMappingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'urls.json'

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_yields_no_mapping(self):
        self.assertEqual(upload.load_mapping(self.path), {})

    def test_previous_manifest_is_returned(self):
        self.path.write_text(json.dumps({'001': {'url': 'oss://a/001.mp4'}}), encoding='utf-8')
        self.assertEqual(upload.load_mapping(self.path),
                         {'001': {'url': 'oss://a/001.mp4'}})

    def test_corrupt_manifest_is_ignored(self):
        self.path.write_text('not json', encoding='utf-8')
        self.assertEqual(upload.load_mapping(self.path), {})

    def test_unexpected_json_shape_is_ignored(self):
        self.path.write_text('["a"]', encoding='utf-8')
        self.assertEqual(upload.load_mapping(self.path), {})


if __name__ == '__main__':
    unittest.main()
