"""Atomic write, state helpers and manifest logic for the Ark uploader."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'upload_seed_series.py'
spec = importlib.util.spec_from_file_location('upload_seed_series', SCRIPT)
upload = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upload)


class AtomicWriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'out.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_is_written(self):
        upload.atomic_write(self.path, 'hello')
        self.assertEqual(self.path.read_text(encoding='utf-8'), 'hello')

    def test_no_temp_file_left_behind(self):
        upload.atomic_write(self.path, 'hello')
        leftovers = list(Path(self.tmp.name).glob('*.tmp'))
        self.assertEqual(leftovers, [])

    def test_overwrites_existing(self):
        upload.atomic_write(self.path, 'first')
        upload.atomic_write(self.path, 'second')
        self.assertEqual(self.path.read_text(encoding='utf-8'), 'second')


class IsActiveTests(unittest.TestCase):
    def test_permanent_file_is_active(self):
        self.assertTrue(upload.is_active({'file_id': 'f1', 'status': 'active', 'expire_at': -1}))

    def test_future_expiry_is_active(self):
        import time
        self.assertTrue(upload.is_active({'file_id': 'f1', 'status': 'active',
                                          'expire_at': time.time() + 3600}))

    def test_past_expiry_is_not_active(self):
        self.assertFalse(upload.is_active({'file_id': 'f1', 'status': 'active',
                                           'expire_at': 1}))

    def test_missing_file_id_is_not_active(self):
        self.assertFalse(upload.is_active({'status': 'active', 'expire_at': -1}))

    def test_non_active_status_is_not_active(self):
        self.assertFalse(upload.is_active({'file_id': 'f1', 'status': 'processing',
                                           'expire_at': -1}))


class SaveOutputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.state_path = d / 'state.json'
        self.mapping_path = d / 'mapping.jsonl'
        self.urls_path = d / 'urls.json'
        self.txt_path = d / 'urls.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def sources(self, *video_ids):
        return {vid: {'video_id': vid, 'model_id': 'doubao-seed-2-1-lite-260915',
                      'fps': 1.0} for vid in video_ids}

    def state_active(self, vid, fid):
        return {vid: {'video_id': vid, 'model_id': 'doubao-seed-2-1-lite-260915',
                      'fps': 1.0, 'file_id': fid, 'status': 'active',
                      'expire_at': -1, 'url': f'https://host/{vid}'}}

    def test_only_active_entries_appear_in_mapping(self):
        sources = self.sources('001', '002')
        state = {**self.state_active('001', 'f-001'),
                 '002': {'video_id': '002', 'model_id': 'doubao-seed-2-1-lite-260915',
                         'fps': 1.0, 'file_id': 'f-002', 'status': 'processing',
                         'expire_at': -1}}
        upload.save_outputs(self.state_path, self.mapping_path, self.urls_path,
                            self.txt_path, state, sources)
        lines = [l for l in self.mapping_path.read_text(encoding='utf-8').splitlines() if l]
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])['file_id'], 'f-001')

    def test_txt_header_and_data(self):
        sources = self.sources('001')
        state = self.state_active('001', 'f-001')
        upload.save_outputs(self.state_path, self.mapping_path, self.urls_path,
                            self.txt_path, state, sources)
        rows = self.txt_path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(rows[0], 'video_id\tfile_id\turl')
        self.assertIn('001\tf-001\t', rows[1])

    def test_state_is_fully_written(self):
        sources = self.sources('001')
        state = self.state_active('001', 'f-001')
        upload.save_outputs(self.state_path, self.mapping_path, self.urls_path,
                            self.txt_path, state, sources)
        saved = json.loads(self.state_path.read_text(encoding='utf-8'))
        self.assertIn('001', saved)


class MetadataMatchesTests(unittest.TestCase):
    def test_exact_match(self):
        source = {'model_id': 'doubao-seed-2-1-lite-260915', 'fps': 1.0}
        record = {**source, 'file_id': 'f1', 'status': 'active'}
        self.assertTrue(upload._metadata_matches(record, source))

    def test_changed_fps_does_not_match(self):
        source = {'model_id': 'doubao-seed-2-1-lite-260915', 'fps': 2.0}
        record = {'model_id': 'doubao-seed-2-1-lite-260915', 'fps': 1.0,
                  'file_id': 'f1', 'status': 'active'}
        self.assertFalse(upload._metadata_matches(record, source))

    def test_missing_key_does_not_match(self):
        source = {'model_id': 'doubao-seed-2-1-lite-260915', 'fps': 1.0}
        record = {'model_id': 'doubao-seed-2-1-lite-260915'}
        self.assertFalse(upload._metadata_matches(record, source))


if __name__ == '__main__':
    unittest.main()
