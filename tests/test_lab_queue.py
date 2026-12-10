import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('lab_queue', ROOT/'scripts/lab_queue.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class QueueTests(unittest.TestCase):
    def test_imported_library_change_invalidates_resume(self):
        """Исправление камеры учитывается даже без её файла в inputs задания."""
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(queue, 'disk_preflight', return_value={}), \
                patch('uirs.research.lab.disk_preflight', return_value={}):
            repo = Path(temp) / 'repo'
            (repo / 'scripts').mkdir(parents=True)
            (repo / 'scripts/lab_queue.py').write_text('queue')
            (repo / 'uirs').mkdir()
            module = repo / 'uirs/camera.py'
            module.write_text('old calibration')
            config = {'jobs': [{'id': 'job', 'argv': [sys.executable, '-c', 'pass'],
                                'timeout_s': 5}]}
            with patch.object(queue, 'ROOT', repo):
                root = Path(temp) / 'lab'
                self.assertEqual(queue.run_queue(config, root, True)[0]['status'], 'passed')
                self.assertEqual(queue.run_queue(config, root, True)[0]['status'], 'already_passed')
                module.write_text('corrected calibration')
                self.assertEqual(queue.run_queue(config, root, True)[0]['status'], 'passed')

    def test_resume_skips_success_but_retries_failure_in_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(queue,'disk_preflight',return_value={}), \
                patch('uirs.research.lab.disk_preflight',return_value={}):
            root = Path(temp)
            config = {'jobs':[{'id':'job','argv':[sys.executable,'-c','pass'],'timeout_s':5}]}
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'passed')
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'already_passed')
            config['jobs'][0]['argv'][-1] = 'raise SystemExit(2)'
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'failed')
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'failed')
            self.assertEqual(len(list((root/'queue/job').glob('attempt-*'))),3)

    def test_deleted_artifact_or_changed_input_invalidates_success(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(queue,'disk_preflight',return_value={}), \
                patch('uirs.research.lab.disk_preflight',return_value={}):
            root = Path(temp)
            source = root/'input.txt'
            source.write_text('one')
            code = "from pathlib import Path; Path('{attempt}/artifact.txt').write_text('result')"
            config = {'jobs':[{'id':'job','argv':[sys.executable,'-c',code],
                              'inputs':[str(source)],'timeout_s':5}]}
            first = queue.run_queue(config,root,True)[0]
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'already_passed')
            (Path(first['attempt'])/'artifact.txt').unlink()
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'passed')
            source.write_text('two')
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'passed')

    def test_external_artifact_changes_invalidate_success(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(queue,'disk_preflight',return_value={}), \
                patch('uirs.research.lab.disk_preflight',return_value={}):
            root = Path(temp)
            artifact = root/'shared'/'descriptor.txt'
            code = "from pathlib import Path; p=Path("+repr(str(artifact))+"); p.parent.mkdir(exist_ok=True); p.write_text('valid')"
            config = {'jobs':[{'id':'external','argv':[sys.executable,'-c',code],
                              'outputs':[str(artifact)],'timeout_s':5}]}
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'passed')
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'already_passed')
            artifact.write_text('corrupted')
            self.assertEqual(queue.run_queue(config,root,True)[0]['status'],'passed')

    def test_invalid_ids_and_duplicate_jobs_rejected(self):
        for jobs in [[{'id':'../escape'}],[{'id':'a'},{'id':'a'}]]:
            with self.assertRaises(ValueError):
                queue.run_queue({'jobs':jobs},Path('/tmp'),False)
