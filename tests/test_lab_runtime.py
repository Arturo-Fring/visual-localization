"""Проверки ресурсов и происхождения без сети, GPU и ROS."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import os
import signal
import subprocess
import time
from unittest.mock import patch

from uirs.research.lab import check_capacity, disk_preflight, exclusive_lock, run_job, verify_file


class LabRuntimeTests(unittest.TestCase):
    def test_budget_counts_external_roots_beside_unreadable_system_storage(self):
        from collections import namedtuple
        usage = namedtuple('usage','total used free')(1000*10**9,300*10**9,700*10**9)
        with tempfile.TemporaryDirectory() as temp, \
                patch('uirs.research.lab.shutil.disk_usage',return_value=usage), \
                patch('uirs.research.lab.subprocess.check_output',return_value='170000000000 total\n'):
            with self.assertRaisesRegex(RuntimeError,'400 GB'):
                disk_preflight(Path(temp),0,[Path(temp)/'external'])

    def test_sigterm_cleans_child_before_releasing_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            child_code = "import os,time; from pathlib import Path; Path(%r).write_text(str(os.getpid())); time.sleep(60)" % str(root/'pid')
            supervisor = "from pathlib import Path; from uirs.research.lab import exclusive_lock,run_job; import sys\nwith exclusive_lock(Path(%r)):\n run_job([sys.executable,'-c',%r],Path(%r),60)" % (str(root/'lock'),child_code,str(root/'run'))
            proc = subprocess.Popen([sys.executable,'-c',supervisor], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            pid = None
            try:
                deadline = time.monotonic()+5
                while not (root/'pid').exists() and time.monotonic()<deadline:
                    time.sleep(.02)
                pid = int((root/'pid').read_text())
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(root/'lock'): pass
                proc.terminate()
                proc.wait(timeout=15)
                with self.assertRaises(ProcessLookupError): os.kill(pid,0)
                with exclusive_lock(root/'lock'): pass
                self.assertEqual(json.loads((root/'run/status.json').read_text())['status'],'interrupted')
            finally:
                if proc.poll() is None: proc.kill()
                proc.wait()
                if pid:
                    try: os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError: pass

    def test_running_job_rechecks_capacity(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch('uirs.research.lab.disk_preflight', side_effect=RuntimeError('budget')):
                with self.assertRaisesRegex(RuntimeError,'budget'):
                    run_job([sys.executable,'-c','import time; time.sleep(5)'],Path(temp)/'run',10,
                            capacity_root=Path(temp))

    def test_disk_budget_and_system_reserve(self):
        check_capacity(100, 80, 10, 20, 200, 30)
        for values in [(100, 49, 10, 20, 200, 30),
                       (49, 100, 10, 20, 200, 30),
                       (100, 100, 190, 20, 200, 30)]:
            with self.assertRaises(RuntimeError):
                check_capacity(*values)
        with self.assertRaises(ValueError):
            check_capacity(100, 100, 0, -1, 200, 30)

    def test_checksum_does_not_trust_existing_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weight'
            path.write_bytes(b'corrupt')
            self.assertFalse(verify_file(path, hashlib.sha256(b'expected').hexdigest()))
            self.assertTrue(verify_file(path, hashlib.sha256(b'corrupt').hexdigest()))

    def test_lock_refuses_concurrent_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lock'
            with exclusive_lock(path):
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(path):
                        pass
            with exclusive_lock(path):
                pass

    def test_job_retains_failure_timeout_and_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            result = run_job([sys.executable, '-c', "print('saved'); raise SystemExit(3)"],
                             output, timeout=5)
            self.assertEqual(result['returncode'], 3)
            self.assertEqual(result['status'], 'failed')
            self.assertIn('saved', (output/'stdout.log').read_text())
            with self.assertRaises(FileExistsError):
                run_job([sys.executable, '-c', 'pass'], output, timeout=5)
            timed = run_job([sys.executable, '-c', 'import time; time.sleep(10)'],
                            Path(tmp)/'timed', timeout=0.1)
            self.assertEqual(timed['status'], 'timeout')
            self.assertEqual(json.loads((Path(tmp)/'timed/status.json').read_text())['status'], 'timeout')

    def test_ram_reserve_blocks_job_before_start(self):
        """При недостатке доступной RAM процесс не запускается."""
        from uirs.research.lab import available_ram_bytes

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'blocked'
            with self.assertRaises(RuntimeError):
                run_job([sys.executable, '-c', 'pass'], output, timeout=1,
                        min_available_ram_bytes=available_ram_bytes() + 1_000_000_000)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
