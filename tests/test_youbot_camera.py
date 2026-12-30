"""Проверки сохранённых измерений без робота, ROS и изображений."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.youbot.camera import summary, stream

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/lab_evidence/youbot_camera'


class YouBotCameraTests(unittest.TestCase):
    def test_summary_reproduces_saved_values(self):
        actual = subprocess.check_output([sys.executable, summary.__file__, EVIDENCE])
        self.assertEqual(actual, (EVIDENCE / 'summary.csv').read_bytes())

    def test_measured_modes(self):
        for mode, capture, target, width in (
                ('jpeg5', 15, 5, 640), ('jpeg10', 15, 10, 640), ('small', 15, 5, 320),
                ('raw5', 15, 5, 640), ('max', 30, 0, 640), ('max_repeat', 30, 0, 640)):
            with self.subTest(mode=mode):
                path = EVIDENCE / (mode + '.json')
                data = json.loads(path.read_text())
                row = summary.describe(path)
                self.assertEqual(data['actual'], [640, 480, capture])
                config = data['config']
                self.assertEqual(config['mode'], 'raw' if mode == 'raw5' else 'jpeg')
                self.assertEqual(config['quality'], 75)
                self.assertEqual(config['fps'], target)
                self.assertEqual((config['out_width'], config['out_height']), (width, width*3//4))
                self.assertGreaterEqual(row['seconds'], 25)
                self.assertLess(row['seconds'], 26)
                self.assertEqual(row['missing'], 0)
                self.assertEqual(row['read_errors'] + row['encode_errors'], 0)
                self.assertEqual(data['seq'], list(range(1, row['publish_count']+1)))
                if mode == 'raw5':
                    self.assertEqual(set(data['payload_bytes']), {640*480*3})

    def test_dropped_message_is_not_intentional_throttling(self):
        data = json.loads((EVIDENCE / 'jpeg5.json').read_text())
        data['seq'].pop(1)
        data['message_bytes'].pop(1)
        gaps = data['receive']['intervals_ms']
        gaps[0] += gaps.pop(1)
        data['receive']['count'] -= 1
        data['receive']['fps'] = len(gaps)*1000/sum(gaps)
        data['topic_Bps'] = sum(data['message_bytes'][1:])*1000/sum(gaps)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.json'
            path.write_text(json.dumps(data))
            row = summary.describe(path)
            self.assertEqual(row['missing'], 1)
            self.assertEqual(row['intentional_skip'], 250)
            data['message_bytes'][1] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                summary.describe(path)

    def test_monotonic_intervals(self):
        result = stream.series([1000.0, 1000.15, 1000.4])
        self.assertAlmostEqual(result['fps'], 5.0)
        self.assertEqual(result['intervals_ms'], [150.0, 250.0])
