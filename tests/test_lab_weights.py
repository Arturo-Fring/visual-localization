import importlib.util
from pathlib import Path
import tempfile
import unittest
from uirs.research.lab import hash_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('lab_weights',ROOT/'scripts/lab_weights.py')
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)


class WeightRegistryTests(unittest.TestCase):
    def test_aliases_deduplicate_and_resume_without_copying(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'model.pth'
            source.write_bytes(b'weights')
            snapshot = root/'snapshot.pth'
            snapshot.symlink_to(source)
            records = [{'path':str(p),'bytes':p.stat().st_size,'sha256':hash_file(p)} for p in (source,snapshot)]
            result = weights.register_weights(records,root/'central')
            self.assertEqual(len(result),1)
            self.assertTrue(Path(result[0]['alias']).is_symlink())
            self.assertEqual(weights.register_weights(records,root/'central'),result)
            source.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'changed'):
                weights.register_weights(records,root/'central')
