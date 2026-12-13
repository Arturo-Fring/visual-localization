"""Проверки разделения серий, обработки пустого RGB и сохранённых результатов."""

import json
import unittest
from pathlib import Path

import numpy as np
from adapt import candidates
from evaluate_transfer import measures
from pairs import pool_descriptors
from workspace import clips


class Transfer(unittest.TestCase):
    def test_empty(self):
        d = np.eye(128, dtype="f")
        mix = [(None, d[:2]), (None, d[:0]), (None, d[2:4])]
        x, v = pool_descriptors(mix)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(v, [True, False, True])
        np.testing.assert_allclose(x[v], pool_descriptors(mix[::2])[0])
        with self.assertRaises(ValueError):
            pool_descriptors([mix[1]])

    def test_clips(self):
        for split in ("dev", "test", "stress", "frontier"):
            records = clips(split)
            keys = [key for block in records for key in block]
            self.assertEqual(len(keys), 1200 if split == "frontier" else 3000)
            self.assertEqual(len(keys), len(set(keys)))
            for block in records:
                self.assertEqual(len({i // 120 for _, i in block}), 1)

    def test_select(self):
        m = np.zeros((1, 5, 11))
        m[0, :4, 0] = 10
        m[0, 1, 6] = 1
        m[0, 2, 9] = -1
        m[0, 3, 5] = 2
        z = {"m": m, "x": np.zeros((1, 5, 29))}
        for name, ids in [
            ("pair", [0]),
            ("frame", [0, 3]),
            ("temporal", [0, 1, 3]),
            ("graph", [0, 1, 3]),
        ]:
            np.testing.assert_array_equal(candidates(z, name)[1], ids)

    def test_time_and_mask(self):
        y = np.zeros((1200, 7))
        y[:2, 3] = -1
        v = np.zeros((len(y), 6))
        v[:6, 5] = [0.8, 0.79, 0.79, 0.8, 0.99, 0.81]
        v[4, 0] = 1
        v[5, 2] = 0.26
        dt = np.full(len(y), 0.1)
        dt[3] = 0.65
        r = measures(y, v, dt, "frontier")
        self.assertEqual(r["joint"], 1)
        self.assertEqual(r["gross"], 1)
        self.assertEqual(r["off"], 1)
        self.assertEqual(r["episodes"][0][2], 0.65)

    def test_evidence(self):
        evidence = Path("docs/lab_evidence/transfer")
        a = json.loads((evidence / "combined.json").read_text())
        for split in ("test", "stress", "frontier"):
            assert a["audit"][split]["overlap"] == 0
            stats = a[split]
            assert stats["readback"]["pairs"] == a["audit"][split]["n"]
            for row in stats["methods"].values():
                assert (
                    sum(row["per_group"])
                    == row["joint"]
                    <= row["address"]
                    <= row["issued"]
                )
                assert (
                    row["issued"] + row["miss"]
                    == row["known"] + row["off"] + row["unknown"]
                )
            assert stats["readback"]["output"] == stats["methods"]["guard"]["issued"]
            for method in ("graph", "temporal", "guard"):
                row = stats["methods"][method]
                assert row["dark"] == 0 and row["unknown"] == 0
                self.assertEqual(
                    row["joint"]
                    + row["lost_selection"]
                    + row["rejected_correct"]
                    + stats["failures"]["missing"],
                    row["known"],
                )


if __name__ == "__main__":
    unittest.main()
