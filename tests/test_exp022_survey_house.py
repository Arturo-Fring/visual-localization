"""EXP-022 survey must only inspect exported exploratory data, never query GT."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("exp022_survey_house", ROOT/"scripts/exp022_survey_house.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def save_csv(path, fields, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SurveyTests(unittest.TestCase):
    def test_nearest_gt_tolerance(self):
        rows=[{"stamp":"1","x":"0"},{"stamp":"1.2","x":"1"}]
        times=[1,1.2]
        self.assertEqual(module.nearest_gt(rows,times,1.18)[0]["x"],"1")
        self.assertIsNone(module.nearest_gt(rows,times,2.0))
        self.assertIsNone(module.nearest_gt([],[],1.0))

    def test_sample_evenly_with_endpoints(self):
        rows=[{"i":i} for i in range(25)]
        selected=module.choose_frames(rows,5)
        self.assertEqual([x["i"] for x in selected],[0,6,12,18,24])
        self.assertEqual(module.choose_frames(rows[:2],5),rows[:2])
        self.assertEqual(module.choose_frames(rows,1),[rows[12]])

    def test_collect_survey_joins_exported_gt_without_zone_labels(self):
        with tempfile.TemporaryDirectory() as td:
            s=Path(td)/"house_survey_001"
            (s/"derived/images").mkdir(parents=True)
            for name in ("f1.png","f2.png","f3.png"):
                (s/"derived/images"/name).write_bytes(b"test")
            save_csv(s/"derived/frames.csv",["stamp","image_path","frame_id"],[
                {"stamp":"1.02","image_path":"derived/images/f1.png","frame_id":"cam"},
                {"stamp":"2.02","image_path":"derived/images/f2.png","frame_id":"cam"},
                {"stamp":"5.00","image_path":"derived/images/f3.png","frame_id":"cam"},
            ])
            save_csv(s/"evaluation/ground_truth.csv",["stamp","x","y","yaw","frame_id"],[
                {"stamp":"1","x":"0","y":"0","yaw":"0","frame_id":"world"},
                {"stamp":"2","x":"1","y":"0","yaw":"1","frame_id":"world"},
            ])
            report,aligned,gt=module.collect_survey(s)
            self.assertEqual(report["camera_frames"],3)
            self.assertEqual(report["camera_frames_aligned_with_GT"],2)
            self.assertEqual(report["camera_frames_without_GT"],1)
            self.assertEqual(report["path_length_GT_m"],1)
            self.assertNotIn("place",aligned[0])
            self.assertEqual(aligned[1]["x"],1)

    def test_parse_world_points_are_not_fictional_obstacle_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"world.sdf"
            path.write_text("<sdf version='1.6'><world name='x'>"
                            "<model name='chair'><pose>1 2 0 0 0 1.5</pose></model>"
                            "</world></sdf>")
            self.assertEqual(module.landmarks_from_world(path),
                             [{"name":"chair","x":1.0,"y":2.0}])


if __name__=="__main__":
    unittest.main()
