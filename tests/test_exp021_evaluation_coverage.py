"""Evaluation failures must distinguish out-of-zone from missing GT timestamps."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT))
from exp021_gazebo_vpr_odometry import evaluate_later
from uirs.topology import TopologicalMap


class EvaluationCoverageTests(unittest.TestCase):
    def setUp(self):
        self.graph=TopologicalMap(
            [{"id":"a","anchor_xy_m":[0,0],"radius_m":.3},
             {"id":"b","anchor_xy_m":[2,0],"radius_m":.3}],
            [{"source":"a","target":"b","cost":2}]
        )

    def write_truth(self,session,rows):
        target=session/"evaluation"
        target.mkdir(parents=True)
        with (target/"ground_truth.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=["stamp","x","y","yaw","frame_id"])
            writer.writeheader()
            writer.writerows(rows)

    def predictions(self, stamps):
        return [
            {"stamp":str(t),"frame":"frame.png",
             "image_only":"a","graph_only":"a","odometry_fused":"a"}
            for t in stamps
        ]

    def test_classifies_out_of_map_and_missing_sync_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            session=base/"test_001"
            self.write_truth(session,[
                {"stamp":"1.0","x":"0","y":"0","yaw":"0","frame_id":"world"},
                {"stamp":"2.0","x":"1","y":"0","yaw":"0","frame_id":"world"}
            ])
            metrics=evaluate_later(self.predictions([1,2,9]),session,self.graph,base/"out")
            self.assertEqual(metrics["evaluated_frames"],1)
            self.assertEqual(metrics["evaluation_status_counts"],{
                "labeled":1,"outside_known_areas":1,
                "no_time_matched_GT":1,"ambiguous_area":0
            })
            self.assertEqual(metrics["image_only_top1_accuracy"],1.0)
            lines=list(csv.DictReader((base/"out/evaluation/labeled_predictions.csv").open()))
            self.assertEqual([row["evaluation_status"] for row in lines],
                             ["labeled","outside_known_areas","no_time_matched_GT"])

    def test_zero_accuracy_is_not_reported_for_no_evaluable_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            session=base/"test_001"
            self.write_truth(session,[
                {"stamp":"1.0","x":"1","y":"0","yaw":"0","frame_id":"world"}
            ])
            metrics=evaluate_later(self.predictions([1]),session,self.graph,base/"out")
            self.assertEqual(metrics["evaluated_frames"],0)
            self.assertIsNone(metrics["image_only_top1_accuracy"])
            self.assertIn("undefined",metrics["warning"])
            self.assertEqual(metrics["evaluation_status_counts"]["outside_known_areas"],1)


if __name__=="__main__":
    unittest.main()
