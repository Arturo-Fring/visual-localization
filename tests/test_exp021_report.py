"""One-command EXP-021 report is generated only from real evaluation files."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/exp021_run_report.py"
spec=importlib.util.spec_from_file_location("exp021_run_report",SCRIPT)
tool=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class ReportTests(unittest.TestCase):
    def test_summary_with_real_file_provenance_and_null_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"evaluation").mkdir()
            (root/"figures").mkdir()
            (root/"config.json").write_text(json.dumps({
                "reference_session":str(root/"ref_002"),
                "query_session":str(root/"test_001"),"model":"orb"
            }))
            (root/"evaluation/metrics.json").write_text(json.dumps({
                "total_query_frames":12,"evaluated_frames":8,
                "unlabeled_or_boundary":4,
                "image_only_top1_accuracy":.5,
                "graph_only_top1_accuracy":.75,
                "odometry_fused_top1_accuracy":None
            }))
            (root/"figures/visualization_summary.json").write_text(json.dumps({
                "time_matched_gt_samples":10,
                "gt_samples_total":12,
                "xy_error_mean_m":.025,"xy_error_max_m":.11
            }))
            tool.create_report(root)
            report=(root/"REPORT.md").read_text()
            self.assertIn("50.00%",report)
            self.assertIn("75.00%",report)
            self.assertIn("not evaluable",report)
            self.assertIn("8 / 12",report)
            self.assertIn("figures/trajectory.png",report)
            self.assertIn("initial",report.lower())


if __name__=="__main__":
    unittest.main()
