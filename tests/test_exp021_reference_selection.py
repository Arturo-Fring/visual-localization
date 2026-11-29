"""EXP-021 reference selection + GT separation contracts; no ROS or CV."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from uirs.topology import TopologicalMap, load_references
from uirs.recordings import RecordingManifest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/exp021_prepare_references.py"
spec = importlib.util.spec_from_file_location("exp021_prepare_references", SOURCE)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class ReferenceSelectionTests(unittest.TestCase):
    def test_manifest_selects_independent_frames_nearest_to_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "ref_001"
            (session / "derived/images").mkdir(parents=True)
            (session / "evaluation").mkdir()
            graph = ROOT / "examples/gazebo_room_v1/map.json"
            frames = []
            truth = []
            # pretest-2026-11-17 moved this zone away from the table collision.
            positions = [(0.,0.),(1.4,0.),(0.9,-1.3)]
            for index,(x,y) in enumerate(positions):
                stamp = index + 1
                name = "frame_%06d.png" % index
                (session / "derived/images" / name).write_bytes(b"PNG-STUB")
                frames.append({"stamp":str(stamp),
                               "image_path":"derived/images/"+name,
                               "frame_id":"uirs_camera_optical_frame"})
                truth.append({"stamp":str(stamp), "x":str(x),
                              "y":str(y), "yaw":"0", "frame_id":"world"})

            def save(path,fields,rows):
                with path.open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            save(session/"derived/frames.csv",
                 ["stamp","image_path","frame_id"],frames)
            save(session/"evaluation/ground_truth.csv",
                 ["stamp","x","y","yaw","frame_id"],truth)
            coverage=prepare.inspect_coverage(
                session, TopologicalMap.from_file(graph))
            self.assertEqual(coverage["camera_frames"],3)
            self.assertEqual(coverage["camera_frames_aligned_with_GT"],3)
            self.assertEqual(coverage["places"]["cabinet_approach"]["labeled_camera_frames"],1)
            self.assertEqual(coverage["places"]["table_approach"]["labeled_camera_frames"],1)
            output=session/"references.csv"
            selected=prepare.make_references(session,graph,output,
                                             max_per_node=1,min_interval=.5)
            self.assertEqual(len(selected),3)
            reference=load_references(output,TopologicalMap.from_file(graph),
                                      check_images=True)
            self.assertEqual({r.node_id for r in reference},
                             {"start_area","cabinet_approach","table_approach"})
            self.assertEqual({r.run_id for r in reference},{"ref_001"})

    def test_gt_border_ambiguity_and_missing(self):
        graph=TopologicalMap.from_file(ROOT/"examples/gazebo_room_v1/map.json")
        self.assertIsNone(prepare.label_pose(1.3, -1.1, graph))
        self.assertEqual(prepare.label_pose(0.9, -1.3, graph), "table_approach")
        self.assertIsNone(prepare.label_pose(99,99,graph))
        self.assertIsNone(prepare.closest_gt([],1.0))
        self.assertIsNone(prepare.closest_gt([{"stamp":"1"}],2.0))

    def test_recording_manifest_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"sensors.bag").write_bytes(b"sensors")
            (root/"ground_truth.bag").write_bytes(b"evaluation")
            doc={
                "schema_version":1,
                "recording_id":"ref_001",
                "source":"gazebo",
                "time_domain":"ros_simulation_time",
                "camera_setup":{"camera_id":"uirs_front_camera"},
                "streams":[{"name":"sensors","kind":"rosbag_observations",
                            "file":"sensors.bag","frame_id":"odom"}],
                "evaluation_only":[{"name":"ground_truth","kind":"ground_truth_pose",
                                    "file":"ground_truth.bag","frame_id":"world"}],
            }
            (root/"recording.json").write_text(json.dumps(doc))
            recording=RecordingManifest.from_file(root/"recording.json",check_files=True)
            self.assertEqual(recording.sensor_streams[0].file_path,"sensors.bag")
            self.assertEqual(recording.evaluation_streams[0].file_path,"ground_truth.bag")

    def test_no_gt_leakage_in_ros_sensor_topic_contract(self):
        recorder=(ROOT/"robot/ros1/uirs_youbot_sim/scripts/record_session.py").read_text()
        sensors=recorder.split("SENSOR_TOPICS = (",1)[1].split(")",1)[0]
        self.assertNotIn("ground_truth",sensors)
        self.assertIn("/uirs/front_camera/image_raw",sensors)
        self.assertIn("/odom",sensors)
        cmake=(ROOT/"robot/ros1/uirs_youbot_sim/CMakeLists.txt").read_text()
        for script in ("check_camera_motion.py","record_session.py",
                       "publish_ground_truth.py","export_session.py"):
            self.assertIn(script,cmake)


if __name__=="__main__":
    unittest.main()
