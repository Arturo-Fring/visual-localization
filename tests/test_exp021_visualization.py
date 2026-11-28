"""No-GPU/no-ROS tests for EXP-021 SDF map review and visualization data.

Matplotlib is deliberately imported only inside draw functions; running tests
does not require a graphics backend, actual rosbag, DINOv2 or Gazebo.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))


def load_script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


review=load_script("exp021_review_map")
viz=load_script("exp021_visualize")
from uirs.topology import TopologicalMap


class GazeboMapReviewTests(unittest.TestCase):
    def setUp(self):
        self.graph=TopologicalMap.from_file(ROOT/"examples/gazebo_room_v1/map.json")
        self.world=ROOT/"robot/ros1/uirs_youbot_sim/worlds/first_room.world"

    def test_current_sdf_static_obstacles_are_found(self):
        obstacles=review.parse_world_obstacles(self.world)
        self.assertEqual({o["name"] for o in obstacles},
                         {"cabinet","blue_table","back_wall"})
        cabinet=next(o for o in obstacles if o["name"]=="cabinet")
        self.assertAlmostEqual(cabinet["center_xy_m"][0],2.6)
        self.assertAlmostEqual(cabinet["size_xy_m"][1],.8)

    def test_provisional_anchors_and_edges_do_not_cross_static_geometry(self):
        report=review.inspect_map(self.graph,
                                  review.parse_world_obstacles(self.world),.32)
        self.assertEqual(len(report["nodes"]),3)
        self.assertEqual(len(report["edges"]),3)
        self.assertTrue(all(x["anchor_clearance_ok"] for x in report["nodes"].values()))
        for name,node in report["nodes"].items():
            self.assertEqual(node["zone_may_overlap_inflated_collisions"],[],
                             "Unsafe labeled zone: "+name)
        # This tests the *whole* labeled area, not just free node centers.
        # Test will catch an inadvertent radius increase or zone move.
        self.assertEqual(self.graph.nodes["cabinet_approach"]["radius_m"],.45)
        self.assertEqual(self.graph.nodes["table_approach"]["radius_m"],.4)
        self.assertEqual(self.graph.nodes["table_approach"]["anchor_xy_m"],[.9,-1.3])
        self.assertTrue(all(x["straight_segment_clear"] for x in report["edges"]))
        self.assertTrue(all(not edge["traversal_verified"] for edge in report["edges"]))

    def test_segment_collision_and_buffer(self):
        b=(1.,2.,1.,2.)
        self.assertTrue(review.crosses_box((0,1.5),(3,1.5),b))
        self.assertFalse(review.crosses_box((0,0),(0,3),b))
        self.assertFalse(review.crosses_box((0,.6),(3,.6),b))
        self.assertTrue(review.crosses_box((0,.6),(3,.6),b,.5))
        self.assertTrue(review.within_box(1.5,1.5,b,0))
        self.assertFalse(review.within_box(0,0,b,0))
        with self.assertRaises(ValueError):
            review.inspect_map(self.graph,[],1.1)


class GazeboVisualizationDataTests(unittest.TestCase):
    def setUp(self):
        self.graph=TopologicalMap.from_file(ROOT/"examples/gazebo_room_v1/map.json")

    def test_one_time_odom_alignment_does_not_correct_each_sample(self):
        odom=[
            {"stamp":"1.0","x":"0","y":"0","yaw":"0"},
            {"stamp":"2.0","x":"1","y":"0","yaw":"0"},
        ]
        gt=[
            {"stamp":"1.0","x":"5","y":"2","yaw":str(math.pi/2)},
            {"stamp":"2.0","x":"5","y":"3","yaw":str(math.pi/2)},
        ]
        aligned=viz.align_odometry(odom,gt)
        self.assertAlmostEqual(aligned[0]["x"],5)
        self.assertAlmostEqual(aligned[1]["x"],5,places=9)
        self.assertAlmostEqual(aligned[1]["y"],3,places=9)
        report=viz.trajectory_error(aligned,gt)
        self.assertEqual(report["time_matched_gt_samples"],2)
        self.assertAlmostEqual(report["xy_error_mean_m"],0)

    def test_closest_time_rejects_bad_sync(self):
        rows=[{"stamp":"1","x":"0"},{"stamp":"2","x":"1"}]
        self.assertEqual(viz.nearest_time(rows,1.06)["x"],"0")
        self.assertIsNone(viz.nearest_time(rows,5.0))

    def test_posterior_distribution_validation(self):
        rows=[]
        for frame,stamp in (("f1","1.0"),("f2","2.0")):
            for method in viz.METHODS:
                for node in sorted(self.graph.nodes):
                    rows.append({"frame":frame,"stamp":stamp,"method":method,
                                 "node_id":node,"posterior":str(1/3)})
        series=viz.validate_posteriors(rows,self.graph)
        self.assertEqual(len(series["odometry_fused"]["start_area"]),2)
        with self.assertRaises(ValueError):
            viz.validate_posteriors(rows[:-1],self.graph)
        with self.assertRaises(ValueError):
            viz.validate_posteriors(rows+[rows[0]],self.graph)


if __name__=="__main__":
    unittest.main()
