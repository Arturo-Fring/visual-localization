"""Проверки одометрии и топологического слияния EXP-021 на чистом Python."""
import csv
import tempfile
import unittest
from pathlib import Path

from uirs.topology import TopologicalMap,load_references
from uirs.methods.topological_fusion import CausalPlaceFilter, odometry_travel, softmax_scores


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.graph=TopologicalMap(
            [{"id":"a"},{"id":"b"},{"id":"c"}],
            [{"source":"a","target":"b","cost":1.0},
             {"source":"b","target":"c","cost":2.0}]
        )

    def test_uniform_start_and_posterior(self):
        f=CausalPlaceFilter(self.graph,mode="odometry",temperature=.1)
        posterior=f.update({"a":0,"b":0,"c":0},distance_m=0)
        self.assertEqual(posterior,{"a":1/3,"b":1/3,"c":1/3})

    def test_motion_changes_transition_prediction(self):
        no_motion=CausalPlaceFilter(self.graph,mode="odometry",temperature=.1,
                                    relocalization=0)
        moving=CausalPlaceFilter(self.graph,mode="odometry",temperature=.1,
                                 relocalization=0)
        for f in (no_motion,moving):
            f.update({"a":1,"b":0,"c":0},distance_m=0)
        stand=no_motion.update({"a":0,"b":0,"c":0},distance_m=0)
        drive=moving.update({"a":0,"b":0,"c":0},distance_m=1.0)
        self.assertGreater(drive["b"],stand["b"])
        self.assertLess(drive["a"],stand["a"])
        self.assertAlmostEqual(sum(drive.values()),1.0)

    def test_no_graph_leak_and_unknown_start(self):
        f=CausalPlaceFilter(self.graph,mode="graph",temperature=.1)
        f.update({"a":1,"b":0,"c":0},distance_m=0)
        values=f.update({"a":0,"b":0,"c":0},distance_m=0)
        self.assertGreater(values["a"],values["c"])

    def test_out_and_back_counts_as_motion(self):
        samples=[{"stamp":str(t),"x":str(x),"y":"0"}
                 for t,x in ((0,0),(1,1),(2,0))]
        self.assertAlmostEqual(odometry_travel(samples,0,2),2.0)
        self.assertAlmostEqual(odometry_travel(samples,.5,1.5),1.0)
        with self.assertRaises(ValueError):
            odometry_travel(samples,3,4)

    def test_bad_temperatures(self):
        with self.assertRaises(ValueError):
            softmax_scores([1,2],0)


if __name__=="__main__":
    unittest.main()
