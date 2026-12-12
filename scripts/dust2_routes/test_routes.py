"""Проверки путей, направляющих точек и отбора вершин."""
import unittest
from planner import Network, keyframes

class RouteTests(unittest.TestCase):
    def setUp(self):
        points = {"a":[0,0,0],"b":[1,0,0],"c":[1,1,0],"d":[0,1,0],"e":[0,1,3]}
        self.n = Network({"vertices":points,"edges":[{"ends":[a,b],"xyz":[points[a],points[b]]}
            for a,b in [("a","b"),("b","c"),("c","d"),("d","a")]]})

    def test_via_uses_requested_branch(self):
        self.assertEqual(self.n.through(["a","d","c"]),["a","d","c"])
        self.assertIsNone(self.n.through(["a","e","c"]))

    def test_nearest_checks_height_and_radius(self):
        self.assertEqual(self.n.snap([0,1,3],.1),"e")
        self.assertIsNone(self.n.snap([0,1,2],.1))

    def test_corner_and_endpoint(self):
        self.assertEqual(keyframes([[0,0,0],[1,0,0],[1,1,0]],10,45),[0,1,2])

    def test_return_is_not_a_proximity_edge(self):
        p = self.n.through(["a","b","a"])
        self.assertEqual(p,["a","b","a"])
        self.assertIsNone(self.n.through(["c","e"]))

if __name__=="__main__":
    unittest.main()
