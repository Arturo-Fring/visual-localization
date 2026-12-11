import networkx as nx
import numpy as np

from uirs.methods.place_consensus import Hypothesis, Limits, RouteBudget, consistency, project_places


def pose(x, y=0, angle=0):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.]])


def test_compatibility_distinguishes_motion_and_missing_graph_path():
    frames = [[Hypothesis(0, 0, 0, .8, 40, pose(0))],
              [Hypothesis(1, 1, 1, .9, 40, pose(-1)), Hypothesis(2, 2, 2, .8, 40, pose(1))]]
    odom = np.stack([pose(0), pose(1)])
    route = np.array([[0, 1, 8], [1, 0, 7], [8, 7, 0]])
    kwargs = dict(frames=frames, times=np.array([0., 1.]), odom=odom, paths=route,
                  limits=Limits(.2, 15, .3, 5), index=1)
    motion, _ = consistency(**kwargs, mode="motion")
    topology, _ = consistency(**kwargs, mode="route")
    joint, _ = consistency(**kwargs, mode="joint")
    unsigned, _ = consistency(**kwargs, mode="joint_unsigned")
    assert motion.has_edge((0, 0), (1, 2))
    assert topology.has_edge((0, 0), (1, 1))
    assert nx.is_empty(joint)
    assert unsigned.has_edge((0, 0), (1, 1))
    assert not motion.has_edge((1, 1), (1, 2))


def test_rgb_route_constraint_works_without_odom_or_future_frames():
    observations = [[Hypothesis(i, i, i, .9, 40, pose(i))] for i in range(3)]
    distances = np.array([[0, .3, 10], [.3, 0, 10], [10, 10, 0]])
    graph, evidence = consistency(observations, np.array([0., 1., 2.]), None, None,
                                  Limits(.2, 15, .16, 5), 1, 'rgb_route', RouteBudget(distances, .2))
    assert list(graph.edges) == [((0, 0), (1, 1))]
    assert (2, 2) not in graph
    assert evidence[0][1:5] == (None, None, True, None)
    np.testing.assert_allclose(evidence[0][5:], (.3, .36))


def test_place_boundary_and_outside_are_separate():
    places, distance, margin = project_places(
        np.array([[.2, 0], [.76, 0], [1.01, 0], [3, 0]]),
        np.array([[0, 0], [.5, 0], [1.5, 0]]), np.array([0, 0, 1]),
    )
    assert places.tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(distance, [.2, .26, .49, 1.5])
    np.testing.assert_allclose(margin, [1.1, .48, .02, 1.0], atol=1e-8)


def test_a_chain_of_compatible_pairs_is_not_three_way_consensus():
    from uirs.methods.place_consensus import current_support

    graph = nx.Graph([((0, 0), (1, 0)), ((1, 0), (2, 0)),
                      ((0, 1), (2, 1)), ((1, 1), (2, 1)), ((0, 1), (1, 1))])
    result = current_support(graph, 2)
    assert len(result[0]) == 2
    assert len(result[1]) == 3
