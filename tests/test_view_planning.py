"""Контракты скрытого replay и математических оценок следующего вида."""

import numpy as np
import pytest

from uirs.research.view_planning import CandidatePose, candidate_scores, pose_information, replay_plan


def scene():
    """Создать четыре дискретные камеры и поверхности на глубине 2 м."""
    poses = {}
    for index in range(4):
        matrix = np.eye(4)
        matrix[0, 3] = index * .5
        poses[str(index)] = CandidatePose(str(index), matrix)
    points = np.array([[x, y, 2.] for x in np.linspace(-.5, 1.5, 12)
                       for y in np.linspace(-.4, .4, 8)])
    k = np.array([[25., 0, 19.5], [0, 25., 14.5], [0, 0, 1]])
    return poses, points, k


def test_fisher_prefers_more_constraints():
    """Дополнительные лучи повышают информацию переноса."""
    _, points, k = scene()
    assert pose_information(points[:2], k) > 0
    assert pose_information(points, k) > pose_information(np.empty((0, 3)), k)


@pytest.mark.parametrize("policy", ["uniform", "random", "poisson", "nbv", "fisher"])
def test_replay_reveals_only_selected_views(policy):
    """Пул кандидатов содержит позы, но не открывает будущие поверхности."""
    poses, points, k = scene()
    opened = []

    def reveal(view_id):
        """Зафиксировать факт открытия только выбранного вида."""
        opened.append(view_id)
        return points + np.array([int(view_id) * .1, 0, 0])

    rows = replay_plan(poses, ["0"], 3, reveal, k, 40, 30, policy, seed=4)
    assert opened == [row["view_id"] for row in rows]
    assert len(set(opened)) == 3
    assert all(row["covered_surface_cells"] >= row["new_surface_cells"] for row in rows)


def test_adaptive_scores_need_known_map():
    """Без открытых точек NBV не получает оракульный прогноз будущего кадра."""
    poses, _, k = scene()
    scores = candidate_scores(np.empty((0, 3)), poses, k, 40, 30, "nbv")
    assert set(scores.values()) == {0.0}
