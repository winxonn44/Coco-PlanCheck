import numpy as np
import pytest

from plancheck.run_policy import H, add_error, driven_path, eval_frames, signed_offset, test_frames

EAST = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [50.0, 0.0]])


@pytest.mark.parametrize("yaw,want", [(0.0, [0, 2]), (np.pi / 2, [-2, 0])])
def test_positive_shift_is_left(yaw, want):
    out = add_error(np.array([[0.0, 0.0, yaw]] * 3), "side", 2.0)
    assert np.allclose(out[:, :2], want) and np.allclose(out[:, 2], yaw)


@pytest.mark.parametrize("y", [-3.0, 0.0, 4.0])
def test_signed_offset(y):
    assert signed_offset(EAST, np.array([12.0, y, 0.0])) == pytest.approx(y)


def test_driven_path_is_in_the_ego_frame():
    """Driving north then curving left (west): x grows, y goes positive."""
    n = H + 5
    xy = np.c_[-0.001 * np.arange(n) ** 2, 0.1 * np.arange(n)]
    d = driven_path(dict(odom_xy=xy, odom_yaw=np.full(n, np.pi / 2)), 0)
    assert d.shape == (H, 2) and np.all(d[1:, 0] > 0) and np.all(d[1:, 1] > 0)
    assert np.isnan(driven_path(dict(odom_xy=xy, odom_yaw=np.full(n, np.pi / 2)), n - 10)[-1]).all()


def test_ahead_and_yaw_errors():
    north = np.array([[0.0, 0.0, np.pi / 2]] * 3)
    assert np.allclose(add_error(north, "ahead", 3.0)[-1], [0, 3, np.pi / 2])
    assert np.allclose(add_error(north, "yaw", 90)[-1], [0, 0, np.pi])


def test_positive_heading_error_swings_the_goal_right():
    """Facing north with the goal 20 m north: the robot thinks it faces west, so north is on its right."""
    x, y, yaw = add_error(np.array([[0.0, 0.0, np.pi / 2]]), "yaw", 90)[-1]
    left = -np.sin(yaw) * (0 - x) + np.cos(yaw) * (20 - y)
    assert left == pytest.approx(-20)


def test_fresh_frames_are_the_ones_in_the_plan_and_never_labeled_before():
    fresh = test_frames(400).tolist()
    assert fresh == [29, 50, 93, 115, 158, 179, 222, 243, 286, 308]  # docs/TEMPORAL_PLAN.md
    assert not set(fresh) & set(eval_frames(400, 15).tolist())
