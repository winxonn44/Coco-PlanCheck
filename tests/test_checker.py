import numpy as np
import pytest
from test_clearance import CAM, sidewalk

from plancheck.checker import STOP, choose, is_short, margins, read_ground, strip_margins
from plancheck.clearance import UNKNOWN, WALKABLE

X = np.linspace(0.05, 4, 80)


def straight(y):
    return np.c_[X, np.full_like(X, y)]


def test_margin_on_a_known_sidewalk():
    m = margins(np.stack([straight(0), straight(0.9), straight(1.5)]), read_ground(sidewalk(1.0, 1.0), CAM))
    assert m == pytest.approx([0.72, -0.18, -0.78], abs=0.1)


def test_fully_walkable_keeps_the_top_path():
    m = margins(np.stack([straight(0.5), straight(0)]), read_ground(np.full((216, 384), WALKABLE), CAM))
    assert choose(m) == 0


def test_nothing_walkable_stops():
    m = margins(np.stack([straight(0.5), straight(0)]), read_ground(np.zeros((216, 384), np.uint8), CAM))
    assert (m < 0).all() and choose(m) == STOP


def test_unknown_ground_is_never_safe():
    m = margins(straight(0)[None], read_ground(np.full((216, 384), UNKNOWN), CAM))
    assert np.isnan(m).all() and choose(m) == STOP


def test_rules():
    m = np.array([-0.2, 0.1, 0.5, -0.1])
    assert choose(m, "next") == 1 and choose(m, "widest") == 2
    assert choose(np.array([0.01, 0.9])) == 0
    with pytest.raises(ValueError):
        choose(m, "best")


def test_a_planned_stop_is_never_turned_into_a_move():
    plans = np.stack([straight(0) * 0.1, straight(0)])
    short = is_short(plans)
    m = margins(plans, read_ground(np.full((216, 384), WALKABLE), CAM))
    assert short.tolist() == [True, False] and np.isnan(m[0])
    assert choose(m, short=short) == 0


def test_strip_agrees_with_clearance_on_a_clear_cut_sidewalk():
    mask, plans = sidewalk(1.0, 1.0), np.stack([straight(0), straight(0.5), straight(0.9), straight(1.5)])
    assert strip_margins(plans, mask).tolist() == [1, 1, -1, -1]
    assert np.isnan(strip_margins(plans[:1], np.full((216, 384), UNKNOWN))).all()


def test_strip_follows_the_path_round_a_turn():
    # A quarter circle to the left: at its end the robot's sides are ahead and behind, not left and right.
    a = np.linspace(0, np.pi / 2, 80)
    turn = np.c_[0.8 + 1.0 * np.sin(a), 1.0 - 1.0 * np.cos(a)]
    edge = CAM.unproject(np.stack(np.meshgrid(np.arange(384), np.arange(216)), -1).astype(float))[..., 0]
    short = np.where(edge < 1.95, WALKABLE, 0).astype(np.uint8)  # blocked beyond 1.95 m ahead; the robot's side reaches 2.08
    assert strip_margins(turn[None], short)[0] == -1
    assert strip_margins(turn[None], np.where(edge < 2.3, WALKABLE, 0).astype(np.uint8))[0] == 1
