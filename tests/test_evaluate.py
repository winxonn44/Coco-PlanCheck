import numpy as np

from plancheck.checker import STOP
from plancheck.evaluate import balanced, drive, iou, rejects


def test_iou_skips_unknown_labels():
    mask, label = np.array([[1, 1, 0, 1]]), np.array([[1, 0, 1, 2]])
    assert iou(mask, label) == (1, 3)


def test_unjudged_paths_are_rejected_but_never_scored():
    assert rejects(np.array([0.1, -0.1, np.nan])).tolist() == [False, True, True]
    truth, model = np.array([-1.0, 1.0, np.nan]), np.array([np.nan, 1.0, 1.0])
    assert balanced(truth, model) == 1.0


def test_drive_reports_what_the_robot_does():
    truth = np.array([[[-1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]])  # one condition, three frames, two paths
    margin = np.array([[[-1.0, 0.5], [0.5, 0.5], [-1.0, -1.0]]])  # catch and switch; miss; stop
    off, stop = drive(truth, margin, np.zeros((1, 3, 2), bool), "widest")
    assert off.tolist() == [[False, True, False]] and stop.tolist() == [[False, False, True]]
    assert STOP == -1
