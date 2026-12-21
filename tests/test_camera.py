import numpy as np
import pytest

from plancheck.camera import Fisheye

CAM = Fisheye()


@pytest.mark.parametrize("pitch_deg", [-3, 0, 3])
def test_round_trip_under_1mm(pitch_deg):
    cam = Fisheye(pitch_rad=np.radians(pitch_deg))
    rng = np.random.default_rng(0)
    xy = np.c_[rng.uniform(0.9, 5, 1000), rng.uniform(-3, 3, 1000)]
    assert np.abs(cam.unproject(cam.project(xy)) - xy).max() < 1e-3


def test_matches_published_formula():
    """The formula in visnavkit docs/flowpilot_dst_onnx.md, written out independently."""
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0.5, 20, 1000), rng.uniform(-5, 5, 1000)
    xn, yn = -y / x, 0.456 / x  # x measured from the camera, 0.38 m ahead of the robot's origin
    r = np.hypot(xn, yn)
    th = np.arctan(r)
    s = th * (1 - 0.027864114 * th**2 + 0.002959364 * th**4) / r
    want = np.c_[160.6 * xn * s + 192, 160.6 * yn * s + 108]
    assert np.abs(CAM.project(np.c_[x + 0.38, y]) - want).max() < 0.01


def test_conventions():
    ahead, left = CAM.project([[2.0, 0.0], [2.0, 0.5]])
    assert ahead[0] == pytest.approx(192) and left[0] < 192
    near, far = CAM.project([[1.0, 0.0], [4.0, 0.0]])
    assert near[1] > far[1] > 108


def test_looking_down_moves_points_up_the_image():
    assert Fisheye(pitch_rad=0.05).project([3.0, 0.0])[1] < CAM.project([3.0, 0.0])[1]


def test_invalid_points_are_nan():
    assert np.isnan(CAM.project([-1.0, 0.0])).all()
    assert np.isnan(CAM.unproject([192.0, 50.0])).all()
