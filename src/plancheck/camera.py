"""Fisheye camera: ego-frame ground points (metres) <-> image pixels.

Ego frame: x forward, y left, on flat ground, with the robot's own origin. The camera sits `forward_m`
ahead of that origin, as in FlowPilot's examples/render_clips.py. Image: u right, v down.
Lens: Kannala-Brandt (OpenCV `fisheye`), r = f * theta * (1 + k1 theta^2 + k2 theta^4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fisheye:
    """Defaults are FlowPilot's published camera at 384 x 216."""

    f: float = 160.6
    cx: float = 192.0
    cy: float = 108.0
    k1: float = -0.027864114
    k2: float = 0.002959364
    width: int = 384
    height: int = 216
    height_m: float = 0.456
    forward_m: float = 0.38
    pitch_rad: float = 0.0  # positive = looking down

    def project(self, xy_m) -> np.ndarray:
        """Ground points [..., 2] -> pixels [..., 2]; NaN behind the camera."""
        xy = np.asarray(xy_m, dtype=np.float64)
        s, c = np.sin(self.pitch_rad), np.cos(self.pitch_rad)
        x = xy[..., 0] - self.forward_m
        right = -xy[..., 1]
        down = c * self.height_m - s * x
        fwd = s * self.height_m + c * x
        rho = np.hypot(right, down)
        theta = np.arctan2(rho, fwd)
        r = self.f * theta * (1 + self.k1 * theta**2 + self.k2 * theta**4)
        scale = r / np.maximum(rho, 1e-12)
        uv = np.stack([self.cx + scale * right, self.cy + scale * down], axis=-1)
        return np.where((fwd > 0)[..., None], uv, np.nan)

    def unproject(self, uv) -> np.ndarray:
        """Pixels [..., 2] -> ground points [..., 2]; NaN at or above the horizon."""
        uv = np.asarray(uv, dtype=np.float64)
        du, dv = uv[..., 0] - self.cx, uv[..., 1] - self.cy
        r = np.hypot(du, dv)
        target = r / self.f
        theta = target.copy()
        for _ in range(8):  # Newton; the distortion is mild, so this converges to machine precision
            t2 = theta**2
            g = theta * (1 + self.k1 * t2 + self.k2 * t2**2) - target
            theta = theta - g / (1 + 3 * self.k1 * t2 + 5 * self.k2 * t2**2)
        k = np.sin(theta) / np.maximum(r, 1e-12)
        right, down, fwd = k * du, k * dv, np.cos(theta)
        s, c = np.sin(self.pitch_rad), np.cos(self.pitch_rad)
        drop = c * down + s * fwd  # component towards the ground
        ahead = -s * down + c * fwd
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(drop > 1e-9, self.height_m / drop, np.nan)
        return np.stack([t * ahead + self.forward_m, -t * right], axis=-1)

    def visible(self, uv) -> np.ndarray:
        """True where a pixel position rounds to a pixel inside the image."""
        uv = np.asarray(uv)
        with np.errstate(invalid="ignore"):
            u, v = np.floor(uv[..., 0] + 0.5), np.floor(uv[..., 1] + 0.5)
            return (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
