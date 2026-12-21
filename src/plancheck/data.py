"""Sidewalk Semantic (CC BY-NC 4.0, gated) -> training images that look like the robot's fisheye."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from .camera import Fisheye
from .clearance import BLOCKED, WALKABLE
from .labels import outside_lens

IGNORE = 255
W, B, X = WALKABLE, BLOCKED, IGNORE
# Every class is mapped on purpose, following docs/LABELING.md. Ignored: classes our labeling rules
# split (a driveway is walkable only where the sidewalk crosses it) or that nobody could identify.
CLASSES = {
    "unlabeled": X, "flat-road": B, "flat-sidewalk": W, "flat-crosswalk": W, "flat-cyclinglane": X,
    "flat-parkingdriveway": X, "flat-railtrack": B, "flat-curb": B, "human-person": B, "human-rider": B,
    "vehicle-car": B, "vehicle-truck": B, "vehicle-bus": B, "vehicle-tramtrain": B, "vehicle-motorcycle": B,
    "vehicle-bicycle": B, "vehicle-caravan": B, "vehicle-cartrailer": B, "construction-building": B,
    "construction-door": B, "construction-wall": B, "construction-fenceguardrail": B,
    "construction-bridge": B, "construction-tunnel": B, "construction-stairs": B, "object-pole": B,
    "object-trafficsign": B, "object-trafficlight": B, "nature-vegetation": B, "nature-terrain": B,
    "sky": B, "void-ground": X, "void-dynamic": B, "void-static": B, "void-unclear": X,
}  # fmt: skip
CACHE_WH = (768, 432)


def class_table(id2label: dict) -> np.ndarray:
    """256-entry lookup from dataset id to target. Raises on a class we haven't thought about."""
    unknown = set(id2label.values()) - set(CLASSES)
    if unknown:
        raise ValueError(f"unmapped classes: {sorted(unknown)}")
    table = np.full(256, IGNORE, np.uint8)
    for i, name in id2label.items():
        table[int(i)] = CLASSES[name]
    return table


def build_cache(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode the dataset once to small arrays next to it; later calls just open them."""
    img_f, lab_f = root / "images.npy", root / "labels.npy"
    if not lab_f.exists():  # written last, so a half-built cache is rebuilt
        import pyarrow.parquet as pq

        table = class_table(json.loads((root / "id2label.json").read_text()))
        shard = pq.ParquetFile(next((root / "data").glob("*.parquet")))
        n = shard.metadata.num_rows
        images = np.lib.format.open_memmap(img_f, "w+", np.uint8, (n, CACHE_WH[1], CACHE_WH[0], 3))
        labels, i = np.empty((n, CACHE_WH[1], CACHE_WH[0]), np.uint8), 0
        for batch in shard.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                read = lambda k, flag: cv2.imdecode(np.frombuffer(io.BytesIO(row[k]["bytes"]).read(), np.uint8), flag)  # noqa: E731,B023
                image, ids = read("pixel_values", cv2.IMREAD_COLOR_RGB), read("label", cv2.IMREAD_UNCHANGED)
                if ids.ndim != 2 or ids.shape != image.shape[:2]:
                    raise ValueError(f"row {i}: label {ids.shape} does not fit image {image.shape}")
                images[i] = cv2.resize(image, CACHE_WH, interpolation=cv2.INTER_AREA)
                labels[i] = cv2.resize(table[ids], CACHE_WH, interpolation=cv2.INTER_NEAREST)
                i += 1
        images.flush()
        np.save(lab_f, labels)
    return np.load(img_f, mmap_mode="r"), np.load(lab_f, mmap_mode="r")


def split(n: int, blocks=20, every=7) -> tuple[np.ndarray, np.ndarray]:
    """Train and validation indices. Whole blocks are held out, since neighbours may show one street."""
    block = np.arange(n) * blocks // n
    val = block % every == every // 2
    return np.flatnonzero(~val), np.flatnonzero(val)


def to_fisheye(image, label, rng: np.random.Generator, cam=Fisheye(), hfov_deg=(60, 85), zoom=(1.4, 2.8)):
    """Re-render a normal photo through the robot's lens.

    The photo sees less than the robot's 137 degrees, so `zoom` narrows the view until the photo fills
    more of it. Pixels with no photo are black and ignored. The photo's field of view isn't recorded,
    so it's drawn from `hfov_deg`. With these ranges the photo fills about 80% of the view.
    """
    h, w = label.shape
    z = rng.uniform(*zoom)
    v, u = np.mgrid[: cam.height, : cam.width].astype(np.float32)
    du, dv = (u - cam.cx) / (cam.f * z), (v - cam.cy) / (cam.f * z)
    theta = np.hypot(du, dv)
    for _ in range(3):  # undo the lens distortion
        t2 = theta**2
        theta = np.hypot(du, dv) / (1 + cam.k1 * t2 + cam.k2 * t2**2)
    k = np.sin(theta) / np.maximum(np.hypot(du, dv), 1e-9)
    rays = np.stack([k * du, k * dv, np.cos(theta)], axis=-1)
    pitch, yaw, roll = np.radians(rng.normal([-6, 0, 0], [7, 8, 2]))  # up: the photos look down, the robot looks level
    cp, sp, cy, sy, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    turn = (
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    )
    x, y, d = np.moveaxis(rays @ turn.T, -1, 0)
    f = w / 2 / np.tan(np.radians(rng.uniform(*hfov_deg)) / 2)
    ok = d > 0.05
    mx = np.where(ok, f * x / np.where(ok, d, 1) + w / 2 - 0.5, -1e4).astype(np.float32)
    my = np.where(ok, f * y / np.where(ok, d, 1) + h / 2 - 0.5, -1e4).astype(np.float32)
    out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    lab = cv2.remap(label, mx, my, cv2.INTER_NEAREST, borderValue=IGNORE)
    return out, lab


def photometric(image, rng: np.random.Generator):
    """Exposure, colour cast, night-like gamma, blur and noise."""
    x = image.astype(np.float32) / 255
    x = x ** np.exp(rng.normal(0, 0.35) + (0.8 if rng.random() < 0.15 else 0))
    x = x * rng.uniform(0.7, 1.3) * rng.uniform(0.85, 1.15, 3).astype(np.float32)
    grey = x.mean(axis=-1, keepdims=True)
    x = grey + (x - grey) * rng.uniform(0.5, 1.3)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.5))
    x = x + rng.normal(0, rng.uniform(0, 0.03), x.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def smooth_noise(shape, cell: float, rng) -> np.ndarray:
    """Blotchy noise in [0, 1], with blobs about `cell` pixels wide."""
    h, w = shape
    small = rng.random((max(2, int(h / cell) + 1), max(2, int(w / cell) + 1)), np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def add_shade(x, rng):
    """Shadows with soft edges: a wall or pole (a straight band), or leaves (blotches)."""
    h, w = x.shape[:2]
    if rng.random() < 0.6:
        v, u = np.mgrid[:h, :w].astype(np.float32)
        a = rng.uniform(0, np.pi)
        across = (u - rng.uniform(0, w)) * np.cos(a) + (v - rng.uniform(h / 3, h)) * np.sin(a)
        wide = rng.uniform(15, 250)
        shade = ((across > 0) & (across < wide)).astype(np.float32)
    else:
        shade = (smooth_noise((h, w), rng.uniform(8, 50), rng) > rng.uniform(0.35, 0.65)).astype(np.float32)
    shade = cv2.GaussianBlur(shade, (0, 0), rng.uniform(0.6, 4))[..., None]
    tint = np.array([0.92, 1.0, 1.1], np.float32)  # shade is lit by the sky, so it's bluish
    return x * (1 - shade + shade * rng.uniform(0.2, 0.7) * tint)


def add_night(x, rng):
    """Dark, with pools of coloured lamp and headlight light on the ground."""
    h, w = x.shape[:2]
    v, u = np.mgrid[:h, :w].astype(np.float32)
    light = np.full((h, w, 3), rng.uniform(0.15, 0.5), np.float32)
    for _ in range(rng.integers(1, 5)):
        colour = np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.3, 1.3)], np.float32)
        du, dv = (u - rng.uniform(0, w)) / rng.uniform(40, 160), (v - rng.uniform(h / 4, h)) / rng.uniform(20, 90)
        light += np.exp(-(du**2) - dv**2)[..., None] * colour * rng.uniform(0.2, 1.0)
    return x ** rng.uniform(1.0, 1.7) * light


def harsh(image, rng: np.random.Generator):
    """`photometric`, plus shade, night, motion blur, sensor noise and compression."""
    x = photometric(image, rng).astype(np.float32) / 255
    for _ in range(rng.integers(0, 4)):
        x = add_shade(x, rng)
    night = rng.random() < 0.35
    if night:
        x = add_night(x, rng)
    lit = x[x.max(axis=-1) > 0]
    if len(lit):  # a camera brightens a dark scene, so none is left pitch black
        x = x * max(1.0, rng.uniform(0.12, 0.3) / max(float(lit.mean()), 1e-3))
    if rng.random() < 0.3:
        n = int(rng.integers(3, 12))
        line = np.zeros((n, n), np.float32)
        a = rng.uniform(0, np.pi)
        d = np.array([np.cos(a), np.sin(a)]) * n / 2
        c = (n - 1) / 2
        cv2.line(line, tuple(int(round(q)) for q in c - d), tuple(int(round(q)) for q in c + d), 1.0)
        x = cv2.filter2D(x, -1, line / line.sum())
    x = x + rng.normal(0, rng.uniform(0.01, 0.06) if night else rng.uniform(0, 0.02), x.shape)
    out = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.4:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 80))])[1], cv2.IMREAD_COLOR)
    return out


class Sidewalks(Dataset):
    """Items: float image [3, 216, 384] in [0, 1] and an int64 target (BLOCKED, WALKABLE or IGNORE).

    `harsh` trains on shade and night, and validates with them on every other image. `fisheye_share` below 1
    leaves some training photos unwarped; validation always warps all of them.
    """

    def __init__(self, images, labels, index, train: bool, fisheye=True, seed=0, harsh=False, fisheye_share=1.0):
        self.images, self.labels, self.index = images, labels, np.asarray(index)
        self.train, self.fisheye, self.seed, self.epoch = train, fisheye, seed, 0
        self.harsh, self.fisheye_share = harsh, fisheye_share
        self.corners = outside_lens()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k = int(self.index[i])
        # Seeded per item: validation never changes, training changes every epoch, both repeat exactly.
        rng = np.random.default_rng([self.seed, k, self.epoch if self.train else 10**6])
        image, label = np.asarray(self.images[k]), np.asarray(self.labels[k])
        # Drawn only when needed, so the round-one configs still give exactly the same images.
        warp = self.fisheye and not (self.train and self.fisheye_share < 1 and rng.random() >= self.fisheye_share)
        if warp:
            image, label = to_fisheye(image, label, rng)
        else:
            size = (self.corners.shape[1], self.corners.shape[0])
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)
        if self.train:
            image = harsh(image, rng) if self.harsh else photometric(image, rng)
            if rng.random() < 0.5:
                image, label = image[:, ::-1], label[:, ::-1]
        elif self.harsh and i % 2:
            image = harsh(image, rng)
        if self.fisheye:
            image, label = image.copy(), label.copy()
            image[self.corners], label[self.corners] = 0, IGNORE
        return np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32) / 255, label.astype(np.int64)
