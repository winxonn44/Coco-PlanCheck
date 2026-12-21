from pathlib import Path

import numpy as np
import pytest
import torch

from plancheck.clearance import BLOCKED, WALKABLE
from plancheck.data import CLASSES, IGNORE, Sidewalks, class_table, harsh, split, to_fisheye
from plancheck.model import WalkableNet, walkable_probability
from plancheck.train import Config, counts, fit, load_config


CACHED = Path(torch.hub.get_dir()) / "checkpoints/mobilenet_v3_large-8738ca79.pth"


def photos(n=4, h=432, w=768):
    """Synthetic scenes: a grey sidewalk trapezoid on green ground under a blue sky."""
    rng = np.random.default_rng(0)
    v, u = np.mgrid[:h, :w]
    images, labels = np.empty((n, h, w, 3), np.uint8), np.empty((n, h, w), np.uint8)
    for i in range(n):
        half = (v - h * 0.4) * rng.uniform(0.6, 1.0)
        walk = (v > h * 0.45) & (np.abs(u - w / 2 - rng.uniform(-60, 60)) < half)
        images[i] = np.where(walk[..., None], [150, 150, 150], np.where((v > h * 0.4)[..., None], [60, 120, 50], [120, 160, 220]))
        labels[i] = np.where(walk, WALKABLE, BLOCKED)
    return images, labels


def test_every_class_is_mapped_and_new_ones_fail():
    assert len(CLASSES) == 35
    table = class_table({"2": "flat-sidewalk", "1": "flat-road", "0": "unlabeled"})
    assert table[[2, 1, 0, 200]].tolist() == [WALKABLE, BLOCKED, IGNORE, IGNORE]
    with pytest.raises(ValueError):
        class_table({"0": "flat-lava"})


def test_split_is_disjoint_and_in_blocks():
    train, val = split(1000)
    assert not set(train) & set(val) and len(train) + len(val) == 1000
    assert 100 <= len(val) <= 200 and (np.diff(val) > 1).sum() <= 3


def test_fisheye_keeps_image_and_label_together():
    images, labels = photos(1)
    filled = []
    for seed in range(20):
        img, lab = to_fisheye(images[0], labels[0], np.random.default_rng(seed))
        assert img.shape == (216, 384, 3) and set(np.unique(lab)) <= {BLOCKED, WALKABLE, IGNORE}
        grey, seen = np.abs(img.astype(int) - 150).max(-1) < 3, lab != IGNORE
        assert (grey == (lab == WALKABLE))[seen].mean() > 0.98
        filled.append(seen.mean())
    assert np.median(filled) > 0.6  # otherwise we mostly train on black


def test_items_repeat_exactly_but_training_changes_by_epoch():
    images, labels = photos(2)
    val, train = (Sidewalks(images, labels, [0, 1], train=t) for t in (False, True))
    assert np.array_equal(val[0][0], val[0][0])
    first = train[0][0]
    assert np.array_equal(first, train[0][0])
    train.epoch = 1
    assert not np.array_equal(first, train[0][0])


def test_iou_ignores_unlabeled_pixels():
    target = torch.tensor([[[WALKABLE, WALKABLE, BLOCKED, IGNORE]]])
    logits = torch.zeros(1, 2, 1, 4)
    logits[0, WALKABLE, 0, [0, 2, 3]] = 5.0
    logits[0, BLOCKED, 0, 1] = 5.0
    assert counts(logits, target).tolist() == [1, 3]


def test_unknown_config_key(tmp_path):
    (tmp_path / "c.yaml").write_text("epoch: 5\n")
    with pytest.raises(ValueError):
        load_config(tmp_path / "c.yaml")


def learn(pretrained, epochs):
    images, labels = photos(4)
    data = Sidewalks(images, labels, range(4), train=False)
    torch.set_num_threads(4)
    cfg = Config(epochs=epochs, batch=4, workers=0, lr=3e-3)
    return fit(cfg, data, data, torch.device("cpu"), log=lambda s: None, pretrained=pretrained)


def test_loss_falls_from_scratch():
    model, history = learn(pretrained=False, epochs=8)
    assert history[-1]["loss"] < history[0]["loss"] / 2
    p = walkable_probability(model, np.zeros((1, 216, 384, 3), np.uint8), torch.device("cpu"))
    assert p.shape == (1, 216, 384) and 0 <= p.min() <= p.max() <= 1


@pytest.mark.skipif(not CACHED.exists(), reason="pretrained weights not downloaded; CI never downloads them")
def test_pretrained_model_learns_synthetic_sidewalks():
    _, history = learn(pretrained=True, epochs=10)
    assert max(r["val_iou"] for r in history) > 0.8


def test_model_is_small():
    assert sum(p.numel() for p in WalkableNet(pretrained=False).parameters()) < 4e6


def test_harsh_changes_pixels_only_and_repeats():
    image = photos(1)[0][0]
    a, b = (harsh(image, np.random.default_rng(3)) for _ in range(2))
    assert a.shape == image.shape and a.dtype == np.uint8 and (a == b).all()
    means = [harsh(image, np.random.default_rng(k)).mean() for k in range(60)]
    assert min(means) < 0.4 * image.mean()  # some come out as night
    assert np.median(means) > 0.5 * image.mean()  # most don't


def test_harsh_sets_keep_round_one_targets():
    images, labels = photos()
    plain, hard = (Sidewalks(images, labels, range(4), train=False, harsh=h) for h in (False, True))
    for i in range(4):
        assert (plain[i][1] == hard[i][1]).all()  # effects never move a label
        assert (plain[i][0] == hard[i][0]).all() == (i % 2 == 0)


def test_fisheye_share_mixes_training_only():
    images, labels = photos()
    half = Sidewalks(images, labels, range(4), train=True, fisheye_share=0.0)
    full = Sidewalks(images, labels, range(4), train=False, fisheye_share=0.0)
    inside = ~half.corners
    assert all((half[i][1][inside] != IGNORE).mean() > 0.99 for i in range(4))  # an unwarped photo fills the view
    assert all((full[i][1] == Sidewalks(images, labels, range(4), train=False)[i][1]).all() for i in range(4))
