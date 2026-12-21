"""Train the walkable-ground model.

    python -m plancheck.train --config configs/train.yaml --out runs/train/main

The robot clips are never used here, not even to pick the best epoch.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .clearance import WALKABLE
from .data import IGNORE, Sidewalks, build_cache, split
from .model import WalkableNet


@dataclass
class Config:
    data: str = "data/sidewalk-semantic"
    epochs: int = 60
    batch: int = 16
    lr: float = 1e-3  # the new head; the pretrained backbone gets a tenth
    weight_decay: float = 1e-2
    fisheye: bool = True
    fisheye_share: float = 1.0  # share of training photos that get the fisheye warp
    harsh: bool = False  # shade, night, motion blur
    limit: int = 0  # train on only this many images
    overfit: bool = False  # same images, no augmentation, scored on themselves
    workers: int = 4
    seed: int = 0


def load_config(path) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - set(Config.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**raw)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def counts(logits, target) -> np.ndarray:
    """[intersection, union] of walkable, skipping ignored pixels."""
    keep, p, t = target != IGNORE, logits.argmax(1) == WALKABLE, target == WALKABLE
    return np.array([(p & t & keep).sum().item(), ((p | t) & keep).sum().item()], dtype=np.int64)


def fit(cfg: Config, train_set, val_set, device, log=print, pretrained=True):
    """Train; return the model with the best validation IoU, and one history row per epoch."""
    torch.manual_seed(cfg.seed)
    model = WalkableNet(pretrained).to(device)
    head = [p for n, p in model.named_parameters() if "backbone" not in n]
    body = [p for n, p in model.named_parameters() if "backbone" in n]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.lr / 10}, {"params": head, "lr": cfg.lr}], weight_decay=cfg.weight_decay)
    cuda = device.type == "cuda"
    mix = dict(batch_size=cfg.batch, num_workers=cfg.workers, pin_memory=cuda)
    drop = len(train_set) > cfg.batch  # batch norm can't train on a leftover batch of one
    train = DataLoader(train_set, shuffle=True, drop_last=drop, generator=torch.Generator().manual_seed(cfg.seed), **mix)
    val = DataLoader(val_set, **mix)
    steps = cfg.epochs * len(train)
    warmup = min(0.5, max(0.1, 2 / steps))  # a warm-up of one step or less divides by zero
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [cfg.lr / 10, cfg.lr], total_steps=steps, pct_start=warmup)
    loss_fn, scaler = nn.CrossEntropyLoss(ignore_index=IGNORE), torch.amp.GradScaler(enabled=cuda)
    history, best, best_state = [], -1.0, None
    for epoch in range(cfg.epochs):
        train_set.epoch, t0, total = epoch, time.perf_counter(), 0.0
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=cuda):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        model.eval()
        c = np.zeros(2, np.int64)
        with torch.inference_mode():
            for x, y in val:
                c += counts(model(x.to(device)), y.to(device))
        row = dict(epoch=epoch + 1, loss=total / len(train), val_iou=c[0] / max(c[1], 1), seconds=time.perf_counter() - t0)
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"loss is {row['loss']} at epoch {epoch + 1}")
        history.append(row)
        log(f"epoch {row['epoch']:3d}  loss {row['loss']:.4f}  val IoU {row['val_iou']:.4f}  {row['seconds']:.1f} s")
        if row["val_iou"] > best:
            best, best_state = row["val_iou"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, help="overrides the config")
    a = ap.parse_args()
    cfg, device = load_config(a.config), pick_device()
    if a.seed is not None:
        cfg.seed = a.seed
    if (a.out / "model.pt").exists():
        raise SystemExit(f"{a.out} already holds a trained model; pick another --out")
    images, labels = build_cache(Path(cfg.data))
    train_i, val_i = split(len(images))
    if cfg.limit:
        train_i = train_i[np.linspace(0, len(train_i) - 1, cfg.limit).astype(int)]
    if cfg.overfit:
        val_i = train_i
    sets = [Sidewalks(images, labels, i, train=t and not cfg.overfit, fisheye=cfg.fisheye, seed=cfg.seed, harsh=cfg.harsh, fisheye_share=cfg.fisheye_share) for i, t in ((train_i, True), (val_i, False))]
    name = torch.cuda.get_device_name() if device.type == "cuda" else device.type
    print(f"{len(train_i)} training and {len(val_i)} validation images on {name}", flush=True)
    model, history = fit(cfg, *sets, device, log=lambda s: print(s, flush=True))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, history[0])
        w.writeheader()
        w.writerows(history)
    best = max(history, key=lambda r: r["val_iou"])
    info = dict(config=asdict(cfg), device=name, torch=torch.__version__, train=len(train_i), val=len(val_i), best=best)
    (a.out / "info.json").write_text(json.dumps(info, indent=1))
    torch.save(model.state_dict(), a.out / "model.pt")
    print(f"best val IoU {best['val_iou']:.4f} at epoch {best['epoch']}; saved to {a.out}")


if __name__ == "__main__":
    main()
