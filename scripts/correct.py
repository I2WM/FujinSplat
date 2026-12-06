#!/usr/bin/env python3
"""Correct the hazy RAW training views of a RealX3D scene with the predictor of its fold.

    python scripts/correct.py --realx3d <RealX3D root> --scene Hinoki --ckpt <fold checkpoint> --out <dir>

Writes <dir>/<stem>.npy: the corrected camera RAW (H, W, 3) float32 at the working resolution, without white
balance, in the units of the capture. The known camera noise is the median of the per-room fits over the rooms
other than the scene (the rooms that drive the simulator of the fold).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from fujinsplat import network, noise
from fujinsplat.removal import correct
from fujinsplat.realx3d import SCENES, Scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realx3d", type=Path, required=True)
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    scene = Scene(a.realx3d, a.scene)
    net = network.load(a.ckpt, dev)
    known = noise.known_noise(a.scene)
    wb = scene.white_balance()
    a.out.mkdir(parents=True, exist_ok=True)
    for stem in scene.stems("train"):
        out = correct(net, scene.raw(stem, "train"), wb, known, dev)
        assert np.isfinite(out).all()
        np.save(a.out / f"{stem}.npy", out.astype(np.float32))
    print(f"corrected {len(scene.stems('train'))} views of {a.scene} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
