#!/usr/bin/env python3
"""Fit the per-scene ISP from the hazy RAW training captures to the hazy camera JPEGs of the scene.

    python scripts/fit_isp.py --realx3d <RealX3D root> --scene Hinoki --out <dir>/Hinoki_isp.pt
"""
import argparse
from pathlib import Path

import torch

from fujinsplat.isp import fit_scene_isp
from fujinsplat.realx3d import SCENES, Scene


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realx3d", type=Path, required=True)
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scene = Scene(a.realx3d, a.scene)
    stems = scene.stems("train")
    raws = [scene.raw(s, "train") for s in stems]
    jpgs = [scene.jpg(s, "train") for s in stems]
    isp = fit_scene_isp(raws, jpgs, scene.camera_matrix(), scene.white_balance(), device=dev, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(scene=a.scene, fit_views=stems, **isp.state()), a.out)
    print(f"ISP of {a.scene} fitted on {len(stems)} hazy views -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
