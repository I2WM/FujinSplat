#!/usr/bin/env python3
"""Reconstruct a RealX3D scene with 3D Gaussian splatting in linear RAW from its corrected views and render the
four novel views in camera RAW.

    python scripts/reconstruct.py --realx3d <RealX3D root> --scene Hinoki --images <corrected views> \
        --out <dir> --seed 190087
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fujinsplat.realx3d import SCENES, Scene, initial_points
from fujinsplat.reconstruct import reconstruct


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realx3d", type=Path, required=True)
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=190087)
    ap.add_argument("--iterations", type=int, default=18000)
    a = ap.parse_args()
    scene = Scene(a.realx3d, a.scene)
    hazy = np.stack([scene.raw(s, "train") for s in scene.stems("train")])
    eta = 0.18 / float(np.median(hazy))
    xyz, info = initial_points(scene)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "init.json").write_text(json.dumps(dict(eta=eta, **info), indent=1))
    print(f"{a.scene}: eta {eta:.4f}, {len(xyz)} initial points, similarity scale {info['scale']:.4f}, "
          f"camera residual {info['max_residual']:.2e}", flush=True)
    reconstruct(scene, a.images, eta, xyz, a.out, seed=a.seed, iterations=a.iterations)


if __name__ == "__main__":
    main()
