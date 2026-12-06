#!/usr/bin/env python3
"""Score rendered novel views against the clean captures of the benchmark.

Each rendering (camera RAW) is developed with the per-scene ISP, clipped to [0, 1] and quantised to 8 bits; the
clean novel-view JPEG is averaged to the working resolution and quantised in the same way. Scores average the four
novel views of a scene and the seeds, then the scenes.

    python scripts/evaluate.py --realx3d <RealX3D root> --isp-dir <dir with <scene>_isp.pt> \
        --renders "<runs>/{scene}_{seed}/it18000/test" --scenes Akikaze ... --seeds 190087 2 3 --out scores.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fujinsplat.isp import load_scene_isp
from fujinsplat.metrics import scores
from fujinsplat.realx3d import SCENES, Scene, q8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realx3d", type=Path, required=True)
    ap.add_argument("--isp-dir", type=Path, required=True)
    ap.add_argument("--renders", required=True, help="Pattern with {scene} and {seed}.")
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[190087, 2, 3])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows, per_scene = [], {}
    for name in a.scenes:
        scene = Scene(a.realx3d, name)
        isp = load_scene_isp(a.isp_dir / f"{name}_isp.pt", scene.camera_matrix(), scene.white_balance())
        vals = []
        for seed in a.seeds:
            d = Path(a.renders.format(scene=name, seed=seed))
            for stem in scene.stems("test"):
                pred8 = q8(isp.develop(np.load(d / f"{stem}.npy").astype(np.float32)))
                tgt8 = q8(scene.jpg(stem, "test"))
                assert pred8.shape == tgt8.shape, (pred8.shape, tgt8.shape)
                r = dict(scene=name, seed=seed, view=stem, **scores(pred8, tgt8))
                rows.append(r)
                vals.append(r)
        per_scene[name] = {k: float(np.mean([r[k] for r in vals])) for k in ("psnr", "ssim", "lpips")}
        print(name, " ".join(f"{k} {v:.4f}" for k, v in per_scene[name].items()), flush=True)
    avg = {k: float(np.mean([v[k] for v in per_scene.values()])) for k in ("psnr", "ssim", "lpips")}
    print("average", " ".join(f"{k} {v:.4f}" for k, v in avg.items()), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(average=avg, scenes=per_scene, rows=rows), indent=1))


if __name__ == "__main__":
    main()
