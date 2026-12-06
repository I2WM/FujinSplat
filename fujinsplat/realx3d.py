"""Reading the RealX3D smoke scenes.

Expected layout (as released by the benchmark):
  <root>/data_4/smoke/<scene>/transforms_{train,test}.json, train/<stem>.JPG (hazy), test/<stem>.JPG (clean novel
                                views), sparse/0/images.txt (COLMAP), point3d.ply (COLMAP points)
  <root>/data_arw_4/smoke/<scene>/train/<stem>.npz (hazy RAW of the training views), linear_rgb uint16 camera RGB
                                without white balance, black level removed, white level 65535; metadata_json

The working resolution crops every image at its right and bottom edges to a multiple of 4 pixels and averages
4 x 4 blocks (between 433 x 288 and 452 x 297 pixels).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .common import RGB_CAM

SCENES = ["Akikaze", "Futaba", "Hinoki", "Koharu", "Midori", "Natsume", "Shirohana", "Tsubaki"]
FACTOR = 4
SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]])


class Scene:
    def __init__(self, root, name):
        self.root = Path(root)
        self.name = name
        self.jpg_dir = self.root / "data_4" / "smoke" / name
        self.raw_dir = self.root / "data_arw_4" / "smoke" / name
        self.transforms = {split: json.loads((self.jpg_dir / f"transforms_{split}.json").read_text())
                           for split in ("train", "test")}

    def stems(self, split):
        return [Path(f["file_path"]).stem for f in self.transforms[split]["frames"]]

    def raw(self, stem, split="train"):
        """Camera RAW (H, W, 3) float32 in [0, 1] without white balance, at the working resolution."""
        with np.load(self.raw_dir / split / f"{stem}.npz") as z:
            return area_down(z["linear_rgb"].astype(np.float32) / 65535.0)

    def jpg(self, stem, split):
        """Camera JPEG (H, W, 3) float32 in [0, 1] at the working resolution."""
        return area_down(load_rgb01(self.jpg_dir / split / f"{stem}.JPG"))

    def metadata(self, stem, split="train"):
        with np.load(self.raw_dir / split / f"{stem}.npz") as z:
            return json.loads(str(z["metadata_json"]))

    def white_balance(self):
        """As-shot white balance normalised by green (identical for every capture of the benchmark)."""
        wb = self.metadata(self.stems("train")[0])["raw"]["camera_whitebalance"]
        return np.array([wb[0] / wb[1], 1.0, wb[2] / wb[1]], np.float32)

    def camera_matrix(self):
        """dcraw camera-to-linear-sRGB matrix from rgb_xyz_matrix in the metadata (RGB_CAM if no file holds it)."""
        for split in ("train", "test"):
            for stem in self.stems(split):
                path = self.raw_dir / split / f"{stem}.npz"
                if not path.is_file():
                    continue
                raw = self.metadata(stem, split)["raw"]
                if "rgb_xyz_matrix" in raw:
                    cam_rgb = np.asarray(raw["rgb_xyz_matrix"], np.float64)[:3] @ SRGB2XYZ
                    cam_rgb = cam_rgb / cam_rgb.sum(1, keepdims=True)
                    return np.linalg.inv(cam_rgb)
        return RGB_CAM.copy()


def area_down(x, f=FACTOR):
    h, w = (x.shape[0] // f) * f, (x.shape[1] // f) * f
    x = x[:h, :w]
    return x.reshape(h // f, f, w // f, f, *x.shape[2:]).mean(axis=(1, 3)).astype(np.float32)


def load_rgb01(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32) / 255.0


def q8(x):
    return np.round(np.clip(x, 0, 1) * 255.0).astype(np.uint8)


def read_ply_xyz(path):
    """xyz (N, 3) float64 of a PLY point cloud."""
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def colmap_camera_centres(images_txt):
    """{image stem: camera centre} from a COLMAP images.txt."""
    out = {}
    lines = [l for l in Path(images_txt).read_text().splitlines() if l and not l.startswith("#")]
    for l in lines[::2]:
        s = l.split()
        qw, qx, qy, qz = map(float, s[1:5])
        t = np.array(list(map(float, s[5:8])))
        R = np.array([[1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qx * qz + 2 * qw * qy],
                      [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
                      [2 * qx * qz - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy]])
        out[Path(s[9]).stem] = -R.T @ t
    return out


def similarity(src, dst):
    """Least-squares similarity (Umeyama): dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / ((xs ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def initial_points(scene):
    """COLMAP points of the benchmark mapped into the frame of the official poses by the similarity transform that
    takes the COLMAP camera centres of the training views onto the official ones. Returns (xyz, info)."""
    official = {Path(f["file_path"]).stem: np.array(f["transform_matrix"], float)[:3, 3]
                for f in scene.transforms["train"]["frames"]}
    colmap = colmap_camera_centres(scene.jpg_dir / "sparse" / "0" / "images.txt")
    names = sorted(set(official) & set(colmap))
    src = np.array([colmap[n] for n in names])
    dst = np.array([official[n] for n in names])
    s, R, t = similarity(src, dst)
    residual = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
    xyz = s * read_ply_xyz(scene.jpg_dir / "point3d.ply") @ R.T + t
    return xyz.astype(np.float32), dict(scale=float(s), n_cameras=len(names), max_residual=float(residual.max()))
