"""3D Gaussian splatting in linear camera RAW (Sec. 3.3 and the supplementary material).

The reference implementation of 3D Gaussian splatting with these changes:
  * the Gaussians store camera RAW values; images are never clipped and renderings are not clamped;
  * the photometric loss 0.8 L1 + 0.2 D-SSIM is computed after the fixed tone curve
        T(x) = (eta max(x, 0) + 1e-4)^(1/2.2) - (1e-4)^(1/2.2),
    eta = 0.18 / median RAW value of the scene's hazy training views;
  * the COLMAP points of the benchmark are mapped into the frame of the official poses by a similarity transform;
    their initial colour is the per-channel median of the corrected views;
  * densification ends at iteration 6,000 and the opacities are never reset; 18,000 iterations.
Cameras are the official pinhole cameras at the working resolution (focal lengths and principal point / 4).
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from .gs.scene.gaussian_model import GaussianModel
from .gs.utils.graphics_utils import BasicPointCloud, getWorld2View2
from .gs.utils.loss_utils import ssim

F_DOWN = 4
DELTA = 1e-4


class Camera:
    def __init__(self, frame, meta, name, W, H):
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]
        self.image_name = name
        self.image_width, self.image_height = W, H
        fx, fy = meta["fl_x"] / F_DOWN, meta["fl_y"] / F_DOWN
        cx, cy = meta["cx"] / F_DOWN, meta["cy"] / F_DOWN
        self.FoVx = 2 * math.atan(W / (2 * fx))
        self.FoVy = 2 * math.atan(H / (2 * fy))
        znear, zfar = 0.01, 100.0
        P = torch.zeros(4, 4)
        P[0, 0] = 2 * fx / W
        P[1, 1] = 2 * fy / H
        P[0, 2] = 2 * cx / W - 1
        P[1, 2] = 2 * cy / H - 1
        P[3, 2] = 1.0
        P[2, 2] = zfar / (zfar - znear)
        P[2, 3] = -(zfar * znear) / (zfar - znear)
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        self.projection_matrix = P.transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.R, self.T = R, T


def render(cam, pc, bg):
    W, H = cam.image_width, cam.image_height
    sp = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        sp.retain_grad()
    except Exception:
        pass
    rs = GaussianRasterizationSettings(image_height=H, image_width=W, tanfovx=math.tan(cam.FoVx * .5),
                                       tanfovy=math.tan(cam.FoVy * .5), bg=bg, scale_modifier=1.0,
                                       viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
                                       sh_degree=pc.active_sh_degree, campos=cam.camera_center, prefiltered=False,
                                       debug=False, antialiasing=False)
    img, radii, _ = GaussianRasterizer(raster_settings=rs)(means3D=pc.get_xyz, means2D=sp, shs=pc.get_features,
                                                          colors_precomp=None, opacities=pc.get_opacity,
                                                          scales=pc.get_scaling, rotations=pc.get_rotation,
                                                          cov3D_precomp=None)
    return img, sp, (radii > 0).nonzero(), radii


class Opt:
    iterations = 18000
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_delay_mult = 0.01
    position_lr_max_steps = 30000
    feature_lr = 0.0025
    opacity_lr = 0.025
    scaling_lr = 0.005
    rotation_lr = 0.001
    exposure_lr_init = 0.01
    exposure_lr_final = 0.001
    exposure_lr_delay_steps = 0
    exposure_lr_delay_mult = 0.0
    percent_dense = 0.01
    lambda_dssim = 0.2
    densification_interval = 100
    opacity_reset_interval = 20000      # > iterations: the opacities are never reset
    densify_from_iter = 500
    densify_until_iter = 6000
    densify_grad_threshold = 0.0002


def cameras(transforms, split, W, H):
    meta = transforms[split]
    return [Camera(f, meta, Path(f["file_path"]).stem, W, H) for f in meta["frames"]]


def reconstruct(scene, images_dir, eta, xyz, out, seed=190087, iterations=18000, log=print):
    """scene: realx3d.Scene; images_dir: corrected RAW views <stem>.npy (H, W, 3) at the working resolution;
    eta: tone-curve gain; xyz: initial points in the frame of the official poses. Writes the test renders."""
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    opt = Opt()
    opt.iterations = iterations
    tr, te = scene.transforms["train"], scene.transforms["test"]
    W, H = int(tr["w"]) // F_DOWN, int(tr["h"]) // F_DOWN
    assert (int(te["w"]) // F_DOWN, int(te["h"]) // F_DOWN) == (W, H)
    tcams = cameras(scene.transforms, "train", W, H)
    hcams = cameras(scene.transforms, "test", W, H)
    imgs = {}
    for c in tcams:
        x = np.load(Path(images_dir) / f"{c.image_name}.npy").astype(np.float32)
        assert x.shape == (H, W, 3), x.shape
        imgs[c.image_name] = torch.from_numpy(x).permute(2, 0, 1).contiguous().cuda()
    g = float(eta)
    T = lambda x: (g * x.clamp_min(0) + DELTA).pow(1 / 2.2) - DELTA ** (1 / 2.2)  # noqa: E731
    centres = np.stack([np.linalg.inv(getWorld2View2(c.R, c.T))[:3, 3] for c in tcams])
    radius = float(np.linalg.norm(centres - centres.mean(0), axis=1).max() * 1.1)
    med = torch.stack([imgs[k] for k in imgs]).permute(1, 0, 2, 3).reshape(3, -1).median(1).values.cpu().numpy()
    pcd = BasicPointCloud(points=xyz, colors=np.tile(med[None], (len(xyz), 1)), normals=np.zeros_like(xyz))
    gs = GaussianModel(3, "default")
    gs.create_from_pcd(pcd, tcams, radius)
    gs.training_setup(opt)
    bg = torch.zeros(3, device="cuda")
    stack = []
    t0 = time.time()
    ema = None
    (out / "settings.json").write_text(json.dumps(dict(scene=scene.name, images=str(images_dir), seed=seed,
                                                       iterations=opt.iterations, W=W, H=H, eta=g, radius=radius,
                                                       n_init_points=len(xyz), init_colour=med.tolist()), indent=1))
    for it in range(1, opt.iterations + 1):
        gs.update_learning_rate(it)
        if it % 1000 == 0:
            gs.oneupSHdegree()
        if not stack:
            stack = list(range(len(tcams)))
        cam = tcams[stack.pop(random.randrange(len(stack)))]
        img, vsp, vis, radii = render(cam, gs, bg)
        ri, gi = T(img), T(imgs[cam.image_name])
        l1 = (ri - gi).abs().mean()
        loss = (1 - opt.lambda_dssim) * l1 + opt.lambda_dssim * (1 - ssim(ri, gi))
        loss.backward()
        with torch.no_grad():
            ema = float(loss) if ema is None else .99 * ema + .01 * float(loss)
            if it < opt.densify_until_iter:
                gs.max_radii2D[vis] = torch.max(gs.max_radii2D[vis], radii[vis])
                gs.add_densification_stats(vsp, vis)
                if it > opt.densify_from_iter and it % opt.densification_interval == 0:
                    size_threshold = 20 if it > opt.opacity_reset_interval else None
                    gs.densify_and_prune(opt.densify_grad_threshold, 0.005, radius, size_threshold, radii)
                if it % opt.opacity_reset_interval == 0:
                    gs.reset_opacity()
            gs.optimizer.step()
            gs.optimizer.zero_grad(set_to_none=True)
            if it % 1000 == 0:
                log(f"it {it} loss_ema {ema:.5f} n {gs.get_xyz.shape[0]} t {time.time() - t0:.0f}s")
    d = out / f"it{opt.iterations}"
    (d / "test").mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for c in hcams:
            r, _, _, _ = render(c, gs, bg)
            np.save(d / "test" / f"{c.image_name}.npy", r.permute(1, 2, 0).cpu().numpy().astype(np.float32))
    gs.save_ply(str(d / "point_cloud.ply"))
    (out / "DONE").write_text(f"{time.time() - t0:.0f}s\n")
    return d
