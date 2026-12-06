"""Per-scene ISP used to develop the linear RAW output for evaluation (supplementary material, evaluation protocol).

The ISP is fitted for each scene from its hazy RAW training captures to its hazy camera JPEGs, so it uses
neither clean captures nor other scenes. Camera RAW values are clipped to [0, 1] and white-balanced; three channel
gains, a 3 x 3 colour matrix (initialised from the camera metadata, rows keep their sums) and one monotone tone
curve per output channel follow. Each curve interpolates 129 knots linearly on the axis x / (x + 0.2) for
non-negative linear intensity x. The fit samples 8,192 pixel pairs per hazy training view at the working
resolution and runs 2,000 Adam steps with 8,192 pairs per batch on the mean squared error in display RGB plus a
smoothness penalty on the curves. The developed image is clipped to [0, 1] before quantisation.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import REC709, eotf, oetf

KNOTS = 129
CURVE_S = 0.2
STEPS = 2000
PAIRS_PER_VIEW = 8192
BATCH = 8192
LAM_TONE = 1e-6
LR_MATRIX, LR_TONE = 1e-2, 2e-2


def _pwl(v, ordinates):
    """Per-channel piecewise-linear curve on uniform knots; v (N, 3) in [0, 1], ordinates (3, K)."""
    k = ordinates.shape[1]
    s = v.clamp(0.0, 1.0) * (k - 1)
    i = s.detach().floor().long().clamp(0, k - 2)
    f = s - i.to(s.dtype)
    o = ordinates.t()
    lo = torch.gather(o, 0, i)
    hi = torch.gather(o, 0, i + 1)
    return lo + f * (hi - lo)


class SceneISP(nn.Module):
    def __init__(self, rgb_cam, wb, knots=KNOTS, s=CURVE_S):
        super().__init__()
        self.knots, self.s = int(knots), float(s)
        self.register_buffer("M0", torch.as_tensor(rgb_cam, dtype=torch.float32).clone())
        self.register_buffer("wb", torch.as_tensor(np.asarray(wb, np.float32)).clone())
        self.log_gain = nn.Parameter(torch.zeros(3))
        self.dM = nn.Parameter(torch.zeros(3, 3))
        self.tone_logit = nn.Parameter(torch.zeros(3, self.knots - 1))

    def matrix(self):
        return self.M0 + self.dM - self.dM.mean(1, keepdim=True)

    def ordinates(self):
        inc = F.softplus(self.tone_logit)
        cum = torch.cat([torch.zeros_like(inc[:, :1]), torch.cumsum(inc, 1)], 1)
        return cum / cum[:, -1:]

    def forward_flat(self, x):
        """x (N, 3) white-balanced camera RGB in [0, wb] -> display RGB (N, 3) in [0, 1]."""
        lin = (x * torch.exp(self.log_gain)) @ self.matrix().t()
        lin = lin.clamp_min(0.0)
        return _pwl(lin / (lin + self.s), self.ordinates()).clamp(0.0, 1.0)

    def to_x(self, raw):
        """Camera RAW without white balance -> clipped to [0, 1], white-balanced."""
        return raw.clamp(0.0, 1.0) * self.wb

    def develop(self, raw_hwc):
        """raw (H, W, 3) camera RAW (numpy or tensor) -> display (H, W, 3) numpy in [0, 1]."""
        r = torch.as_tensor(np.asarray(raw_hwc, np.float32), device=self.M0.device)
        with torch.no_grad():
            y = self.forward_flat(self.to_x(r).reshape(-1, 3)).reshape(r.shape)
        return y.cpu().numpy()

    def tone_smoothness(self):
        o = self.ordinates()
        n = self.knots - 1
        return (o[:, 2:] - 2 * o[:, 1:-1] + o[:, :-2]).square().mean() * float(n) ** 4

    @torch.no_grad()
    def init_tone_srgb(self, gain):
        """Start from the plain ISP oetf(min(gain * l, 1)) on the l / (l + s) axis."""
        v = torch.linspace(0, 1, self.knots)
        l = self.s * v / (1 - v).clamp_min(1e-9)
        lin = (gain * l).clamp(0, 1)
        y = oetf(lin)
        inc = (y[1:] - y[:-1]).clamp_min(1e-6) * (self.knots - 1)
        self.tone_logit.copy_(torch.log(torch.expm1(inc)).expand(3, -1))
        self.log_gain.zero_()

    def state(self):
        return {"knots": self.knots, "s": self.s, "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()}}


def exposure_match(x, jpg, rgb_cam):
    """Exposure of the plain ISP that matches the JPEG: median luminance(eotf(jpg)) / median luminance(M x)."""
    m = torch.as_tensor(rgb_cam, dtype=x.dtype, device=x.device)
    w = torch.tensor(REC709, dtype=x.dtype, device=x.device)
    lin = (x @ m.T).clamp_min(0)
    return float((eotf(jpg) @ w).median() / (lin @ w).median().clamp_min(1e-6))


def fit_scene_isp(raws, jpgs, rgb_cam, wb, device="cpu", seed=0, log=print):
    """raws / jpgs: lists of (H, W, 3) float32 arrays of the hazy training views (RAW without WB, JPEG in [0, 1])."""
    g = torch.Generator().manual_seed(seed)
    wbt = torch.as_tensor(np.asarray(wb, np.float32))
    xs, ys, ks = [], [], []
    for raw, jpg in zip(raws, jpgs):
        x = torch.from_numpy(np.ascontiguousarray(raw)).clamp(0, 1) * wbt
        y = torch.from_numpy(np.ascontiguousarray(jpg))
        ks.append(exposure_match(x.reshape(-1, 3).double(), y.reshape(-1, 3).double(), rgb_cam))
        idx = torch.randint(0, x.shape[0] * x.shape[1], (PAIRS_PER_VIEW,), generator=g)
        xs.append(x.reshape(-1, 3)[idx])
        ys.append(y.reshape(-1, 3)[idx])
    X = torch.cat(xs).to(device)
    Y = torch.cat(ys).to(device)
    isp = SceneISP(rgb_cam, wb)
    isp.init_tone_srgb(float(np.median(ks)))
    isp = isp.to(device)
    opt = torch.optim.Adam([{"params": [isp.log_gain, isp.dM], "lr": LR_MATRIX},
                            {"params": [isp.tone_logit], "lr": LR_TONE}])
    base = [p["lr"] for p in opt.param_groups]
    n = X.shape[0]
    gb = torch.Generator(device=device).manual_seed(seed + 1)
    for step in range(STEPS):
        frac = step / max(1, STEPS - 1)
        scale = min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for p, b in zip(opt.param_groups, base):
            p["lr"] = b * scale
        idx = torch.randint(0, n, (BATCH,), device=device, generator=gb)
        mse = (isp.forward_flat(X[idx]) - Y[idx]).square().mean()
        loss = mse + LAM_TONE * isp.tone_smoothness()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == STEPS - 1:
            log(f"  ISP step {step} mse {float(mse):.6f}")
    return isp.eval().requires_grad_(False)


def load_scene_isp(path, rgb_cam, wb, device="cpu"):
    d = torch.load(path, map_location="cpu")
    isp = SceneISP(rgb_cam, wb, d["knots"], d["s"])
    isp.load_state_dict(d["state_dict"])
    return isp.to(device).eval().requires_grad_(False)
