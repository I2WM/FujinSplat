"""The ISP-style operator of Eq. (4).

    J_hat = U(G * exp(rho)) + D + sum_b w_b (g - 1) * D_b,     g_c = t^(-kappa_c)

G holds the means of 8x8-pixel blocks (clipped pixels left out), U is bilinear upsampling and D = z - U(G) is the
detail layer. The network predicts the log-gains rho and the transmission t of the view.

`forward` is the operator used in training: one detail band with w = 1 outside the mask m_8 around light sources.
`correct` is the full correction of a view (supplementary material, smoke removal in linear RAW): the detail splits into three bands whose
weights w_b withhold amplification where the band holds mostly the camera's known noise; next to light sources
each pixel within m_8 is multiplied by the upsampled gain, and the detail gain is withheld within m_24.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .common import (TARGET, WL, WL_NORM, encode, gauss, light_source_mask, lum, median_luminance,
                     neutral_clip, pad32, pad32_mask, soft_white)
from .display import display_encoding

KAPPA = torch.tensor([1.0, 1.236, 1.52])   # relative optical thickness of the R, G, B channels
RHO_MAX = 4.0                              # rho = 4 tanh(raw / 4)
T_MIN, T_INIT = 0.05, 0.98                 # t = 0.05 + 0.95 sigmoid(p + c0), t = 0.98 at initialisation
C0T = math.log(((T_INIT - T_MIN) / (1 - T_MIN)) / (1 - (T_INIT - T_MIN) / (1 - T_MIN)))
BLOCK = 8
MASK_DETAIL_TRAIN = dict(ratio=4.0, dilate=8, sigma=2.0)   # m_8 used for the detail gain in training
H_DILATE = 8                                               # per-pixel gain within m_8
DETAIL_MASK_DILATE = 24                                    # detail gain withheld within m_24
# Variances that white noise of unit variance leaves in the three detail bands (see noise_band_coefficients).
NOISE_K = (0.7611979246139526, 0.03583413362503052, 0.012027408927679062)
ENERGY_SIGMA = 2


def block_means(x, w, s=BLOCK, eps=1e-3):
    """Means of s x s blocks with pixel weights w; an (almost) fully clipped block falls back to the plain mean."""
    return (F.avg_pool2d(x * w, s) + eps * F.avg_pool2d(x, s)) / (F.avg_pool2d(w, s) + eps)


def upsample(g, size):
    return F.interpolate(g, size=size, mode="bilinear", align_corners=False)


def t_luminance(t, wl=WL):
    """Luminance transmission sum_c y_c t^kappa_c of the red-channel transmission t (weights normalised)."""
    wl = torch.as_tensor(wl, device=t.device, dtype=t.dtype)
    wl = wl / wl.sum()
    return (t ** KAPPA.to(t.device).view(1, 3, 1, 1) * wl.view(1, 3, 1, 1)).sum(1, keepdim=True)


def forward(net, z, clip, s, amp=True, protect=None, with_display=True):
    """Operator of the training objective.

    z: neutral-clipped RAW (B, 3, H, W), clip: (B, 1, H, W), s: (B,) normalisation factors.
    Returns (e, z_out, white, aux): e = Gamma(z_out) with clipped regions set to white (None if not with_display),
    z_out the corrected RAW in the units of z, white the soft white mask, aux the intermediate quantities.
    """
    h, w = z.shape[-2:]
    x = z * s[:, None, None, None]
    xp = pad32(x)[0]
    ep = pad32(encode(x))[0]
    r, p = net(ep, amp)
    p = torch.nan_to_num(p, nan=0.0, posinf=1e4, neginf=-1e4)
    wp = 1 - F.max_pool2d(pad32_mask(clip).float(), 5, 1, 2)
    G = block_means(xp, wp, BLOCK)
    rho = RHO_MAX * torch.tanh(r / RHO_MAX)
    Bg = G * torch.exp(rho)
    B = upsample(Bg, xp.shape[2:])[:, :, :h, :w]
    det = (xp - upsample(G, xp.shape[2:]))[:, :, :h, :w]
    tr = T_MIN + (1 - T_MIN) * torch.sigmoid(p[:, 0, None, None, None] + C0T)
    tr_full = F.interpolate(tr, size=xp.shape[-2:], mode="bilinear", align_corners=False)[:, :, :h, :w]
    if protect is None:
        mask, core = light_source_mask(z, clip, **MASK_DETAIL_TRAIN)
    else:
        mask, core = protect, (protect >= 1)
    # The image term has no path to t: the detail gain uses the detached transmission.
    gain = 1 + (tr_full.detach() ** (-KAPPA.to(z.device).view(1, 3, 1, 1)) - 1) * (1 - mask)
    out = (B + gain * det).clamp_min(0)
    zo = out / s[:, None, None, None]
    white = soft_white(clip)
    e = None
    if with_display:
        e = display_encoding(z.device).disp(zo)
        e = e + white * (1 - e)
    aux = dict(T=tr, Tfull=tr_full, Tlum=t_luminance(tr), g=gain, rho=rho, G=G, Bg=Bg, B=B, det=det, J=out, x=x,
               wlp=wp, protect=mask, core=core, padshape=xp.shape[-2:])
    return e, zo, white, aux


def bands(x, det):
    """Three detail bands D_1 = z - phi_1 z, D_2 = phi_1 z - phi_2 z, D_3 = phi_2 z - U(G); D_1 + D_2 + D_3 = D."""
    l1, l2 = gauss(x, 1.0), gauss(x, 2.0)
    return [x - l1, l1 - l2, l2 - (x - det)]


@torch.no_grad()
def noise_band_coefficients(device="cpu"):
    """k_b: variance that unit white noise leaves in band b (averaged over the 64 phases of the 8x8 grid)."""
    xx = torch.zeros((64, 1, 64, 64), device=device)
    for iy in range(8):
        for ix in range(8):
            xx[iy * 8 + ix, 0, 24 + iy, 24 + ix] = 1
    low = upsample(F.avg_pool2d(xx, 8), xx.shape[-2:])
    return [float(d.square().sum() / 64) for d in bands(xx, xx - low)]


def compose(aux, var, hm, wl=WL_NORM):
    """Eq. (4) with the band weights w_b = [1 - k_b var / E_b]_0^1, E_b = phi_2 * Y(D_b)^2, and the per-pixel
    gain J_hat <- J_hat + m_8 (z * U(exp(rho)) - J_hat) within the light-source mask hm."""
    x = aux["x"]
    det = aux["det"]
    g = aux["g"]
    h, w = x.shape[-2:]
    low = upsample(aux["G"], aux["padshape"])[:, :, :h, :w]
    base_delta = aux["B"] - low
    extras = torch.zeros_like(x)
    for db, kb in zip(bands(x, det), NOISE_K):
        E = gauss(lum(db, wl).square(), ENERGY_SIGMA)
        ww = (1 - float(kb) * var / E.clamp_min(1e-15)).clamp(0, 1)
        extras = extras + (g - 1) * ww * db
    raw = x + base_delta + extras
    mult = upsample(torch.exp(aux["rho"]), aux["padshape"])[:, :, :h, :w]
    direct = x * mult
    pre = raw + hm * (direct - raw)
    return pre.clamp_min(0)


def known_variance(z, s, a, b, wl=WL_NORM):
    """Noise variance of the luminance of the normalised view: s^2 sum_c y_c^2 (a_c z_c + b_c)."""
    a = torch.as_tensor(a, device=z.device, dtype=torch.float32).view(1, 3, 1, 1)
    b = torch.as_tensor(b, device=z.device, dtype=torch.float32).view(1, 3, 1, 1)
    s = s.view(-1, 1, 1, 1)
    w = torch.as_tensor(wl, device=z.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (s * s * (a * z.clamp_min(0) + b) * w * w).sum(1, keepdim=True)


@torch.no_grad()
def correct(net, raw, wb, noise_ab, device, amp=True):
    """Correct one hazy RAW view.

    raw: (H, W, 3) float32 camera RAW without white balance (green white level 1), at the working resolution.
    wb: (3,) float32 camera white-balance gains. noise_ab: (a, b) known noise of the camera, each (3,).
    Returns the corrected RAW (H, W, 3) float32 in the same units and without white balance.
    """
    wb_np = np.asarray(wb, np.float32)
    wbt = torch.as_tensor(wb_np, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    z = torch.as_tensor(raw * wb_np, device=device, dtype=torch.float32).permute(2, 0, 1)[None].contiguous()
    zin, clip = neutral_clip(z, wbt)
    s = (TARGET / median_luminance(zin, clip)).reshape(-1).float()
    _, _, white, a = forward(net, zin, clip, s, amp=amp, with_display=False)
    kap = KAPPA.to(device).view(1, 3, 1, 1)
    m24 = light_source_mask(zin, clip, ratio=4.0, dilate=DETAIL_MASK_DILATE, sigma=2.0)[0]
    a2 = dict(a)
    a2["g"] = 1 + (a["Tfull"] ** (-kap) - 1) * (1 - m24)
    hm, _ = light_source_mask(zin, clip, ratio=4.0, dilate=H_DILATE, sigma=2.0, wl=WL_NORM)
    var = known_variance(zin, s, noise_ab[0], noise_ab[1], WL_NORM)
    out = compose(a2, var, hm, WL_NORM)
    zo = out / s.view(-1, 1, 1, 1)
    zo = zo + white * (wbt - zo)
    return zo[0].permute(1, 2, 0).float().cpu().numpy() / wb_np
