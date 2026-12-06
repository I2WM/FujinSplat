"""PSNR, SSIM and LPIPS on 8-bit images (supplementary material, evaluation protocol).

PSNR and SSIM are computed on the 8-bit images divided by 255 with a data range of 1; SSIM uses scikit-image
with its default 7 x 7 uniform window, averaged over the three channels. LPIPS uses VGG features on images
scaled to [-1, 1].
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

_LPIPS = {}


def lpips_model(device="cpu"):
    key = str(device)
    if key not in _LPIPS:
        import lpips
        _LPIPS[key] = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    return _LPIPS[key]


def scores(pred8, tgt8, device="cpu"):
    """pred8, tgt8: (H, W, 3) uint8."""
    a, b = pred8.astype(np.float32) / 255., tgt8.astype(np.float32) / 255.
    t = lambda x: torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None].to(device) / 127.5 - 1  # noqa: E731
    with torch.no_grad():
        lp = float(lpips_model(device)(t(pred8), t(tgt8)).item())
    return dict(psnr=float(peak_signal_noise_ratio(b, a, data_range=1.0)),
                ssim=float(structural_similarity(b, a, channel_axis=2, data_range=1.0)),
                lpips=lp)
