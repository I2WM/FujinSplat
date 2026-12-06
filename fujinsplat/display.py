"""Display encoding Gamma of the simulated pairs.

The simulated clean targets are stored as 8-bit display images. Gamma maps linear camera RAW to this display
encoding: a camera colour conversion, a per-channel spline curve, and a highlight shoulder above 0.9. The image
term of the training loss compares Gamma(J_hat) with the stored target; from8 inverts Gamma for the gain labels.
"""
from pathlib import Path

import numpy as np
import torch

ASSET = Path(__file__).resolve().parent / "assets" / "display_encoding.npz"
VK = 0.90      # start of the highlight shoulder
VCAP = 0.998   # 8-bit values are capped here before from8


class DisplayEncoding:
    def __init__(self, device, path=ASSET):
        zz = np.load(path)
        self.kv = torch.tensor(zz["kv"], dtype=torch.float32, device=device)   # (3, 25) spline knots
        M = torch.tensor(zz["M"], dtype=torch.float64)
        self.M = M.float().to(device)
        self.Mi = torch.linalg.inv(M).float().to(device)

    def from8(self, v):
        """Display values in [0, 1] -> linear camera RAW (inverse shoulder, spline, colour conversion)."""
        w = torch.where(v > VK, VK - (1 - VK) * torch.log((1 - (v - VK) / (1 - VK)).clamp_min(1e-6)), v)
        t = w * 24
        i0 = t.floor().clamp(0, 23).long()
        fr = t - i0
        u = torch.empty_like(v)
        for c in range(3):
            k = self.kv[c]
            ii = i0[:, c]
            u[:, c] = k[ii] + fr[:, c] * (k[ii + 1] - k[ii])
        return torch.einsum("bjhw,ij->bihw", u, self.M)

    def disp(self, z):
        """Linear camera RAW -> display values in [0, 1]; differentiable."""
        u = torch.einsum("bjhw,ij->bihw", z, self.Mi)
        out = []
        for c in range(3):
            k = self.kv[c]
            uc = u[:, c].contiguous()
            i = (torch.searchsorted(k, uc.detach()).clamp(1, 24) - 1)
            vc = (i.to(uc.dtype) + (uc - k[i]) / (k[i + 1] - k[i])) / 24
            vc = torch.where(uc <= k[0], torch.zeros_like(vc), vc)
            tt = ((vc - VK) / (1 - VK)).clamp_min(0)
            out.append(torch.where(vc > VK, VK + (1 - VK) * (1 - torch.exp(-tt)), vc))
        return torch.stack(out, 1).clamp(0, 1)

    def to8(self, z, white):
        """Storage of a RAW image: neutral clip at 0.97 of `white` (B, 3, 1, 1), then disp; clipped pixels -> 1."""
        clipped = (z >= 0.97 * white).any(1, keepdim=True)
        v = self.disp(torch.where(clipped, white.amin(1, keepdim=True).expand_as(z), z))
        return torch.where(clipped, torch.ones_like(v), v)


def q8(v):
    """Round to 8-bit levels."""
    return torch.round(v.clamp(0, 1) * 255) / 255


_CACHE = {}


def display_encoding(device):
    key = str(device)
    if key not in _CACHE:
        _CACHE[key] = DisplayEncoding(device)
    return _CACHE[key]
