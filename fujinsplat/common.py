"""Conventions of the linear RAW domain shared by training, correction and evaluation.

A RAW view z is white-balanced camera RGB with the green white level at 1. Pixels with a channel at or above
0.97 of its white level count as clipped and are set to a neutral white. The view is scaled by s so that the
median luminance of its unclipped pixels is 0.18; the network sees this view through the power curve
(max(x, 0) / 4)^(1/2.2), and the operator acts on the linear values.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

# Camera of RealX3D (Sony ILCE-7M4): camera-to-linear-sRGB matrix of the white-balanced camera RGB,
# computed from the ARW metadata as in dcraw (rows of cam_rgb normalised to one, then inverted).
RGB_CAM = np.array([[1.636061730609405, -0.4486187263820162, -0.18744300422738874],
                    [-0.11516476235011792, 1.4889707796827172, -0.373806017332599],
                    [-0.00474022811008527, -0.3236012474432399, 1.3283414755533252]], dtype=np.float64)
REC709 = np.array([0.2126, 0.7152, 0.0722])

# Luminance weights of the white-balanced camera RGB (Rec. 709 luminance of RGB_CAM z).
WL = torch.tensor(RGB_CAM.T @ REC709, dtype=torch.float32)
# The same weights normalised to sum one, as a float32 array (used by the correction of real views).
WL_NORM = np.array(WL, np.float32)
WL_NORM = WL_NORM / WL_NORM.sum()

TARGET = 0.18      # median luminance of the normalised view
HEAD = 4.0         # input encoding (max(x, 0) / HEAD)^(1/2.2)
CLIP_LEVEL = 0.97  # a channel at or above this fraction of its white level counts as clipped


def default_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------------------ image helpers
def gauss_blur(y, sigma):
    """Separable Gaussian blur of a (B, 1, H, W) tensor with reflect padding (radius ceil(3 sigma))."""
    r = int(math.ceil(3 * sigma))
    xs = torch.arange(-r, r + 1, device=y.device, dtype=y.dtype)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y


def gauss(x, sigma):
    """gauss_blur applied to every channel of a (B, C, H, W) tensor."""
    b, c, h, w = x.shape
    return gauss_blur(x.reshape(b * c, 1, h, w), sigma).reshape(b, c, h, w)


def pad32(x):
    """Reflect-pad the bottom and right edges to a multiple of 32. Returns (padded, h, w)."""
    h, w = x.shape[2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    return F.pad(x, (0, pw, 0, ph), "reflect"), h, w


def pad32_mask(c):
    """pad32 for a boolean mask."""
    h, w = c.shape[2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    return F.pad(c.float(), (0, pw, 0, ph), "reflect") > 0.5 if (ph or pw) else c


def eotf(v):
    """sRGB decoding."""
    return torch.where(v <= 0.04045, v / 12.92, ((v.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def oetf(x):
    """sRGB encoding."""
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0031308).pow(1 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------ RAW domain
def neutral_clip(z, white):
    """z (B, 3, H, W), white (B, 3, 1, 1) -> (z with clipped pixels set to min_c(white), clip mask (B, 1, H, W))."""
    clip = (z >= CLIP_LEVEL * white).any(1, keepdim=True)
    return torch.where(clip, white.amin(1, keepdim=True).expand_as(z), z), clip


def median_luminance(z, clip, wl=None):
    """Median luminance z . wl over the unclipped pixels of each image (all pixels if every pixel is clipped)."""
    wl = (WL if wl is None else wl).to(z.device).view(1, 3, 1, 1)
    Y = (z * wl).sum(1, keepdim=True)
    Yf = Y.flatten(1).masked_fill(clip.flatten(1), float("nan"))
    m = torch.nanmedian(Yf, 1).values
    return torch.where(torch.isfinite(m), m, Y.flatten(1).median(1).values).clamp_min(1e-8)


def encode(x):
    """Input encoding of the network: (max(x, 0) / 4)^(1/2.2), applied to the normalised view."""
    return (x.clamp_min(0) / HEAD).pow(1 / 2.2)


def soft_white(clip):
    """Transition to white around clipped pixels: blur(dilate(clip, 2 px), 1 px), at least the mask itself."""
    c = clip.float()
    m = gauss_blur(F.max_pool2d(c, 5, 1, 2), 1.0).clamp(0, 1)
    return torch.maximum(m, c)


def lum(x, wl=WL):
    """Luminance with the weights normalised to sum one."""
    wl = torch.as_tensor(wl, device=x.device, dtype=x.dtype)
    wl = wl / wl.sum()
    return (x * wl.view(1, 3, 1, 1)).sum(1, keepdim=True)


def light_source_mask(z, clip, ratio=4.0, dilate=4, sigma=2.0, wl=WL):
    """Mask m_r around light sources: clipped pixels and pixels brighter than `ratio` times the median luminance,
    dilated by `dilate` pixels and blurred with a Gaussian of `sigma` pixels; the original pixels stay at one.
    Returns (soft mask, core)."""
    wl = torch.as_tensor(wl, device=z.device, dtype=z.dtype)
    Y = lum(z, wl)
    med = median_luminance(z, clip, wl).view(-1, 1, 1, 1)
    core = clip | (Y > ratio * med)
    hard = F.max_pool2d(core.float(), 2 * dilate + 1, 1, dilate)
    smooth = gauss_blur(hard, sigma).clamp(0, 1)
    return torch.maximum(smooth, core.float()), core
