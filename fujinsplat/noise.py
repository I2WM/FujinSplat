"""Sensor noise of the RAW captures.

The noise of the white-balanced view is var_c = a_c z_c + b_c (green white level 1), fitted per room and channel
on the hazy RAW captures of that room (assets/noise_fits.json). Training adds this noise to the simulated inputs,
drawn from a random room among the rooms other than the evaluated one; the correction uses, as the camera's known
noise, the median of the fits over these rooms. Both are scaled by the same factor.
"""
import json
from pathlib import Path

import numpy as np
import torch

ASSET = Path(__file__).resolve().parent / "assets" / "noise_fits.json"
ROOMS = ["Akikaze", "Futaba", "Hinoki", "Koharu", "Midori", "Natsume", "Shirohana", "Tsubaki"]
NOISE_STD_SCALE = 0.6824575330486532


def load_fits(path=ASSET):
    return json.loads(Path(path).read_text())["fits"]


def training_noise(fold, fits=None):
    """{room: (a, b)} of the rooms other than `fold`, scaled for training."""
    fits = fits or load_fits()
    rooms = [r for r in ROOMS if r != fold]
    raw = {r: (np.array([fits[r][str(c)]["a"] for c in range(3)]), np.array([fits[r][str(c)]["b"] for c in range(3)]))
           for r in rooms}
    return {r: (a * NOISE_STD_SCALE ** 2, b * NOISE_STD_SCALE ** 2) for r, (a, b) in raw.items()}


def validation_noise(fold, fits=None):
    """{room: (a, b)} of the rooms other than `fold`, as fitted (the fixed noise of the validation pairs)."""
    fits = fits or load_fits()
    rooms = [r for r in ROOMS if r != fold]
    return {r: (np.array([fits[r][str(c)]["a"] for c in range(3)]), np.array([fits[r][str(c)]["b"] for c in range(3)]))
            for r in rooms}


def known_noise(fold, fits=None):
    """Known camera noise for the correction of `fold`: medians over the other rooms, scaled like training."""
    fits = fits or load_fits()
    rooms = [r for r in fits if r != fold]
    s2 = 0.682457533 ** 2
    return (np.array([np.median([fits[r][str(c)]["a"] for r in rooms]) for c in range(3)]) * s2,
            np.array([np.median([fits[r][str(c)]["b"] for r in rooms]) for c in range(3)]) * s2)


def add_noise(z, white_g, a, b, gen):
    """z (1, 3, H, W) RAW with green white level white_g; var = a u + b in units u = z / white_g."""
    u = z / white_g
    var = (torch.as_tensor(a, dtype=z.dtype, device=z.device).view(1, 3, 1, 1) * u.clamp_min(0)
           + torch.as_tensor(b, dtype=z.dtype, device=z.device).view(1, 3, 1, 1))
    nz = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
    return (u + var.sqrt() * nz) * white_g
