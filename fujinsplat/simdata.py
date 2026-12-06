"""Simulated training pairs of one fold (the rooms other than the evaluated room drive the simulator).

A fold directory holds:
  pairs.npz      num (N,), clean (N, H, W, 3) uint8 display-encoded clean images, hazy (N, H, W, 3) uint8 display
                 images (only the validation pairs are read), sat_h / sat_c (N, H, W) bool saturation masks,
                 val (N,) bool validation flags (pairs are split by content)
  Q.npy          (N, H, W, 3) float16 hazy RAW in the units of the label (multiplied by kexp to get camera units)
  WK.npy         (N, 4) float32 white levels W_n (3) and exposure kexp per pair
  TL.npy         (N, H, W) float16 luminance transmission map
  T_labels.npy   (N, 2) float32; column 0 is the luminance transmission of the pair (label of t)
The simulated pairs are rendered by the light-aware simulator of Sec. 3.2 (to be released separately).

Training pairs are resampled (long side 520 x U(0.7, 1.3)), get a paired white-balance and exposure gain in RAW,
the signal-dependent noise of a random room, the neutral clip, a 256 x 256 crop and a random horizontal flip.
"""
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import TARGET, eotf, light_source_mask, median_luminance, neutral_clip, oetf
from .display import display_encoding, q8
from .noise import add_noise, training_noise, validation_noise

BASE_LONG = 520.0
MASK_DETAIL_TRAIN = dict(ratio=4.0, dilate=8, sigma=2.0)


def npz_arrays(path, keys):
    """{key: array} for members of an .npz; uncompressed members are memory-mapped."""
    out, todo = {}, []
    with zipfile.ZipFile(path) as zf:
        infos = {i.filename[:-4]: i for i in zf.infolist() if i.filename.endswith(".npy")}
    with open(path, "rb") as f:
        for k in keys:
            info = infos[k]
            if info.compress_type != zipfile.ZIP_STORED:
                todo.append(k)
                continue
            f.seek(info.header_offset)
            h = f.read(30)
            n_name, n_extra = struct.unpack("<HH", h[26:30])
            f.seek(info.header_offset + 30 + n_name + n_extra)
            ver = np.lib.format.read_magic(f)
            shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0)
                                     else np.lib.format.read_array_header_2_0(f))
            out[k] = np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=f.tell(), order="F" if fortran else "C")
    if todo:
        with np.load(path) as z:
            for k in todo:
                out[k] = z[k]
    return out


def to_device(a, n, device, chunk=100):
    first = torch.from_numpy(np.array(a[:min(n, chunk)]))
    out = torch.empty((n,) + tuple(first.shape[1:]), dtype=first.dtype, device=device)
    for s in range(0, n, chunk):
        out[s:s + chunk] = torch.from_numpy(np.array(a[s:min(n, s + chunk)])).to(device)
    return out


class SimFold:
    def __init__(self, fold_dir, fold, device, limit=0, noise=True):
        fold_dir = Path(fold_dir)
        self.fold = fold
        A = npz_arrays(fold_dir / "pairs.npz", ["num", "hazy", "clean", "sat_h", "sat_c", "val"])
        n = len(A["num"]) if not limit else min(limit, len(A["num"]))
        self.num = np.asarray(A["num"][:n]).tolist()
        assert self.num == list(range(n)), "pairs must be stored in order"
        self.c = to_device(A["clean"], n, device).permute(0, 3, 1, 2).contiguous()
        sh, sc = to_device(A["sat_h"], n, device), to_device(A["sat_c"], n, device)
        self.sat = (sh | sc)[:, None]
        del sh, sc
        v = np.asarray(A["val"][:n]).astype(bool)
        self.val = [i for i in range(n) if v[i]]
        self.train = [i for i in range(n) if not v[i]]
        self.n = n
        self.hval = {i: torch.from_numpy(np.array(A["hazy"][i])).to(device).permute(2, 0, 1)[None].contiguous()
                     for i in self.val}
        self.store_long = float(max(self.c.shape[2:]))
        Qm = np.load(fold_dir / "Q.npy", mmap_mode="r")
        self.Q = torch.empty((n, 3) + tuple(self.c.shape[2:]), dtype=torch.float16, device=device)
        for s0 in range(0, n, 50):
            self.Q[s0:s0 + 50] = torch.from_numpy(np.array(Qm[s0:min(n, s0 + 50)])).to(device).permute(0, 3, 1, 2)
        WK = np.load(fold_dir / "WK.npy")[:n]
        self.kexp = torch.tensor(WK[:, 3], dtype=torch.float32, device=device)
        self.Wk = torch.tensor(WK[:, :3] * WK[:, 3:4], dtype=torch.float32, device=device)
        self.noise_val = validation_noise(fold) if noise else None
        self.noise_train = training_noise(fold) if noise else None
        self.nrooms = sorted(self.noise_val) if noise else []
        self.nrng = np.random.RandomState(1234)      # noise rooms; separate from the batch RNG
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(1234)
        tm = np.load(fold_dir / "TL.npy", mmap_mode="r")
        self.lab_T = torch.empty((self.n, 1) + tuple(self.c.shape[-2:]), dtype=torch.float16, device=device)
        for i in range(0, self.n, 50):
            self.lab_T[i:i + 50, 0] = torch.from_numpy(np.array(tm[i:min(self.n, i + 50)])).to(device)
        self.scalar = torch.tensor(np.load(fold_dir / "T_labels.npy")[:self.n], device=device, dtype=torch.float32)

    # ----------------------------------------------------------------------------------------- helpers
    def raw_store(self, i):
        """Stored 8-bit clean -> RAW (x kexp); stored-white pixels -> neutral white."""
        C = display_encoding(self.c.device)
        v = self.c[i:i + 1].float() / 255
        z = C.from8(v)
        wk = self.Wk[i].view(1, 3, 1, 1)
        sat = v.amax(1, keepdim=True) >= 0.999
        return torch.where(sat, wk.amin(1, keepdim=True).expand_as(z), z)

    def _f(self, long_side):
        H0, W0 = self.c.shape[2:]
        long_side = max(long_side, 260.0 * max(H0, W0) / min(H0, W0))
        return long_side / self.store_long

    def rs(self, x, f):
        return F.interpolate(x, scale_factor=f, mode="bilinear", antialias=True, align_corners=False)

    def smoke_in(self, i, f, gv, noise, noise_table, gen=None, room=None):
        """Hazy RAW input at scale f, times the paired gain gv, plus noise, neutral-clipped -> (z, clip)."""
        zh = self.rs(self.Q[i:i + 1].float() * self.kexp[i], f) * gv
        wk = self.Wk[i].view(1, 3, 1, 1)
        if noise and noise_table is not None:
            room = room or self.nrooms[self.nrng.randint(len(self.nrooms))]
            a, b = noise_table[room]
            zh = add_noise(zh, float(self.Wk[i, 1]), a, b, gen or self.gen)
        return neutral_clip(zh, wk)

    def protect_labels(self, z, clip, i, f):
        tl = self.rs(self.lab_T[i:i + 1].float(), f)
        protect, _ = light_source_mask(z, clip, **MASK_DETAIL_TRAIN)
        return tl, torch.cat([self.scalar[i, 0].expand_as(tl), protect], 1)

    # ----------------------------------------------------------------------------------------- pairs
    def pair(self, i, long_side, gain, noise=True):
        """Training pair: (z, clip, s, target, loss mask, (T map, [T label, m_8]))."""
        f = self._f(long_side)
        C = display_encoding(self.c.device)
        gv = torch.as_tensor(gain, dtype=torch.float32, device=self.c.device).view(1, 3, 1, 1)
        z, clip = self.smoke_in(i, f, gv, noise, self.noise_train)
        zc = self.rs(self.raw_store(i), f)
        sm = F.interpolate(self.sat[i:i + 1].float(), size=z.shape[2:], mode="bilinear", antialias=True,
                           align_corners=False) > 1e-3
        vc = q8(C.to8(zc * gv, self.Wk[i].view(1, 3, 1, 1)))
        m = ~(sm | clip | (vc.amax(1, keepdim=True) >= 0.999))
        s = TARGET / median_luminance(z, clip)
        return z, clip, s, vc, m, self.protect_labels(z, clip, i, f)

    def val_pair(self, i, noise=True):
        """Validation pair at long side 520 with a fixed noise draw per pair."""
        f = self._f(BASE_LONG)
        g = torch.Generator(device=self.c.device)
        g.manual_seed(10_000 + int(self.num[i]))
        room = self.nrooms[int(self.num[i]) % len(self.nrooms)] if self.nrooms else None
        z, clip = self.smoke_in(i, f, torch.ones((1, 3, 1, 1), device=self.c.device), noise, self.noise_val,
                                gen=g, room=room)
        vh = self.rs(self.hval[i].float() / 255, f)
        vc = self.rs(self.c[i:i + 1].float() / 255, f)
        sm = F.interpolate(self.sat[i:i + 1].float(), size=vh.shape[2:], mode="bilinear", antialias=True,
                           align_corners=False) > 1e-3
        lh, lc = eotf(vh.clamp(0, 1)), eotf(vc.clamp(0, 1))
        cl = (lh.amax(1, keepdim=True) >= 0.999) | (lc.amax(1, keepdim=True) >= 0.999)
        vc = oetf(lc.clamp(0, 1))
        m = ~(sm | cl)
        s = TARGET / median_luminance(z, clip)
        return z, clip, s, vc, m, self.protect_labels(z, clip, i, self._f(BASE_LONG))


def batch(S, bs, rng, cs=256):
    """bs random training pairs with random scale, gains, crop and flip (numpy RandomState rng)."""
    Z, CL, SS, VC, M, TL_, AL_ = [], [], [], [], [], [], []
    for _ in range(bs):
        i = S.train[rng.randint(len(S.train))]
        long_side = BASE_LONG * rng.uniform(0.7, 1.3)
        gain = np.exp(rng.uniform(math.log(0.85), math.log(1.15), 3)) * 2.0 ** rng.uniform(-0.5, 0.5)
        z, clip, s, vc, m, lab = S.pair(i, long_side, gain)
        hh, ww = z.shape[2:]
        y0, x0 = rng.randint(0, hh - cs + 1), rng.randint(0, ww - cs + 1)
        items = [t[..., y0:y0 + cs, x0:x0 + cs] for t in (z, clip, vc, m, lab[0], lab[1])]
        if rng.rand() < 0.5:
            items = [t.flip(-1) for t in items]
        Z.append(items[0]); CL.append(items[1]); VC.append(items[2]); M.append(items[3]); SS.append(s)
        TL_.append(items[4]); AL_.append(items[5])
    return torch.cat(Z), torch.cat(CL), torch.cat(SS), torch.cat(VC), torch.cat(M), torch.cat(TL_), torch.cat(AL_)
