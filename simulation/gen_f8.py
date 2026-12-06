"""Generate light-aware synthetic smoke pairs in camera RAW."""

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--picks", default="res/picks.json")
ap.add_argument("--out", default="cache/proto_v3")
ap.add_argument("--halo_win", default="0.06,0.045,0.12")       # glow omega for sigma 2 / 6 / 20 px (295-px scale) around windows / big bright areas
ap.add_argument("--halo_lamp", default="0.0018,0.0006,0.00013")  # ... around lamps
ap.add_argument("--halo_spec", default="0.020,0.006,0.0015")   # ... around surface highlights (calibrated on the AMAP pixel profiles, R5DESIGN)
ap.add_argument("--taucal", type=float, default=1.2)            # tau0 = bank tau x taucal: the AMAP window regression returns ~0.84 x tau0 on the sim
ap.add_argument("--bxk", type=float, default=0.6)               # generation |b_x| / measured |b_x| (the source kernels add their own left-right tilt)
ap.add_argument("--fwin", type=float, default=1.0)
ap.add_argument("--srk", type=float, default=1.0)               # scale on the path-length spread (diagnostic: 0 = no depth term in T)
ap.add_argument("--tausm", type=float, default=0.0)             # Gaussian smoothing (px, 295 scale) of the depth term of log tau (0 = sharp)
ap.add_argument("--blobk", type=float, default=0.30)            # generation sd / measured sd for the 16-64 px blobs (v1 0.45)
ap.add_argument("--slowk", type=float, default=0.40)            # same for the >= 64 px slow residual
ap.add_argument("--pullk", type=float, default=1.25)            # generation pull / measured pull
ap.add_argument("--only", default="")
# ---- R5TUNE
ap.add_argument("--prior_lo", type=float, default=1 / 16)       # room-brightness prior lower end (v1 1/32); tentative default
ap.add_argument("--neutral_frac", type=float, default=0.15)     # share of near-neutral kappa (v1 0.25); tentative default
ap.add_argument("--kresp_sd", type=float, default=0.25)         # log sd of the per-scene source-kernel strength k_resp (v1 0.25)
ap.add_argument("--kresp_med", type=float, default=0.85)        # its median (v1 0.85)
ap.add_argument("--tau_noise", type=float, default=0.08)        # sd of the smooth log tau noise (v1 0.08)
ap.add_argument("--lamp_mode", default="split")                 # 'sum' = v1; 'cap' = per blob, capped, q-norm over all scales; 'split' = near q-norm + far sum
ap.add_argument("--lamp_ecap", type=float, default=889.0)       # per-blob lamp energy cap (sum Y/median, <= 17.5 per px, 295 x 446): real p90
ap.add_argument("--lamp_q", type=float, default=2.0)            # q-norm over the lamp blobs (1 = sum, inf = max)
ap.add_argument("--lamp_gain", type=float, default=1.0)         # factor on the lamp kernel weights
ap.add_argument("--col_cap", type=int, default=1)
ap.add_argument("--col_locus", type=int, default=1)             # eps in the light-locus coordinates (v1: independent per channel)
ap.add_argument("--win_floor", type=int, default=1)
ap.add_argument("--shoulder", type=int, default=1)
ap.add_argument("--shoulder_vk", type=float, default=0.90)
ap.add_argument("--gwin_hi", type=float, default=1.0)          # HDR gain of source-clipped window pixels ~ log-uniform(1, gwin_hi) x Wn (v1: 2)
ap.add_argument("--halo_s_win", default="2,6,20")              # glow sigmas (px, 295 scale) per class; v1 2,6,20 for all classes
ap.add_argument("--halo_s_lamp", default="2,6,20")
ap.add_argument("--halo_s_spec", default="2,6,20")
ap.add_argument("--tau0_cap", type=float, default=-1.0)         # cap on tau0: -1 = the fold bank's largest measured tau (real max), 0 = none (v1)
ap.add_argument("--lamp_gnear", type=float, default=1.0)        # lamp_mode split: gain of the near part (AMAP sigma-8 weight), per blob, q-norm
ap.add_argument("--lamp_gfar", type=float, default=1.0)         # ... gain of the sigma-32/64 (far) part, summed over blobs
ap.add_argument("--lamp_snear", type=float, default=4.0)        # ... sigma (px, 295 scale) of the near part; < 8 is computed at full analysis resolution
ap.add_argument("--lamp_etot", type=float, default=2197.0)      # ... per-image cap on the summed (blob-capped) lamp energy of the far part (real p90)
ap.add_argument("--win_glow_on", type=float, default=0.3)       # factor of the window glow on the window pixels themselves (v1 0.5)
ap.add_argument("--subst", default="")                          # 'k:set:name' replace the content of pick k (e.g. 22) for a side check
# ---- R5V3
ap.add_argument("--t_mode", default="view")                     # 'view' = v3 (tau0 solved for a real view's whole-image T); 'tau' = v2
ap.add_argument("--t_key", default="T_lvl")                     # bank key of the real whole-image T (T_lvl = COLORRESP lvl Tlum)
ap.add_argument("--lr_fixed", type=float, default=0.0)          # > 0: light ratio fixed at this value (draws still consumed); 0 = drawn (v3)
ap.add_argument("--kresp_off", type=int, default=0)             # 1: no light-source kernel in the shape of A (k_resp = 0; draw consumed)
ap.add_argument("--t_flat", type=int, default=0)                # diagnostic: 1 = T constant over the image (no path / vertical / noise term)
ap.add_argument("--exp_from", default="")                       # diagnostic: take the exposure view of pair k from <dir>/pair_k.json (e.g.
                                                                 # cache/proto_v2) instead of re-picking it (the draw is still consumed)
ap.add_argument("--jpg_target", type=float, default=0.0)        # diagnostic: > 0 forces the smoke JPG median target (exposure view kept)
# ---- R5FOLD
ap.add_argument("--mode", default="proto")                      # proto | fold
ap.add_argument("--fold", default="Hinoki")
ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--exp_mode", default="indep")                  # indep (ruling 1) | near (v2 / v3)
ap.add_argument("--vd_cap", type=float, default=30.0)           # ruling 2: max generation-side veil / direct at the median pixel (0 = off)
ap.add_argument("--bank", default="res/real_bank.json")         # 8-room kernel (see doc)
ap.add_argument("--sampler", default="")                        # '' = replay for proto, clean for fold
ap.add_argument("--shard", default="0/1")
ap.add_argument("--klist", default="")                          # fold mode: only these pair indices (comma list), still resumable
ap.add_argument("--clip_refine", type=int, default=0)           # 1 = re-expose on the final pass when the stored JPG clips > 1 % (tested,
                                                                 # not used: the extreme pairs only fall to the 0.55 median floor, see report)
ap.add_argument("--drop", default="hdri_georgentor_y045_p+00,hdri_short_tunnel_y045_p+00")   # ruling 9
# ---- SIMTIED
ap.add_argument("--lr_rule", default="tied")                    # tied: A0 = w <L> (new); r5: A0 = LR E95 (reproduces r5)
ap.add_argument("--w_sd", type=float, default=0.35)             # sd of log2 w (EV), the 7 non-Hinoki rooms (LINK1_SCENE.txt)
ap.add_argument("--w_lim", type=float, default=1.0)             # truncation |log2 w| <= w_lim (redraw)
ap.add_argument("--glow", type=int, default=0)                  # 0: no glow term H (new); 1: r5 glow
ap.add_argument("--L_pass", default="pass1")                   # pass1: <L> of the pass-1 render, kept for pass 2 (see render); final: literal
ap.add_argument("--wn_from", default="")                        # diagnostic only: use the final Wn / kexp of the pairs in this data dir
ap.add_argument("--claim", default="")                          # fold mode: claim dir for work sharing (O_EXCL claim files)
ap.add_argument("--wprior", default=str(Path(__file__).with_name("wprior8.json")))   # [FOLD8] per-fold m / s / lim
a_ = ap.parse_args()

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

try:
    import am_lib as A
    import conv_srgb as CS
except ModuleNotFoundError as exc:
    if exc.name not in {"am_lib", "conv_srgb"}:
        raise
    ap.error(f"the original simulator helper {exc.name!r} is required (see the README)")

torch.set_grad_enabled(False)
torch.set_num_threads(2)

assert a_.lr_rule in ("tied", "r5") and a_.L_pass in ("pass1", "final"), (a_.lr_rule, a_.L_pass)
W_M = 0.0                                                        # [FOLD8] per-fold prior of log2 w (fold mode); proto keeps 0 / w_sd / w_lim
if a_.mode == "fold" and a_.wprior:
    _wp = json.loads(Path(a_.wprior).read_text())["folds"][a_.fold]
    W_M, a_.w_sd, a_.w_lim = float(_wp["m"]), float(_wp["s"]), float(_wp["lim"])
    a_.w_m = W_M
if not a_.glow:                                                  # [SIMTIED] H = 0: every glow weight 0 (render skips wk <= 0)
    a_.halo_win = a_.halo_lamp = a_.halo_spec = "0,0,0"
if not a_.sampler:
    a_.sampler = "replay" if a_.mode == "proto" else "clean"
assert a_.mode in ("proto", "fold") and a_.exp_mode in ("indep", "near") and a_.sampler in ("replay", "clean")
SEEDP = [2026, 11, 10] if a_.mode == "proto" else [2026, 11, 10, 7]   # proto = the v1-v3 seeds; fold = a separate family
assert a_.t_mode in ("view", "tau"), a_.t_mode
R5 = A.RUNS / "20261110_sim_r5_design"
assert Path(a_.out).is_absolute(), "[SIMTIED] --out must be absolute (never write into the r5 run)"
assert not str(Path(a_.out).resolve()).startswith(str(R5)), "[SIMTIED] refusing to write into the r5 run"
OUTD = Path(a_.out)
OUTD.mkdir(parents=True, exist_ok=True)
MID = 0.18
HALO_WC = {1: [float(x) for x in a_.halo_win.split(",")], 2: [float(x) for x in a_.halo_lamp.split(",")], 3: [float(x) for x in a_.halo_spec.split(",")]}
HALO_SC = {1: [float(x) for x in a_.halo_s_win.split(",")], 2: [float(x) for x in a_.halo_s_lamp.split(",")], 3: [float(x) for x in a_.halo_s_spec.split(",")]}
for _c in (1, 2, 3):
    assert len(HALO_SC[_c]) == len(HALO_WC[_c]), "glow weights and sigmas must have the same length"
LO_H, LO_W = 295, 446
H_, W_ = 450, 680
SS = W_ / LO_W                                                   # 1.525
cam, WB = A.cam_wb()
cam, WB = cam.float(), WB.float()
wl = (cam.T @ A.LUMA.float())
BANK = json.loads((R5 / a_.bank).read_text())                  # [R5FOLD] default res/real_bank.json (8-room kernel)
ROWS = BANK["rows"]
W_COMB = np.array(BANK["w_comb"]); COLS = BANK["cols"]
VIEWS = A.views()
VIDX = {(s, st): i for i, (s, st) in enumerate(VIEWS)}
GAINS = A.jpg_gains()
CV = CS.InvConv(torch.device("cpu"))
REAL_MED = CS.real_jpg_medians()                                 # real smoke camera-JPG medians (195 views, VIEWS order)
U = A.U
SC = A.SC
KRATIO_RX = np.array([1.0, 1.236, 1.52])
LD_R4 = np.load(A.R4 / "cache/ldep680_r4.npz")
LD_NEW = np.load(R5 / "cache/ldep_new.npz") if (R5 / "cache/ldep_new.npz").exists() else None
MY8 = A.RUNS / "20261113_fold8_real"   # [FOLD8]
LD_F8 = np.load(MY8 / "cache/ldep680_f8.npz")
SETS = {"r4pool": A.R4 / "cache/content680_r4", "new680": A.R4 / "cache/new680", "hdri": R5 / "cache/hdri680", "f8new": MY8 / "cache/content680_f8"}
_cache = {}


def content(setn, name):
    if setn not in _cache:
        d = SETS[setn]
        MT = json.loads((d / "meta680.json").read_text())["items"]
        _cache[setn] = (np.load(d / "z680.npy", mmap_mode="r"), np.load(d / "clip680.npy", mmap_mode="r"), {m["name"]: k for k, m in enumerate(MT)})
    Z, C, idx = _cache[setn]
    k = idx[name]
    z = torch.from_numpy(np.array(Z[k], np.float32))
    m0 = torch.from_numpy(np.array(C[k], bool))
    if name in LD_R4.files:
        ld = torch.from_numpy(LD_R4[name].astype(np.float32))
    elif LD_NEW is not None and name in LD_NEW.files:
        ld = torch.from_numpy(LD_NEW[name].astype(np.float32))
    else:                                                        # [FOLD8] new contents of the 8-fold pools
        ld = torch.from_numpy(LD_F8[name].astype(np.float32))
    return z, m0, ld


def area(x, h, w):
    return A.area(x.double(), h, w).float()


def up(x, h=H_, w=W_):
    """(h,w) or (h,w,C) -> bilinear"""
    if x.dim() == 2:
        return F.interpolate(x[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return F.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def plane_slope(m, H, W):
    yy = (np.arange(H) + 0.5) / H - 0.5
    xx = (np.arange(W) + 0.5) / W - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    Z = np.c_[np.ones(H * W), Y.ravel(), X.ravel()]
    return np.linalg.lstsq(Z, m.ravel(), rcond=None)[0]


def noise_field(rng, H, W, kind, sd):
    n = rng.standard_normal((H, W))
    if kind == "blob":
        f = ndimage.gaussian_filter(n, 12.0, mode="reflect") - ndimage.gaussian_filter(n, 32.0, mode="reflect")   # 6.8 px gave a cauliflower texture
    elif kind == "slow":
        f = ndimage.gaussian_filter(n, 40.0, mode="reflect")
    else:  # tau noise
        f = ndimage.gaussian_filter(n, 32.0, mode="reflect")
    f = f - f.mean()
    return torch.from_numpy((f / max(f.std(), 1e-12) * sd).astype(np.float32))


def bank_for(fold):
    return [r for r in ROWS if r["scene"] != fold]


def color_fit(fold, slope=0.45):
    b = bank_for(fold)
    ach = np.array([r["achr"] for r in b], float); gw = np.array([r["gw"] for r in b], float)
    ok = np.isfinite(ach).all(1) & np.isfinite(gw).all(1)
    a = np.median(ach[ok] - slope * gw[ok], 0)
    res = ach[ok] - (a + slope * gw[ok])
    return a, res.std(0)


def color_locus(fold, slope=0.45):
    """[4] the real 'light locus' of the fold's bank: principal axis of the view A chroma (u1, warm +), perpendicular tint (u2, magenta +),
    residual sd of A = a + slope gw along each axis, and the caps (bank quantiles of u1 / u2)."""
    b = bank_for(fold)
    ach = np.array([r["achr"] for r in b], float); gw = np.array([r["gw"] for r in b], float)
    ok = np.isfinite(ach).all(1) & np.isfinite(gw).all(1)
    ach, gw = ach[ok], gw[ok]
    mu = np.median(ach, 0)
    ev, evec = np.linalg.eigh(np.cov((ach - mu).T))
    ax1 = evec[:, 1] * (1.0 if evec[0, 1] > 0 else -1.0)
    ax2 = np.array([-ax1[1], ax1[0]])
    if ax2[1] < 0:
        ax2 = -ax2
    a = np.median(ach - slope * gw, 0)
    res = ach - (a + slope * gw)
    u1, u2 = (ach - mu) @ ax1, (ach - mu) @ ax2
    q = lambda x, p: float(np.quantile(x, p))  # noqa: E731
    return {"mu": mu.tolist(), "ax1": ax1.tolist(), "ax2": ax2.tolist(), "sd_u1": float((res @ ax1).std()), "sd_u2": float((res @ ax2).std()),
            "cap_g": [q(u1, 0.05), q(u1, 0.95), q(u2, 0.05), q(u2, 0.95)], "cap_p": [q(u1, 0.025), q(u1, 0.975), q(u2, 0.025), q(u2, 0.975)]}


def softclip(x, lo, hi, m=0.015):
    """C1 soft clip of x into (lo, hi): identity inside [lo + m, hi - m], exponential approach to the bound outside"""
    x = np.asarray(x, float)
    m = min(m, 0.25 * (hi - lo))
    a, b = lo + m, hi - m
    y = np.where(x > b, hi - m * np.exp(-(x - b) / m), x)
    y = np.where(x < a, lo + m * np.exp((x - a) / m), y)
    return y


def cap_chroma(ch, loc, which):
    """ch (..., 2) log chroma (R/G, B/G) -> soft-capped in the locus coordinates"""
    mu, ax1, ax2 = np.array(loc["mu"]), np.array(loc["ax1"]), np.array(loc["ax2"])
    c = loc["cap_g"] if which == "global" else loc["cap_p"]
    d = np.asarray(ch, float) - mu
    u1, u2 = d @ ax1, d @ ax2
    u1, u2 = softclip(u1, c[0], c[1]), softclip(u2, c[2], c[3])
    return mu + u1[..., None] * ax1 + u2[..., None] * ax2


def win_bank(b, rng):
    """mean window luminance / clean median of a random bank view that has a window class (AMAP src['window'] E / area)"""
    vals = [r["E_window"] / r["area_window"] for r in b if r["area_window"] > 0]
    return float(vals[int(rng.integers(len(vals)))])


def sample(rng, fold, group, k):
    """scene draws (all distributions from the 7 bank rooms or fixed a-priori; nothing from the held-out room).
    v2: replays v1's draws in v1's order (same seed), maps them to the R5TUNE defaults; extra draws from a child stream."""
    rx = np.random.default_rng(SEEDP + [k, 77])                 # child stream for draws that v1 did not make
    b = bank_for(fold)
    pick = lambda key: float(b[int(rng.integers(len(b)))][key])   # noqa: E731
    lrb = BANK["lr_room_brightness"]["loro"][fold]
    lo1, hi_ = math.log(1 / 32), math.log(8)                     # v1 prior (only to replay v1's stream)
    lo2 = math.log(a_.prior_lo)                                  # a-priori room-brightness prior (fixed for all folds); tentative 1/16
    if group == "dark":
        r1, r2 = (lo1, math.log(1 / 4)), (lo2, math.log(1 / 4))
    elif group == "white":
        r1, r2 = (0.0, hi_), (0.0, hi_)
    else:
        r1, r2 = (lo1, hi_), (lo2, hi_)
    u = rng.random()                                             # = v1's rng.uniform(lo, hi) draw (same consumption)
    logB_v1 = r1[0] + u * (r1[1] - r1[0])
    logB = r2[0] + u * (r2[1] - r2[0])
    n1 = n2 = 0.0
    redraw = 0
    if a_.sampler == "clean":                                    # [R5FOLD] plain truncated draw (redraw the noise until LR in [0.35, 6])
        for redraw in range(1000):
            n1 = rng.standard_normal(); n2 = rng.standard_normal()
            logLR = lrb["intercept"] + lrb["slope"] * logB + lrb["res_sd"] * n1 + 0.21 * n2
            if math.log(0.35) <= logLR <= math.log(6.0):
                break
    else:
        for _ in range(200):                                     # v1's truncated redraw loop, replayed with v1's logB
            n1 = rng.standard_normal(); n2 = rng.standard_normal()
            lv1 = lrb["intercept"] + lrb["slope"] * logB_v1 + lrb["res_sd"] * n1 + 0.21 * n2
            if math.log(0.35) <= lv1 <= math.log(6.0):
                break
        logLR = lrb["intercept"] + lrb["slope"] * logB + lrb["res_sd"] * n1 + 0.21 * n2
        while not (math.log(0.35) <= logLR <= math.log(6.0)) and redraw < 200:
            logLR = lrb["intercept"] + lrb["slope"] * logB + lrb["res_sd"] * rx.standard_normal() + 0.21 * rx.standard_normal()
            redraw += 1
    LR = float(np.clip(math.exp(logLR), 0.35, 6.0))
    LR_drawn = LR
    if a_.lr_fixed > 0:                                          # [R5V3] light-ratio switch for the before / after figure
        LR = float(a_.lr_fixed)
    bv = b[int(rng.integers(len(b)))]
    tau0 = float(bv["tau"] * a_.taucal * math.exp(0.10 * rng.standard_normal()))
    tau0_cap = max(r_["tau"] for r_ in b) if a_.tau0_cap < 0 else a_.tau0_cap
    tau0_uncapped = tau0
    if tau0_cap > 0:
        tau0 = min(tau0, tau0_cap)
    tau0_v2 = tau0                                               # [R5V3] what v2 would have used (record only)
    # [R5V3] the same bank view gives the target whole-image transmission; tau0 is solved for it in render() (t_mode 'view')
    T_view = float(bv[a_.t_key])
    T_view_src = f"{bv['scene']}/{bv['stem']}"
    r = rng.random()
    if r < 0.75:
        kb = float(np.clip(math.exp(math.log(1.52) + 0.09 * rng.standard_normal()), 1.30, 1.95)); kmode = "realx3d"
    else:
        kb_neu = float(rng.uniform(0.92, 1.08))
        if r < 1.0 - a_.neutral_frac:                            # neutral in v1, RealX3D-like under the new share
            kb = float(np.clip(math.exp(math.log(1.52) + 0.09 * rx.standard_normal()), 1.30, 1.95)); kmode = "realx3d"
        else:
            kb = kb_neu; kmode = "neutral"
    kr = np.array([1.0, kb ** 0.51, kb])
    ca, csd = color_fit(fold)
    loc = color_locus(fold)
    wv = b[int(rng.integers(len(b)))]                             # bank view for white level and JPG gain
    g_view = float(GAINS[VIDX[(wv["scene"], wv["stem"])]])
    s = {"fold": fold, "group": group, "logB": logB, "logB_v1": logB_v1, "LR_redraw": redraw, "LR": LR, "tau0": tau0, "tau0_uncapped": tau0_uncapped, "kappa_ratio": kr.tolist(),
         "kappa_mode": kmode, "t_mode": a_.t_mode, "T_view": T_view, "T_view_src": T_view_src, "tau_view_amap": float(bv["tau"]), "tau0_v2": tau0_v2,
         "LR_drawn": LR_drawn, "lr_fixed": a_.lr_fixed, "kresp_off": a_.kresp_off,
         "gtau": pick("btau") + 0.05 * rng.standard_normal(), "s_r": pick("rspread"), "gamma": 0.95,
         "v": pick("vtot") + 0.05 * rng.standard_normal(), "bx": a_.bxk * abs(pick("bx")) * (1 if rng.random() < 0.5 else -1),
         "blob_sd": float(np.clip(pick("blob"), 0.02, 0.09)), "slow_sd": float(np.clip(pick("slow"), 0.03, 0.12)),
         "k_resp": float(np.clip(math.exp(math.log(a_.kresp_med) + a_.kresp_sd * rng.standard_normal()), 0.4, 2.0)),
         "k_pull": float(np.clip(math.exp(math.log(0.12) + 0.5 * rng.standard_normal()), 0.02, 0.45)),
         "col_a": ca.tolist(), "col_n": rng.standard_normal(2).tolist(), "col_slope": 0.45, "col_locus": loc,
         "Wn_view": f"{wv['scene']}/{wv['stem']}", "c_view": float(wv["c"]), "g_view": g_view,
         "g_lamp": float(math.exp(rng.uniform(math.log(4), math.log(25)))), "g_window": float(math.exp(rng.uniform(0.0, 1.0) * math.log(a_.gwin_hi))),
         "g_spec": float(math.exp(rng.uniform(0, math.log(2.5)))), "g_other": 1.2,
         "win_mean": float(np.clip(win_bank(b, rng) * math.exp(0.1 * rng.standard_normal()), 3.0, 16.0)),
         "tau_noise": a_.tau_noise}
    if a_.kresp_off:                                             # [R5V3] no light-source kernel in A (the draw above is still consumed)
        s["k_resp_drawn"] = s["k_resp"]; s["k_resp"] = 0.0
    n = np.array(s["col_n"])
    if a_.col_locus:
        s["col_eps"] = (n[0] * loc["sd_u1"] * np.array(loc["ax1"]) + n[1] * loc["sd_u2"] * np.array(loc["ax2"])).tolist()
    else:
        s["col_eps"] = (csd * n).tolist()
    # [SIMTIED] veil-level factor w: log2 w ~ N(0, w_sd) truncated to [-w_lim, w_lim] (redrawn), from its own child stream (drawn in both
    # rules so that the stream is identical; used only with --lr_rule tied).  No draw of rng / rx above is changed.
    rw = np.random.default_rng(SEEDP + [k, 33])
    for wred in range(1000):
        l2w = float(W_M + a_.w_sd * rw.standard_normal())            # [FOLD8] m + s N (Hinoki: 0 + 0.35 N, bit-identical)
        if abs(l2w - W_M) <= a_.w_lim:
            break
    s.update({"lr_rule": a_.lr_rule, "log2w": l2w, "w": float(2.0 ** l2w), "w_redraws": wred})
    return s


def kernel_map(Ys, Mc, skip_lamp=False):
    """AMAP combined kernel response sum_cs w_cs (G_s * S_c) at 295 x 446 (S_c = Ys on class-c pixels, half-resolution zero-padded blur)"""
    srcmaps = {"L_window": Ys * Mc[1], "L_lamp": Ys * Mc[2] * (0.0 if skip_lamp else 1.0), "L_specular": Ys * Mc[3]}
    names, blurred = A.source_features(srcmaps, LO_H, LO_W)
    R = torch.zeros_like(blurred[8][0])
    for j, cn in enumerate(COLS):
        nm, s = cn.split("@")
        R = R + float(W_COMB[j]) * blurred[int(s)][names.index(nm)]
    return F.interpolate(R[None, None].float(), size=(LO_H, LO_W), mode="bilinear", align_corners=False)[0, 0]


LAMP_W = {int(cn.split("@")[1]): float(W_COMB[j]) for j, cn in enumerate(COLS) if cn.startswith("L_lamp@") and float(W_COMB[j]) > 1e-6}


def lamp_map(Ys, lab, table):
    """[1] lamp part of the source kernel, per lamp blob: S_j = Ys on blob j, its energy capped at lamp_ecap, the AMAP lamp weights
    (same half-resolution zero-padded features), blobs combined by a q-norm.  -> (LO_H, LO_W), info"""
    lamps = [t["label"] for t in table if t["cls"] == 2]
    if not lamps:
        return torch.zeros(LO_H, LO_W), {"n": 0}
    S, E = [], []
    for lb in lamps:
        Sj = Ys * torch.from_numpy(lab == lb).double()
        e = float(Sj.sum())
        E.append(e)
        S.append(Sj * (min(1.0, a_.lamp_ecap / e) if e > 0 else 0.0))
    X = torch.stack(S)
    h2, w2 = LO_H // 2, LO_W // 2
    X2 = F.avg_pool2d(X[None, :, :h2 * 2, :w2 * 2], 2)[0]
    Rj = torch.zeros_like(X2)
    for sc, w in LAMP_W.items():
        Rj = Rj + w * A.gblur0(X2, sc / 2.0)
    Rj = Rj.clamp_min(0) * a_.lamp_gain
    if a_.lamp_mode == "split":
        # near part (sigma lamp_snear, weight = the AMAP sigma-8 weight): per blob, q-norm; far part (AMAP sigma 32 / 64): sum over blobs,
        # total (blob-capped) energy capped per image at lamp_etot
        wn = sum(w for sc, w in LAMP_W.items() if sc <= 8)
        if a_.lamp_snear >= 8:
            Rn = wn * A.gblur0(X2, a_.lamp_snear / 2.0)
        else:     # finer than the AMAP features: blur the capped blob maps at the analysis resolution (same density units)
            Rn = wn * A.gblur0(X, a_.lamp_snear)
        Rn = Rn.clamp_min(0)
        Rn = Rn.max(0).values if math.isinf(a_.lamp_q) else (Rn ** a_.lamp_q).sum(0) ** (1.0 / a_.lamp_q)
        Xs = X2.sum(0, keepdim=True)
        etot = float(sum(min(e, a_.lamp_ecap) for e in E))
        if etot > a_.lamp_etot:
            Xs = Xs * (a_.lamp_etot / etot)
        Rf = torch.zeros_like(Xs)
        for sc, w in LAMP_W.items():
            if sc > 8:
                Rf = Rf + w * A.gblur0(Xs, sc / 2.0)
        up_ = lambda t: t if t.shape[-2:] == (LO_H, LO_W) else F.interpolate(t[None, None].float(), size=(LO_H, LO_W), mode="bilinear", align_corners=False)[0, 0]  # noqa: E731
        Rl = a_.lamp_gnear * up_(Rn).float() + a_.lamp_gfar * up_(Rf[0].clamp_min(0)).float()
        return Rl, {"n": len(lamps), "E": [round(e, 1) for e in E], "E_capped_sum": etot}
    if math.isinf(a_.lamp_q):
        Rl = Rj.max(0).values
    else:
        Rl = (Rj ** a_.lamp_q).sum(0) ** (1.0 / a_.lamp_q)
    Rl = F.interpolate(Rl[None, None].float(), size=(LO_H, LO_W), mode="bilinear", align_corners=False)[0, 0]
    return Rl, {"n": len(lamps), "E": [round(e, 1) for e in E], "E_capped_sum": float(sum(min(e, a_.lamp_ecap) for e in E))}


def render(z, m0, ld, s, rng, Wn, lvl_pass=False):
    info = {}
    c = MID / float((z @ wl).median().clamp_min(1e-12))
    Pz = (c * z).clamp_min(0)
    # ---- camera clean at analysis scale, light classes (AMAP / BRIGHT rule), E95, grey world
    clip_full = m0 | (Pz >= 0.999 * Wn).any(-1)
    Pcam0 = torch.where(m0[..., None], Wn.expand_as(Pz), torch.minimum(Pz, Wn))
    Pl = area(Pcam0, LO_H, LO_W)
    clipl = area(clip_full.float(), LO_H, LO_W) > 0
    Py = (Pl @ wl).double()
    valid = ~U.maxpool(clipl, 5)
    hl = (Py > 4 * MID) | clipl
    lab, cls, table = U.classify_lights(Py, hl, clipl, valid)
    Mc = {k: torch.from_numpy(np.isin(lab, [t["label"] for t in table if t["cls"] == k]) if table else np.zeros((LO_H, LO_W), bool)).float() for k in (1, 2, 3)}
    info.update({"n_window": sum(t["cls"] == 1 for t in table), "n_lamp": sum(t["cls"] == 2 for t in table),
                 "n_spec": sum(t["cls"] == 3 for t in table), "c": c})
    # full-resolution class map (nearest) restricted to bright / clipped pixels
    clsmap_lo = torch.from_numpy(cls[lab]).float()
    clsmap = F.interpolate(clsmap_lo[None, None], size=(H_, W_), mode="nearest")[0, 0].long()
    Yhdr = Pz @ wl
    bright_full = (Yhdr > 4 * MID) | clip_full
    clsmap = torch.where(bright_full, clsmap, torch.zeros_like(clsmap))
    # ---- HDR radiance of source-clipped pixels (neutral, g x Wn)
    g_pix = torch.full((H_, W_), s["g_other"])
    g_pix = torch.where(clsmap == 1, torch.tensor(s["g_window"]), g_pix)
    g_pix = torch.where(clsmap == 2, torch.tensor(s["g_lamp"]), g_pix)
    g_pix = torch.where(clsmap == 3, torch.tensor(s["g_spec"]), g_pix)
    # neutral in WB camera space (equal channels at g x the green white): per-channel g x Wn would be magenta and stay pink through the smoke
    P_hdr = torch.where(m0[..., None], (g_pix * Wn[1])[..., None].expand_as(Pz), Pz)
    # windows / big bright areas: RealX3D-like brightness (luminance above 4 x median inside the window class compressed linearly until the
    # window mean = the drawn target).  [5] v2: source-clipped window pixels (m0) are recorded clipped in the clean, so their radiance stays
    # g_window x Wn (>= the white level); only the unclipped part is compressed (if that cannot reach the target, the window stays brighter).
    win = clsmap == 1
    info["win_mean_before"] = float((P_hdr @ wl)[win].mean() / MID) if win.any() else float("nan")
    if win.any():
        Yh = P_hdr @ wl
        Y0 = 4 * MID
        fixed = (win & m0) if a_.win_floor else torch.zeros_like(win)
        sel = win & (Yh > Y0) & ~fixed
        tgt = s["win_mean"] * MID
        n_all = float(win.sum()); S_lo = float(Yh[win & ~sel & ~fixed].sum()); S_fix = float(Yh[fixed].sum())
        n_hi = float(sel.sum()); S_ex = float((Yh[sel] - Y0).sum())
        info["win_m0_share"] = float(fixed.sum()) / max(n_all, 1.0)
        if float(Yh[win].mean()) > tgt and S_ex > 0:
            f = float(np.clip((tgt * n_all - S_lo - S_fix - n_hi * Y0) / S_ex, 0.0, 1.0))
            Ynew = torch.where(sel, Y0 + f * (Yh - Y0), Yh)
            P_hdr = P_hdr * (Ynew / Yh.clamp_min(1e-9))[..., None]
            info["win_compress_f"] = f
    info["win_mean_after"] = float((P_hdr @ wl)[win].mean() / MID) if win.any() else float("nan")
    # [SIMTIED] <L>: mean luminance of the whole clean frame (full resolution), light sources at the true radiance P_hdr of the direct term
    L_mean = float((P_hdr.double() @ wl.double()).mean())
    # [SIMTIED] --L_pass pass1 (default): the level uses <L> of the pass-1 render (white level of a real bank view, drawn independently of the
    # smoke) and keeps it for pass 2, like T_view.  Reason: r5 sets the radiance of source-clipped pixels (m0) to g x the CURRENT white level,
    # and the final white level follows the exposure chosen on the pass-1 smoke; with <L> of the final pass the veil level would follow the
    # camera's exposure (feedback; literal sample: #94 b 7.3 -> 62.6, JPG 0.97 for target 0.73).  --L_pass final = literal variant.
    if lvl_pass or "L_mean_lvl" not in s:
        s["L_mean_lvl"] = L_mean
    L_lvl = s["L_mean_lvl"] if a_.L_pass == "pass1" else L_mean
    P = torch.minimum(P_hdr, Wn)
    P = torch.where(m0[..., None], Wn.expand_as(P), P)
    # ---- analysis maps of the clean as recorded (after the window normalisation): E95, grey world, source luminance for the kernels
    clip_full = m0 | (P >= 0.999 * Wn).any(-1)
    Pl = area(P, LO_H, LO_W)
    clipl = area(clip_full.float(), LO_H, LO_W) > 0
    Py = (Pl @ wl).double()
    valid = ~U.maxpool(clipl, 5)
    hl = (Py > 4 * MID) | clipl
    nonhl = (valid & ~hl)
    E95 = float(torch.quantile(Py[nonhl], 0.95)) if nonhl.sum() > 100 else float(torch.quantile(Py, 0.9))
    gw = Pl[nonhl].mean(0).double().numpy()
    gw_ch = A.lchroma(gw)
    info.update({"E95": E95, "gw_chroma": gw_ch.tolist(), "clip_frac_clean": float(clipl.float().mean())})
    # ---- transmission
    ldn = ld.clone()
    v = ldn.reshape(-1)[::5]
    q = torch.quantile(v, torch.tensor([0.10, 0.5, 0.90]))
    dn = ((ldn - q[1]) / (q[2] - q[0]).clamp_min(1e-3)).clamp(-1.5, 1.5)
    srcmask = (clsmap == 1) | (clsmap == 2)
    if srcmask.any():   # windows / lamps sit on the wall: their path length is that of the surround (smoke ends at the window)
        sm = ndimage.binary_dilation(srcmask.numpy(), iterations=3)
        w0 = (~sm).astype(np.float64)
        num = ndimage.gaussian_filter(dn.numpy().astype(np.float64) * w0, 12.0)
        den = ndimage.gaussian_filter(w0, 12.0)
        fill = num / np.maximum(den, 1e-6)
        dn = torch.from_numpy(np.where(sm, fill, dn.numpy())).float()
    ell = s["s_r"] * a_.srk * dn
    if a_.tausm > 0:
        ell = torch.from_numpy(ndimage.gaussian_filter(ell.numpy().astype(np.float64), a_.tausm * SS, mode="reflect")).float()
    ell_lo = area(ell, LO_H, LO_W).numpy()
    g_ell = float(plane_slope(ell_lo, LO_H, LO_W)[1])
    b_v = s["gtau"] - s["gamma"] * g_ell
    yy = ((torch.arange(H_) + 0.5) / H_ - 0.5)[:, None].expand(H_, W_)
    xx = ((torch.arange(W_) + 0.5) / W_ - 0.5)[None, :].expand(H_, W_)
    ntau = up(noise_field(rng, LO_H, LO_W, "tau", max(s["tau_noise"], 1e-9)))
    kr = torch.tensor(s["kappa_ratio"], dtype=torch.float32)
    kap = kr / float(kr @ wl)
    gterm = s["gamma"] * (ell - ell.median())                       # where it is denser / thinner: path length ...
    vterm = b_v * yy                                                # ... and vertical stratification (relative log tau, as v2)
    if a_.t_flat:                                                   # diagnostic only (default off)
        gterm, vterm, ntau = gterm * 0, vterm * 0, ntau * 0
    # [R5FOLD] ruling 2: generation-side veil / direct at the median pixel, (1 - T) A0 / (T P_med), A0 = LR E95 (= median of the true A
    # over non-highlight pixels), P_med = median recorded clean luminance; if > vd_cap, redraw T_view from the bank (child stream), once
    # (pass 1), the result is kept in s for pass 2
    P_med = float((P @ wl).median())
    # [SIMTIED] the veil level: r5 A0 = LR E95; tied A0 = w <L> (same meaning: median of A over the non-highlight pixels)
    A0 = s["w"] * L_lvl if a_.lr_rule == "tied" else s["LR"] * E95
    info.update({"L_mean": L_lvl, "L_mean_this_pass": L_mean, "L_over_Pmed": L_lvl / P_med, "LR_post": A0 / E95})
    if a_.lr_rule == "tied":
        vd_of = lambda t: (1 - t) * A0 / (t * P_med)  # noqa: E731
    else:                                                       # r5 expression verbatim (bit-exact reproduction)
        vd_of = lambda t: (1 - t) * s["LR"] * E95 / (t * P_med)  # noqa: E731
    if a_.t_mode == "view" and a_.vd_cap > 0 and not s.get("vd_done"):
        b_ = bank_for(s["fold"])
        rt = np.random.default_rng(SEEDP + [s["k"], 55])
        cap = s.get("vd_cap_eff", a_.vd_cap)                     # tightened by make_pair when the final pass overshoots (E95 moves with Wn)
        if "T_view_first" in s:                                  # a retry restarts from the first draw (deterministic)
            s["T_view"], s["T_view_src"] = s["T_view_first"], s["T_view_src_first"]
        s["T_view_first"], s["T_view_src_first"], nred = s["T_view"], s["T_view_src"], 0
        while vd_of(s["T_view"]) > cap and nred < 500:
            bv_ = b_[int(rt.integers(len(b_)))]
            s["T_view"], s["T_view_src"] = float(bv_[a_.t_key]), f"{bv_['scene']}/{bv_['stem']}"
            nred += 1
        if vd_of(s["T_view"]) > cap:                             # not reachable with any bank view: take the thinnest one
            bv_ = max(b_, key=lambda r_: r_[a_.t_key])
            s["T_view"], s["T_view_src"] = float(bv_[a_.t_key]), f"{bv_['scene']}/{bv_['stem']}"
            s["vd_unmet"] = True
        s["vd_redraws"] = nred
        s["vd_done"] = True
    info.update({"P_med": P_med, "VD_gen": vd_of(s["T_view"]) if a_.t_mode == "view" else float("nan")})
    if a_.t_mode == "view":
        # [R5V3] level: tau0 such that the generation-side whole-image T (median of the stored 295 x 446 T_lum map) = T_view.
        # T_lum(x) is monotone in tau0, so a bisection on log tau0 converges; 40 steps -> |T - T_view| < 1e-6
        def t_med(lt0):
            tl = torch.exp(-(lt0 + gterm + vterm + ntau).exp().clamp(0.03, 5.0)[..., None] * kap) @ wl
            return float(np.median(area(tl, LO_H, LO_W).numpy().astype(np.float16).astype(np.float64)))
        lo_, hi_ = math.log(0.02), math.log(8.0)
        for _ in range(40):
            mid = 0.5 * (lo_ + hi_)
            if t_med(mid) > s["T_view"]:
                lo_ = mid
            else:
                hi_ = mid
        lt0 = 0.5 * (lo_ + hi_)
        info.update({"tau0_solved": math.exp(lt0), "T_lum_med_solved": t_med(lt0)})
    else:
        lt0 = math.log(s["tau0"])
    ltau = lt0 + gterm + vterm + ntau                               # same summation order as v2 (bit-exact with --t_mode tau)
    tau = ltau.exp().clamp(0.03, 5.0)
    Tc = torch.exp(-tau[..., None] * kap)
    info.update({"g_ell": g_ell, "b_v": b_v})
    # ---- A(x): level, shape, colour  ([SIMTIED] A0 set above by the rule; r5: A0 = s["LR"] * E95)
    # source luminance for the kernels capped at the median RealX3D white level (17.5 x median): the AMAP kernel was fitted on RAW that
    # clips there; a sim camera with more headroom (Wn up to 80 x median) would otherwise feed it 2-4 x the energy per lamp
    Ys = (Py / MID).clamp(0, 17.5).float()
    Mcd = {k: v_.double() for k, v_ in Mc.items()}
    if a_.lamp_mode in ("cap", "split"):
        R = kernel_map(Ys.double(), Mcd, skip_lamp=True).float()
        Rl, linfo = lamp_map(Ys.double(), lab, table)
        R = R + Rl.float()
        info["lamp_kernel"] = linfo
    else:
        R = kernel_map(Ys.double(), Mcd).float()
    yl = ((torch.arange(LO_H) + 0.5) / LO_H - 0.5)[:, None].expand(LO_H, LO_W)
    xl = ((torch.arange(LO_W) + 0.5) / LO_W - 0.5)[None, :].expand(LO_H, LO_W)
    blob = noise_field(rng, LO_H, LO_W, "blob", max(s["blob_sd"] * a_.blobk, 1e-9))
    slow = noise_field(rng, LO_H, LO_W, "slow", max(s["slow_sd"] * a_.slowk, 1e-9))
    loga = s["v"] * yl + s["bx"] * xl + torch.log1p(s["k_resp"] * R) + blob + slow
    am = float(loga[nonhl].median())
    a_lo = torch.exp(loga - am)
    # colour: global light colour from the clean grey world, local pull towards the blurred local clean colour
    loc = s["col_locus"]
    cg0 = np.array(s["col_a"]) + s["col_slope"] * gw_ch + np.array(s["col_eps"])
    cg = cap_chroma(cg0, loc, "global") if a_.col_cap else cg0
    wgt = nonhl.numpy().astype(np.float64)
    Pb = np.stack([ndimage.gaussian_filter(Pl[..., k].double().numpy() * wgt, 32.0) for k in range(3)], -1)
    den = ndimage.gaussian_filter(wgt, 32.0)[..., None]
    Pb = Pb / np.maximum(den, 1e-6)
    dloc = A.lchroma(np.maximum(Pb, 1e-6)) - gw_ch[None, None, :]
    chl = cg[None, None, :] + s["k_pull"] * a_.pullk * dloc
    if a_.col_cap:
        chl = cap_chroma(chl, loc, "pixel")
    u_lo = np.stack([np.exp(chl[..., 0]), np.ones(chl.shape[:2]), np.exp(chl[..., 1])], -1)
    u_lo = torch.from_numpy(u_lo).float()
    u_lo = u_lo / (u_lo @ wl)[..., None]
    A_full = up(A0 * a_lo)[..., None] * up(u_lo)
    info.update({"A0_target": A0, "light_chroma": cg.tolist(), "light_chroma_uncapped": cg0.tolist()})
    # [SIMTIED] check of the level: median of the generated A luminance over the non-highlight pixels at 295 x 446 (should be ~ A0)
    info["A0_meas_gen"] = float((area(A_full, LO_H, LO_W) @ wl)[nonhl].median())
    # ---- glow around the light sources (source radiance, its own colour)
    # per light class (own weights; the window glow is halved on the window itself so that its direct reading stays ~1.1 x T)
    Hs = torch.zeros(3, H_, W_, dtype=torch.float64)
    Mwin = (clsmap == 1).double()
    for ci in (1, 2, 3):
        Ms = (clsmap == ci).double()
        if Ms.sum() == 0:
            continue
        Psrc = torch.minimum(P_hdr, 25 * Wn) if ci == 2 else P_hdr      # lamp glow from at most 25 x the white level (true-HDR bulbs reach 1000 x)
        Ssrc = (Psrc.double() * Ms[..., None]).permute(2, 0, 1)
        Hk = torch.zeros(3, H_, W_, dtype=torch.float64)
        for wk, sk in zip(HALO_WC[ci], HALO_SC[ci]):
            if wk > 0:
                Hk = Hk + wk * A.gblur0(Ssrc, sk * SS)
        if ci == 1:
            Hk = Hk * (1 - (1 - a_.win_glow_on) * Mwin)[None]
        Hs = Hs + Hk
    Hc = (1 - Tc) * Hs.permute(1, 2, 0).float()
    # ---- compose
    Tdir = torch.where((clsmap == 1)[..., None], (Tc * a_.fwin).clamp(max=1.0), Tc)
    D = Tdir * P_hdr
    V = (1 - Tc) * A_full
    Q = torch.minimum(D + V + Hc, Wn)
    lo = lambda x: area(x, LO_H, LO_W)   # noqa: E731
    comp = {"T_lum": lo(Tc @ wl).numpy().astype(np.float16), "A_lum": lo(A_full @ wl).numpy().astype(np.float16),
            "V_lum": lo(V @ wl).numpy().astype(np.float16), "H_lum": lo(Hc @ wl).numpy().astype(np.float16),
            "D_lum": lo(D @ wl).numpy().astype(np.float16), "R": R.numpy().astype(np.float16), "cls": cls[lab].astype(np.int8)}
    # [R5FOLD] full-resolution physics labels (camera RAW linear, the same scale as P / Q): tau (luminance optical depth; T_c = exp(-kap_c tau),
    # fwin = 1 so the direct transmission of windows is the same T), A (veil radiance at infinite depth, RGB), H (glow), P_hdr (true clean
    # radiance incl. unclipped light sources; P = min(P_hdr, Wn) with source-clipped pixels at Wn)
    lab = {"tau": tau, "kap": kap, "A": A_full, "H": Hc, "P_hdr": P_hdr}
    return P, Q, Wn, m0, comp, info, lab


def neutral_clip(X, Wn):
    """camera-JPG-like highlight handling for the 8-bit copy only: a RAW-clipped pixel (any channel >= 0.97 Wn_c) becomes the neutral
    [Wn_G]*3, which is above the JPG white for every real JPG gain (RAW white / JPG white = 1.65-7.8), i.e. it is stored white instead of
    the magenta that per-channel clipping gives in WB camera space."""
    clipped = (X >= 0.97 * Wn).any(-1, keepdim=True)
    return torch.where(clipped, Wn.min().expand_as(X), X)


class ShoulderConv:
    """[6] RAW -> 8-bit like the camera JPG engine: inverse of conversion (c) (CS.InvConv), extended linearly above the top knot, then a
    highlight shoulder v > vk -> vk + (1 - vk)(1 - exp(-(v - vk)/(1 - vk))) (C1 at vk); RAW-clipped pixels (mask) are stored white."""

    def __init__(self, base, vk):
        self.kv, self.Mi, self.luma, self.vk = base.kv, base.Mi, base.luma, vk

    def __call__(self, z, clipped=None):
        u = z @ self.Mi.T
        v = torch.empty_like(u)
        for c in range(3):
            k = self.kv[c]
            uc = u[..., c].contiguous()
            i = torch.searchsorted(k, uc).clamp(1, 24) - 1
            vc = (i.float() + (uc - k[i]) / (k[i + 1] - k[i])) / 24
            vc = torch.where(uc <= k[0], torch.zeros_like(vc), vc)
            t = (vc - self.vk) / (1 - self.vk)
            v[..., c] = torch.where(vc > self.vk, self.vk + (1 - self.vk) * (1 - torch.exp(-t.clamp(min=0))), vc)
        if clipped is not None:
            v = torch.where(clipped[..., None], torch.ones_like(v), v)
        return v.clamp(0, 1)

    def expose(self, Q, m_target, stride=4, iters=30, clip_max=None, med_floor=None):
        """CS.InvConv.expose with the shouldered conversion"""
        Qs = Q.reshape(-1, 3)[::stride]
        lo, hi = -12.0, 12.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if float((self(Qs * math.exp(mid)) @ self.luma).median()) < m_target:
                lo = mid
            else:
                hi = mid
        lk = 0.5 * (lo + hi)
        if clip_max is not None:
            def cf(x):
                return float((self(Qs * math.exp(x)).amax(-1) >= 0.999).float().mean())
            if cf(lk) > clip_max:
                lo2, hi2 = -12.0, lk
                for _ in range(iters):
                    mid = 0.5 * (lo2 + hi2)
                    if cf(mid) > clip_max:
                        hi2 = mid
                    else:
                        lo2 = mid
                lk = lo2
        if med_floor is not None and float((self(Qs * math.exp(lk)) @ self.luma).median()) < med_floor:
            lo3, hi3 = lk, 12.0
            for _ in range(iters):
                mid = 0.5 * (lo3 + hi3)
                if float((self(Qs * math.exp(mid)) @ self.luma).median()) < med_floor:
                    lo3 = mid
                else:
                    hi3 = mid
            lk = 0.5 * (lo3 + hi3)
        return math.exp(lk), None


CVS = ShoulderConv(CV, a_.shoulder_vk)

# ================================================================ main
def make_pair(k, pk, s):
    """render one pair (two passes) -> (row dict, arrays dict for the proto npz, lab dict, 8-bit / mask dict)"""
    bank = bank_for(pk["fold"])
    z, m0, ld = content(pk["set"], pk["name"])
    rng_r = lambda: np.random.default_rng(SEEDP + [k, 1])  # noqa: E731   (same noise draws in both passes)
    CONV = CVS if a_.shoulder else CV
    Pz1 = MID / float((z @ wl).median()) * z
    q90 = float(torch.quantile((Pz1 / WB).amax(-1).reshape(-1)[::3], 0.90))
    mv = None
    for attempt in range(4):
        # pass 1: provisional white level (a bank view's) -> smoke image for the exposure
        P1, Q1, _, _, _, info1, _ = render(z, m0, ld, s, rng_r(), (s["c_view"] * WB).float(), lvl_pass=True)
        b1 = float((Q1 @ wl).median() / (P1 @ wl).median())
        if mv is None:                                           # the exposure view is drawn once per pair
            if a_.exp_mode == "indep":                           # [R5FOLD] ruling 1: exposure view independent of b
                mv = bank[int(s["_rng"].integers(len(bank)))]
            else:                                                # v2 / v3: one of the 8 bank views nearest in log b
                lb = np.array([math.log(r["b"]) for r in bank])
                near = np.argsort(np.abs(lb - math.log(max(b1, 1e-3))))[:8]
                mv = bank[int(near[int(s["_rng"].integers(len(near)))])]
            if a_.exp_from:
                ev = json.loads((R5 / a_.exp_from / f"pair_{k:03d}.json").read_text())["scene_draw"]["exp_view"]
                mv = next(r_ for r_ in bank if f"{r_['scene']}/{r_['stem']}" == ev)
                s["exp_from"] = a_.exp_from
        s["b_pass1"] = b1
        s["exp_view"] = f"{mv['scene']}/{mv['stem']}"; s["exp_view_b"] = float(mv["b"])
        s["jpg_med_target"] = float(REAL_MED[VIDX[(mv["scene"], mv["stem"])]])
        if a_.jpg_target > 0:
            s["jpg_med_target_view"] = s["jpg_med_target"]; s["jpg_med_target"] = float(a_.jpg_target)
        s["g_view"] = float(GAINS[VIDX[(mv["scene"], mv["stem"])]])
        kexp, _ = CONV.expose(Q1, s["jpg_med_target"], clip_max=0.01, med_floor=0.55)
        for refine in range(4):
            # pass 2: RAW white level from the exposure view's real JPG-white-to-RAW-white relation (Wn = WB / (g_view k)), never so
            # low that more than 10 % of the clean clips
            Wn_use = (WB / (s["g_view"] * kexp)).float()
            s["Wn_raised"] = bool(q90 > float(Wn_use[1]))
            Wn_use = torch.maximum(Wn_use, (q90 * WB).float())
            if a_.wn_from:                                       # [SIMTIED] diagnostic only: final white level / exposure of the r5 pair
                with np.load(Path(a_.wn_from) / f"labels_{pk['fold']}" / f"pair_{k:04d}.npz") as lb_:
                    Wn_use, kexp = torch.from_numpy(lb_["Wn"].astype(np.float32)), float(lb_["kexp"])
                s["wn_from"] = a_.wn_from
            P, Q, Wn, m0, comp, info, lab = render(z, m0, ld, s, rng_r(), Wn_use)
            rawh = (Q >= 0.97 * Wn).any(-1); rawc = (P >= 0.97 * Wn).any(-1)
            vh_rt = CV(neutral_clip(Q, Wn) * kexp); vc_rt = CV(neutral_clip(P, Wn) * kexp)
            if a_.shoulder:
                vh = CVS(neutral_clip(Q, Wn) * kexp, clipped=rawh); vc = CVS(neutral_clip(P, Wn) * kexp, clipped=rawc | m0)
            else:
                vh, vc = vh_rt, vc_rt
            clip = float((vh.amax(-1) >= 0.999).float().mean())
            # [R5FOLD] the <= 1 % clip rule on the FINAL pair: pass 1 used a provisional white level that can clip the windows, so its
            # clip test can be too low; re-expose on this pass's smoke image and re-render (pairs that already pass are unchanged)
            if clip <= 0.01 or refine == 3 or not a_.clip_refine:
                break
            k_new, _ = CONV.expose(Q, s["jpg_med_target"], clip_max=0.01, med_floor=0.55)
            if k_new >= 0.995 * kexp:                            # cannot lower it further (median floor / clipped sources)
                break
            kexp = k_new
            s["exp_refines"] = refine + 1; s["clip_before_refine"] = s.get("clip_before_refine", clip)
        # [R5FOLD] ruling 2 on the FINAL pass: E95 (hence A0 = LR E95) moves with the white level; if the final veil / direct is still
        # above the cap, tighten the cap used in pass 1 and redo the pair (same exposure view, T_view redrawn from the same child stream)
        if a_.t_mode != "view" or a_.vd_cap <= 0 or info["VD_gen"] <= a_.vd_cap + 1e-9 or attempt == 3:
            break
        # same T_view: VD_final = r VD_pass1 (r = E95 / P_med ratio of the two passes, independent of T) -> pass-1 cap = cap / r, 2 % margin
        r_ = info["VD_gen"] / max(info1["VD_gen"], 1e-9)
        s["vd_cap_eff"] = a_.vd_cap / max(r_, 1e-9) * 0.98 if attempt == 0 else s["vd_cap_eff"] * 0.95
        s["vd_done"] = False; s["vd_retries"] = attempt + 1
    if a_.t_mode == "view":
        s["tau0"] = info["tau0_solved"]; s["tau0_uncapped"] = info["tau0_solved"]
    # [SIMTIED] record the level actually used on the final pass; LR becomes the post-hoc light ratio A0 / E95 (LR_drawn keeps r5's draw)
    s["L_mean"] = info["L_mean"]; s["A0"] = info["A0_target"]; s["L_mean_final_pass"] = info["L_mean_this_pass"]
    if a_.lr_rule == "tied":
        s["LR"] = info["LR_post"]
    s["host"] = socket.gethostname()
    sat_h =(vh.amax(-1) >= 0.999) | (Q >= 0.97 * Wn).any(-1)
    sat_c = (vc.amax(-1) >= 0.999) | m0 | (P >= 0.999 * Wn).any(-1)
    sat_h_rt = (vh_rt.amax(-1) >= 0.999) | (Q >= 0.97 * Wn).any(-1)
    sat_c_rt = (vc_rt.amax(-1) >= 0.999) | m0 | (P >= 0.999 * Wn).any(-1)
    jm = float((vh @ CS.LUMA_T).median()); jc = float((vc @ CS.LUMA_T).median())
    sd = {kk: v for kk, v in s.items() if not kk.startswith("_")}
    row = {"k": k, **pk, "scene_draw": sd, "info": info, "kexp": kexp, "jpg_med_smoke": jm, "jpg_med_clean": jc,
           "sat_h_frac": float(sat_h.float().mean()), "sat_c_frac": float(sat_c.float().mean()),
           "sat_h_rt_frac": float(sat_h_rt.float().mean()), "sat_c_rt_frac": float(sat_c_rt.float().mean()),
           "jpg_clip_smoke": float((vh.amax(-1) >= 0.999).float().mean()), "jpg_clip_clean": float((vc.amax(-1) >= 0.999).float().mean()),
           "jpg_clip_smoke_rt": float((vh_rt.amax(-1) >= 0.999).float().mean()), "jpg_clip_clean_rt": float((vc_rt.amax(-1) >= 0.999).float().mean()),
           "b_raw": float((Q @ wl).median() / (P @ wl).median()), "Wn_over_med": float(Wn @ wl) / MID, "gen": "r5fold",
           "T_lum_med": float(np.median(comp["T_lum"].astype(np.float64))), "VD_gen": info["VD_gen"]}
    q8 = lambda v: (v.clamp(0, 1) * 255 + 0.5).byte().numpy()  # noqa: E731
    store = {"hazy": q8(vh), "clean": q8(vc), "sat_h": sat_h.numpy(), "sat_c": sat_c.numpy()}
    arrays = dict(P=P.numpy().astype(np.float32), Q=Q.numpy().astype(np.float32), Wn=Wn.numpy(), m0=m0.numpy(), **store,
                  sat_h_rt=sat_h_rt.numpy(), sat_c_rt=sat_c_rt.numpy(), **comp)
    f16 = lambda t: t.numpy().astype(np.float16)  # noqa: E731
    labels = {"P": f16(P), "Q": f16(Q), "A": f16(lab["A"]), "H": f16(lab["H"]), "tau": f16(lab["tau"]),
              "T_lum": f16(torch.exp(-lab["tau"][..., None] * lab["kap"]) @ wl), "kappa": lab["kap"].numpy().astype(np.float32),
              "P_hdr_clipped_mask": (m0 | (lab["P_hdr"] > Wn).any(-1)).numpy(), "Wn": Wn.numpy().astype(np.float32),
              "kexp": np.float32(kexp), "shoulder_vk": np.float32(a_.shoulder_vk if a_.shoulder else 1.0)}
    return row, arrays, labels, store


T0 = time.time()
LOG = []
(OUTD / "args.json").write_text(json.dumps(vars(a_), indent=1))
if a_.mode == "proto":
    PK = json.loads((R5 / a_.picks).read_text())
    only = {int(x) for x in a_.only.split(",") if x}
    for k, pk in enumerate(PK["picks"]):
        if only and k not in only:
            continue
        pk = dict(pk)
        rng = np.random.default_rng(SEEDP + [k])
        s = sample(rng, pk["fold"], pk["group"], k)
        s["k"] = k; s["_rng"] = rng
        row, arrays, labels, store = make_pair(k, pk, s)
        np.savez_compressed(OUTD / f"pair_{k:03d}.npz", **arrays)
        (OUTD / f"pair_{k:03d}.json").write_text(json.dumps(row, indent=1))
        sd = row["scene_draw"]
        msg = (f"[{time.time() - T0:5.0f}s] {k:2d} {pk['group']:6s} {pk['name'][:26]:26s} {pk['fold'][:4]} LR {sd['LR']:.2f} T {row['T_lum_med']:.3f} "
               f"(first {sd.get('T_view_first', sd['T_view']):.3f}, redraws {sd.get('vd_redraws', 0)}) VD {row['VD_gen']:.1f} b {row['b_raw']:.2f} "
               f"exp {sd['exp_view']} jpg {row['jpg_med_smoke']:.2f} (target {sd['jpg_med_target']:.2f}) clip {row['jpg_clip_smoke']:.4f}")
        print(msg, flush=True)
        LOG.append(msg)
    print(f"[R5FOLD] proto: {len(LOG)} pairs in {time.time() - T0:.0f}s", flush=True)
else:
    # ---------------------------------------------------------------- formal training set of one fold
    FOLDS8 = ["Akikaze", "Hinoki", "Midori", "Shirohana", "Futaba", "Koharu", "Natsume", "Tsubaki"]   # [FOLD8] original four keep 0-3
    fi = FOLDS8.index(a_.fold)
    MT4 = json.loads((A.R4 / "cache/content680_r4/meta680.json").read_text())["items"]
    idx4 = {m["name"]: j for j, m in enumerate(MT4)}
    MT8 = json.loads((MY8 / "cache/content680_f8/meta680.json").read_text())["items"]     # [FOLD8] contents not in the r4 cache
    idx8 = {m["name"]: j for j, m in enumerate(MT8)}
    def _ok(nm):
        m = MT4[idx4[nm]] if nm in idx4 else MT8[idx8[nm]]
        return "error" not in m and not m.get("drop")
    pool8 = [it["name"] for it in json.loads((MY8 / "res/pool8.json").read_text())[a_.fold] if (it["name"] in idx4 or it["name"] in idx8) and _ok(it["name"])]
    pool4 = pool8
    drop = set(x for x in a_.drop.split(",") if x)
    hdri = [p_["name"] for p_ in json.loads((R5 / a_.picks).read_text())["picks"] if p_["set"] == "hdri" and p_["name"] not in drop]
    POOL = [("r4pool" if nm in idx4 else "f8new", nm) for nm in pool4] + [("hdri", nm) for nm in hdri]
    VAL_C = set(json.loads((MY8 / "res/val_contents8.json").read_text())["folds"][a_.fold]["val_contents"])   # [FOLD8] gen_v8r4 rule (= r4 for Akikaze / Hinoki)
    assert VAL_C <= set(pool4), "r4 validation contents must be in the pool"
    rc = np.random.default_rng(SEEDP + [fi, 99])
    order = []
    while len(order) < a_.n:
        order += [POOL[j] for j in rc.permutation(len(POOL))]
    order = order[:a_.n]
    si, sn = (int(x) for x in a_.shard.split("/"))
    for dd in ("stage", "labels", "meta"):
        (OUTD / f"{dd}_{a_.fold}").mkdir(parents=True, exist_ok=True)
    if si == 0:
        (OUTD / f"plan_{a_.fold}.json").write_text(json.dumps({"fold": a_.fold, "n": a_.n, "pool": POOL, "val_contents": sorted(VAL_C),
                                                               "order": order, "seed_prefix": SEEDP, "args": vars(a_)}, indent=1))
    done = 0
    klist = [int(x) for x in a_.klist.split(",") if x]
    if a_.claim:                                                 # [SIMTIED] work sharing: walk all pairs from this shard's start, claim each
        CL = Path(a_.claim); CL.mkdir(parents=True, exist_ok=True)
        allk = klist if klist else list(range(a_.n))
        st0 = (len(allk) * si) // sn
        ks_iter = allk[st0:] + allk[:st0]
    else:
        ks_iter = klist[si::sn] if klist else range(si, a_.n, sn)
    for k in ks_iter:
        st_, nm = order[k]
        fm = OUTD / f"meta_{a_.fold}" / f"pair_{k:04d}.json"
        if fm.exists():                                          # resumable
            continue
        if a_.claim:
            try:
                fd = os.open(str(CL / f"pair_{k:04d}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.strftime('%H:%M:%S')}\n".encode()); os.close(fd)
        pk = {"set": st_, "name": nm, "group": "all", "fold": a_.fold, "val": nm in VAL_C}
        rng = np.random.default_rng(SEEDP + [k])
        s = sample(rng, a_.fold, "all", k)
        s["k"] = k; s["_rng"] = rng
        row, arrays, labels, store = make_pair(k, pk, s)
        np.savez_compressed(OUTD / f"stage_{a_.fold}" / f"pair_{k:04d}.npz", **store)
        np.savez_compressed(OUTD / f"labels_{a_.fold}" / f"pair_{k:04d}.npz", **labels)
        fm.write_text(json.dumps(row, indent=1))                 # written last = the pair is complete
        done += 1
        sd = row["scene_draw"]
        if done % 10 == 1:
            print(f"[{time.time() - T0:6.0f}s] {k:4d} {nm[:28]:28s} val {int(pk['val'])} LR {sd['LR']:.2f} T {row['T_lum_med']:.3f} "
                  f"(redraws {sd.get('vd_redraws', 0)}) VD {row['VD_gen']:.1f} b {row['b_raw']:.2f} jpg {row['jpg_med_smoke']:.2f} "
                  f"(target {sd['jpg_med_target']:.2f}) clip {row['jpg_clip_smoke']:.4f} kap {sd['kappa_mode'][:4]}", flush=True)
    print(f"[R5FOLD] fold {a_.fold} shard {a_.shard}: {done} pairs in {time.time() - T0:.0f}s", flush=True)
