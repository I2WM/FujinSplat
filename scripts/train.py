#!/usr/bin/env python3
"""Train the predictor of one fold on its simulated pairs (Eq. (5)).

    L = || Gamma(J_hat) - Gamma(J) ||_1 + 0.2 || rho - rho* ||_1 + | log t - log t* |

Gamma is the display encoding of the simulated targets. The image term has no path to t; t is learned from its
label alone (as the luminance transmission sum_c y_c t^kappa_c). Batch 8 of 256 x 256 crops, Adam with learning
rate 4e-4, 1,000 warm-up iterations and cosine decay, 10,000 iterations, seed 1. The checkpoint with the lowest
image term on the noisy simulated validation pairs is kept.

    python scripts/train.py --fold-dir <simulated fold> --fold Hinoki --out runs/train/Hinoki
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fujinsplat import network, simdata
from fujinsplat.common import pad32
from fujinsplat.display import VCAP, display_encoding
from fujinsplat.removal import BLOCK, block_means, forward

FOLDS = ["Akikaze", "Futaba", "Hinoki", "Koharu", "Midori", "Natsume", "Shirohana", "Tsubaki"]


def masked_l1(y, t, m):
    m = m.float()
    return ((y - t).abs() * m).sum() / (m.sum() * 3).clamp_min(1.0)


def rho_target(vc, m, aux, s):
    """rho* = log of the clean-to-hazy ratio of block means; valid blocks lie >= 90 % inside the loss mask."""
    C = display_encoding(vc.device)
    Pp = pad32(C.from8(vc.clamp(max=VCAP)) * s.view(-1, 1, 1, 1))[0]
    mp = pad32(m.float())[0]
    GP, Gm = block_means(Pp, aux["wlp"], BLOCK), F.avg_pool2d(mp, BLOCK)
    Gz = aux["G"]
    ok = (Gm >= 0.9) & (GP.amin(1, keepdim=True) > 1e-6) & (Gz.amin(1, keepdim=True) > 1e-6)
    return torch.log(GP.clamp_min(1e-6) / Gz.clamp_min(1e-6)), ok


def rho_loss(aux, tgt, ok):
    okf = ok.float()
    return ((aux["rho"] - tgt).abs().mean(1, keepdim=True) * okf).sum() / okf.sum().clamp_min(1.0)


def t_loss(aux, labels):
    target = labels[:, 0, 0, 0].view(-1, 1, 1, 1).clamp_min(1e-5).log()
    valid = torch.ones_like(target, dtype=torch.bool)
    pred = aux["Tlum"].clamp_min(1e-5).log()
    return (pred - target).abs()[valid].mean()


def losses(net, z, cl, s, vc, m, lab, lam_rho):
    e, _, _, aux = forward(net, z, cl, s, protect=lab[1][:, 1:2])
    l1 = masked_l1(e.clamp(0, 1), vc, m)
    tgt, ok = rho_target(vc, m, aux, s)
    lr_ = rho_loss(aux, tgt, ok)
    lt = t_loss(aux, lab[1])
    loss = l1 + lam_rho * lr_ + lt
    return loss, l1, e, aux, {"rho": lr_, "Tlog": lt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold-dir", type=Path, required=True)
    ap.add_argument("--fold", required=True, choices=FOLDS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lam-rho", type=float, default=0.2)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N pairs (code checks).")
    ap.add_argument("--stop", type=int, default=0, help="Stop after N iterations without evaluation (code checks).")
    a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.RandomState(a.seed)
    torch.backends.cudnn.benchmark = True
    (a.out / "ckpt").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    net = network.build().to(dev)
    print(f"parameters {sum(p.numel() for p in net.parameters())}", flush=True)
    S = simdata.SimFold(a.fold_dir, a.fold, dev, limit=a.limit)
    print(f"{a.fold}: {len(S.train)} training pairs, {len(S.val)} validation pairs, noise rooms {S.nrooms}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.999))

    def lr_at(it):
        if it < a.warm:
            return a.lr * (it + 1) / a.warm
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * (it - a.warm) / max(1, a.steps - a.warm)))

    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    bufs = [b for b in net.buffers() if b.dtype.is_floating_point]
    good = [b.detach().clone() for b in bufs]

    @torch.no_grad()
    def evaluate():
        net.eval()
        out = {}
        for name, noise in (("noisy", True), ("clean", False)):
            l1s, pss, tn, tl = [], [], [], []
            for i in S.val:
                z, cl, s, vc, m, lab = S.val_pair(i, noise=noise)
                _, l1, e, aux, _ = losses(net, z, cl, s, vc, m, lab, a.lam_rho)
                y = e.clamp(0, 1)
                l1s.append(float(l1))
                mse = float((((y - vc) ** 2) * m.float()).sum() / (m.float().sum() * 3))
                pss.append(10 * math.log10(1 / max(mse, 1e-12)))
                tn.append(float(aux["Tlum"].median()))
                tl.append(float(S.scalar[i, 0]))
            tn, tl = np.array(tn), np.array(tl)
            out[name] = {"mean_l1": float(np.mean(l1s)), "psnr": float(np.mean(pss)), "n": len(l1s),
                         "T_net_med": float(np.median(tn)), "T_lab_med": float(np.median(tl))}
        net.train()
        return out

    curve = []
    if not a.stop:
        curve.append({"it": 0, "val": evaluate()})
        torch.save(net.state_dict(), a.out / "ckpt" / f"{a.fold}_it0.pt")
    # The image term passes no gradient to the t head; the label term does.
    net.eval()
    z0, cl0, s0, vc0, m0, lab0 = S.val_pair(S.val[0], noise=True)
    e0, _, _, aux0 = forward(net, z0, cl0, s0)
    li0 = masked_l1(e0.clamp(0, 1), vc0, m0)
    g0 = torch.autograd.grad(li0, list(net.mlp.parameters()), allow_unused=True, retain_graph=True)
    assert all(g is None or not bool(g.abs().any()) for g in g0)
    g1 = torch.autograd.grad(t_loss(aux0, lab0[1]), list(net.mlp.parameters()), allow_unused=True)
    assert any(g is not None and bool(g.abs().any()) for g in g1)
    del z0, cl0, s0, vc0, m0, lab0, e0, aux0, li0, g0, g1
    net.train()

    run_l, skipped, nonfinite = [], [], []
    n_it = a.stop or a.steps
    for it in range(n_it):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(it)
        z, cl, s, vc, m, tl, al = simdata.batch(S, a.bs, rng)
        loss, l1, _, _, extra = losses(net, z, cl, s, vc, m, (tl, al), a.lam_rho)
        opt.zero_grad(set_to_none=True)
        if not bool(torch.isfinite(loss)):
            nonfinite.append(it)
            with torch.no_grad():
                for b, gc in zip(bufs, good):
                    b.copy_(gc)
            run_l.append(float("nan"))
            continue
        s0 = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < s0:
            skipped.append(it)
        with torch.no_grad():
            if all(bool(torch.isfinite(b).all()) for b in bufs):
                for b, gc in zip(bufs, good):
                    gc.copy_(b)
            else:
                nonfinite.append(it)
                for b, gc in zip(bufs, good):
                    b.copy_(gc)
        run_l.append(float(l1))
        if (it + 1) % 100 == 0:
            print(f"  it {it + 1} l1 {np.nanmean(run_l[-100:]):.4f} rho {float(extra['rho']):.3f} "
                  f"Tlog {float(extra['Tlog']):.3f} lr {lr_at(it):.2e} ({time.time() - t0:.0f}s)", flush=True)
        if not a.stop and ((it + 1) % a.every == 0 or it + 1 == n_it):
            res = evaluate()
            curve.append({"it": it + 1, "train_l1": float(np.nanmean(run_l)), "val": res})
            torch.save(net.state_dict(), a.out / "ckpt" / f"{a.fold}_it{it + 1}.pt")
            print(f"it {it + 1} val L1 noisy {res['noisy']['mean_l1']:.5f} clean {res['clean']['mean_l1']:.5f} "
                  f"| T_lum net {res['noisy']['T_net_med']:.3f} label {res['noisy']['T_lab_med']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            run_l = []
            (a.out / "curve.json").write_text(json.dumps(curve, indent=1))
    if a.stop:
        torch.save(net.state_dict(), a.out / "ckpt" / f"{a.fold}_stop{a.stop}.pt")
        return
    best = min([c for c in curve if c["it"] > 0], key=lambda c: c["val"]["noisy"]["mean_l1"])
    result = dict(fold=a.fold, best_it=best["it"], best_ckpt=str(a.out / "ckpt" / f"{a.fold}_it{best['it']}.pt"),
                  val_best=best["val"], steps=a.steps, skipped=len(skipped), nonfinite=len(nonfinite),
                  seconds=time.time() - t0, args={k: str(v) for k, v in vars(a).items()})
    (a.out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"DONE {a.fold}: best iteration {best['it']}", flush=True)


if __name__ == "__main__":
    main()
