"""The predictor: a U-Net that reads the encoded RAW view and outputs per-block log-gains and one transmission.

Encoder: five levels at 1/2 to 1/32 resolution with 16, 32, 64, 128 and 256 channels. Each level downsamples
with a strided 3x3 convolution, merges a shallow feature of the area-downscaled input (as in ConvIR) and applies
two residual blocks (bottleneck blocks at the two deepest levels). The decoder ends at 1/8 resolution.
  rho head : two 3x3 convolutions on the 1/8 features, one log-gain per 8x8 block and channel.
  t head   : a perceptron with 128 hidden units on the mean and standard deviation of the 1/32 features.
The last layers of both heads start at zero.

A full-resolution decoder, a per-pixel head and a 1/16 head are also constructed. They are not used by the
forward pass; they are kept so that a fixed seed gives the same initial weights as in the paper's experiments
and so that the checkpoints keep their layout (1.8M parameters in total).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CH = (16, 32, 64, 128, 256)
N_GLOBAL = 24       # outputs of the perceptron; output 0 is the transmission
T_MIN, T_INIT = 0.05, 0.98


def _kaiming(m, gain_relu=True, scale=1.0):
    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu" if gain_relu else "linear")
    with torch.no_grad():
        m.weight.mul_(scale)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


def norm(c):
    return nn.BatchNorm2d(c)


class RB(nn.Module):
    """Residual block, pre-norm: x + conv3x3(GELU(conv3x3(BN(x))))."""

    def __init__(self, c):
        super().__init__()
        self.n = norm(c)
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        _kaiming(self.c1)
        _kaiming(self.c2, False, 0.1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(self.n(x))))


class BRB(nn.Module):
    """Bottleneck residual block, pre-norm: x + 1x1(GELU(3x3(GELU(1x1(BN(x)))))), C/2 inside."""

    def __init__(self, c):
        super().__init__()
        m = c // 2
        self.n = norm(c)
        self.a, self.b, self.c = nn.Conv2d(c, m, 1), nn.Conv2d(m, m, 3, padding=1), nn.Conv2d(m, c, 1)
        _kaiming(self.a)
        _kaiming(self.b)
        _kaiming(self.c, False, 0.1)

    def forward(self, x):
        return x + self.c(F.gelu(self.b(F.gelu(self.a(self.n(x))))))


def block(c, level):
    return RB(c) if level < 3 else BRB(c)


class SCM(nn.Module):
    """Shallow feature of the area-downscaled input."""

    def __init__(self, c):
        super().__init__()
        m = max(c // 4, 4)
        self.c1, self.c2 = nn.Conv2d(3, m, 3, padding=1), nn.Conv2d(m, m, 3, padding=1)
        _kaiming(self.c1)
        _kaiming(self.c2)
        self.out = m

    def forward(self, x):
        return F.gelu(self.c2(F.gelu(self.c1(x))))


class Backbone(nn.Module):
    """Encoder (1/2 ... 1/32) and decoder to 1/8."""

    def __init__(self, ch=CH, nblk=2, ndec=2):
        super().__init__()
        self.ch = ch
        cin = [3] + list(ch[:-1])
        self.down = nn.ModuleList([nn.Conv2d(cin[l], ch[l], 3, stride=2, padding=1) for l in range(5)])
        self.dn = nn.ModuleList([norm(ch[l]) for l in range(5)])
        self.scm = nn.ModuleList([SCM(ch[l]) for l in range(5)])
        self.merge = nn.ModuleList([nn.Conv2d(ch[l] + self.scm[l].out, ch[l], 1) for l in range(5)])
        self.enc = nn.ModuleList([nn.Sequential(*[block(ch[l], l) for _ in range(nblk)]) for l in range(5)])
        for m in list(self.down):
            _kaiming(m)
        for m in list(self.merge):
            _kaiming(m, False)
        self.up = nn.ModuleList([nn.Conv2d(ch[4], ch[3], 1), nn.Conv2d(ch[3], ch[2], 1)])
        self.un = nn.ModuleList([norm(ch[3]), norm(ch[2])])
        self.dmerge = nn.ModuleList([nn.Conv2d(2 * ch[3], ch[3], 1), nn.Conv2d(2 * ch[2], ch[2], 1)])
        self.dec = nn.ModuleList([nn.Sequential(*[block(ch[3], 3) for _ in range(ndec)]),
                                  nn.Sequential(*[block(ch[2], 2) for _ in range(ndec)])])
        for m in list(self.up):
            _kaiming(m)
        for m in list(self.dmerge):
            _kaiming(m, False)

    def forward(self, x):
        """x (B, 3, H, W), H and W multiples of 32 -> (1/32 features, 1/16 features, 1/8 features)."""
        f = x
        feats = []
        for l in range(5):
            xi = F.avg_pool2d(x, 2 ** (l + 1))
            f = F.gelu(self.dn[l](self.down[l](f)))
            f = self.merge[l](torch.cat([f, self.scm[l](xi)], 1))
            f = self.enc[l](f)
            feats.append(f)
        deep = feats[4]
        z = F.gelu(self.un[0](self.up[0](F.interpolate(deep, scale_factor=2, mode="bilinear", align_corners=False))))
        z16 = self.dec[0](self.dmerge[0](torch.cat([z, feats[3]], 1)))
        z = F.gelu(self.un[1](self.up[1](F.interpolate(z16, scale_factor=2, mode="bilinear", align_corners=False))))
        z8 = self.dec[1](self.dmerge[1](torch.cat([z, feats[2]], 1)))
        return deep, z16, z8


class Predictor(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.bb = Backbone(ch)
        # Full-resolution decoder and per-pixel / 1/16 heads: constructed, not used (see the module docstring).
        cin, cout, cskip, lev = (ch[2], ch[1], ch[0]), (ch[1], ch[0], ch[0]), (ch[1], ch[0], 3), (1, 0, 0)
        self.up = nn.ModuleList([nn.Conv2d(cin[k], cout[k], 1) for k in range(3)])
        self.un = nn.ModuleList([norm(cout[k]) for k in range(3)])
        self.dmerge = nn.ModuleList([nn.Conv2d(cout[k] + cskip[k], cout[k], 1) for k in range(3)])
        self.dec = nn.ModuleList([nn.Sequential(*[block(cout[k], lev[k]) for _ in range(2)]) for k in range(3)])
        for m in list(self.up):
            _kaiming(m)
        for m in list(self.dmerge):
            _kaiming(m, False)
        self.th = nn.Conv2d(ch[0], 1, 3, padding=1)
        nn.init.zeros_(self.th.weight)
        with torch.no_grad():
            p = (T_INIT - T_MIN) / (1 - T_MIN)
            self.th.bias.fill_(math.log(p / (1 - p)))
        self.ah = nn.Sequential(nn.Conv2d(ch[3], 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 3, padding=1))
        _kaiming(self.ah[0])
        nn.init.zeros_(self.ah[2].weight)
        nn.init.zeros_(self.ah[2].bias)
        # t head: perceptron on the mean and standard deviation of the 1/32 features (output 0 is used).
        self.mlp = nn.Sequential(nn.Linear(2 * ch[4], 128), nn.ReLU(inplace=True), nn.Linear(128, N_GLOBAL))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        # rho head on the 1/8 features.
        self.rh = nn.Sequential(nn.Conv2d(ch[2], 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 3, padding=1))
        _kaiming(self.rh[0])
        nn.init.zeros_(self.rh[2].weight)
        nn.init.zeros_(self.rh[2].bias)

    def forward(self, e, amp=True):
        """e: encoded view (B, 3, H, W), H and W multiples of 32 -> (raw log-gains at 1/8 (B, 3, H/8, W/8),
        raw global outputs (B, 24))."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            deep, z16, z8 = self.bb(e)
        deep, z16, z8 = deep.float(), z16.float(), z8.float()
        r = self.rh(z8)
        p = self.mlp(torch.cat([deep.mean((2, 3)), deep.std((2, 3))], 1))
        return r, p


def build(seed=None):
    """Construct the predictor on the CPU; with a seed, the initial weights are those of the paper's runs."""
    if seed is not None:
        torch.manual_seed(seed)
    return Predictor()


def load(path, device):
    net = Predictor()
    net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return net.to(device).eval()
