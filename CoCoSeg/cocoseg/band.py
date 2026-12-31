"""Learned boundary-band score.

Let phi(v) be the signed distance from pixel v to the predicted boundary (positive outside). A small
convolutional network maps the segmenter's outputs to three fields per structure, a shift mu(v) and
two positive scales w_out(v), w_in(v), and

    a(v) = h(phi(v) - mu(v); w_out(v))      price of v being foreground
    b(v) = h(mu(v) - phi(v); w_in(v))       price of v being background
    S_band(x, y) = max_v max( y(v) a(v), (1 - y(v)) b(v), 0 )
    h(e; w) = e / w              for e <= w
              1 + (e - w) / s    for e > w

Up to the threshold 1 the band grows in proportion to the learned width. Past it, every band grows by
the same step s: an error the network did not foresee then costs a few pixels everywhere instead of
multiplying all widths. The set {S_band <= 1} does not depend on s, so the fields are trained first
(at the threshold 1) and s is chosen afterwards, on the same data part D.

S_band is a maximum of functions that are linear in the mask y, hence convex on [0, 1]^V, and its
sublevel set {S_band <= tau} is exactly {inner(tau) subset Y subset outer(tau)} with

    outer(tau) = {a <= tau},   inner(tau) = {b > tau}.

The prices are increasing functions of the distance and do not depend on y, so nothing changes in the
convexity argument. With mu = 0 and constant scales this is the morphological margin (distance-transform) score, which
is also the initialisation. A "unit" is what the guarantee is about: an image, or a patient whose
images must all be covered at once. Arrays are shaped (units, views, structures, H, W).
"""
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .segnet import conv_bn
from .train_seg import GOV

DEV = "cuda"
SCALE = 0.02            # one unit of mu and w is this fraction of the image side


def boundary_distance(prob):
    """phi: distance to the predicted mask, positive outside, in pixels. An empty prediction is
    replaced by its most probable pixel so that the distance is always defined."""
    m = (prob > 0.5).astype(np.uint8)
    if not m.any():
        m[np.unravel_index(int(np.argmax(prob)), prob.shape)] = 1
    if m.all():
        return -np.full(prob.shape, float(max(prob.shape)), np.float32)
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return out - cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def make_inputs(images, prob, spread, dist):
    """Network input at half resolution: image, and per structure logit, view spread, phi and the
    segmenter's own distance map. images (n,H,W,3) uint8; prob (n,K,H,W); spread, dist (n,K,H/2,W/2)."""
    n, k, h, w = prob.shape
    out = np.empty((n, 3 + 4 * k, h // 2, w // 2), np.float16)
    for i in range(n):
        out[i, :3] = (cv2.resize(images[i], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                      .transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)
        for j in range(k):
            p = prob[i, j].astype(np.float32)
            ph = cv2.resize(p, (w // 2, h // 2), interpolation=cv2.INTER_AREA).clip(1e-4, 1 - 1e-4)
            out[i, 3 + 4 * j] = np.log(ph / (1 - ph)) / 4
            out[i, 4 + 4 * j] = spread[i, j].astype(np.float32) * 5
            out[i, 5 + 4 * j] = np.clip(boundary_distance(p)[::2, ::2] / (0.15 * h), -1, 2)
            out[i, 6 + 4 * j] = dist[i, j]
    return out


class FieldNet(nn.Module):
    """Small U-Net that works at half of its input resolution (the fields are smooth). The last layer
    starts at zero, so training starts from constant margins."""

    def __init__(self, c_in, k, width=32, adaptive=True):
        super().__init__()
        self.adaptive = adaptive
        c = [width, width * 2, width * 3, width * 4]
        self.k = k
        self.stem = nn.Sequential(conv_bn(c_in * 4, c[0]), conv_bn(c[0], c[0]))
        self.down = nn.ModuleList([nn.Sequential(conv_bn(c[i], c[i + 1]), conv_bn(c[i + 1], c[i + 1]))
                                   for i in range(3)])
        self.glob = nn.Sequential(nn.Linear(c[3], c[3]), nn.GELU(), nn.Linear(c[3], c[3]))
        self.drop = nn.Dropout2d(0.1)
        self.up = nn.ModuleList([nn.Sequential(conv_bn(c[i + 1] + c[i], c[i]), conv_bn(c[i], c[i]))
                                 for i in (2, 1, 0)])
        self.head = nn.Conv2d(c[0], 3 * k, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if not self.adaptive:         # ablation: dataset-level constants, the bias of the last layer
            return self.split(self.head.bias.float().view(1, -1, 1, 1).expand(len(x), -1, *x.shape[-2:]))
        skips = [self.stem(F.pixel_unshuffle(x, 2))]
        for d in self.down:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        y = self.drop(y + self.glob(y.mean((2, 3)))[..., None, None])
        for u in self.up:
            s = skips.pop()
            y = u(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.split(F.interpolate(self.head(y).float(), scale_factor=2, mode="bilinear", align_corners=False))

    def split(self, o):
        o = o.reshape(o.shape[0], 3, self.k, *o.shape[-2:])
        mu = 3.0 * torch.tanh(o[:, 0] / 3.0)
        return mu, o[:, 1].clamp(-3.5, 4.5), o[:, 2].clamp(-3.5, 4.5)     # shift, log w_out, log w_in


def step(phi, tail):
    """Growth step s past the threshold 1, in units of SCALE * image side: one unit, or a tenth of the
    root of the predicted area, per image and structure; None gives purely proportional growth."""
    if tail == "const":
        return torch.ones_like(phi[..., :1, :1])
    if tail == "size":
        h = phi.shape[-1]
        area = (phi <= 0).sum((-2, -1), keepdim=True) / h ** 2                  # fraction of the image
        return area.clamp_min(25 / 352 ** 2).sqrt() / 10 / SCALE
    return None


def ab(phi, mu, lo, li, s):
    """Price fields; phi in units of SCALE * image side."""
    def price(e, logw):
        w = torch.exp(logw)
        return e / w if s is None else torch.where(e <= w, e / w, 1 + (e - w) / s)
    return price(phi - mu, lo), price(mu - phi, li)


def unit_scores(a, b, y, topk=1):
    """Band score of every unit. a, b, y are (units, anything...); topk > 1 averages the largest
    prices, which spreads the training gradient over more than one pixel."""
    s = torch.where(y > 0.5, a, b).flatten(1)
    if topk == 1:
        return s.amax(1).clamp_min(0)
    return s.topk(topk, dim=1).values.mean(1).clamp_min(0)


def train_fields(X, PHI, Y, *, alpha=0.1, views=1, flips=(True, True), epochs=40, batch=24, lr=2e-3, wd=1e-3,
                 width=32, seed=0, t_size=0.15, t_miss=0.15, topk=8, use_shift=True, use_scale=True,
                 adaptive=True, symmetric=False, log=None):
    """Minimise the soft band size subject to a soft miss rate of alpha (threshold fixed at 1).

    X (n, C, h, w), PHI and Y (n, K, h, w) with n = units * views. The constraint is handled by a
    dual variable that grows while the training miss rate is above alpha and shrinks below it.
    The flags switch parts off for the ablation study."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_units, (k, h, w) = len(X) // views, PHI.shape[1:]
    net = FieldNet(X.shape[1], k, width, adaptive).to(DEV)
    ema = FieldNet(X.shape[1], k, width, adaptive).to(DEV)
    ema.load_state_dict(net.state_dict())
    ema_t = [v for v in ema.state_dict().values() if v.dtype.is_floating_point]
    net_t = [v for v in net.state_dict().values() if v.dtype.is_floating_point]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    unit = SCALE * 2 * h                                    # phi is in full-resolution pixels
    per = max(4, batch // views)
    steps = max(1, n_units // per)
    dual, hist = 2.0, []
    # start from the constant margin whose miss rate on the training units is alpha
    with torch.no_grad():
        s0 = []
        for i in range(0, n_units, per):
            sl = slice(i * views, (i + per) * views)
            phi = PHI[sl].float() / unit
            s0.append(unit_scores(phi.reshape(-1, views * k * h * w), -phi.reshape(-1, views * k * h * w),
                                  Y[sl].reshape(-1, views * k * h * w)))
        q0 = float(torch.quantile(torch.cat(s0), 1 - alpha))
        for m in (net, ema):
            m.head.bias.view(3, k)[1:] = math.log(max(q0, 0.2))
    it, total = 0, epochs * steps
    for ep in range(epochs):
        net.train()
        order = rng.permutation(n_units)
        acc = np.zeros(3)
        for s in range(steps):
            u = order[s * per:(s + 1) * per]
            idx = torch.from_numpy((u[:, None] * views + np.arange(views)).ravel()).to(DEV)
            x, phi, y = X[idx].float(), PHI[idx].float() / unit, Y[idx].float()
            for ok, dim in zip(flips, (3, 2)):
                if ok and rng.random() < 0.5:
                    x, phi, y = x.flip(dim), phi.flip(dim), y.flip(dim)
            if all(flips) and rng.random() < 0.5:
                x, phi, y = (t.transpose(2, 3) for t in (x, phi, y))
            if rng.random() < 0.5:
                x = torch.cat([x[:, :3] * (1 + 0.3 * (torch.rand(len(x), 1, 1, 1, device=DEV) - 0.5))
                               + 0.2 * (torch.rand(len(x), 1, 1, 1, device=DEV) - 0.5), x[:, 3:]], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mu, lo, li = net(x)
            mu, lo, li = restrict(mu, lo, li, use_shift, use_scale, symmetric)
            a, b = ab(phi, mu, lo, li, None)      # {S <= 1} is the same set for every growth step
            band = torch.sigmoid((1 - a) / t_size) * torch.sigmoid((1 - b) / t_size)
            # band area over the square root of the predicted area: a mean band width in pixels
            size = band.sum((2, 3)) / (phi <= 0).sum((2, 3)).clamp_min(25).sqrt()
            size = size.mean()
            S = unit_scores(a.reshape(len(u), -1), b.reshape(len(u), -1), y.reshape(len(u), -1), topk)
            miss = torch.sigmoid((S - 1) / t_miss).mean()
            smooth = 1e-3 * ((lo[..., 1:] - lo[..., :-1]).abs().mean() + (li[..., 1:] - li[..., :-1]).abs().mean()
                             + (lo[..., 1:, :] - lo[..., :-1, :]).abs().mean()
                             + (li[..., 1:, :] - li[..., :-1, :]).abs().mean())
            loss = torch.log(size) + dual * miss + smooth
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (it + 1) / 100) * 0.5 * (1 + math.cos(math.pi * it / total))
            opt.step()
            hard = float((S > 1).float().mean())
            dual = float(np.clip(dual * math.exp(0.05 * (hard - alpha) / alpha), 0.3, 60.0))
            with torch.no_grad():
                torch._foreach_lerp_(ema_t, net_t, 1 - min(0.995, (1 + it) / (10 + it)))
            it += 1
            acc += [float(size.detach()), hard, dual]
            GOV()
        hist.append(acc / steps)
        if log and (ep % 10 == 9 or ep == 0):
            log(f"    epoch {ep + 1}: size {hist[-1][0]:.3f} miss {hist[-1][1]:.3f} dual {hist[-1][2]:.2f}", flush=True)
    ema.eval()
    ema.flags = (use_shift, use_scale, symmetric)
    ema.history = np.array(hist)
    return ema


def restrict(mu, lo, li, use_shift, use_scale, symmetric):
    """Ablation switches: no shift, one scale per image, equal inner and outer scale."""
    if not use_shift:
        mu = torch.zeros_like(mu)
    if not use_scale:                 # one value per image and structure
        mu, lo, li = (t.mean((2, 3), keepdim=True).expand_as(t) for t in (mu, lo, li))
    if symmetric:
        lo = li = 0.5 * (lo + li)
    return mu, lo, li


@torch.no_grad()
def fields(nets, X, batch=32):
    """Average (mu, log w_out, log w_in) of several networks at half resolution, as float16."""
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(DEV).float()
        acc = 0.0
        for n in nets:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = n(x)
            acc = acc + torch.stack(restrict(*o, *n.flags), 1) / len(nets)
        out.append(acc.half().cpu())
    return torch.cat(out)                               # (n, 3, K, h, w)


def full_resolution(f, phi, tail):
    """Price fields at full resolution from half-resolution fields f (3, K, h, w) and phi (K, H, W)."""
    H, W = phi.shape[-2:]
    up = F.interpolate(f.to(DEV).float(), size=(H, W), mode="bilinear", align_corners=False)
    phi = phi.to(DEV).float() / (SCALE * H)
    return ab(phi, up[0], up[1], up[2], step(phi, tail))
