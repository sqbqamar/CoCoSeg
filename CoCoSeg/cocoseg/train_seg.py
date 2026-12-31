"""Segmentation training with GPU-side augmentation, EMA weights and cosine schedule.

`fit` trains on arrays and returns the EMA model. There is no test-set (or validation-set)
checkpoint selection: the last EMA weights are used, so every reported number is free of
selection on the evaluation images.
"""
import ctypes
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .segnet import SegNet, seg_loss

DEV = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def signed_distance(masks, clip=0.15):
    """Signed distance (positive inside) in units of image side, divided by clip, limited to [-1, 1];
    stored at half resolution as int8 (x 127) so that the whole training set fits on the GPU."""
    n, k, h, w = masks.shape
    out = np.empty((n, k, h // 2, w // 2), np.int8)
    for i in range(n):
        for j in range(k):
            m = masks[i, j]
            if m.any():
                d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
            else:
                d = np.full((h, w), -h, np.float32)
            out[i, j] = np.round(127 * np.clip(d[::2, ::2] / (clip * h), -1, 1))
    return out

def augment(x, y, d, cfg):
    """Random affine on image, mask and distance map together; colour changes on the image only."""
    b, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.rand(b, device=dev) * (hi - lo) + lo
    ang = r(-cfg["rot"], cfg["rot"]) * math.pi / 180
    sc = torch.exp(r(-cfg["scale"], cfg["scale"]))
    fx = torch.where(torch.rand(b, device=dev) < cfg["hflip"], -1.0, 1.0)
    fy = torch.where(torch.rand(b, device=dev) < cfg["vflip"], -1.0, 1.0)
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c * fx, -s * fy, r(-cfg["shift"], cfg["shift"])], 1),
                         torch.stack([s * fx, c * fy, r(-cfg["shift"], cfg["shift"])], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()
    d = F.grid_sample(d + 1, grid, mode="bilinear", padding_mode="zeros", align_corners=False) - 1
    d = (d * sc.view(-1, 1, 1, 1)).clamp(-1, 1)
    j = cfg["colour"]
    v = lambda t: t.view(-1, 1, 1, 1)
    x = x * v(1 + r(-j, j))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * v(1 + r(-j, j)) + m
    g = x.mean(1, keepdim=True)
    x = (x - g) * v(1 + r(-j, j)) + g
    x = x * (1 + (torch.rand(b, 3, 1, 1, device=dev) - 0.5) * 2 * cfg.get("tint", 0.0))
    x = x.clamp(0, 1)
    x = torch.where(v(torch.rand(b, device=dev)) < 0.3, x.clamp_min(1e-4) ** v(torch.exp(r(-0.4, 0.4))), x)
    if cfg.get("blur", 0) > 0 and torch.rand(1).item() < cfg["blur"]:
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return x, y, d


AUG = {
    "polyp": dict(rot=90, scale=0.25, shift=0.1, hflip=0.5, vflip=0.5, colour=0.3, tint=0.08, blur=0.15),
    "isic": dict(rot=180, scale=0.25, shift=0.1, hflip=0.5, vflip=0.5, colour=0.25, tint=0.05, blur=0.1),
    "camus": dict(rot=15, scale=0.15, shift=0.08, hflip=0.0, vflip=0.0, colour=0.3, tint=0.0, blur=0.1),
    "refuge": dict(rot=20, scale=0.2, shift=0.08, hflip=0.5, vflip=0.0, colour=0.35, tint=0.12, blur=0.2),
}


def wait_for_power(log, min_charge=40):
    """On an unplugged laptop, pause between epochs while the battery is below min_charge percent."""
    if os.name != "nt":
        return
    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("charge", ctypes.c_ubyte),
                    ("saver", ctypes.c_byte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    st, told = Status(), False
    while ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)) and st.ac == 0 and st.charge < min_charge:
        if not told:
            log(f"paused: on battery at {st.charge}%", flush=True)
            told = True
        time.sleep(30)
    if told:
        log("power is back, continuing", flush=True)

class Governor:
    """Work-rest cycles for a laptop GPU that is limited by heat.

    Rests have to be long enough for the clocks to fall, because an idle GPU at full clock still
    heats. The best cycle depends on the cooling, so it is measured: every pattern is tried for a
    few minutes, then the fastest one is kept and the others are tried again now and then."""
    PATTERNS = [(0, 0), (12, 8), (20, 10), (20, 20), (12, 16), (40, 20)]      # seconds of work, of rest

    def __init__(self, period=150):
        self.period, self.rest, self.units, self.h = period, 0.0, 0.0, None
        self.speed, self.tried = [None] * len(self.PATTERNS), [0] * len(self.PATTERNS)
        self.arm, self.t_arm, self.t_work, self.rounds = 1, None, None, 0
        try:
            self.lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
            h = ctypes.c_void_p()
            if self.lib.nvmlInit_v2() == 0 and self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
                self.h = h
        except OSError:
            pass

    def temperature(self):
        t = ctypes.c_uint()
        return t.value if self.h and self.lib.nvmlDeviceGetTemperature(self.h, 0, ctypes.byref(t)) == 0 else 0

    def choose(self):
        v = self.units / (time.time() - self.t_arm)
        k = self.arm
        self.speed[k] = v if self.speed[k] is None else 0.5 * self.speed[k] + 0.5 * v
        self.tried[k] += 1
        self.rounds += 1
        new = [i for i, q in enumerate(self.speed) if q is None]
        order = sorted((i for i in range(len(self.speed)) if self.speed[i] is not None), key=lambda i: -self.speed[i])
        self.arm = new[0] if new else (order[1 + self.rounds // 8 % 2] if self.rounds % 8 == 0 else order[0])
        self.t_arm, self.units = time.time(), 0.0

    def __call__(self, units=1.0):
        """Call after every step with its amount of work."""
        now = time.time()
        if self.t_arm is None or now - self.t_work > 60:                       # start, or back from other work
            self.t_arm, self.t_work, self.units = now, now, 0.0
        self.units += units
        work, rest = self.PATTERNS[self.arm]
        if self.temperature() >= 93:
            work, rest = 0.1, 30
        if rest and now - self.t_work >= work:
            torch.cuda.synchronize()
            time.sleep(rest)
            self.rest += rest
            self.t_work = time.time()
        elif not rest:
            self.t_work = now
        if time.time() - self.t_arm > self.period:
            self.choose()

    def state(self):
        return " ".join(f"{w}/{r}:{v:.1f}" for (w, r), v in zip(self.PATTERNS, self.speed) if v is not None)


GOV = Governor()


def fit(images, masks, name, *, epochs, batch=8, lr=2e-4, wd=0.05, backbone="pvt_v2_b2", seed=0,
        multiscale=(1.0,), ema_decay=0.998, log=print, tag="", checkpoint=None):
    """Trains on uint8 arrays and returns the EMA model. With a checkpoint path the run saves its
    full state every four epochs and continues from there after an interruption."""
    wait_for_power(log)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # fail instead of silently spilling into slow shared memory
    torch.cuda.set_per_process_memory_fraction(0.88)
    torch.cuda.empty_cache()
    model = SegNet(masks.shape[1], backbone).to(DEV).to(memory_format=torch.channels_last)
    ema = SegNet(masks.shape[1], backbone, pretrained=False).to(DEV).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.param_groups(lr, wd), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    # every floating-point tensor of the two networks (weights and batch-norm statistics)
    ema_t = [v for v in ema.state_dict().values() if v.dtype.is_floating_point]
    model_t = [v for v in model.state_dict().values() if v.dtype.is_floating_point]
    n, steps, s = len(images), len(images) // batch, images.shape[1]
    total, warm = epochs * steps, 2 * steps
    mean, std, cfg = MEAN.to(DEV), STD.to(DEV), AUG[name]
    X, Y, D = (torch.from_numpy(a).to(DEV) for a in (images, masks, signed_distance(masks)))
    del images, masks
    it, start, t0, GOV.rest = 0, 0, time.time(), 0.0
    resume = checkpoint.with_suffix(".resume") if checkpoint is not None else None
    if resume is not None and resume.exists():
        st = torch.load(resume, map_location=DEV, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        it, start, rng = st["it"], st["epoch"], st["rng"]
        torch.set_rng_state(st["cpu_rng"].cpu())
        torch.cuda.set_rng_state(st["gpu_rng"].cpu())
        log(f"{tag} resumed after epoch {start}", flush=True)
        del st
    for ep in range(start, epochs):
        model.train()
        order, tot = torch.from_numpy(rng.permutation(n)).to(DEV), 0.0
        for b in range(steps):
            idx = order[b * batch:(b + 1) * batch]
            with torch.no_grad():
                x = X[idx].permute(0, 3, 1, 2).float() / 255
                y = Y[idx].float()
                d = F.interpolate(D[idx].float() / 127, size=(s, s), mode="bilinear", align_corners=False)
                x, y, d = augment(x, y, d, cfg)
                f = float(rng.choice(multiscale))
                if f != 1.0:
                    t = int(round(s * f / 32) * 32)
                    x = F.interpolate(x, size=(t, t), mode="bilinear", align_corners=False)
                    y = (F.interpolate(y, size=(t, t), mode="bilinear", align_corners=False) > 0.5).float()
                    d = F.interpolate(d, size=(t, t), mode="bilinear", align_corners=False)
                x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            k = it / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * max(k, 1e-3)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, sdf, aux = model(x)
            loss = seg_loss((logit.float(), sdf.float(), [a.float() for a in aux]), y, d)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_t, model_t, 1 - min(ema_decay, (1 + it) / (10 + it)))
            tot = tot + loss.detach()
            it += 1
            GOV(len(x) * (x.shape[-1] / 352) ** 2)
        if ep % 5 == 4 or ep in (start, epochs - 1):
            log(f"{tag} epoch {ep + 1}/{epochs} loss {float(tot) / steps:.4f} "
                f"{(time.time() - t0) / (ep + 1 - start):.1f}s/ep (resting {GOV.rest / (time.time() - t0):.0%}; {GOV.state()})", flush=True)
        if resume is not None and ep % 4 == 3 and ep < epochs - 1:
            resume.parent.mkdir(parents=True, exist_ok=True)
            tmp = resume.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), it=it,
                            epoch=ep + 1, rng=rng, cpu_rng=torch.get_rng_state(),
                            gpu_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(resume)
            wait_for_power(log)
    del X, Y, D, model, opt
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ema.state_dict(), checkpoint)
        resume.unlink(missing_ok=True)
    torch.cuda.empty_cache()
    return ema.eval()

FLIPS = {"none": [()], "h": [(), (3,)], "hv": [(), (3,), (2,), (2, 3)]}
TTA = {"polyp": "hv", "isic": "hv", "camus": "none", "refuge": "h"}


@torch.no_grad()
def predict(models, images, name, batch=16, scales=None):
    """Mean probability, between-view standard deviation and mean signed distance.

    Views are flips times scales; with several models their predictions are averaged. Ultrasound
    has a fixed orientation, so there only the scales vary."""
    mean, std = MEAN.to(DEV), STD.to(DEV)
    scales = scales or ((0.875, 1.0, 1.125))
    s = images.shape[1]
    P, U, D = [], [], []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(DEV).permute(0, 3, 1, 2).float() / 255
        x = (x - mean) / std
        views, dist = [], 0.0
        for f in scales:
            t = int(round(s * f / 32) * 32)
            xs = x if t == s else F.interpolate(x, size=(t, t), mode="bilinear", align_corners=False)
            for dims in FLIPS[TTA[name]]:
                xv = torch.flip(xs, dims) if dims else xs
                acc = 0.0
                for m in models:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lo, sd = m(xv.contiguous(memory_format=torch.channels_last))
                    lo, sd = lo.float(), torch.tanh(sd.float())
                    if dims:
                        lo, sd = torch.flip(lo, dims), torch.flip(sd, dims)
                    if t != s:
                        lo = F.interpolate(lo, size=(s, s), mode="bilinear", align_corners=False)
                        sd = F.interpolate(sd, size=(s, s), mode="bilinear", align_corners=False)
                    acc = acc + torch.sigmoid(lo) / len(models)
                    dist = dist + sd / len(models)
                views.append(acc)
        v = torch.stack(views)
        P.append(v.mean(0).half().cpu().numpy())
        U.append(v.std(0, unbiased=False).half().cpu().numpy())
        D.append((dist / len(views)).half().cpu().numpy())
        GOV()
    return np.concatenate(P), np.concatenate(U), np.concatenate(D)
