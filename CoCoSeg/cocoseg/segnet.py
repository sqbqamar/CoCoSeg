"""Segmentation network: pretrained pyramid encoder, multi-scale gated decoder, and two heads
per structure (occupancy logit and signed boundary distance)."""
import timm
import torch
from torch import nn
from torch.nn import functional as F


def conv_bn(i, o, k=3, g=1, act=True):
    layers = [nn.Conv2d(i, o, k, padding=k // 2, groups=g, bias=False), nn.BatchNorm2d(o)]
    if act:
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        h = max(8, c // r)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1), nn.GELU(), nn.Conv2d(h, c, 1))

    def forward(self, x):
        a = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        return x * torch.sigmoid(a)


class MultiScaleBlock(nn.Module):
    """Channel attention, then parallel depthwise kernels, then pointwise mixing, with a residual."""

    def __init__(self, c, kernels=(1, 3, 5), expand=2):
        super().__init__()
        e = c * expand
        self.attn = ChannelAttention(c)
        self.up = conv_bn(c, e, 1)
        self.dw = nn.ModuleList([conv_bn(e, e, k, g=e) for k in kernels])
        self.down = conv_bn(e, c, 1, act=False)

    def forward(self, x):
        y = self.up(self.attn(x))
        return x + self.down(sum(d(y) for d in self.dw))


class GatedFusion(nn.Module):
    """The coarser decoder state decides which parts of the skip connection pass."""

    def __init__(self, c):
        super().__init__()
        self.q, self.k = conv_bn(c, c // 2, 3, g=c // 2, act=False), conv_bn(c, c // 2, 3, g=c // 2, act=False)
        self.psi = nn.Sequential(nn.Conv2d(c // 2, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, up, skip):
        return up + skip * self.psi(F.gelu(self.q(up) + self.k(skip)))


class SegNet(nn.Module):
    def __init__(self, n_structures, backbone="pvt_v2_b2", width=96, pretrained=True, drop_path=0.1):
        super().__init__()
        self.encoder = timm.create_model(backbone, features_only=True, pretrained=pretrained,
                                         drop_path_rate=drop_path, out_indices=(0, 1, 2, 3))
        chans = self.encoder.feature_info.channels()
        self.k = n_structures
        self.lateral = nn.ModuleList([conv_bn(c, width, 1) for c in chans])
        self.blocks = nn.ModuleList([MultiScaleBlock(width) for _ in chans])
        self.fuse = nn.ModuleList([GatedFusion(width) for _ in chans[:-1]])
        self.refine = nn.Sequential(conv_bn(width, width // 2), conv_bn(width // 2, width // 2))
        self.head = nn.Conv2d(width // 2, n_structures, 1)
        self.sdf_head = nn.Conv2d(width // 2, n_structures, 1)
        self.aux = nn.ModuleList([nn.Conv2d(width, n_structures, 1) for _ in chans])

    def param_groups(self, lr, wd, encoder_mult=0.5):
        enc, dec, nodecay = [], [], []
        for n, p in self.named_parameters():
            if p.ndim <= 1:
                nodecay.append(p)
            elif n.startswith("encoder."):
                enc.append(p)
            else:
                dec.append(p)
        return [dict(params=enc, lr=lr * encoder_mult, weight_decay=wd), dict(params=dec, lr=lr, weight_decay=wd),
                dict(params=nodecay, lr=lr * encoder_mult, weight_decay=0.0)]

    def forward(self, x):
        size = x.shape[-2:]
        feats = [l(f) for l, f in zip(self.lateral, self.encoder(x))]
        y = self.blocks[3](feats[3])
        aux = [self.aux[3](y)]
        for i in (2, 1, 0):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.blocks[i](self.fuse[i](y, feats[i]))
            aux.append(self.aux[i](y))
        y = self.refine(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        logit, sdf = up(self.head(y)), up(self.sdf_head(y))
        if self.training:
            return logit, sdf, [up(a) for a in aux]
        return logit, sdf


# ---- losses ---------------------------------------------------------------------------------
def structure_loss(logit, y):
    """Boundary-weighted BCE + boundary-weighted soft IoU (per image and structure)."""
    w = 1 + 5 * (F.avg_pool2d(y, 31, stride=1, padding=15, count_include_pad=False) - y).abs()
    bce = (w * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).sum((2, 3)) / w.sum((2, 3))
    p = torch.sigmoid(logit)
    inter = (w * p * y).sum((2, 3))
    union = (w * (p + y)).sum((2, 3))
    return (bce + 1 - (inter + 1) / (union - inter + 1)).mean()


def seg_loss(out, y, sdf, sdf_weight=0.5):
    logit, sdf_hat, aux = out
    main = structure_loss(logit, y)
    deep = sum(structure_loss(a, y) for a in aux) / len(aux)
    return main + 0.5 * deep + sdf_weight * F.smooth_l1_loss(torch.tanh(sdf_hat), sdf, beta=0.1)
