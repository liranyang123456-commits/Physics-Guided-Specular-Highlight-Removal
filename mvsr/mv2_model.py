"""A multi-frame network for specular removal on v2 (RGB only: neither depth nor poses at test time).

FlowNet  the correspondence from the reference frame to a neighbour, coarse to fine over four levels (1/16 ... 1/2): at
         every level the neighbour features warped by the flow so far are compared with the reference features in a
         search window (+-6 steps at the coarsest level, +-4 in between, +-2 at the last: displacements up to 148 px; the
         true ones reach 57 px) by a local correlation, and a small network predicts the flow update and, at the last
         level, whether the point is seen in the neighbour.  Supervised with the true correspondence of the dataset
         (mv2_data.Seq.correspondence), so that nothing is learned from the images where the highlights make them differ.
Fusion   a U-Net on the reference image and the neighbours warped by the predicted flows (with their visibility); it
         outputs the specular-free image of the reference frame.  It has to tell which frames are clean at a pixel and
         to allow for the change of exposure and irradiance between the frames.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mv2_data import warp


def conv(a, b, k=3):
    return nn.Conv2d(a, b, k, padding=k // 2)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv(c, c), nn.ReLU(inplace=True), conv(c, c))

    def forward(self, x):
        return x + self.body(x)


def block(cin, cout, pool):
    return nn.Sequential(nn.AvgPool2d(2) if pool else nn.Identity(), conv(cin, cout), nn.ReLU(inplace=True), Res(cout), Res(cout))


class Encoder(nn.Module):
    """Features of one image at 1/16, 1/8, 1/4 and 1/2 of its size; the same for the reference and for the neighbours."""

    def __init__(self, c=24):
        super().__init__()
        self.f1 = block(3, c, pool=False)
        self.f2 = block(c, 2 * c, pool=True)
        self.f3 = block(2 * c, 4 * c, pool=True)
        self.f4 = block(4 * c, 4 * c, pool=True)
        self.f5 = block(4 * c, 4 * c, pool=True)

    def forward(self, x):
        f1 = self.f1(x)
        f2 = self.f2(f1)
        f3 = self.f3(f2)
        f4 = self.f4(f3)
        return [self.f5(f4), f4, f3, f2]


def correlate(a, b, r):
    """Local correlation: for every position the dot product of `a` with `b` at the (2r+1)^2 offsets -r..r."""
    n = (2 * r + 1) ** 2
    bb = F.unfold(b, 2 * r + 1, padding=r).view(b.shape[0], b.shape[1], n, *b.shape[2:])
    return (a.unsqueeze(2) * bb).sum(1) / a.shape[1] ** 0.5


class FlowNet(nn.Module):
    """The flow from the reference frame to a neighbour at 1/2 of the size, and the visibility logit there."""

    def __init__(self, c=24, m=16, radii=(6, 4, 4, 2)):
        super().__init__()
        self.radii = radii
        self.pa = nn.ModuleList([conv(ch, m, 1) for ch in (4 * c, 4 * c, 4 * c, 2 * c)])
        self.pb = nn.ModuleList([conv(ch, m, 1) for ch in (4 * c, 4 * c, 4 * c, 2 * c)])
        self.up = nn.ModuleList([nn.Sequential(conv(2 * m + (2 * r + 1) ** 2 + 2, 96), nn.ReLU(inplace=True), Res(96), Res(96), conv(96, 3)) for r in radii])

    def forward(self, fr, fn):
        """Features of the reference and of the neighbour (the lists of Encoder) -> the flow (B, 2, h, w) at 1/2, and the
        list of (flow, visibility logit) of every level (the logit only at the last)."""
        flow, outs = None, []
        for i, (a, b, r) in enumerate(zip(fr, fn, self.radii)):
            flow = a.new_zeros(a.shape[0], 2, *a.shape[2:]) if flow is None else 2 * F.interpolate(flow, size=a.shape[2:], mode="bilinear", align_corners=False)
            wa = warp(b, flow)
            ea, eb = self.pa[i](a), self.pb[i](wa)
            x = self.up[i](torch.cat([ea, eb, correlate(ea, eb, r), flow], 1))
            flow = flow + x[:, :2]
            outs.append((flow, x[:, 2:] if i == len(fr) - 1 else None))
        return flow, outs


class Fusion(nn.Module):
    """The specular-free image of the reference frame from the reference, the neighbours warped to it and their visibility."""

    def __init__(self, n=4, c=48):
        super().__init__()
        self.e1 = block(3 + 4 * n, c, pool=False)
        self.e2 = block(c, 2 * c, pool=True)
        self.e3 = block(2 * c, 4 * c, pool=True)
        self.e4 = block(4 * c, 8 * c, pool=True)
        self.d3 = nn.Sequential(conv(12 * c, 4 * c), nn.ReLU(inplace=True), Res(4 * c))
        self.d2 = nn.Sequential(conv(6 * c, 2 * c), nn.ReLU(inplace=True), Res(2 * c))
        self.d1 = nn.Sequential(conv(3 * c, c), nn.ReLU(inplace=True), Res(c))
        self.out = conv(c, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)  # the identity at the start

    def forward(self, ref, nb, flow, vis):
        x1 = self.e1(torch.cat([ref, (nb * vis).flatten(1, 2), vis.flatten(1, 2)], 1))
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        x3 = self.d3(torch.cat([F.interpolate(x4, size=x3.shape[2:], mode="bilinear", align_corners=False), x3], 1))
        x2 = self.d2(torch.cat([F.interpolate(x3, size=x2.shape[2:], mode="bilinear", align_corners=False), x2], 1))
        x1 = self.d1(torch.cat([F.interpolate(x2, size=x1.shape[2:], mode="bilinear", align_corners=False), x1], 1))
        return (ref + self.out(x1)).clamp(0, 1)


class MVSR(nn.Module):
    def __init__(self, c=24, m=16, n=4, f=48):
        super().__init__()
        self.enc, self.flownet, self.fusion = Encoder(c), FlowNet(c, m), Fusion(n, f)

    def forward(self, ref, nb, targets=None, gt_flow=False):
        """ref (B, 3, H, W), nb (B, N, 3, H, W) -> the prediction (B, 3, H, W) and a dict of diagnostics; with `targets`
        (the true flows (B, N, 2, H, W) and visibility (B, N, 1, H, W)) also the flow loss.  `gt_flow` (an ablation): the
        fusion is given the true flow; the visibility stays the network's own."""
        fr = self.enc(ref)
        flows, viss, moved, loss, epe = [], [], [], [], []
        for j in range(nb.shape[1]):
            half, outs = self.flownet(fr, self.enc(nb[:, j]))
            predicted = 2 * F.interpolate(half, size=ref.shape[2:], mode="bilinear", align_corners=False)
            vis = F.interpolate(outs[-1][1].sigmoid(), size=ref.shape[2:], mode="bilinear", align_corners=False)
            flow = targets[0][:, j] if gt_flow else predicted
            flows.append(flow.detach())
            viss.append(vis.detach())
            moved.append(warp(nb[:, j], flows[-1]))
            if targets is not None:
                gt, seen, obj = targets[0][:, j], targets[1][:, j], targets[2]  # obj is shared by the neighbours: (B, 1, H, W)
                for (pred, logit), s in zip(outs, (16, 8, 4, 2)):
                    o = F.adaptive_avg_pool2d(obj, pred.shape[2:])  # the fractions of a cell of this level that are on the object ...
                    v = F.adaptive_avg_pool2d(seen * obj, pred.shape[2:])  # ... and seen in the neighbour, with the true flow of their mean
                    g = F.adaptive_avg_pool2d(gt * seen * obj, pred.shape[2:]) / v.clamp(min=1e-6) / s
                    loss.append(((pred - g).abs().mean(1, keepdim=True) * v).sum() / v.sum().clamp(min=1))
                    if logit is not None:
                        loss.append(0.2 * (F.binary_cross_entropy_with_logits(logit, v, reduction="none") * o).sum() / o.sum().clamp(min=1))
                w = seen * obj
                epe.append(((predicted - gt).abs().sum(1, keepdim=True) * w).sum() / w.sum().clamp(min=1))
        flow, vis = torch.stack(flows, 1), torch.stack(viss, 1)  # detached above: the fusion must not move the flow, as the images differ where the highlight is
        pred = self.fusion(ref, torch.stack(moved, 1), flow, vis)
        return pred, dict(flow=torch.stack(loss).mean() if loss else None, epe=torch.stack(epe).mean() if epe else None, flow_full=flow, vis=vis)


def ssim_loss(pred, gt, obj):
    """1 - SSIM over the object pixels whose 11x11 window lies on the object."""
    inner = F.avg_pool2d(obj, 11, 1, padding=5) > 0.999
    p, t = F.pad(pred, (5, 5, 5, 5), mode="reflect"), F.pad(gt, (5, 5, 5, 5), mode="reflect")
    mp, mt = F.avg_pool2d(p, 11, 1), F.avg_pool2d(t, 11, 1)
    vp, vt = F.avg_pool2d(p.square(), 11, 1) - mp.square(), F.avg_pool2d(t.square(), 11, 1) - mt.square()
    cov = F.avg_pool2d(p * t, 11, 1) - mp * mt
    c1, c2 = 0.01**2, 0.03**2
    s = (((2 * mp * mt + c1) * (2 * cov + c2)) / ((mp.square() + mt.square() + c1) * (vp + vt + c2) + 1e-12)).mean(1, keepdim=True)
    return 1 - (s * inner).sum() / inner.sum().clamp(min=1)
