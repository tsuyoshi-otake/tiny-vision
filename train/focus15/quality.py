"""Train the q12 mining model on the original v14 windows alone."""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from focus import START, cpu
from fit14 import body, stem
from model14 import Grid
from export14 import suffix


def quality(pred, t):
    # Express predicted and annotated extents relative to the anchor center.
    def box(v):
        x, y = v[..., 1], 1.5*v[..., 2]
        h = 6*(v[..., 4].clamp(-4, 4)*.25).exp()
        w = h*.37*(v[..., 3].clamp(-4, 4)/2.25).exp()
        return x-w, y-h, x+w, y+h, 4*w*h

    a, b, c, d, area = box(pred)
    e, f, g, h, true = box(t)
    width = (torch.minimum(c, g)-torch.maximum(a, e)).clamp(min=0)
    height = (torch.minimum(d, h)-torch.maximum(b, f)).clamp(min=0)
    inter = width*height
    union = area+true-inter
    iou = inter/union
    outer = (torch.maximum(c, g)-torch.minimum(a, e))*(torch.maximum(d, h)-torch.minimum(b, f))
    giou = iou + union/outer - 1
    score = pred[..., 0]
    peak = t[..., 0].pow(.45)
    target = peak*(.10 + .90*iou.detach())
    weight = (.055 + (score.sigmoid()-target).abs()**2)*t[..., 5]
    cl = F.binary_cross_entropy_with_logits(score, target, reduction='none')*weight
    count = peak.sum().clamp(min=1)
    reg = F.smooth_l1_loss(pred[..., 1:], t[..., 1:5], reduction='none', beta=.5).sum(-1)
    r = ((1-giou+.10*reg)*peak).sum()/count
    c = cl.sum()/count
    return c+.65*r, c.detach(), r.detach()


def train(epochs=12, lr=.0016):
    torch.manual_seed(215)
    m = Grid(START, last=3)
    x = torch.from_numpy(np.fromfile('prep/inputs', 'u1').reshape(-1, 19, 13, 15))
    y = torch.from_numpy(np.fromfile('prep/atss', 'e').reshape(-1, 5, 5, 6)).float()
    if len(x) != len(y):
        raise ValueError('Inconsistent v14 window count')
    with torch.no_grad():
        features = torch.cat([stem(m, v) for v in x.split(384)])
    ema = copy.deepcopy(m)
    params = [(k, v) for k, v in m.named_parameters() if v.requires_grad]
    opt = torch.optim.AdamW([
        dict(params=[v for k, v in params if not k.endswith('scale')], lr=lr),
        dict(params=[v for k, v in params if k.endswith('scale')], lr=.08*lr),
    ], weight_decay=0)
    for epoch in range(epochs):
        logs = []
        for group, factor in zip(opt.param_groups, [1, .08]):
            group['lr'] = lr*factor*(1 if epoch < epochs*.55 else .3 if epoch < epochs*.8 else .12)
        for ix in torch.randperm(len(x)).split(256):
            opt.zero_grad(set_to_none=True)
            total, c, r = quality(body(m, features[ix]), y[ix])
            total.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 3)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), .05 if epoch else .12)
            logs.append([total.item(), c.item(), r.item()])
        data = ema.export()
        tag = 'q'+str(epoch+1)
        Path('net/'+tag+'.bin').write_bytes(data)
        Path('net/'+tag+'.suffix').write_bytes(suffix(data))
        print(tag, np.round(np.mean(logs, 0), 4), len(data), flush=True)


if __name__ == '__main__':
    cpu()
    train()
