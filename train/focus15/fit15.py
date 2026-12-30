"""Train on both window sets. The first argument is the number of frozen layers."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from focus import START, cpu
from model14 import Grid
from export14 import decode


def prefix(m, x, n):
    x = ((x.float()-m.shift)/m.scale).permute(0, 3, 1, 2)
    for i, layer in enumerate(m.layers[:n]):
        w, b = layer(True)
        h = w.index_select(1, m.swap if i else m.mirror).flip(3)
        x = F.silu(F.conv2d(x, torch.cat([w, h]), b.repeat(2)))
    return x.permute(0, 2, 3, 1).contiguous()


def suffix(m, x, n):
    x = x.permute(0, 3, 1, 2)
    for i, layer in enumerate(m.layers[n:], n):
        w, b = layer(True)
        h = w.index_select(1, m.swap).flip(3)
        x = F.silu(F.conv2d(x, torch.cat([w, h]), b.repeat(2), dilation=(2 if i >= 3 else 1, 1)))
    w, b = m.head(True)
    y = torch.cat([w, w*m.sign[:, None, None, None]], 1)
    return F.conv2d(x, y, b*m.bias_mask).permute(0, 2, 3, 1)


def objective(z, t):
    # Give positives farther from the anchor center more weight than v14.
    p = z[..., 0]
    y = t[..., 0].pow(.48)
    cls = F.binary_cross_entropy_with_logits(p, y, reduction='none')
    weight = .055+(p.sigmoid()-y).abs().square()
    target = t[..., 1:5].clamp(-2.6, 2.6)
    reg = F.smooth_l1_loss(z[..., 1:], target, reduction='none', beta=.42)
    count = y.sum().clamp(min=1)
    c = (cls*weight*t[..., 5]).sum()/count
    r = (reg.sum(-1)*y).sum()/count
    return c+.17*r, c.detach(), r.detach()


def pack(blob, n):
    # Unpack the grid, retaining only trainable convolution weights, their
    # affine transforms and the output head. Each affine layer takes 32 bytes.
    raw = decode(blob)
    start = 1269 if n == 3 else 837
    return raw[start:1845] + raw[1845+32*n:]


def fit(n, epochs=10, lr=.0018):
    torch.manual_seed(719)
    # q12 contributes proposals only. Both fits begin with the v14 grid.
    m = Grid(START, last=6-n)
    features, targets = [], []
    with torch.no_grad():
        for part in ['prep', 'more']:
            x = torch.from_numpy(np.fromfile(part+'/inputs', 'u1').reshape(-1, 19, 13, 15))
            y = torch.from_numpy(np.fromfile(part+'/atss', 'e').reshape(-1, 5, 5, 6)).float()
            if len(x) != len(y):
                raise ValueError('Inconsistent window count in '+part)
            targets.append(y)
            features.append(torch.cat([prefix(m, v, n) for v in x.split(384)]))
            if not torch.allclose(suffix(m, features[-1][:20], n), m(x[:20]), atol=1e-6):
                raise ValueError('Cached features disagree with the full grid')
            print(part, features[-1].shape, flush=True)
        X, Y = torch.cat(features), torch.cat(targets)
        del features, targets
    ema = copy.deepcopy(m)
    params = [(k, p) for k, p in m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        dict(params=[p for k, p in params if not k.endswith('scale')], lr=lr),
        dict(params=[p for k, p in params if k.endswith('scale')], lr=.08*lr),
    ], weight_decay=0)
    for epoch in range(epochs):
        logs = []
        for group, factor in zip(opt.param_groups, [1, .08]):
            group['lr'] = lr*factor*(1 if epoch < epochs*.65 else .30)
        for ix in torch.randperm(len(Y)).split(320):
            opt.zero_grad(set_to_none=True)
            total, c, r = objective(suffix(m, X[ix], n), Y[ix])
            total.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 3.)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), .045 if epoch else .09)
            logs.append([total.item(), c.item(), r.item()])
        blob = ema.export()
        name = f'focus{n}e{epoch+1}'
        Path('net/'+name+'.bin').write_bytes(blob)
        data = pack(blob, n)
        Path('net/'+name+'.suffix').write_bytes(data)
        print(name, len(data), np.mean(logs, axis=0).round(4), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen', nargs='+', type=int, choices=[2, 3])
    args = parser.parse_args()
    cpu()
    for n in args.frozen:
        fit(n)
