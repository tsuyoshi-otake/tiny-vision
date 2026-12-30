"""Tune the last two v13 grid convolutions and the head on CPU.

Run after prep.py. The reference used THREADS=2 for raw.py, fit14.py and passes.py.
Each policy starts from the same frozen v13 grid and minibatch seed.
"""
import argparse
import copy
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from model14 import Grid
from prep import POLICIES

SEED = 412


def stem(m, x):
    """Precompute the first three convolutions for all training windows."""
    x = ((x.float()-m.shift)/m.scale).permute(0, 3, 1, 2)
    for i, layer in enumerate(m.layers[:3]):
        w, b = layer(m.qat)
        reflected = w.index_select(1, m.mirror if not i else m.swap).flip(3)
        x = F.silu(F.conv2d(x, torch.cat([w, reflected]), b.repeat(2)))
    return x.permute(0, 2, 3, 1)


def body(m, x):
    x = x.permute(0, 3, 1, 2)
    for layer in m.layers[3:]:
        w, b = layer(m.qat)
        reflected = w.index_select(1, m.swap).flip(3)
        x = F.silu(F.conv2d(x, torch.cat([w, reflected]), b.repeat(2), dilation=(2, 1)))
    w, b = m.head(m.qat)
    full = torch.cat([w, w*m.sign[:, None, None, None]], 1)
    return F.conv2d(x, full, b*m.bias_mask).permute(0, 2, 3, 1)


def loss(pred, t):
    prob = pred[..., 0].sigmoid()
    goal = t[..., 0].pow(.65)
    weight = (.08 + (prob-goal).abs()**2)*t[..., 5]
    cl = F.binary_cross_entropy_with_logits(pred[..., 0], goal, reduction='none')*weight
    reg = F.smooth_l1_loss(pred[..., 1:], t[..., 1:5], reduction='none', beta=.5)
    count = goal.sum().clamp(min=1)
    r = (reg.sum(-1)*goal).sum()/count
    c = cl.sum()/count
    return c + .14*r, c.detach(), r.detach()


def fit(mode, features, epochs=6, lr=.0007):
    y = torch.from_numpy(np.fromfile(Path('prep') / mode, 'e').reshape(-1, 5, 5, 6)).float()
    if len(y) != len(features):
        raise ValueError(f'Mismatched input and {mode} label counts')
    torch.manual_seed(SEED)
    net = Grid(last=3)
    ema = copy.deepcopy(net)
    trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        dict(params=[p for n, p in trainable if not n.endswith('scale')], lr=lr),
        dict(params=[p for n, p in trainable if n.endswith('scale')], lr=lr*.10),
    ], weight_decay=0.)
    for epoch in range(epochs):
        start = time.time()
        logs = []
        for group, factor in zip(opt.param_groups, [1, .1]):
            group['lr'] = lr*factor*(1 if epoch < epochs*.6 else .35)
        for ix in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            z = body(net, features[ix])
            total, c, r = loss(z, y[ix])
            total.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .05 if epoch else .13)
            logs.append([total.item(), c.item(), r.item()])
        out = ema.export()
        Path(f'net/{mode}{epoch+1}.bin').write_bytes(out)
        print(mode, epoch+1, round(time.time()-start, 2), np.mean(logs, axis=0).round(4), len(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modes', nargs='+', choices=POLICIES)
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv('THREADS', '2')))
    torch.set_num_interop_threads(1)
    Path('net').mkdir(exist_ok=True)
    m = Grid(last=0)
    with torch.no_grad():
        x = torch.from_numpy(np.fromfile('prep/inputs', 'u1').reshape(-1, 19, 13, 15))
        features = torch.cat([stem(m, v) for v in x.split(384)])
        if not torch.allclose(body(m, features[:20]), m(x[:20]), atol=1e-6):
            raise ValueError('Cached features disagree with the full grid')
    print('Ready', features.shape, flush=True)
    for mode in args.modes:
        fit(mode, features)


if __name__ == '__main__':
    main()
