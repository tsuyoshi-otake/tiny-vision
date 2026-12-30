"""Generate one shared set of training windows and three alternative label policies."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from raw import grids, readsplit

SEED = 85214
POLICIES = ('standing', 'fixed', 'atss')


def boxes(group):
    a = np.array([[g['x'], g['y'], g['w'], g['h']] for g in group], dtype=np.float64).reshape(-1, 4)
    a[:, :2] += a[:, 2:]/2
    return a


def atss(gs, gt):
    """Choose up to nine nearest legal centers per target and grid level.

    The positive IoU threshold for each target is its mean plus one sample
    standard deviation over these candidates across all levels.
    """
    def nearest(n, d, start):
        a = np.clip(np.rint(d-start).astype(int)-4, 0, max(0, n-9))
        return a[:, None] + np.arange(min(n, 9))[None, :]

    def overlap(delta, k, g):
        return np.maximum(0, np.minimum(np.minimum(k, g[:, None]), (g[:, None]+k)/2-delta))

    values, ids = [], []
    for j, (s, v) in enumerate(gs):
        h, w = v.shape[0]-14, v.shape[1]-8
        cx, cy, gw, gh = (gt/s).T
        x = nearest(w, cx, 1.5)
        y = nearest(h, cy, 5.5)
        sq = (x+1.5-cx[:, None])[:, None, :]**2 + (y+5.5-cy[:, None])[:, :, None]**2
        order = np.argsort(sq.reshape(len(gt), -1), kind='stable')[:, :9]
        i = np.arange(len(gt))[:, None]
        u = x[i, order % x.shape[1]]
        b = y[i, order // x.shape[1]]
        dx = np.abs(u+1.5-cx[:, None])
        dy = np.abs(b+5.5-cy[:, None])
        inter = overlap(dx, 4.44, gw)*overlap(dy, 12, gh)
        values.append(inter/(4.44*12+(gw*gh)[:, None]-inter))
        ids.append((j, u, b, (dx < gw[:, None]*.5) & (dy < gh[:, None]*.5)))
    a = np.concatenate(values, axis=1)
    threshold = a.mean(1) + a.std(1, ddof=1)
    positive = {}
    for (j, x, y, inside), iou in zip(ids, values):
        for i, k in zip(*np.where(inside & (iou >= threshold[:, None]))):
            key = (j, y[i, k], x[i, k])
            if key not in positive or positive[key][0] < iou[i, k]:
                positive[key] = (iou[i, k], i)
    return positive


def samples(row, gs, raw, rng):
    crops = {}

    def add(k, x, y):
        v = gs[k][1]
        i = max(0, min(v.shape[1]-13, int(x)-2))
        j = max(0, min(v.shape[0]-19, int(y)-2))
        if any(l == k and abs(u-i) <= 1 and abs(t-j) <= 1 for l, u, t in crops):
            return False
        crops[k, i, j] = None
        return True

    sizes = np.log([s*12 for s, v in gs])
    for x, y, w, h in boxes(row['gt']):
        order = np.argsort(np.abs(sizes-np.log(h)))[:3]
        for k in order:
            s = gs[k][0]
            add(k, round(x/s-1.5)+rng.integers(-1, 2), round(y/s-5.5)+rng.integers(-1, 2))
    # Mine difficult examples from the same original detector for all policies.
    for offset, n in [(0, 7), (140, 4)]:
        count = 0
        for k, x, y in raw[offset:offset+90, :3].astype(int):
            if add(k, x, y):
                count += 1
            if count >= n:
                break
    for _ in range(3):
        k = rng.integers(len(gs))
        h, w = gs[k][1].shape[:2]
        add(k, rng.integers(w-8), rng.integers(h-14))
    return np.array(list(crops)).astype(int)


def prepare(row, gs, raw, rng):
    gt, ig = boxes(row['gt']), boxes(row['ignore'])
    pos = atss(gs, gt)
    coords = samples(row, gs, raw, rng)
    n = len(coords)
    inputs = np.zeros((n, 19, 13, 15), 'u1')
    valid = np.zeros((n, 5, 5), 'f')
    which = np.full((n, 5, 5), -1, int)
    for i, (k, x, y) in enumerate(coords):
        v = gs[k][1][y:y+19, x:x+13]
        h, w = v.shape[:2]
        inputs[i, :h, :w] = v
        valid[i, :h-14, :w-8] = 1
        for t in range(h-14):
            for a in range(w-8):
                which[i, t, a] = pos.get((k, t+y, a+x), (0, -1))[1]
    scales = np.array([gs[k][0] for k in coords[:, 0]])[:, None, None, None]
    px = coords[:, 1, None, None, None]+1.5+np.arange(5)[None, None, :, None]
    py = coords[:, 2, None, None, None]+5.5+np.arange(5)[None, :, None, None]

    def get(a):
        u, v, w, h = a.T[:, None, None, None, :]/scales
        dx, dy, lh = u-px, v-py, np.log(h/12)
        cost = (dx/1.4)**2 + (dy/2)**2 + (lh/.35)**2
        return cost, dx, dy, lh, np.log(w/h/.37)

    ignore = get(ig)[0].min(-1, initial=100) < 1.6
    cost, dx, dy, lh, ar = get(gt)
    standing = np.array([g['standing'] for g in row['gt']])

    def labels(mode):
        def pick(v):
            return np.take_along_axis(np.broadcast_to(v, cost.shape), ix[..., None], -1)[..., 0]

        skip = ignore
        if mode == 'standing':
            ix = (cost+1000*(~standing)).argmin(-1)
            active = standing[ix] & (pick(cost) < 1.75)
            skip = ignore | (cost[..., ~standing].min(-1, initial=100) < 1.6)
        elif mode == 'fixed':
            ix = cost.argmin(-1)
            active = pick(cost) < 1.75
        else:
            ix = which.clip(min=0)
            active = which >= 0
        out = np.stack([np.exp(-1.25*pick(cost)), pick(dx), pick(dy)/1.5,
                        pick(ar)*2.25, pick(lh)*4, valid], -1)
        out[~active, :5] = 0
        out[~active & skip, 5] = 0
        out[valid == 0] = 0
        return out.astype('e')

    return (inputs, *(labels(k) for k in POLICIES), len({i for _, i in pos.values()}), len(gt), len(pos))


def build():
    rng = np.random.default_rng(SEED)
    dest = Path('prep')
    dest.mkdir(exist_ok=True)
    total = np.zeros(7, dtype=int)
    with ExitStack() as stack:
        files = [stack.enter_context((dest / k).open('wb')) for k in ('inputs', *POLICIES)]
        for i, row in enumerate(readsplit('train')):
            raw = np.load(Path('raw') / f"{row['id']}.npy")
            a = prepare(row, grids(row), raw, rng)
            total += np.array([len(a[0]), *((y[..., 0] > 0).sum() for y in a[1:4]), *a[4:]])
            for file, array in zip(files, a):
                array.tofile(file)
            if i % 200 == 0:
                print(i, total, flush=True)
    print('Total windows, positives by policy, assigned targets, targets, positive cells:', total)


if __name__ == '__main__':
    build()
