"""Check the soft code gradients and the packed CPU inference path."""
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np
from scipy.special import expit

import direct
import network


def params(rng):
    return [rng.normal(0, 1.1, (159, 95)),
            np.log([.15, .19, .18, .17, .27]),
            rng.uniform(-.3, .3, 12),
            rng.uniform(-.25, .25, (4, 5)),
            rng.uniform(-.2, .2, 2)]


def frozen(inputs, base):
    layers, head, offset = base
    x = inputs
    xs = []
    for layer in layers:
        xs.append(x)
        z = network.conv(x, layer)
        x = z*expit(z)
    xs.append(x.reshape(len(inputs), 16) @ head + offset)
    return xs


class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = network.bases()[2]

    def test_soft_gradients(self):
        rng = np.random.default_rng(3207)
        x = rng.normal(size=(5, 15, 9, 16))
        x[..., 15] = 0
        xs = frozen(x, self.base)
        labels = np.array([[.90, .4, -.5, .7, -.3, .74, 54, 0],
                           [.65, -.2, .5, -.3, .8, .39, 120, 0],
                           [.50, .6, .3, 3., -.2, .92, 76, 0],
                           [0]*7+[1], [0]*8])
        p, temp = params(rng), .61
        net, prob, _ = direct.materialize(p, temp, hard=False)
        pred, tape = direct.forward(xs, net)
        args = (labels, xs[-1], .7, 2.)
        _, delta = direct.objective(pred, *args)
        grad = direct.backward(delta, tape, net, prob, p[1], temp)
        # A separate directional derivative for every layer's seed block
        # and a scalar difference for each gain, bias and head parameter.
        bounds = [0, 27, 63, 99, 135, 159]
        groups = [(0, slice(a, b)) for a, b in zip(bounds, bounds[1:])]
        groups += [(i, k) for i in range(1, 5) for k in np.ndindex(p[i].shape)]
        for i, k in groups:
            with self.subTest(field=i, index=k):
                v = rng.normal(size=p[i][k].shape) if i == 0 else 1.

                def cost(t):
                    q = [a.copy() for a in p]
                    q[i][k] += t*v
                    model = direct.materialize(q, temp, hard=False)[0]
                    z = direct.forward(xs, model)[0]
                    return direct.objective(z, *args)[0]

                actual = np.sum(grad[i][k]*v)
                expected = (cost(1e-5)-cost(-1e-5))/2e-5
                self.assertGreater(np.linalg.norm(grad[i][k]), 0.)
                np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-5)

    def test_hard_dense_parity(self):
        rng = np.random.default_rng(3208)
        # The larger descriptor exercises vectorized rows and leftover cells.
        grids = [rng.normal(size=(h, w, 16)).astype('f')
                 for h, w in [(15, 9), (15, 9), (19, 18)]]
        patches = []
        for grid in grids:
            grid[..., 15] = 0
            h, w, _ = grid.shape
            patches.extend(grid[y:y+15, x:x+9]
                           for y in range(h-14) for x in range(w-8))
        xs = frozen(np.stack(patches), self.base)
        net, _, blob = direct.materialize(params(rng), .61, hard=True)
        self.assertEqual(len(blob), 187)
        pred, tape = direct.forward(xs, net)
        expected = np.column_stack((pred, tape[-1][2].reshape(-1, 8)))
        script = """
const {base}=require('../full30/codec.cjs')
const {decode}=require('./codec.cjs'),{createScan}=require('./scan.cjs')
const {hex,grids}=JSON.parse(require('node:fs').readFileSync(0))
const side=decode(Buffer.from(hex,'hex'))
const run=createScan(base()[2],[side])
const dense=grids.flatMap(({values,w,h})=>Array.from(run(Float32Array.from(values),w,h,true)[0]))
console.log(JSON.stringify({dense,head:Array.from(side.head),bias:Array.from(side.bias),
 layers:side.layers.map(l=>[Array.from(l.weights),Array.from(l.bias)])}))
"""
        payload = dict(hex=blob.hex(), grids=[
            dict(values=g.ravel().tolist(), w=g.shape[1], h=g.shape[0]) for g in grids])
        result = json.loads(subprocess.check_output(
            ['node', '-e', script], cwd=Path(__file__).parent,
            input=json.dumps(payload), text=True))
        for (w, b), (kernel, bias) in zip(net[0], result['layers'], strict=True):
            np.testing.assert_allclose(w.ravel(), kernel, rtol=2e-7)
            np.testing.assert_array_equal(b, bias)
        np.testing.assert_allclose(net[1].T.ravel(), result['head'], rtol=2e-7)
        np.testing.assert_array_equal(net[2], result['bias'])
        actual = np.asarray(result['dense']).reshape(-1, 13)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual[:, :5], expected[:, :5], atol=5e-5, rtol=2e-5)
        np.testing.assert_allclose(actual[:, 5:], expected[:, 5:], atol=5e-5, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
