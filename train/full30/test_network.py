"""Differentiable training path and packed JS/native inference parity."""
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from network import (TABLE, bases, block, gradblock, conv, backconv, forward,
                     backward, materialize, chain)
from train import objective

HERE = Path(__file__).resolve().parent


def params(rng):
    return [rng.normal(0, .72, (165, 95)), rng.uniform(-4., -2., 15),
            np.array([-.25, .125])]


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = bases()

    def test_signed_codes_and_reflection(self):
        # Independent integer arithmetic before conversion to float32.
        self.assertEqual(TABLE.shape, (95, 10))
        for i, seed in enumerate(range(32, 127)):
            signed = [((seed**e + 2**63) % 2**64 - 2**63)/2**63 for e in range(11, 21)]
            np.testing.assert_array_equal(TABLE[i], np.asarray(signed, 'f'))
        self.assertLess(TABLE.min(), 0)
        self.assertGreater(TABLE.max(), 0)
        np.testing.assert_array_equal(TABLE[64-32], 0)
        p = params(np.random.default_rng(3004))
        (layers, head, bias), _, body = materialize(p, .4, True)
        self.assertEqual(len(body), 182)
        seeds = np.frombuffer(body[:160]+body[170:175], 'u1')
        self.assertEqual(len(seeds), 165)
        np.testing.assert_array_equal(seeds, p[0].argmax(1)+32)
        np.testing.assert_array_equal(head[8:], head[:8]*[1, -1, 1, 1, 1])
        np.testing.assert_array_equal(bias, [-.25, 0, 0, .125, 0])
        for u, v, _, _ in layers:
            for w in (u, v.T):
                np.testing.assert_array_equal(w[:, :10], w[np.arange(16)^8, 10:])

    def test_block_and_spatial_derivatives(self):
        rng = np.random.default_rng(3005)
        x = rng.normal(size=(2, 15, 9, 16))
        for layer in self.models[2][0]:
            z = conv(x, layer)
            d = rng.normal(size=z.shape)
            # The adjoint omits the constant bias.
            self.assertAlmostEqual(np.sum((z-layer[1])*d), np.sum(x*backconv(d, layer)), 9)
            x = rng.normal(size=z.shape)
        self.assertEqual(x.shape, (2, 1, 1, 16))
        adapter = [rng.normal(0, .2, (16, 20)), rng.normal(0, .2, (20, 16)), .1, .2]
        _, tape = block(x, adapter)
        dx, grad = gradblock(d, adapter, tape)
        args = [x, *adapter]
        for i, g in enumerate((dx, *grad)):
            vec = rng.normal(size=np.shape(g))
            def loss(t):
                a = args.copy()
                a[i] = args[i] + t*vec
                return np.sum(block(a[0], a[1:])[0]*d)
            self.assertAlmostEqual((loss(1e-5)-loss(-1e-5))/2e-5, np.sum(vec*g), 6)

    def test_soft_gradients_all_stages_and_heads(self):
        rng = np.random.default_rng(3020)
        x = rng.normal(size=(4, 15, 9, 16))
        labels = np.array([[.8, -.4, .1, .3, -.1, .68, 55, 0],
                           [.5, .2, -.3, -1, .4, .32, 100, 0], [0]*7+[1], [0]*8])
        p, temp = params(rng), .61
        # Group directions by each projection and readout. This exercises
        # all 165x95 logits plus each log-gain and signed bias separately.
        groups = [(0, slice(i, i+16)) for i in range(0, 160, 16)]
        groups += [(0, i) for i in range(160, 165)]
        groups += [(k, i) for k in (1, 2) for i in range(len(p[k]))]
        for model in self.models:
            first = conv(x, model[0][0])
            teacher = forward(first, model)[0]
            net, prob, _ = materialize(p, temp, False)
            z, y, tape = forward(first, model, net)
            _, delta = objective(z, labels, teacher, .7)
            g = chain(backward(delta, y, tape, model, net), prob, p[1], net, temp)
            for k, key in groups:
                vec = rng.normal(size=np.shape(p[k][key]))
                def cost(t):
                    q = [a.copy() for a in p]
                    q[k][key] += t*vec
                    f = forward(first, model, materialize(q, temp, False)[0])[0]
                    return objective(f, labels, teacher, .7)[0]
                analytic = (vec*g[k][key]).sum()
                self.assertGreater(np.linalg.norm(g[k][key]), 0)
                numeric = (cost(1e-5)-cost(-1e-5))/2e-5
                np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-5)

    def test_hard_weights_and_native_forward(self):
        rng = np.random.default_rng(3031)
        x = rng.normal(size=(3, 15, 9, 16)).astype('f')
        x[..., 15] = 0
        net, _, body = materialize(params(rng), .32, True)
        script = """
const {base,decode}=require('./codec.cjs'), {forward}=require('./scan.cjs')
const {body,images}=JSON.parse(require('fs').readFileSync(0))
const nets=base(),{blocks,heads}=decode(Buffer.from(body,'hex'),nets)
const layers=blocks.map(b=>[Array.from(b.U),Array.from(b.V),b.r,b.gain])
const outputs=nets.map((n,i)=>[Array.from(heads[i].head),Array.from(heads[i].bias),
 images.map(x=>Array.from(forward(n,blocks,heads[i],Float32Array.from(x),9,15)))])
console.log(JSON.stringify({layers,outputs}))"""
        data = json.dumps(dict(body=body.hex(), images=x.reshape(len(x), -1).tolist()))
        result = json.loads(subprocess.check_output(
            ['node', '-e', script], cwd=HERE, input=data, text=True))
        for a, b in zip(net[0], result['layers'], strict=True):
            for v, w in zip(a, b, strict=True):
                np.testing.assert_allclose(np.ravel(v), np.ravel(w), rtol=2e-7)
        for model, (head, bias, features) in zip(self.models, result['outputs'], strict=True):
            z, y, _ = forward(conv(x, model[0][0]), model, net)
            matrix = np.array(head).reshape(5, 16).T
            np.testing.assert_allclose(model[1]+net[1], matrix, atol=1e-7)
            np.testing.assert_allclose(model[2]+net[2], bias, atol=1e-7)
            np.testing.assert_allclose(y, features, atol=5e-5, rtol=2e-5)
            np.testing.assert_allclose(z, features @ matrix+bias, atol=5e-5, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
