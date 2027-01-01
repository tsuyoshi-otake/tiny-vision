"""Joint gradient, teacher, and cross-runtime serialization tests."""
from pathlib import Path
import json
import unittest
import subprocess
import numpy as np
from scipy.special import expit
from joint import initial, start, combine, gradients, objective, MIRROR, project


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = initial()

    def test_joint_gradient(self):
        rng = np.random.default_rng(929)
        params = [x.astype(float) for x in start(self.base, rng)]
        params[3][:] = rng.normal(0, .002, params[3].shape)
        data = rng.normal(size=(48, 72))
        data[:, 64] = rng.uniform(size=len(data))
        data[:, 69:] = [1, .67, 50]
        temp = .7
        actual, p, _ = combine(self.base, params, temp, False)
        _, grad = objective(data, self.base, actual, 1)
        chain = gradients(grad, actual[0]-self.base[0], p, params[1], temp)
        for i, x in enumerate(params):
            v = rng.normal(size=x.shape)
            if i in [4, 6]:
                v[1] = 0
            before = x.copy()
            def value(step):
                x[:] = before+step*v
                model = combine(self.base, params, temp, False)[0]
                return objective(data, self.base, model, 1)[0]
            diff = (value(1e-5)-value(-1e-5))/2e-5
            x[:] = before
            self.assertAlmostEqual(diff, (v*chain[i]).sum(), places=5)

    def test_both_heads_train_the_same_filters(self):
        rng = np.random.default_rng(935)
        batch = rng.normal(size=(32, 72))
        batch[:, 64] = rng.uniform(size=len(batch))
        w, b, v, c = self.base
        z = batch[:, :48] @ np.hstack((w, w[MIRROR]))+np.tile(b, 2)
        batch[:, 48:64] = z*expit(z)
        actual = [w, b, v, c, v, c]
        main_loss, main = objective(batch, self.base, actual, 0., 0.)
        self.assertAlmostEqual(objective(batch, self.base, actual, 8., 0.)[0], main_loss)
        both = objective(batch, self.base, actual, 0.)[1]
        self.assertGreater(np.linalg.norm(main[0]), 0.)
        self.assertGreater(np.linalg.norm(both[0]-main[0]), 0.)
        np.testing.assert_array_equal(main[2], both[2])
        np.testing.assert_array_equal(main[4], 0.)
        self.assertGreater(np.linalg.norm(both[4]), 0.)
        self.assertGreater(np.linalg.norm(project(batch[:, 48:64], v, c)), 0.)

    def test_numpy_vs_simd_model(self):
        rng = np.random.default_rng(515)
        params = start(self.base, rng)
        params[2][:] = rng.normal(0, .02, 8)
        params[3][:] = rng.normal(0, .02, (8, 5))
        params[4][:] = [.05, 0, -.08, .005, -.02]
        expected, _, blob = combine(self.base, params, 1., True)
        code = """
const {createGrid}=require('./grid.cjs')
const {decode}=require('./codec.cjs')
const buf=Buffer.from(process.argv[1],'hex')
const grid=createGrid(buf)
const b=grid.model.grids[1],l=b.conv[4],side=decode(buf).side
console.log(JSON.stringify([l.weights,l.bias,b.head,b.bias,side.head,side.bias].map(x=>Array.from(x))))"""
        r = subprocess.check_output(['node', '-e', code, blob.hex()], cwd=Path(__file__).resolve().parent)
        k, b, v, c, a, d = map(np.array, json.loads(r))
        w = k.reshape(48, 16)
        np.testing.assert_allclose(w[:, 8:], w[MIRROR, :8], atol=1e-6)
        for want, got in zip(expected, [w[:, :8], b[:8], v.reshape(5, 16)[:, :8].T, c, a.reshape(5, 8).T, d]):
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
