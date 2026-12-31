"""Arithmetic parity, quantized round trip and actual soft seed gradients."""
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from train_power import POWERS, TABLE, start, materialize, backward, loss


def node(script, *args):
    return json.loads(subprocess.check_output(["node", "-e", script, *args],
                                              cwd=Path(__file__).resolve().parent))


class PowerTests(unittest.TestCase):
    def test_all_powers(self):
        expected = [[(pow(i, k, 1 << 64)+(1 << 63)) % (1 << 64)-(1 << 63)
                     for k in range(11, 21)] for i in range(32, 127)]
        np.testing.assert_array_equal(POWERS, expected)
        actual = node("""const {powers}=require('./power.cjs')
            console.log(JSON.stringify(Array.from({length:95},(_,i)=>Array.from(powers(i+32)))))""")
        np.testing.assert_array_equal(actual, TABLE)

    def test_codec(self):
        params = start(np.random.default_rng(807))
        (w, b, v, c), _, buf = materialize(params, .3, True)
        k, bias, head, off = node("""const {decode}=require('./power.cjs')
            const obj=decode(Buffer.from(process.argv[1],'hex'))
            console.log(JSON.stringify(Object.values(obj).map(x=>Array.from(x))))""", buf.hex())
        kernel = np.reshape(k, (48, 20))
        np.testing.assert_allclose(kernel[:, :10], w, rtol=2e-7)
        np.testing.assert_allclose(kernel[:, 10:], w[np.arange(48)^8], rtol=2e-7)
        np.testing.assert_allclose(np.reshape(head, (5, 18)), v.T, rtol=2e-7)
        np.testing.assert_array_equal(bias, b)
        np.testing.assert_array_equal(off, c)

    def test_seed_gradient(self):
        rng = np.random.default_rng(2811)
        params = [a.astype(float) for a in start(rng)]
        batch = rng.normal(size=(45, 72))
        batch[:, 64] = rng.uniform(size=len(batch))
        batch[:, 69:] = [1, .70, 58]
        temp = .75
        actual, p, _ = materialize(params, temp, False)
        grad = loss(batch, actual, 1.5)[1]
        grads = backward(grad, actual[0], p, params[1], temp)
        for i, u in enumerate(params):
            direction = rng.normal(size=u.shape)
            if i == 4:
                direction[1] = 0
            saved = u.copy()
            def value(step):
                u[:] = saved + step*direction
                return loss(batch, materialize(params, temp, False)[0], 1.5)[0]
            approx = (value(1e-5)-value(-1e-5))/2e-5
            u[:] = saved
            self.assertAlmostEqual(approx, np.sum(grads[i]*direction), places=5)


if __name__ == "__main__":
    unittest.main()
