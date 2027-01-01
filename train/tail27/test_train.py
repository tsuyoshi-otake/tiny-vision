"""Analytic gradient and 3 / 4 bit codec checks, using synthetic data."""
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from train import initial, loss, encode


class TailTests(unittest.TestCase):
    def test_backward(self):
        rng=np.random.default_rng(27)
        batch=rng.normal(size=(32,72))
        batch[:,64]=rng.uniform(size=32)
        batch[:,69:]=[1,.68,53]
        params=[p.astype(float) for p in initial()]
        _,grads=loss(batch,params,1.5)
        for i,p in enumerate(params):
            d=rng.normal(size=p.shape)
            if i==3:d[1]=0
            before=p.copy()
            p[:]=before+1e-5*d
            a=loss(batch,params,1.5)[0]
            p[:]=before-1e-5*d
            b=loss(batch,params,1.5)[0]
            p[:]=before
            self.assertAlmostEqual((a-b)/2e-5,float(np.sum(grads[i]*d)),places=5)

    def test_hard_negatives(self):
        from pairs import mine
        groups=np.array([0,0,0,0,0,1,1,2,3])
        logits=np.array([1,3,2,4,0,4,8,0,5])
        truth=np.array([1,0,0,0,0,1,0,1,0])
        pos,neg=mine(groups,logits,truth)
        np.testing.assert_array_equal(pos,[0,0,0,5])
        np.testing.assert_array_equal(neg,[3,1,2,6])

    def test_codec(self):
        (w,b,h,c),buf=encode(initial())
        script="""const {decode}=require('./grid.cjs')
const obj=decode(Buffer.from(process.argv[1],'hex'))
console.log(JSON.stringify(Object.values(obj).map(x=>Array.from(x))))"""
        a,u,v,t=json.loads(subprocess.check_output(['node','-e',script,buf.hex()],
                                                  cwd=Path(__file__).resolve().parent))
        np.testing.assert_allclose(np.reshape(a,(48,8))[:,:4],w,rtol=1e-6)
        np.testing.assert_allclose(np.reshape(a,(48,8))[:,4:],w[np.arange(48)^8],rtol=1e-6)
        np.testing.assert_allclose(np.reshape(v,(5,12)),h.T,rtol=1e-6)
        np.testing.assert_allclose(u,b)
        np.testing.assert_allclose(t,c)


if __name__=='__main__':
    unittest.main()
