"""Check pair mining and packed int4 scoring across Python and JavaScript."""
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from train import contrast, quantized_score, quantize, rank


class TestRanking(unittest.TestCase):
    def test_mining(self):
        y = np.array([1,0,0,0,0,0,1,1,0])
        ids = np.array([0,0,0,0,0,0,1,2,2])
        boxes = np.zeros((9,2))
        boxes[5] = 30
        p = contrast(y, ids, boxes, np.arange(9), np.arange(9)==0)
        self.assertEqual(len(p), 9)
        self.assertTrue((ids[p[:,0]] == ids[p[:,1]]).all())
        self.assertTrue((y[p[:,0]] > y[p[:,1]]).all())
        self.assertNotIn(5, p[:,1])
        self.assertEqual((p[:,0]==0).sum(), 8)

    def test_logits(self):
        rng = np.random.default_rng(3301)
        x = rng.normal(size=(128,36))
        mu, std = x.mean(0), x.std(0)
        z = (x-mu)/std
        y = (z[:,0]+z[:,7]-z[:,27] > 1).astype(float)
        wt, d = np.ones(len(x)), np.empty((0,36))
        theta = rank.fit(z, y, wt, d)
        b = quantize(z, mu, std, theta, y, wt, d)
        self.assertEqual(len(b), 23)
        script = """
        const {x,b}=JSON.parse(require('node:fs').readFileSync(0))
        const p=require('./codec.cjs').decode(Buffer.from(b))
        console.log(JSON.stringify(x.map(row=>row.reduce((a,v,i)=>a+p.coef[i]*v,p.bias))))
        """
        inp = json.dumps(dict(x=x.tolist(), b=list(b))).encode()
        js = subprocess.check_output(['node','-e',script], input=inp, cwd=Path(__file__).parent)
        np.testing.assert_allclose(json.loads(js), quantized_score(x,b), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
