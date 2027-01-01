"""Test the missed-person targets and quantized pair ordering."""
import io
import json
import unittest
import numpy as np
from calibrate import DIM, read_data, pairs, fit, quantize


class CalibrationTests(unittest.TestCase):
    def test_no_label_for_ignored_region_or_assigned_gt(self):
        def box(x):
            return dict(x=x,y=2,w=17,h=58,standing=True)
        row=dict(id=9,gt=[box(3),box(90)],ignore=[box(50)])
        meta=dict(id=9,hash='ok',view=0,base=[[3,2,17,58,1.5]],
                  boxes=[[x,2,17,58,2.2,0] for x in (3,50,90,90,130)])
        f=io.BytesIO((json.dumps(meta)+'\n').encode()+np.zeros((5,DIM),'<f4').tobytes())
        x,y,w,_,_=next(read_data([row],f,'ok',0))
        self.assertEqual(x.shape,(4,DIM))
        np.testing.assert_array_equal(y,[0,1,1,0])
        np.testing.assert_allclose(w,[1,2**-.5,2**-.5,1])

    def test_ranking_mines_within_the_same_photo_and_roundtrips(self):
        a=np.zeros((8,DIM))
        a[:,0]=[-3,2,1,0,4,-1,-2,-1]
        a[:4,1]=1
        y=(a[:,0]>0).astype(float)
        d=pairs(a,y,np.repeat([1,2],4),a[:,0])
        self.assertEqual(d.shape,(7,DIM))
        self.assertTrue(np.all(d[:,1]==0))
        w=np.ones(len(a))
        theta=fit(a,y,w,d)
        blob=quantize(a,np.zeros(DIM),np.ones(DIM),theta,y,w,d)
        self.assertEqual(len(blob),32)
        self.assertTrue(0 < blob[0]&15 <= 7)


if __name__=='__main__':
    unittest.main()
