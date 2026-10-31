import unittest
import numpy as np
from gpt_m_resolution import aggregate,fuse

class ResolutionProtocolTest(unittest.TestCase):
    def test_study_mean_retains_empty_label_rows(self):
        p=np.arange(40,dtype=np.float32).reshape(4,10)/40
        out=aggregate(p,np.array([1,0,1,2]),3)
        np.testing.assert_array_equal(out[0],p[1]);np.testing.assert_array_equal(out[1],(p[0]+p[2])/2)
        self.assertEqual(out.shape,(3,10))
    def test_class_table_and_two_scale_mean(self):
        a=np.full((5,10),.2,np.float32);b=np.full((5,10),.8,np.float32)
        table={f'c{c+1}':['a'] if c%2 else ['a','b'] for c in range(10)}
        out=fuse({'a':a,'b':b},table)
        np.testing.assert_allclose(out[:,::2],.5);np.testing.assert_allclose(out[:,1::2],.2)
    def test_missing_study_fails(self):
        with self.assertRaises(AssertionError):aggregate(np.zeros((2,10)),np.array([0,2]),3)

if __name__=='__main__':unittest.main()
