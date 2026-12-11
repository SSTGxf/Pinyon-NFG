import unittest
import numpy as np
from benchmark import frames, stats, to_image

class Tests(unittest.TestCase):
    def test_frames(self):
        a,b=frames(64,48)
        self.assertEqual(a.shape,(48,64,3))
        self.assertFalse(np.array_equal(a,b))
        self.assertGreaterEqual(a.min(),0)
        self.assertLessEqual(a.max(),1)
    def test_stats(self):
        self.assertEqual(stats([1,2,3])['p50_ms'],2)
    def test_layout(self):
        a=np.zeros((1,3,48,64),dtype=np.float16)
        self.assertEqual(to_image(a,48,64).shape,(48,64,3))
        with self.assertRaises(ValueError): to_image(np.zeros((2,3)),48,64)
if __name__=='__main__': unittest.main()
