import unittest
import numpy as np
from benchmark import frames, stats, to_image
from nfg_model import tile_spans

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
    def test_tile_spans_partition_frame(self):
        for length, size in ((1280, 640), (720, 384), (71, 64), (64, 64)):
            with self.subTest(length=length, size=size):
                edge = 0
                for start, end, left, right in tile_spans(length, size, overlap=32):
                    self.assertEqual(end - start, size)
                    self.assertEqual(left, edge)
                    self.assertTrue(0 <= start <= left < right <= end <= length)
                    edge = right
                self.assertEqual(edge, length)

if __name__=='__main__': unittest.main()
