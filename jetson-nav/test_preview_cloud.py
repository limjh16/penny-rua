import unittest
import numpy as np
import depthai as dai
from preview_cloud import make_preview


class PreviewCloudTests(unittest.TestCase):
    def test_preview_is_bounded_valid_and_has_color_and_frame_metadata(self):
        source = dai.PointCloudData()
        source.setTimestamp(dai.Clock.now())
        source.setSequenceNum(42)
        points = np.ones((80010, 3), np.float32)
        points[:5] = np.nan
        points[5:10, 2] = 0
        colors = np.full((len(points), 4), 123, np.uint8)
        out = make_preview(points, colors, source)
        xyz, rgba = out.getPointsRGB()
        self.assertEqual(xyz.shape, (20000, 3))
        self.assertEqual(rgba.shape, (20000, 4))
        self.assertEqual(out.getWidth(), 20000)
        self.assertEqual(out.getHeight(), 1)
        self.assertTrue(out.isColor())
        self.assertTrue(np.isfinite(xyz).all())
        self.assertEqual(out.getSequenceNum(), 42)
        self.assertEqual(out.getTimestamp(), source.getTimestamp())
        self.assertTrue(np.all(rgba == 123))

    def test_empty_frame_clears_preview(self):
        source = dai.PointCloudData()
        out = make_preview(np.zeros((10, 3), np.float32), np.zeros((10, 4), np.uint8), source)
        self.assertEqual(out.getWidth(), 0)
        self.assertEqual(out.getHeight(), 1)
        self.assertEqual(len(out.getPointsRGB()[0]), 0)


if __name__ == '__main__':
    unittest.main()
