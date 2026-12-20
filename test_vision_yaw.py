import math
import unittest
from unittest.mock import patch
import numpy as np
from vision_yaw import compare, robust_rigid


class RelativePoseTests(unittest.TestCase):
    def test_left_yaw_with_translation_and_moving_features(self):
        rng=np.random.default_rng(87)
        a=rng.uniform([-.7,-.4,.6],[.7,.6,3.],size=(150,3))
        theta=math.radians(12.)
        camera_rotation=np.array([[math.cos(theta),0,-math.sin(theta)],
                                  [0,1,0],[math.sin(theta),0,math.cos(theta)]])
        camera_translation=np.array([.08,0.,.03])
        b=(a-camera_translation)@camera_rotation
        b+=rng.normal(0,.001,b.shape)
        b[:40]=rng.uniform(-2,2,size=(40,3))
        descriptors=rng.integers(0,256,size=(150,32),dtype=np.uint8)
        with patch("vision_yaw.features",side_effect=[(a,descriptors),(b,descriptors)]):
            result=compare(dict(sequence=1),dict(sequence=2,timestamp=100.),[0,-1,0])
        self.assertAlmostEqual(result["yaw_left_deg"],12.,delta=.15)
        self.assertAlmostEqual(result["pitch_up_deg"],0.,delta=.15)
        np.testing.assert_allclose(result["camera_translation_initial_frame_m"],camera_translation,atol=.003)
        self.assertGreaterEqual(result["inliers"],100)

    def test_unsupported_scene_rejected(self):
        rng=np.random.default_rng(88)
        a=rng.uniform(-2,2,size=(100,3))
        b=rng.uniform(-2,2,size=(100,3))
        with self.assertRaises(ValueError):
            robust_rigid(a,b)

    def test_collinear_features_rejected(self):
        a=np.array([[float(x)/100,0,1.] for x in range(100)])
        with self.assertRaises(ValueError):
            robust_rigid(a,a)


if __name__=="__main__":
    unittest.main()
