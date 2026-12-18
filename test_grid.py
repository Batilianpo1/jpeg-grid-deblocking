"""Run these independent smoke checks with python -m unittest -v test_grid."""
import unittest
import cv2
import numpy as np
from grid import compress, estimate, spectral, place, psnr, ssim
from protocol import PHASES, crop_at

class GridTests(unittest.TestCase):
    def test_all_residues_and_inverse(self):
        a=np.random.default_rng(13).integers(0,256,(192,192),dtype=np.uint8)
        for y,x in PHASES:
            ext,sl=place(a,(y,x))
            self.assertEqual(ext.shape,(208,208))
            self.assertEqual((sl[0].start%8,sl[1].start%8),(y,x))
            np.testing.assert_array_equal(ext[sl],a)
            self.assertEqual(int(ext[sl[0].start-1,sl[1].start]),int(a[1,0]))

    def test_boundary_sign_on_blocks(self):
        y,x = np.mgrid[0:264,0:264]
        z = np.uint8(50+145*((y//8+x//8)%2))
        for phase in PHASES:
            patch,loc=crop_at(z,phase,192)
            self.assertEqual(tuple(i%8 for i in loc),phase)
            self.assertEqual(estimate(patch),phase)
            self.assertEqual(estimate(patch,'raw'),phase)

    def test_spectral_sign_on_independent_coordinates(self):
        a=np.random.default_rng(78).integers(0,256,(208,208),dtype=np.uint8)
        z=compress(a,40)
        for y,x in PHASES:
            patch=z[y:y+192,x:x+192]
            self.assertEqual(spectral(patch),(y,x))

    def test_metrics(self):
        from skimage.metrics import structural_similarity
        a=np.random.default_rng(8).integers(0,225,(192,192),dtype=np.uint8)
        b=compress(a,40)
        self.assertAlmostEqual(psnr(a,a+1),20*np.log10(255),10)
        self.assertAlmostEqual(psnr(a,b),cv2.PSNR(a,b),10)
        self.assertAlmostEqual(ssim(a,a),1.,10)
        other=structural_similarity(a,b,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)
        self.assertAlmostEqual(ssim(a,b),other,10)

if __name__=='__main__':
    unittest.main()
