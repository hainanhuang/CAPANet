import math
import unittest

import numpy as np
import torch

from thesis.training.metrics import quality, rgb_uint8, luminance


class MetricsTests(unittest.TestCase):
    def test_identical_and_shape_rejection(self):
        image = torch.rand(3, 25, 27, generator=torch.Generator().manual_seed(9))
        result = quality(image, image, 4)
        self.assertTrue(math.isinf(result["psnr_db"]))
        self.assertAlmostEqual(result["ssim"], 1.0, places=12)
        with self.assertRaises(ValueError):
            quality(image[:, :10], image[:, :10], 4)
        with self.assertRaises(ValueError):
            quality(image, image[:, :-1], 4)
        with self.assertRaises(ValueError):
            quality(image * math.nan, image, 4)

    def test_half_up_and_y_coefficients(self):
        values = torch.tensor([[-0.1, 0.5, 1.1]], dtype=torch.float64).expand(3, 1, 3)
        result = rgb_uint8(values)
        self.assertEqual(result[0, :, 0].tolist(), [0, 128, 255])
        white = luminance(np.full((1, 1, 3), 255, dtype=np.uint8))
        self.assertAlmostEqual(float(white[0, 0]), 235.0, places=12)

    def test_independent_ssim_and_psnr(self):
        rng = np.random.RandomState(7)
        a = rng.randint(0, 256, size=(3, 19, 21), dtype=np.uint8)
        b = rng.randint(0, 256, size=(3, 19, 21), dtype=np.uint8)
        actual = quality(torch.tensor(a / 255.0), torch.tensor(b / 255.0), 2)
        coeff = [65.481, 128.553, 24.966]
        ya = 16 + sum(a[c].astype(float) * coeff[c] for c in range(3))/255
        yb = 16 + sum(b[c].astype(float) * coeff[c] for c in range(3))/255
        ya, yb = ya[2:-2, 2:-2], yb[2:-2, 2:-2]
        expected_psnr = 10*math.log10(255**2/np.mean((ya-yb)**2))
        weight = np.asarray([[math.exp(-(x*x+y*y)/(2*1.5**2)) for x in range(-5, 6)] for y in range(-5, 6)])
        weight /= weight.sum()
        values = []
        for row in range(ya.shape[0]-10):
            for col in range(ya.shape[1]-10):
                x, y = ya[row:row+11, col:col+11], yb[row:row+11, col:col+11]
                ux, uy = (weight*x).sum(), (weight*y).sum()
                vx, vy = (weight*(x-ux)**2).sum(), (weight*(y-uy)**2).sum()
                cov = (weight*(x-ux)*(y-uy)).sum()
                c1, c2 = (0.01*255)**2, (0.03*255)**2
                values.append((2*ux*uy+c1)*(2*cov+c2)/((ux*ux+uy*uy+c1)*(vx+vy+c2)))
        self.assertAlmostEqual(actual["psnr_db"], expected_psnr, places=12)
        self.assertAlmostEqual(actual["ssim"], float(np.mean(values)), places=12)


if __name__ == "__main__":
    unittest.main()
