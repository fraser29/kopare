"""Tests for inverse-log ZTE bias correction."""

import unittest

import numpy as np

from zte_bias import correct_zte_bias
from zte_bias.correct import _inverse_log_mode


class InverseLogModeTest(unittest.TestCase):
    def test_soft_tissue_outranks_more_numerous_noise(self):
        # One integer of noise outnumbers every single soft-tissue integer,
        # which is the linear-histogram failure mode. Inverse-log bins are
        # wider at high intensity, so the spread-out soft tissue becomes the mode.
        noise = np.full(30_000, 2.0)
        tissue = np.concatenate([np.full(8_000, float(value)) for value in range(35, 50)])
        samples = np.concatenate([noise, tissue])
        linear_mode = int(np.bincount(samples.astype(np.int32)).argmax())
        self.assertEqual(linear_mode, 2)
        found = _inverse_log_mode(samples, nbins=32, y_lo=1.0, y_hi=60.0)
        self.assertIsNotNone(found)
        self.assertGreater(found[0], 30.0)
        self.assertLess(found[0], 55.0)


class BiasCorrectionTest(unittest.TestCase):
    def test_uniform_soft_tissue_is_unchanged(self):
        image = np.full((32, 40, 40), 25.0, dtype=np.float32)
        image[:3] = 0
        result = correct_zte_bias(image, spacing=(1.0, 1.0, 1.0), levels=(1, 2, 4), sigma_mm=6.0)
        tissue = result.image[3:]
        self.assertAlmostEqual(float(np.median(tissue)), 25.0, delta=1.0)
        self.assertLess(float(tissue.std()), 1.0)
        self.assertTrue(np.all(result.image[:3] == 0))

    def test_smooth_gain_is_flattened_and_bone_stays_dark(self):
        z, y, x = np.mgrid[-1:1:40j, -1:1:48j, -1:1:48j]
        body = (z * z) + (y / 0.85) ** 2 + (x / 0.85) ** 2 < 1.0
        bone = (np.abs(y) < 0.08) & (np.abs(x) < 0.5) & (np.abs(z) < 0.7)
        truth = np.zeros(z.shape, dtype=np.float32)
        truth[body] = 40.0
        truth[bone] = 9.0
        gain = (0.75 + 0.5 * (z + 1.0) / 2.0).astype(np.float32)
        observed = truth * gain
        result = correct_zte_bias(
            observed,
            spacing=(1.0, 1.0, 1.0),
            levels=(1, 2, 4, 8),
            sigma_mm=4.0,
            nmin=30,
        )
        soft = body & ~bone & (np.abs(y) > 0.2)
        observed_std = float(observed[soft].std())
        corrected_std = float(result.image[soft].std())
        self.assertLess(corrected_std, 0.25 * observed_std)
        self.assertAlmostEqual(float(np.median(result.image[soft])), 40.0, delta=3.0)
        self.assertLess(
            float(np.median(result.image[bone])),
            0.5 * float(np.median(result.image[soft])),
        )
        self.assertTrue(np.all(result.image[~body] == 0))

    def test_normalize_puts_soft_tissue_near_one(self):
        image = np.full((24, 24, 24), 40.0, dtype=np.float32)
        result = correct_zte_bias(image, levels=(1, 2), sigma_mm=4.0, normalize=True)
        self.assertAlmostEqual(float(np.median(result.image)), 1.0, delta=0.05)

    def test_rejects_non_volume(self):
        with self.assertRaises(ValueError):
            correct_zte_bias(np.zeros((8, 8), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
