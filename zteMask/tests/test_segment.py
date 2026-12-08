"""Synthetic head-shaped volumes for the histogram split and the air classes."""

import unittest

import numpy as np

from ztemask.histogram import estimate_thresholds
from ztemask.segment import (
    LABEL_EXTERNAL_AIR,
    LABEL_INTERNAL_AIR,
    LABEL_TISSUE,
    segment_volume,
)


def _phantom(with_cavity: bool, with_notch: bool = True):
    z, y, x = np.ogrid[-40:40, -48:48, -48:48]
    body = (z / 30.0) ** 2 + (y / 36.0) ** 2 + (x / 32.0) ** 2 <= 1.0
    cavity = (z / 8.0) ** 2 + ((y + 6) / 10.0) ** 2 + (x / 8.0) ** 2 <= 1.0
    radius = np.sqrt((z - 8.0) ** 2 + y ** 2 + x ** 2)
    shell = (radius >= 16.0) & (radius <= 22.0)
    # Flat cut across the front of the head: an open face, not an enclosed cavity.
    notch = np.zeros(body.shape, dtype=bool)
    notch[:] = y > 28.0
    rng = np.random.default_rng(1)
    vol = np.zeros(body.shape, dtype=np.float32)
    tissue = body & ~shell
    if with_cavity:
        tissue = tissue & ~cavity
    vol[tissue] = rng.normal(100.0, 3.0, size=int(tissue.sum())).astype(np.float32)
    # Bone occupies the dark floor between air and soft tissue, as on ZTE.
    bone = shell & body
    if with_cavity:
        bone = bone & ~cavity
    vol[bone] = rng.uniform(22.0, 40.0, size=int(bone.sum())).astype(np.float32)
    if with_notch:
        vol[notch] = 0
    vol = np.clip(vol, 0, None)
    return vol, body, cavity, shell, notch


class SegmentationTests(unittest.TestCase):
    def test_histogram_peak_and_air_threshold(self):
        vol, *_ = _phantom(with_cavity=True)
        thresholds = estimate_thresholds(vol)
        self.assertGreater(thresholds.soft_tissue_peak, 90)
        self.assertLess(thresholds.soft_tissue_peak, 110)
        self.assertGreater(thresholds.air_fraction, 0.02)
        self.assertLess(thresholds.air_fraction, 0.20)

    def test_cavity_is_internal_and_notch_is_external(self):
        vol, body, cavity, shell, notch = _phantom(with_cavity=True)
        result = segment_volume(vol, spacing=(1.0, 1.0, 1.0), min_internal_mm3=5.0)
        mask = result.mask
        self.assertTrue(result.internal_air_present)
        # Cavity centre: z=0 -> index 40, y=-6 -> index 42, x=0 -> index 48.
        self.assertEqual(mask[40, 42, 48], LABEL_INTERNAL_AIR)
        # Outside the head.
        self.assertEqual(mask[0, 0, 0], LABEL_EXTERNAL_AIR)
        # Deep tissue, away from the shell and the cavity.
        self.assertEqual(mask[40, 20, 48], LABEL_TISSUE)
        # Cortical shell is grouped with tissue.
        self.assertEqual(mask[40 + 8, 48, 48 + 19], LABEL_TISSUE)
        # The cut face is open to the outside, so those voxels stay external air.
        notch_air = notch & (vol == 0)
        self.assertGreater(int(notch_air.sum()), 100)
        self.assertTrue(np.all(mask[notch_air] == LABEL_EXTERNAL_AIR))
        self.assertGreater(result.volumes_ml["air_internal"], 0.5)
        self.assertGreater(result.volumes_ml["tissue"], result.volumes_ml["air_internal"])
        self.assertNotIn("bone", result.volumes_ml)

    def test_no_cavity_reports_internal_air_absent(self):
        vol, *_ = _phantom(with_cavity=False, with_notch=False)
        result = segment_volume(vol, spacing=(1.0, 1.0, 1.0))
        self.assertFalse(result.internal_air_present)
        self.assertLess(result.volumes_ml["air_internal"], 0.05)
        self.assertEqual(int((result.mask == LABEL_INTERNAL_AIR).sum()), 0)

    def test_second_body_part_is_kept_and_a_speck_is_not(self):
        vol, *_ = _phantom(with_cavity=True, with_notch=False)
        # A second soft-tissue object, clear of the head, plus a two-voxel speck.
        second = np.zeros(vol.shape, dtype=bool)
        second[0:20, 0:20, 0:20] = True
        speck = np.zeros(vol.shape, dtype=bool)
        speck[75, 90, 90] = True
        speck[75, 90, 91] = True
        rng = np.random.default_rng(2)
        vol = vol.copy()
        vol[second] = rng.normal(100.0, 3.0, size=int(second.sum())).astype(np.float32)
        vol[speck] = 100.0
        result = segment_volume(vol, spacing=(1.0, 1.0, 1.0))
        self.assertTrue(np.all(result.mask[second] == LABEL_TISSUE))
        self.assertTrue(np.all(result.mask[speck] == LABEL_EXTERNAL_AIR))
        self.assertEqual(result.mask[40, 20, 48], LABEL_TISSUE)
        self.assertTrue(any("smaller" in note for note in result.notes))

    def test_cut_face_bone_is_tissue_and_a_black_opening_stays_external(self):
        vol = np.zeros((20, 48, 36), dtype=np.float32)
        vol[:, 10:, 6:30] = 100.0
        # Dark cortex between the top border and the bright tissue.
        vol[:, 3:10, 6:30] = 22.0
        # A black channel through the tissue, open to the top border.
        vol[:, :, 16:20] = 0.0
        result = segment_volume(vol, spacing=(1.0, 1.0, 1.0), air_fraction=0.40, border_bone_mm=16.0)
        bone = np.zeros(vol.shape, dtype=bool)
        bone[:, 3:10, 6:16] = True
        bone[:, 3:10, 20:30] = True
        self.assertTrue(np.all(result.mask[bone] == LABEL_TISSUE))
        self.assertTrue(np.all(result.mask[:, :3, 6:30] == LABEL_EXTERNAL_AIR))
        self.assertTrue(np.all(result.mask[:, 12:, 16:20] == LABEL_EXTERNAL_AIR))
        # The bright tissue beside the channel is still tissue.
        self.assertEqual(result.mask[10, 20, 10], LABEL_TISSUE)

    def test_thin_sheet_is_tissue_and_a_wide_cavity_stays_internal(self):
        vol = np.zeros((48, 64, 48), dtype=np.float32)
        vol[6:42, 6:58, 6:42] = 100.0
        # Two-voxel sheet: 2 mm thick at 1 mm spacing, enclosed in the block.
        vol[6:42, 12:14, 10:38] = 4.0
        # Wide cavity, 16 mm on each side.
        vol[16:32, 36:52, 16:32] = 4.0
        result = segment_volume(
            vol,
            spacing=(1.0, 1.0, 1.0),
            air_fraction=0.20,
            min_internal_mm3=0.0,
            min_internal_width_mm=4.0,
        )
        self.assertTrue(np.all(result.mask[20, 12:14, 20] == LABEL_TISSUE))
        self.assertEqual(result.mask[24, 44, 24], LABEL_INTERNAL_AIR)
        self.assertTrue(any("thinner" in note for note in result.notes))

    def test_threshold_override(self):
        vol, *_ = _phantom(with_cavity=True)
        thresholds = estimate_thresholds(vol)
        result = segment_volume(
            vol,
            spacing=(1.0, 1.0, 1.0),
            thresholds=thresholds,
            air_fraction=0.05,
        )
        self.assertEqual(result.mask[40, 42, 48], LABEL_INTERNAL_AIR)
        self.assertEqual(result.mask[40 + 8, 48, 48 + 19], LABEL_TISSUE)
        self.assertFalse(np.any(result.mask > LABEL_TISSUE))


if __name__ == "__main__":
    unittest.main()
