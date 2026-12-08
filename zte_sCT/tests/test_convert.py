"""Synthetic head for the inversion, the display scale, and the external-air ramp."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from zte_sct.convert import BONE_VALUE, assert_same_grid, build_pseudo_ct
from zte_sct.io_dicom import save_dicom_series

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def _phantom():
    """Soft-tissue ball, a dark core, a dark skin rim, and an internal airway.

    The skin rim is external-air partial volume and should be crushed. The
    ring around the airway is the same kind of miss on internal air, which
    is feathered but not destroyed, because cortex can face that air.
    """
    z, y, x = np.ogrid[-40:40, -40:40, -40:40]
    radius = np.sqrt(z.astype(np.float32) ** 2 + y.astype(np.float32) ** 2 + x.astype(np.float32) ** 2)
    tissue = radius <= 30
    bone = radius <= 8
    image = np.zeros(tissue.shape, dtype=np.float32)
    image[tissue] = 100.0
    image[bone] = 30.0
    # A darker soft-tissue patch, deep inside, so the inversion can show contrast.
    image[tissue & (z.astype(np.float32) < -10) & (radius < 18) & ~bone] = 80.0
    image[tissue & (radius >= 28)] = 1.0

    cavity = (z.astype(np.float32) ** 2 + (y.astype(np.float32) - 16.0) ** 2 + x.astype(np.float32) ** 2) <= 25.0
    mask = np.zeros(tissue.shape, dtype=np.int16)
    mask[tissue] = 2
    mask[cavity] = 1
    image[cavity] = 0.0

    from scipy.ndimage import distance_transform_edt

    dist_cavity = distance_transform_edt(mask != 1, sampling=(1.0, 1.0, 1.0))
    ring = (mask == 2) & (dist_cavity > 0) & (dist_cavity <= 2)
    image[ring] = 1.0
    return image, mask


class PseudoCTTest(unittest.TestCase):
    def setUp(self):
        image, mask = _phantom()
        self.image = image
        self.mask = mask
        self.result = build_pseudo_ct(image, mask, spacing=(1.0, 1.0, 1.0))

    def test_bone_is_much_brighter_than_tissue_and_tissue_keeps_contrast(self):
        signal = self.result.signal
        levels = self.result.levels
        far = (self.result.distance_external > 16) & (self.result.distance_internal > 8) & (self.mask == 2)
        deep_soft = far & (self.image == 100)
        deep_darker_soft = far & (self.image == 80)
        deep_bone = far & (np.abs(self.image - levels.bone_level) < 1e-3)
        self.assertGreater(int(deep_soft.sum()), 50)
        self.assertGreater(int(deep_darker_soft.sum()), 50)
        self.assertGreater(int(deep_bone.sum()), 50)
        soft = float(np.median(signal[deep_soft]))
        darker = float(np.median(signal[deep_darker_soft]))
        bone = float(np.median(signal[deep_bone]))
        self.assertAlmostEqual(bone, BONE_VALUE, delta=1.0)
        self.assertGreater(bone, 4.0 * soft)
        self.assertGreater(darker, soft + 20.0)
        self.assertLess(darker, bone)

    def test_labelled_air_stays_at_zero(self):
        air = self.mask < 2
        self.assertGreater(int(air.sum()), 100)
        self.assertLess(float(np.max(np.abs(self.result.signal[air]))), 1e-3)
        self.assertTrue(np.any(self.mask == 0))
        self.assertTrue(np.any(self.mask == 1))

    def test_external_rim_is_crushed_harder_than_the_internal_rim(self):
        signal = self.result.signal
        external = (
            (self.mask == 2)
            & (self.image <= 2.0)
            & (self.result.distance_external > 0)
            & (self.result.distance_external <= 2.0)
        )
        internal = (
            (self.mask == 2)
            & (self.image <= 2.0)
            & (self.result.distance_internal > 0)
            & (self.result.distance_internal <= 1.0)
            & (self.result.distance_internal < self.result.distance_external)
        )
        self.assertGreater(int(external.sum()), 100)
        self.assertGreater(int(internal.sum()), 20)
        external_max = float(signal[external].max())
        internal_median = float(np.median(signal[internal]))
        bone = float(np.median(signal[(self.image <= self.result.levels.bone_level + 1e-3) & (self.result.distance_external > 16)]))
        self.assertLess(external_max, 0.25 * bone)
        self.assertLess(external_max, internal_median)
        self.assertLess(float(signal[internal].max()), bone)
        self.assertTrue(self.result.qc["external_rim_suppressed"])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            build_pseudo_ct(self.image, np.zeros_like(self.mask), spacing=(1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            build_pseudo_ct(self.image, self.mask, spacing=(1.0, 1.0))
        with self.assertRaises(ValueError):
            build_pseudo_ct(self.image, self.mask, spacing=(1.0, 1.0, 1.0), bone_value=0)
        mismatch = np.zeros((2, 2, 2), dtype=np.int16)
        with self.assertRaises(ValueError):
            build_pseudo_ct(self.image, mismatch, spacing=(1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            build_pseudo_ct(self.image, self.mask, spacing=(1.0, 1.0, 1.0), smooth_mm=-1.0)

    def test_gaussian_smooths_the_volume_and_keeps_air_at_zero(self):
        self.assertEqual(self.result.parameters["smooth_mm"], 0.0)
        smoothed = build_pseudo_ct(self.image, self.mask, spacing=(1.0, 1.0, 1.0), smooth_mm=1.5)
        self.assertEqual(smoothed.parameters["smooth_mm"], 1.5)
        air = self.mask < 2
        self.assertLess(float(np.max(np.abs(smoothed.signal[air]))), 1e-3)
        self.assertLessEqual(float(smoothed.signal.max()), BONE_VALUE * 1.5 + 1e-3)
        self.assertGreater(float(np.max(np.abs(smoothed.signal - self.result.signal))), 1.0)
        # Same physical sigma on a coarser grid uses a smaller voxel sigma and still runs.
        coarse = build_pseudo_ct(self.image, self.mask, spacing=(2.0, 1.0, 1.0), smooth_mm=1.5)
        self.assertLess(float(np.max(np.abs(coarse.signal[air]))), 1e-3)


class GridTest(unittest.TestCase):
    def test_matching_affine_passes(self):
        affine = np.eye(4)
        assert_same_grid((4, 5, 6), affine, (4, 5, 6), affine.copy())

    def test_shape_or_affine_mismatch_raises(self):
        affine = np.eye(4)
        with self.assertRaises(ValueError):
            assert_same_grid((4, 5, 6), affine, (4, 5, 7), affine)
        shifted = affine.copy()
        shifted[0, 3] = 2.0
        with self.assertRaises(ValueError):
            assert_same_grid((4, 5, 6), affine, (4, 5, 6), shifted)


class DicomWriteTest(unittest.TestCase):
    def test_roundtrip_stays_mr(self):
        signal = np.zeros((2, 4, 4), dtype=np.float32)
        signal[0, 0, 0] = 0
        signal[0, 1, 1] = 200
        signal[1, 2, 2] = 1000
        datasets = [_minimal_dataset(instance=1, z_mm=0.0), _minimal_dataset(instance=2, z_mm=1.0)]
        positions = [list(datasets[0].ImagePositionPatient), list(datasets[1].ImagePositionPatient)]
        with tempfile.TemporaryDirectory() as folder:
            save_dicom_series(
                datasets,
                signal,
                folder,
                series_number=42,
                series_description="ZTE pseudo-CT (1)",
                comment="test",
                window_center=400,
                window_width=1500,
            )
            paths = sorted(Path(folder).glob("*.dcm"))
            self.assertEqual(len(paths), 2)
            frames = [pydicom.dcmread(str(path)) for path in paths]
        self.assertEqual(frames[0].Modality, "MR")
        self.assertEqual(str(frames[0].SOPClassUID), MR_IMAGE_STORAGE)
        self.assertEqual(str(frames[0].file_meta.MediaStorageSOPClassUID), MR_IMAGE_STORAGE)
        self.assertNotIn("RescaleType", frames[0])
        self.assertEqual(frames[0].SeriesInstanceUID, frames[1].SeriesInstanceUID)
        self.assertNotEqual(frames[0].SOPInstanceUID, frames[1].SOPInstanceUID)
        self.assertEqual(int(frames[0].SeriesNumber), 42)
        self.assertEqual(str(frames[0].SeriesDescription), "ZTE pseudo-CT (1)")
        self.assertEqual(float(frames[0].RescaleSlope), 1.0)
        self.assertEqual(float(frames[0].RescaleIntercept), 0.0)
        self.assertEqual(int(frames[0].PixelRepresentation), 1)
        self.assertEqual([float(v) for v in frames[0].ImagePositionPatient], positions[0])
        recovered = frames[0].pixel_array.astype(np.float32) * float(frames[0].RescaleSlope) + float(frames[0].RescaleIntercept)
        self.assertEqual(float(recovered[0, 0]), 0.0)
        self.assertEqual(float(recovered[1, 1]), 200.0)
        recovered_bone = frames[1].pixel_array.astype(np.float32)
        self.assertEqual(float(recovered_bone[2, 2]), 1000.0)


def _minimal_dataset(instance: int, z_mm: float) -> Dataset:
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
    dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.SOPClassUID = dataset.file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID
    dataset.PatientName = "TEST"
    dataset.PatientID = "T"
    dataset.StudyInstanceUID = generate_uid()
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "MR"
    dataset.SeriesNumber = 1
    dataset.SeriesDescription = "source"
    dataset.InstanceNumber = instance
    dataset.ImagePositionPatient = [0.0, 0.0, z_mm]
    dataset.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    dataset.PixelSpacing = [1.0, 1.0]
    dataset.Rows = 4
    dataset.Columns = 4
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.PixelData = np.zeros((4, 4), dtype=np.int16).tobytes()
    return dataset


if __name__ == "__main__":
    unittest.main()
