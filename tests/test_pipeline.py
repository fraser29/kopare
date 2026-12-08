"""kopare wires zteBias, zteMask, and zte_sCT, and reads one series back."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from kopare.kopare import load_parameters, main
from kopare.pipeline import ParameterError, runtime_config, stage_commands
from zte_sct.io_dicom import load_dicom_series, load_mask
from ztemask.io_dicom import load_dicom_series as load_mask_series
from ztemask.io_dicom import save_nifti

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ROOT = Path(__file__).resolve().parents[1]


class _App:
    def __init__(self, parameters, input_dir, output_dir, stages=None, plots=None):
        self.parameters = parameters
        self.input_directory = input_dir
        self.output_dir = output_dir
        self.stages_arg = stages
        self.plots_arg = plots
        self.dry_run = False


class ParametersTest(unittest.TestCase):
    def test_shipped_file_has_the_stage_defaults(self):
        loaded = load_parameters(ROOT / "kopare" / "kopare_parameters.toml")
        self.assertFalse(loaded["plots"])
        self.assertEqual(loaded["stages"], {"bias": True, "mask": True, "sct": True})
        self.assertEqual(loaded["zte_bias"]["levels"], [1, 2, 4, 8, 16])
        self.assertEqual(loaded["zte_bias"]["sigma_mm"], 6.0)
        self.assertEqual(loaded["ztemask"]["min_component_fraction"], 0.01)
        self.assertEqual(loaded["ztemask"]["min_internal_mm3"], 50.0)
        self.assertEqual(loaded["ztemask"]["min_internal_width_mm"], 4.0)
        self.assertEqual(loaded["ztemask"]["border_bone_mm"], 16.0)
        self.assertEqual(loaded["zte_sct"]["external_mm"], 8.0)
        self.assertEqual(loaded["zte_sct"]["smooth_mm"], 0.35)
        self.assertEqual(loaded["zte_sct"]["series_description"], "Kopare PseudoCT")
        self.assertEqual(loaded["Sinus_detection_method"], "")
        self.assertIn("persistent_dark_after_smoothing", loaded["Sinus_airway_parameters"])

    def test_unknown_stage_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parameters.json"
            path.write_text(json.dumps({"zte_bias": {"extra": 1}}))
            app = _App(load_parameters(path), "/data/raw", "/data/out")
            with self.assertRaises(ParameterError):
                runtime_config(app)


class CommandChainTest(unittest.TestCase):
    def test_each_stage_reads_the_previous_output(self):
        loaded = load_parameters(ROOT / "kopare" / "kopare_parameters.toml")
        app = _App(loaded, "/data/raw", "/data/out")
        config = runtime_config(app)
        commands = stage_commands(config)
        self.assertEqual([item["name"] for item in commands], ["bias", "mask", "sct"])
        bias, mask, sct = commands
        self.assertEqual(bias["argv"][0], "zte_bias")
        self.assertTrue(bias["argv"][1].endswith("/data/raw") or bias["argv"][1].endswith("\\data\\raw"))
        self.assertTrue(bias["writes"].endswith("/bias"))
        self.assertEqual(mask["reads"], bias["writes"])
        self.assertTrue(mask["writes"].endswith("/mask/mask.nii.gz"))
        self.assertEqual(sct["reads"], bias["writes"])
        self.assertEqual(sct["argv"][2], mask["writes"])
        self.assertTrue(sct["writes"].endswith("/sct"))
        self.assertIn("--smooth-mm", sct["argv"])
        self.assertNotIn("--normalize", bias["argv"])

    def test_skipped_bias_sends_the_input_to_the_mask(self):
        loaded = load_parameters(ROOT / "kopare" / "kopare_parameters.toml")
        app = _App(loaded, "/data/corrected", "/data/out", stages="mask,sct", plots=True)
        config = runtime_config(app)
        commands = stage_commands(config)
        self.assertEqual([item["name"] for item in commands], ["mask", "sct"])
        self.assertEqual(commands[0]["reads"], commands[1]["reads"])
        self.assertIn("--plots", commands[0]["argv"])
        self.assertIn("--plots", commands[1]["argv"])


class IoRoundTripTest(unittest.TestCase):
    def test_dicom_and_nifti_keep_pixels_and_share_one_affine(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "raw"
            _write_series(source, oblique=True)
            from_mask = load_mask_series(source)
            from_sct = load_dicom_series(source)
            self.assertEqual(from_mask.data.shape, from_sct.data.shape)
            self.assertTrue(np.allclose(from_mask.data, from_sct.data))
            self.assertLess(float(np.max(np.abs(from_mask.affine - from_sct.affine))), 1e-3)
            # Voxel (0, 0) of slice 0 is the first stored pixel of that slice.
            frame = pydicom.dcmread(str(source / "IM-0000.dcm"))
            self.assertTrue(np.array_equal(from_mask.data[0], frame.pixel_array.astype(np.float32)))

            mask = (from_mask.data > 50).astype(np.uint8)
            mask_path = Path(folder) / "mask.nii.gz"
            save_nifti(mask_path, mask, from_mask.affine, descrip="0 ext-air, 1 int-air, 2 tissue")
            labels, affine = load_mask(mask_path)
            self.assertTrue(np.array_equal(labels, mask.astype(np.int16)))
            self.assertLess(float(np.max(np.abs(affine - from_sct.affine))), 1e-3)


class ChainRunTest(unittest.TestCase):
    def test_synthetic_series_flows_through_all_three_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "raw"
            _write_series(source, oblique=False)
            params = {
                "plots": False,
                "Write_intermediate_files": False,
                "Sinus_detection_method": "",
                "zte_sct": {"interior_mm": 4.0, "smooth_mm": 0.5, "series_description": "Kopare PseudoCT"},
            }
            path = root / "parameters.json"
            path.write_text(json.dumps(params))
            code = main(["-i", str(source), "-o", str(root / "out"), "-p", str(path)])
            self.assertIn(code, (0, 2))
            out = root / "out"
            self.assertTrue(any((out / "bias").glob("*.dcm")))
            self.assertTrue((out / "mask" / "mask.nii.gz").is_file())
            self.assertTrue(any((out / "sct").glob("*.dcm")))
            mask_side = json.loads((out / "mask" / "mask.json").read_text())
            sct_side = json.loads((out / "sct" / "sct.json").read_text())
            self.assertEqual(Path(mask_side["input"]).resolve(), (out / "bias").resolve())
            self.assertEqual(Path(sct_side["input"]).resolve(), (out / "bias").resolve())
            self.assertEqual(Path(sct_side["mask"]).resolve(), (out / "mask" / "mask.nii.gz").resolve())
            self.assertEqual(sct_side["parameters"]["smooth_mm"], 0.5)
            record = json.loads((out / "run.json").read_text())
            self.assertEqual(list(record["exit_codes"]), ["bias", "mask", "sct"])
            frame = pydicom.dcmread(str(next((out / "sct").glob("*.dcm"))))
            self.assertEqual(frame.Modality, "MR")
            self.assertEqual(str(frame.SOPClassUID), MR_IMAGE_STORAGE)


def _write_series(directory: Path, *, oblique: bool) -> None:
    """Small head: bright soft tissue, a darker core, an enclosed cavity, air outside."""
    directory.mkdir(parents=True)
    z, y, x = np.ogrid[-18:18, -24:24, -24:24]
    radius = np.sqrt(z.astype(np.float32) ** 2 + y.astype(np.float32) ** 2 + x.astype(np.float32) ** 2)
    volume = np.zeros(radius.shape, dtype=np.int16)
    volume[radius <= 16] = 100
    volume[radius <= 5] = 30
    cavity = (z.astype(np.float32) ** 2 + (y.astype(np.float32) - 8.0) ** 2 + x.astype(np.float32) ** 2) <= 4.0
    volume[cavity] = 0
    if oblique:
        orientation = [1.0, 0.0, 0.0, 0.0, 0.6, 0.8]
    else:
        orientation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    row = np.array(orientation[:3], dtype=np.float64)
    column = np.array(orientation[3:], dtype=np.float64)
    normal = np.cross(row, column)
    normal = normal / np.linalg.norm(normal)
    study = generate_uid()
    series = generate_uid()
    for index in range(volume.shape[0]):
        dataset = Dataset()
        dataset.file_meta = FileMetaDataset()
        dataset.file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
        dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset.SOPClassUID = MR_IMAGE_STORAGE
        dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID
        dataset.PatientName = "TEST"
        dataset.PatientID = "T"
        dataset.StudyInstanceUID = study
        dataset.SeriesInstanceUID = series
        dataset.Modality = "MR"
        dataset.SeriesNumber = 100
        dataset.SeriesDescription = "synthetic ZTE"
        dataset.InstanceNumber = index + 1
        position = normal * float(index)
        dataset.ImagePositionPatient = [float(value) for value in position]
        dataset.ImageOrientationPatient = orientation
        dataset.SliceLocation = float(index)
        dataset.PixelSpacing = [1.0, 1.0]
        dataset.Rows = int(volume.shape[1])
        dataset.Columns = int(volume.shape[2])
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 1
        dataset.RescaleSlope = 1.0
        dataset.RescaleIntercept = 0.0
        dataset.add_new(0x00280106, "SS", int(volume[index].min()))
        dataset.add_new(0x00280107, "SS", int(volume[index].max()))
        dataset.PixelData = np.ascontiguousarray(volume[index]).tobytes()
        dataset.is_little_endian = True
        dataset.is_implicit_VR = False
        dataset.save_as(
            str(directory / f"IM-{index:04d}.dcm"),
            implicit_vr=False,
            little_endian=True,
            enforce_file_format=True,
        )


if __name__ == "__main__":
    unittest.main()
