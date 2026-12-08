"""The parameters file, the command chain, and one synthetic series through all three stages."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from kispi_sct.cli import run
from kispi_sct.parameters import ParameterError, default_parameters_path, load_parameters
from kispi_sct.pipeline import project_directories, resolve_config, stage_commands

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


class ParametersTest(unittest.TestCase):
    def test_shipped_file_has_every_option(self):
        loaded = load_parameters(default_parameters_path())
        self.assertFalse(loaded["plots"])
        self.assertEqual(loaded["stages"], {"bias": True, "mask": True, "sct": True})
        self.assertEqual(loaded["zte_bias"]["levels"], [1, 2, 4, 8, 16])
        self.assertEqual(loaded["zte_bias"]["sigma_mm"], 6.0)
        self.assertIsNone(loaded["ztemask"]["t_air"])
        self.assertEqual(loaded["ztemask"]["min_internal_mm3"], 2.0)
        self.assertEqual(loaded["zte_sct"]["external_mm"], 8.0)
        self.assertEqual(loaded["zte_sct"]["smooth_mm"], 0.0)
        self.assertIsNone(loaded["input"])

    def test_unknown_key_and_bad_value_are_rejected(self):
        raw = json.loads(default_parameters_path().read_text())
        raw["zte_bias"]["extra"] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parameters.json"
            path.write_text(json.dumps(raw))
            with self.assertRaises(ParameterError):
                load_parameters(path)
            raw["zte_bias"].pop("extra")
            raw["zte_bias"]["nbins"] = 4
            path.write_text(json.dumps(raw))
            with self.assertRaises(ParameterError):
                load_parameters(path)


class CommandChainTest(unittest.TestCase):
    def test_each_stage_reads_the_previous_output(self):
        loaded = load_parameters(default_parameters_path())
        config = resolve_config(loaded, input_dir="/data/raw", output_dir="/data/out")
        commands = stage_commands(config)
        self.assertEqual([item["name"] for item in commands], ["bias", "mask", "sct"])
        bias, mask, sct = commands
        self.assertEqual(bias["argv"][:3], ["zte_bias", "/data/raw", "/data/out/bias"])
        self.assertIn("--sigma-mm", bias["argv"])
        self.assertNotIn("--normalize", bias["argv"])
        self.assertNotIn("--series-number", bias["argv"])
        self.assertEqual(mask["argv"][1], "/data/out/bias")
        self.assertEqual(mask["argv"][3], "/data/out/mask/mask.nii.gz")
        self.assertNotIn("--t-air", mask["argv"])
        self.assertNotIn("--plots", mask["argv"])
        self.assertEqual(sct["argv"][1], "/data/out/bias")
        self.assertEqual(sct["argv"][2], "/data/out/mask/mask.nii.gz")
        self.assertEqual(sct["argv"][4], "/data/out/sct")
        self.assertIn("--smooth-mm", sct["argv"])

    def test_skipped_bias_sends_the_input_to_the_mask(self):
        loaded = load_parameters(default_parameters_path())
        config = resolve_config(
            loaded,
            input_dir="/data/corrected",
            output_dir="/data/out",
            plots=True,
            stages="mask,sct",
        )
        commands = stage_commands(config)
        self.assertEqual([item["name"] for item in commands], ["mask", "sct"])
        self.assertEqual(commands[0]["argv"][1], "/data/corrected")
        self.assertEqual(commands[1]["argv"][1], "/data/corrected")
        self.assertIn("--plots", commands[0]["argv"])
        self.assertIn("--plots", commands[1]["argv"])

    def test_projects_sit_beside_this_one(self):
        found = project_directories()
        self.assertTrue((found["zte_bias"] / "zte_bias").is_dir())
        self.assertTrue((found["ztemask"] / "ztemask").is_dir())
        self.assertTrue((found["zte_sct"] / "zte_sct").is_dir())


class ChainRunTest(unittest.TestCase):
    def test_synthetic_series_flows_through_all_three_stages(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            source = root / "raw"
            _write_series(source)
            raw = json.loads(default_parameters_path().read_text())
            raw["input"] = str(source)
            raw["output"] = str(root / "out")
            raw["plots"] = False
            raw["zte_sct"]["smooth_mm"] = 0.5
            raw["zte_sct"]["interior_mm"] = 4.0
            params = root / "parameters.json"
            params.write_text(json.dumps(raw))
            code = run(["--params", str(params)])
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


def _write_series(directory: Path) -> None:
    """Small head: bright soft tissue, a darker core, an enclosed cavity, air outside."""
    directory.mkdir(parents=True)
    z, y, x = np.ogrid[-18:18, -24:24, -24:24]
    radius = np.sqrt(z.astype(np.float32) ** 2 + y.astype(np.float32) ** 2 + x.astype(np.float32) ** 2)
    volume = np.zeros(radius.shape, dtype=np.int16)
    volume[radius <= 16] = 100
    volume[radius <= 5] = 30
    cavity = (z.astype(np.float32) ** 2 + (y.astype(np.float32) - 8.0) ** 2 + x.astype(np.float32) ** 2) <= 4.0
    volume[cavity] = 0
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
        dataset.ImagePositionPatient = [0.0, 0.0, float(index)]
        dataset.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        dataset.PixelSpacing = [1.0, 1.0]
        dataset.Rows = int(volume.shape[1])
        dataset.Columns = int(volume.shape[2])
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 1
        dataset.add_new(0x00280106, "SS", int(volume[index].min()))
        dataset.add_new(0x00280107, "SS", int(volume[index].max()))
        dataset.PixelData = np.ascontiguousarray(volume[index]).tobytes()
        dataset.save_as(
            str(directory / f"IM-{index:04d}.dcm"),
            implicit_vr=False,
            little_endian=True,
            enforce_file_format=True,
        )


if __name__ == "__main__":
    unittest.main()
