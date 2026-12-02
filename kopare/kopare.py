"""Command-line entry point and processing scaffold for kopare."""

from __future__ import annotations

import argparse
import logging
from ngawari import fIO
from ngawari import vtkfilters
import vtk
from spydcmtk import spydcm
import sys
from pathlib import Path
from typing import Any
import numpy as np
import datetime

from kopare import kopare_utils
from kopare.sinus_detection import segment_sinus_and_airways

# =========================================================================================
# Constants and helper functions
# =========================================================================================
THIS_DIR = Path(__file__).parent
DEFAULT_PARAMETER_FILE = THIS_DIR / "kopare_parameters.json"
DEFAULT_LOGGER_NAME = "kopare" # DO NOT CHANGE
PERMITTED_OUTPUT_FORMATS = [".mha", ".vti", ".nii", ".nii.gz"]
PixelData = "PixelData"
LabelMap = "LabelMap"

def configure_logging() -> None:
    """Configure terminal logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# =========================================================================================
# Main Processing Class
# =========================================================================================
class kopare_main:
    """Main processing class for a kopare run."""

    def __init__(
                    self,
                    input_directory: Path,
                    output_dir: Path,
                    parameters: dict[str, Any],
                    quiet: bool = False,
                    verbose: bool = False,
                ) -> None:
        ##
        self.input_directory = input_directory
        self.output_dir = output_dir
        if isinstance(input_directory, str):
            self.input_directory = Path(input_directory)
        if isinstance(output_dir, str):
            self.output_dir = Path(output_dir)
        self.parameters = parameters
        self.verbose = verbose
        configure_logging()
        self.logger = logging.getLogger(DEFAULT_LOGGER_NAME)
        if quiet:
            self.logger.setLevel(logging.ERROR)
        elif verbose:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)

        self.write_intermediate_files = self.parameters["Write_intermediate_files"]
        self.dcmSeries = None
        self.image_array_original = None
        self.patient_matrix = None
        self.logger.info(f"Kopare main initialised with input directory: {self.input_directory}")
        self.start_time = datetime.datetime.now()


    # ----------------------------------------------------------------------------------------
    # Input processing
    # ----------------------------------------------------------------------------------------
    def _process_input_directory(self) -> None:
        """Process the input directory."""
        start_time = datetime.datetime.now()
        if not self.input_directory:
            self.logger.error("No input files found to process.")
            return None
        self.logger.info("Processing input directory: %s", self.input_directory)
        try:
            self.dcmSeries = spydcm.dcmTK.DicomSeries.setFromDirectory(self.input_directory, HIDE_PROGRESSBAR=not self.verbose)
        except ValueError:
            raise ValueError(f"ERROR: More than one DICOM series found in input directory: {self.input_directory}")
        self.logger.info("Found %d DICOMs", len(self.dcmSeries))
        self.image_array_original, self.patient_meta = self.dcmSeries.getPixelDataAsNumpy()
        arr_shape = self.image_array_original.shape
        if arr_shape[3] != 1:
            raise ValueError(f"ERROR: More than one volume data found in input directory: {self.input_directory}")
        self.image_array_original = self.image_array_original[:,:,:,0]
        self.image_array_latest = self.image_array_original
        delta = datetime.datetime.now() - start_time
        self.logger.info(f"--- Input directory processed in {delta.total_seconds()} seconds")

    # ----------------------------------------------------------------------------------------
    # Main processing
    # ----------------------------------------------------------------------------------------
    def run(self) -> int:
        """Run the processing pipeline."""
        self.logger.info("Starting processing")
        self.start_time = datetime.datetime.now()
        self.logger.info("Input directory: %s", self.input_directory)
        self.logger.info("Output directory: %s", self.output_dir)
        self.logger.info("Loaded %d parameter entries", len(self.parameters))

        self._process_input_directory()
        
        # # Set up parameters
        # medFilterSize = self.parameters["Median_filter_size"]

        self._write_intermediate_files(f"imageData_original")

        ## DATA PREPARATION STEPS
        self._bias_field_correction()
        self._denoise()
        self._median_filter()
        self._gaussian_smooth()

        ## THIS IS THE MAIN FUNCTION CALL - BIAS FIELD CORRECTION, MEDIAN FILTERING, AND EXTERNAL AIR MASKING
        image_mask_external = kopare_utils.mask_external_air(image_array=self.image_array_latest, 
                                                        n_iterations=self.parameters.get("n_shrink_wrap_iterations", 5))
        self._write_intermediate_files(f"mask_external_air", image_mask_external)
        return

        ## SINUS / AIRWAYS
        Amask_external = vtkfilters.getArrayAsNumpy(image_mask_external, LabelMap, RETURN_3D=True)
        sinus_and_airways_mask = self._sinus_and_airways_detection(Amask_external)


        ## INVERSION AND MASKING
        A_inverse = kopare_utils.signalLogInverse(A_for_inverse)
        self._write_intermediate_files(f"imageData_inv")
        AI_C = kopare_utils.contrastStretch_percentile(A_inverse)
        self._write_intermediate_files(f"imageData_inv_contrast_stretched")
        AI_C[Amask_external<0.5] = 0.0
        AI_C[sinus_and_airways_mask<0.5] = 0.0
        self._write_intermediate_files(f"imageData_inv_masked")

        # Smooth edges at mask boundaries
        A_masked_smoothed = kopare_utils.smooth_at_mask_edge(AI_C, 
                                                                 Amask_external, 
                                                                 n_iterations=self.parameters["EdgeSmoothing_nIterations"])
        self._write_intermediate_files(A_masked_smoothed, f"imageData_masked_smoothed")
        A_masked_smoothed[Amask_external<0.5] = 0.0
        self._write_intermediate_files(A_masked_smoothed, f"imageData_pseudoCT")

        ## WRITE PSEUDOCT DICOMS
        image_masked = vtkfilters.duplicateImageData(self.imageData_original)
        vtkfilters.setArrayFromNumpy(image_masked, A_masked_smoothed, PixelData, IS_3D=True, SET_SCALAR=True)
        self.dcmSeries.sortBySlice_InstanceNumber()
        tagUpdateDict={"SeriesNumber": int(self.dcmSeries.getTag("SeriesNumber"))*1000, "SeriesDescription": [0x0008103e, "LO", "Kopare PseudoCT"]}
        scale = self.parameters.get("Scale", 1.0)
        image_masked_s = kopare_utils.scaleImageData(image_masked, scaleFactor=1.0/scale)
        dcmDirOut = spydcm.dcmTK.writeVTIToDicoms(image_masked_s, 
                                                    self.dcmSeries[0], 
                                                    outputDir=self.output_dir, 
                                                    tagUpdateDict=tagUpdateDict)
        self.logger.info(f"Written {dcmDirOut}")

        return 0


    def _denoise(self):
        start_time = datetime.datetime.now()
        if self.parameters["Denoising_alpha"] > 0:
            A = vtkfilters.getArrayAsNumpy(self.latest_imageData, PixelData, RETURN_3D=True)
            A_DN = kopare_utils.denoise3DA(A, self.parameters["Denoising_alpha"], self.parameters["Denoising_patch_size"], self.parameters["Denoising_patch_distance"])
            vtkfilters.setArrayFromNumpy(self.latest_imageData, A_DN, PixelData, IS_3D=True, SET_SCALAR=True)
            if self.write_intermediate_files:
                self._write_intermediate_files(self.latest_imageData, f"imageData_denoised")
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Denoising performed in {delta.total_seconds()} seconds")
        else:
            self.logger.warning("Denoising not performed as Denoising_alpha is 0")


    def _gaussian_smooth(self):
        start_time = datetime.datetime.now()
        if self.parameters["Gaussian_smoothing_sigma"] > 0:
            imageData_smoothed = kopare_utils.gaussianSmooth(self.latest_imageData, self.parameters["Gaussian_smoothing_sigma"], self.parameters["Gaussian_smoothing_radius_factor"])
            if self.write_intermediate_files:
                self._write_intermediate_files(imageData_smoothed, f"imageData_smoothed")
            self.latest_imageData = imageData_smoothed
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Gaussian smoothing performed in {delta.total_seconds()} seconds")
        else:
            self.logger.warning("Gaussian smoothing not performed as Gaussian_smoothing_sigma is 0")


    def _median_filter(self):
        start_time = datetime.datetime.now()
        if self.parameters["Median_filter_size"] > 0:
            imageData_median = vtkfilters.filterVtiMedian(vtiObj=self.latest_imageData, filterKernalSize=self.parameters["Median_filter_size"])
            if self.write_intermediate_files:
                self._write_intermediate_files(imageData_median, f"imageData_median")
            self.latest_imageData = imageData_median
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Median filtering performed in {delta.total_seconds()} seconds")
        else:
            self.logger.warning("Median filtering not performed as Median_filter_size is 0")


    def _bias_field_correction(self):
        """
        Bias field correction using SimpleITK or scipy.ndimage.gaussian_filter.

        - Both of these algorithms are slow. 
        - scipy method is probably better but leaves some noise at tissue edges.

        """
        start_time = datetime.datetime.now()
        if self.parameters["BC_Number_of_fitting_levels"] > 0:
            # imageData_BC = kopare_utils.biasFieldCorrection(self._build_image_data(), 
            #                                                 PixelData, 
            #                                                 self.parameters["BC_Number_of_fitting_levels"], 
            #                                                 self.parameters["BC_Maximum_number_of_iterations"], 
            #                                                 self.parameters["BC_Shrink_factor"])
            # self.image_array_latest = self._image_data_to_array(imageData_BC)
            image_array_BC, _, _ = kopare_utils.bias_correct_3d(self.image_array_original, 
                                                                subsample_factor=self.parameters.get("BC_Subsample_factor", 3))
            self.image_array_latest = image_array_BC
            self._write_intermediate_files(f"imageData_BC")
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Bias field correction performed in {delta.total_seconds()} seconds")
        else:
            self.logger.warning("Bias field correction not performed as BC_Number_of_fitting_levels is 0")

    def _sinus_and_airways_detection(self, Amask_external):        
        start_time = datetime.datetime.now()
        sinus_and_airways_mask = np.ones(Amask_external.shape) # Default in case do not run
        if self.parameters["Sinus_detection_method"] and self.parameters["Sinus_airway_parameters"][self.parameters["Sinus_detection_method"]]:
            Aoriginal = vtkfilters.getArrayAsNumpy(self.latest_imageData, PixelData, RETURN_3D=True)
            sinus_and_airways_mask = segment_sinus_and_airways(Aoriginal,
                                                            Amask_external, 
                                                            method=self.parameters["Sinus_detection_method"], 
                                                            **self.parameters["Sinus_airway_parameters"][self.parameters["Sinus_detection_method"]])
            
            image_sinus_airways_mask = vtkfilters.duplicateImageData(self.imageData_original)
            vtkfilters.setArrayFromNumpy(image_sinus_airways_mask, sinus_and_airways_mask.astype(np.int16), LabelMap, IS_3D=True, SET_SCALAR=True)
            self._write_intermediate_files(image_sinus_airways_mask, f"mask_sinus_and_airways")
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Sinus and airways detection performed in {delta.total_seconds()} seconds")
        else:
            self.logger.warning(f"Sinus and airways detection not performed. Detection method unknown: {self.parameters['Sinus_detection_method']}")
        return sinus_and_airways_mask

    def _build_image_data(self, image_array: np.ndarray=None):
        imageDataD = vtkfilters.buildRawImageData(self.patient_meta.Dimensions, 
                                                    self.patient_meta.Spacing, 
                                                    self.patient_meta.Origin)
        if image_array is None:
            image_array = self.image_array_latest
        vtkfilters.setArrayFromNumpy(imageDataD, image_array, PixelData, IS_3D=True, SET_SCALAR=True)
        return imageDataD

    def _image_data_to_array(self, image_data):
        return vtkfilters.getArrayAsNumpy(image_data, PixelData, RETURN_3D=True)

    def _write_intermediate_files(self, output_prefix: str, image_array: np.ndarray | None = None) -> None:
        """Write intermediate files to output directory."""
        if not self.write_intermediate_files:
            return
        imageDataD = self._build_image_data(image_array)
        output_format = self.parameters["Output_format"].lower()
        if not output_format.startswith("."):
            output_format = "." + output_format
        if not output_format in PERMITTED_OUTPUT_FORMATS:
            raise ValueError(f"ERROR: Invalid output format: {output_format}. Permitted formats: {PERMITTED_OUTPUT_FORMATS}")
        fOut = fIO.writeVTKFile(imageDataD, self.output_dir / f"{output_prefix}{output_format}")
        self.logger.info(f"Wrote {output_prefix}{output_format} file to {fOut}")

# =========================================================================================
# =========================================================================================


# =========================================================================================
# Input Validation
# =========================================================================================
def validate_input_dir(input_dir: Path) -> None:
    """Validate that the input directory exists and is a directory."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")


def load_parameters(parameter_file: Path) -> dict[str, Any]:
    """Load and validate JSON parameters."""
    if not parameter_file.exists():
        raise FileNotFoundError(f"Parameter file not found: {parameter_file}")
    if not parameter_file.is_file():
        raise IsADirectoryError(f"Parameter path is not a file: {parameter_file}")

    return fIO.parseJsonToDictionary(parameter_file)


def resolve_output_dir(
    output_dir_arg: Path | None,
    input_dir: Path | None = None,
) -> Path:
    """Resolve output directory from CLI argument or default naming."""
    if output_dir_arg:
        return output_dir_arg.expanduser().resolve()
    if input_dir is not None:
        return input_dir.parent 
    raise ValueError("No output directory provided.")



# =========================================================================================
# =========================================================================================
def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    input_directory = args.input_dir.expanduser().resolve()
    parameter_file = args.parameter_file.expanduser().resolve()

    try:
        validate_input_dir(input_directory)
        output_dir = resolve_output_dir(args.output_dir, input_directory)
        parameters = load_parameters(parameter_file)
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    app = kopare_main(
        input_directory=input_directory,
        output_dir=output_dir,
        parameters=parameters
    )
    return app.run()


# =========================================================================================
# =========================================================================================

# =========================================================================================
# CLI Argument Parsing
# =========================================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="kopare",
        description=(
            "Process input DICOM files (in input directory) using "
            "parameters from a JSON file and write results to an output directory."
        ),
    )
    parser.add_argument("-i", "--input-dir", type=Path, required=True, help="Directory containing input DICOM files.")
    parser.add_argument("-p", "--parameter-file", type=Path, default=DEFAULT_PARAMETER_FILE, help=f"Path to JSON parameter file (default: {DEFAULT_PARAMETER_FILE}).")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory. Defaults to '<input_dir>_output'.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose (debug) logging.")
    return parser.parse_args(argv)


# =========================================================================================
# Main Execution
# =========================================================================================
if __name__ == "__main__":
    sys.exit(main())
