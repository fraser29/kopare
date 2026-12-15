"""Command-line entry point and processing scaffold for kopare."""

from __future__ import annotations

import argparse
import logging
from ngawari import fIO
from ngawari import vtkfilters
import sys
from pathlib import Path
from typing import Any
import numpy as np
import datetime

from kopare.sinus_detection import segment_sinus_and_airways

# =========================================================================================
# Constants and helper functions
# =========================================================================================
THIS_DIR = Path(__file__).parent
DEFAULT_PARAMETER_FILE = THIS_DIR / "kopare_parameters.toml"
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
                    parameters: dict[str, Any] | None = None,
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
        if (parameters is None) or (len(parameters) == 0):
            parameters = load_parameters(DEFAULT_PARAMETER_FILE)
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

        self.write_intermediate_files = self.parameters.get("Write_intermediate_files", False)
        self.patient_meta = None
        self.image_array_latest = None
        self.dry_run = False
        self.stages_arg = None
        self.plots_arg = None
        self.logger.info(f"Kopare main initialised with input directory: {self.input_directory}")
        self.start_time = datetime.datetime.now()

    # ----------------------------------------------------------------------------------------
    # Main processing
    # ----------------------------------------------------------------------------------------
    def run(self) -> int:
        """Run bias correction, masking, and pseudo-CT from the zte projects."""
        from kopare.pipeline import ParameterError, PipelineError, run_pipeline

        self.logger.info("Starting processing")
        self.start_time = datetime.datetime.now()
        self.logger.info("Input directory: %s", self.input_directory)
        self.logger.info("Output directory: %s", self.output_dir)
        self.logger.info("Loaded %d parameter entries", len(self.parameters))
        try:
            code = run_pipeline(self)
        except (ParameterError, PipelineError, FileNotFoundError, ValueError) as exc:
            self.logger.error("%s", exc)
            return 1
        delta = datetime.datetime.now() - self.start_time
        self.logger.info("Finished in %.1f seconds", delta.total_seconds())
        return code

    def fold_sinus_into_mask(self, volume, labels: np.ndarray) -> np.ndarray:
        """Label sinus-detector hits as internal air on a zteMask volume.

        The detector itself is unchanged. It still sees the image in
        (column, row, slice) order, with 1 on external air. Voxels it marks
        inside the head become zteMask label 1 so the pseudo-CT treats them
        as internal air.
        """
        image_cr = np.transpose(volume.data, (2, 1, 0))
        external = np.transpose(np.asarray(labels) == 0, (2, 1, 0)).astype(np.int16)
        self.image_array_latest = image_cr
        if self.write_intermediate_files and getattr(volume, "patient_meta", None) is not None:
            self.patient_meta = volume.patient_meta
        sinus = self._sinus_and_airways_detection(external)
        if not np.any(np.asarray(sinus) > 0.5):
            return labels
        labels_cr = np.transpose(labels, (2, 1, 0)).copy()
        labels_cr[(np.asarray(sinus) > 0.5) & (labels_cr != 0)] = 1
        return np.transpose(labels_cr, (2, 1, 0)).astype(labels.dtype, copy=False)

    def _sinus_and_airways_detection(self, image_mask_external: np.ndarray):        
        start_time = datetime.datetime.now()
        sinus_and_airways_mask = np.zeros(image_mask_external.shape) # Default in case do not run
        method = self.parameters.get("Sinus_detection_method") or ""
        method_params = self.parameters.get("Sinus_airway_parameters", {}).get(method)
        if method and method_params:
            # segment_sinus_and_airways expects 1 inside the body, not on external air.
            body_mask = np.asarray(image_mask_external) <= 0
            sinus_and_airways_mask = segment_sinus_and_airways(self.image_array_latest,
                                                            body_mask, 
                                                            method=method, 
                                                            **method_params)
            
            self._write_intermediate_files(f"mask_sinus_and_airways", sinus_and_airways_mask.astype(np.int16))
            delta = datetime.datetime.now() - start_time
            self.logger.info(f"--- Sinus and airways detection performed in {delta.total_seconds()} seconds")
        elif method:
            self.logger.warning("Sinus and airways detection not performed. Detection method unknown: %s", method)
        return sinus_and_airways_mask

    def _build_image_data(self, image_array: np.ndarray | None = None):
        imageDataD = vtkfilters.buildRawImageData(self.patient_meta.Dimensions, 
                                                    self.patient_meta.Spacing, 
                                                    self.patient_meta.Origin)
        if image_array is None:
            image_array = self.image_array_latest
        vtkfilters.setArrayFromNumpy(imageDataD, image_array, PixelData, IS_3D=True, SET_SCALAR=True)
        return imageDataD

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
        working_dir = self.output_dir / "kopare_working"
        working_dir.mkdir(parents=True, exist_ok=True)
        fOut = fIO.writeVTKFile(imageDataD, working_dir / f"{output_prefix}{output_format}")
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
    """Load a TOML or JSON parameter file.

    TOML is the format to edit: it allows comments. JSON is still accepted so
    an older parameter file can be passed with ``-p``.
    """
    if not parameter_file.exists():
        raise FileNotFoundError(f"Parameter file not found: {parameter_file}")
    if not parameter_file.is_file():
        raise IsADirectoryError(f"Parameter path is not a file: {parameter_file}")

    suffix = parameter_file.suffix.lower()
    if suffix == ".toml":
        return _load_toml(parameter_file)
    if suffix == ".json":
        return fIO.parseJsonToDictionary(parameter_file)
    raise ValueError(
        f"Unsupported parameter file '{parameter_file.name}'. Use .toml (preferred) or .json."
    )


def _load_toml(parameter_file: Path) -> dict[str, Any]:
    """Read a TOML file into a plain dictionary."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        import tomli as tomllib

    with parameter_file.open("rb") as handle:
        loaded = tomllib.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Parameter file did not contain a table: {parameter_file}")
    return loaded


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
        parameters=parameters,
        verbose=args.verbose,
    )
    app.dry_run = args.dry_run
    app.stages_arg = args.stages
    app.plots_arg = args.plots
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
            "Bias-correct a ZTE series, mask external and internal air, and write "
            "a pseudo-CT. The stages are zteBias, zteMask, and zte_sCT. "
            "Parameters come from a TOML file."
        ),
    )
    parser.add_argument("-i", "--input-dir", type=Path, required=True, help="Directory containing input DICOM files.")
    parser.add_argument("-p", "--parameter-file", type=Path, default=DEFAULT_PARAMETER_FILE, help=f"Path to TOML parameter file (default: {DEFAULT_PARAMETER_FILE}). JSON is also accepted.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory. Defaults to the parent of the input directory.")
    parser.add_argument(
        "--stages",
        default=None,
        help="Comma-separated subset to run: bias,mask,sct. Overrides the parameter file.",
    )
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write zteMask and zte_sCT figures. Overrides the parameter file.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the stage plan and do not run it.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose (debug) logging.")
    return parser.parse_args(argv)


# =========================================================================================
# Main Execution
# =========================================================================================
if __name__ == "__main__":
    sys.exit(main())
