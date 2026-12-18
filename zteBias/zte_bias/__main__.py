"""Command line: bias-correct a directory of ZTE DICOM slices.

Example::

    python -m zte_bias /path/to/dicoms /path/to/output
"""

from __future__ import annotations

import argparse
import sys

from .dicom_io import correct_series
from ftksci.ftkimage import BiasFieldCorrection, image_to_DICOMS
import spydcmtk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Histogram-based inverse-log bias correction for a ZTE MRI series. "
            "Soft tissue is flat and bright; air and cortical bone stay dark. "
            "The local soft-tissue peak of -log(intensity) estimates the bias."
        )
    )
    parser.add_argument("input_dir", help="directory of single-frame DICOM slices")
    parser.add_argument("output_dir", help="directory to write the corrected series")
    parser.add_argument(
        "--series-number",
        type=int,
        default=None,
        help="output series number (default: input series number + 10000)",
    )
    parser.add_argument(
        "--sigma-mm",
        type=float,
        default=6.0,
        help="Gaussian low-pass of the bias field, in millimetres (default: 6)",
    )
    parser.add_argument(
        "--levels",
        default="1,2,4,8,16",
        help="comma-separated block subdivisions per axis (default: 1,2,4,8,16)",
    )
    parser.add_argument("--nbins", type=int, default=32, help="inverse-log histogram bins")
    parser.add_argument(
        "--nmin",
        type=int,
        default=80,
        help="minimum soft-tissue-bin count required to update a block",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=2.5,
        help="accept a local peak only within this factor of the global peak",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="scale soft tissue to 1 and store pixels with RescaleSlope",
    )
    args = parser.parse_args(argv)
    levels = tuple(int(part) for part in args.levels.split(",") if part.strip())

    iiBC = BiasFieldCorrection(args.input_dir)
    patientMeta = spydcmtk.dcmVTKTK.PatientMeta()
    patientMeta.initFromVTI(iiBC)
    dcmDir = image_to_DICOMS(iiBC, args.output_dir, args.input_dir, patientMeta)
    print(50*"-")
    print(f"Written bias corrected DICOMS using ftksci.ftImage at {dcmDir}")
    print(50*"-")

    # result = correct_series(
    #     args.input_dir,
    #     args.output_dir,
    #     series_number=args.series_number,
    #     normalize=args.normalize,
    #     sigma_mm=args.sigma_mm,
    #     levels=levels,
    #     nbins=args.nbins,
    #     nmin=args.nmin,
    #     factor=args.factor,
    # )
    # updates = ", ".join(f"L{level}:{count}" for level, count in result.levels_updated)
    # scale = "normalized to 1" if args.normalize else f"peak {result.soft_tissue_peak:.2f}"
    # print(
    #     f"soft tissue {scale}; tissue fraction {result.tissue_fraction:.2f}; "
    #     f"nmin {result.nmin_used}; smooth {result.sigma_mm_used:.2f} mm; "
    #     f"bias updates [{updates}]; wrote {args.output_dir}",
    #     file=sys.stdout,
    # )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
