"""Command-line entry point for ZTE pseudo-CT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from zte_sct import __version__
from zte_sct.convert import BONE_CAP, BONE_VALUE, EXTERNAL_MM, INTERNAL_MM, assert_same_grid, build_pseudo_ct
from zte_sct.io_dicom import load_dicom_series, load_mask, save_dicom_series, save_nifti


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ztesct",
        description=(
            "Build a pseudo-CT from a bias-corrected ZTE series and a zteMask "
            "tissue/air mask. The output is still an MR series. Bone is bright, "
            "soft tissue keeps some contrast, and the external-air boundary is suppressed."
        ),
    )
    parser.add_argument("input", help="DICOM directory of the bias-corrected ZTE series")
    parser.add_argument("mask", help="zteMask NIfTI (0 external air, 1 internal air, 2 tissue)")
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output directory for the MR DICOM series, sct.nii.gz, and sct.json",
    )
    parser.add_argument("--plots", default=None, help="Directory for QC figures. Omit to skip plots.")
    parser.add_argument(
        "--external-mm",
        type=float,
        default=EXTERNAL_MM,
        help="Width of the heavy external-air ramp, in mm (default 8). There is no bone at the skin.",
    )
    parser.add_argument(
        "--internal-mm",
        type=float,
        default=INTERNAL_MM,
        help="Width of the internal-air ramp, in mm (default 2). Sinus and airway can face bone.",
    )
    parser.add_argument(
        "--bone-value",
        type=float,
        default=BONE_VALUE,
        help="Display value assigned to the interior bone level (default 1000).",
    )
    parser.add_argument(
        "--bone-cap",
        type=float,
        default=BONE_CAP,
        help="Darker-than-bone signal stops at bone-value times this (default 1.5).",
    )
    parser.add_argument(
        "--bone-percentile",
        type=float,
        default=2.0,
        help="Low percentile of interior tissue mapped to --bone-value (default 2).",
    )
    parser.add_argument(
        "--interior-mm",
        type=float,
        default=8.0,
        help="Tissue this far from air is used to set the bone level (default 8).",
    )
    parser.add_argument(
        "--smooth-mm",
        type=float,
        default=0.0,
        help="Gaussian sigma in mm applied to the finished volume before it is written. 0 skips it.",
    )
    parser.add_argument("--series-number", type=int, default=None, help="DICOM series number. Default is the source number plus 10000.")
    parser.add_argument("--series-description", default=None, help="DICOM series description, at most 64 characters.")
    parser.add_argument("--version", action="version", version=f"zte_sct {__version__}")
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"Loading {args.input}")
    series = load_dicom_series(args.input)
    print(
        f"  shape {tuple(int(v) for v in series.data.shape)}  "
        f"spacing (mm) {tuple(round(v, 4) for v in series.spacing)}"
    )
    if series.metadata.get("series_description"):
        print(f"  series: {series.metadata['series_description']}")
    error = series.metadata.get("max_slice_position_error_mm")
    if error is not None:
        print(f"  max slice-position error vs affine: {error:.4f} mm")

    print(f"Loading mask {args.mask}")
    labels, mask_affine = load_mask(args.mask)
    assert_same_grid(series.data.shape, series.affine, labels.shape, mask_affine)

    print("Inverting, with a heavy ramp on external air")
    result = build_pseudo_ct(
        series.data,
        labels,
        series.spacing,
        external_mm=args.external_mm,
        internal_mm=args.internal_mm,
        bone_value=args.bone_value,
        bone_cap=args.bone_cap,
        bone_percentile=args.bone_percentile,
        interior_mm=args.interior_mm,
        smooth_mm=args.smooth_mm,
    )
    if args.smooth_mm > 0:
        print(f"  Gaussian smooth {args.smooth_mm:g} mm")
    result.parameters["spacing_mm"] = [float(v) for v in series.spacing]
    levels = result.levels
    print(
        f"  soft-tissue peak {levels.soft_tissue_peak:.4g}  "
        f"bone level {levels.bone_level:.4g} ({levels.bone_fraction:.3f} of peak)"
    )
    print(f"  interior sample {levels.n_interior} voxels at least {levels.interior_mm:.2f} mm from air")
    qc = result.qc
    _print_qc(qc, args.bone_value)

    source_number = int(series.metadata.get("series_number") or 0)
    number = int(args.series_number if args.series_number is not None else source_number + 10002)
    description = args.series_description or f"ZTE pseudo-CT ({source_number})"
    smooth_note = (
        f"Gaussian sigma {args.smooth_mm:g} mm. " if args.smooth_mm > 0 else "No Gaussian smooth. "
    )
    comment = (
        "ZTE pseudo-CT (MR display units, not Hounsfield). Inverse-log inversion "
        f"of bias-corrected ZTE. Interior bone level maps to {args.bone_value:g}. "
        f"External-air boundary crushed over {args.external_mm:g} mm (squared ramp). "
        f"Internal-air boundary feathered over {args.internal_mm:g} mm. "
        f"{smooth_note}"
        f"Source series {source_number}. Soft-tissue peak {levels.soft_tissue_peak:.4g}, "
        f"bone level {levels.bone_level:.4g}."
    )
    window_width = args.bone_value * args.bone_cap
    window_center = window_width * 0.45

    output = Path(args.output)
    print(f"Writing MR series {number} to {output}")
    save_dicom_series(
        series.datasets,
        result.signal,
        output,
        series_number=number,
        series_description=description,
        comment=comment,
        window_center=window_center,
        window_width=window_width,
    )
    nifti_path = output.parent / "sct.nii.gz"
    save_nifti(nifti_path, _as_int16(result.signal), series.affine, descrip="ZTE pseudo-CT")
    print(f"Wrote {nifti_path}")

    sidecar = {
        "input": series.source,
        "mask": str(Path(args.mask)),
        "output": str(output),
        "series_number": number,
        "series_description": description,
        "shape": [int(v) for v in result.signal.shape],
        "spacing_mm": [float(v) for v in series.spacing],
        "metadata": series.metadata,
        "levels": {
            "soft_tissue_peak": levels.soft_tissue_peak,
            "bone_level": levels.bone_level,
            "bone_fraction_of_peak": levels.bone_fraction,
            "interior_mm": levels.interior_mm,
            "n_interior": levels.n_interior,
        },
        "parameters": result.parameters,
        "qc": qc,
        "dicom_encoding": {
            "modality": "MR",
            "series_name": "pseudo-CT",
            "rescale_slope": 1.0,
            "rescale_intercept": 0.0,
            "pixel_representation": "signed",
            "units": "display",
        },
    }
    json_path = output.parent / "sct.json"
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"Wrote {json_path}")

    if args.plots:
        from zte_sct.plots import write_plots

        for plot_path in write_plots(args.plots, series.data, labels, result):
            print(f"Wrote {plot_path}")

    if not qc["external_rim_suppressed"]:
        print(
            "error: the external-air rim is still bright relative to bone. "
            "Increase --external-mm.",
            file=sys.stderr,
        )
        return 2
    print("External-air rim is suppressed below half the bone display value.")
    return 0


def _print_qc(qc: dict, bone_value: float) -> None:
    print(f"  air median {_fmt(qc['air_median'])}  max {_fmt(qc['air_max'])}")
    if qc["soft_median"] is not None:
        print(
            f"  deep soft tissue median {_fmt(qc['soft_median'])}  "
            f"p10 {_fmt(qc['soft_p10'])}  p90 {_fmt(qc['soft_p90'])}"
        )
    if qc["bone_median"] is not None:
        print(f"  deep bone median {_fmt(qc['bone_median'])}  bone display {bone_value:g}")
    print(
        f"  external rim (<={qc['external_shell_mm']:.1f} mm) median {_fmt(qc['external_median'])}  "
        f"p99 {_fmt(qc['external_p99'])}  max {_fmt(qc['external_max'])}"
    )
    print(
        f"  internal rim (<={qc['internal_shell_mm']:.1f} mm) median {_fmt(qc['internal_median'])}  "
        f"p99 {_fmt(qc['internal_p99'])}  max {_fmt(qc['internal_max'])}"
    )
    print("  distance to external air")
    _print_curve(qc["by_external_mm"])
    print("  distance to internal air")
    _print_curve(qc["by_internal_mm"])


def _print_curve(curve: list[dict]) -> None:
    for item in curve:
        print(
            f"    {item['lo_mm']:4.1f}–{item['hi_mm']:4.1f} mm  "
            f"median {item['median']:7.1f}  p99 {item['p99']:7.1f}  max {item['max']:7.1f}"
        )


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}"


def _as_int16(values):
    import numpy as np

    rounded = np.rint(values)
    if rounded.min() < np.iinfo(np.int16).min or rounded.max() > np.iinfo(np.int16).max:
        raise ValueError("Pseudo-CT values do not fit in int16")
    return rounded.astype(np.int16)


def main() -> None:
    try:
        sys.exit(run())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
