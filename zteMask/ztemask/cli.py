"""Command-line entry point for ZTE three-class masking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ztemask import __version__
from ztemask.histogram import estimate_thresholds
from ztemask.io_dicom import load_volume, save_nifti
from ztemask.plots import write_plots
from ztemask.segment import segment_volume


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ztemask",
        description=(
            "Segment a bias-corrected ZTE MRI volume into external air, "
            "internal air, and tissue (bone included with tissue). "
            "The mask is written as NIfTI."
        ),
    )
    parser.add_argument(
        "input",
        help="DICOM series directory, or a 3D NIfTI volume",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output mask path (.nii or .nii.gz). A directory writes mask.nii.gz inside it.",
    )
    parser.add_argument(
        "--plots",
        default=None,
        help="Directory for intermediate histogram and overlay figures. Omit to skip plots.",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Path for a JSON sidecar of thresholds and class volumes. "
        "Defaults to <mask>.json next to the mask.",
    )
    parser.add_argument(
        "--save-volume",
        action="store_true",
        help="Also write the input volume as volume.nii.gz next to the mask.",
    )
    parser.add_argument("--t-air", type=float, default=None, help="Override the air/tissue threshold as a fraction of the soft-tissue peak.")
    parser.add_argument(
        "--min-component-fraction",
        type=float,
        default=0.01,
        help=(
            "Drop a solid component smaller than this fraction of the largest "
            "(default 0.01). Other body parts are kept."
        ),
    )
    parser.add_argument(
        "--min-internal-mm3",
        type=float,
        default=50.0,
        help=(
            "Relabel internal-air components smaller than this as tissue "
            "(default 50 mm^3). Airways and sinuses are larger than cortical-bone "
            "islands, including in infants. 0 keeps every component."
        ),
    )
    parser.add_argument(
        "--min-internal-width-mm",
        type=float,
        default=4.0,
        help=(
            "Relabel an internal-air component as tissue when it is thinner "
            "than this everywhere (default 4 mm). A half-width erosion must "
            "leave something. 0 disables the check."
        ),
    )
    parser.add_argument(
        "--border-bone-mm",
        type=float,
        default=16.0,
        help=(
            "Reclaim dark signal between the image border and the body, up to "
            "this depth, as tissue (default 16). A black gap stops the search. "
            "0 disables it."
        ),
    )
    parser.add_argument("--version", action="version", version=f"ztemask {__version__}")
    return parser


def _sidecar_path(mask_path: Path) -> Path:
    name = mask_path.name
    if name.endswith(".nii.gz"):
        name = name[: -len(".nii.gz")] + ".json"
    elif name.endswith(".nii"):
        name = name[: -len(".nii")] + ".json"
    else:
        name = name + ".json"
    return mask_path.parent / name


def mask_path_from_output(output: str) -> Path:
    path = Path(output)
    if path.suffix == ".gz" or path.suffix == ".nii" or path.name.endswith(".nii.gz"):
        return path
    return path / "mask.nii.gz"


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"Loading {args.input}")
    volume = load_volume(args.input)
    print(
        f"  shape {tuple(int(v) for v in volume.data.shape)}  "
        f"spacing (mm) {tuple(round(v, 4) for v in volume.spacing)}"
    )
    if volume.metadata.get("series_description"):
        print(f"  series: {volume.metadata['series_description']}")
    err = volume.metadata.get("max_slice_position_error_mm")
    if err is not None:
        print(f"  max slice-position error vs affine: {err:.4f} mm")
        if err > 0.2:
            print("  warning: slice geometry is uneven; the NIfTI affine uses median spacing")

    print("Estimating histogram thresholds")
    thresholds = estimate_thresholds(volume.data)
    comment_peak = volume.metadata.get("dicom_soft_tissue_peak")
    print(f"  soft-tissue peak: {thresholds.soft_tissue_peak:.4g}")
    if comment_peak is not None:
        print(f"  DICOM comment soft-tissue peak: {comment_peak:.4g}")
        if abs(comment_peak - thresholds.soft_tissue_peak) / comment_peak > 0.15:
            print("  warning: histogram peak and DICOM comment differ by more than 15%")
    air = args.t_air if args.t_air is not None else thresholds.air_fraction
    print(f"  air/tissue fraction {air:.3f}  intensity {air * thresholds.soft_tissue_peak:.4g}")

    print("Segmenting")
    result = segment_volume(
        volume.data,
        volume.spacing,
        thresholds,
        air_fraction=args.t_air,
        min_component_fraction=args.min_component_fraction,
        min_internal_mm3=args.min_internal_mm3,
        min_internal_width_mm=args.min_internal_width_mm,
        border_bone_mm=args.border_bone_mm,
    )
    for name, ml in result.volumes_ml.items():
        print(f"  {name:16s} {ml:8.2f} ml")
    print(f"  internal air present: {result.internal_air_present}")

    out = mask_path_from_output(args.output)
    descrip = "0 ext-air, 1 int-air, 2 tissue"
    save_nifti(out, result.mask, volume.affine, descrip=descrip)
    print(f"Wrote {out}")

    if args.save_volume:
        vol_path = out.parent / "volume.nii.gz"
        save_nifti(vol_path, volume.data.astype("float32"), volume.affine, descrip="bias-corrected ZTE")
        print(f"Wrote {vol_path}")

    sidecar = {
        "input": volume.source,
        "mask": str(out),
        "shape": [int(v) for v in result.mask.shape],
        "spacing_mm": [float(v) for v in volume.spacing],
        "metadata": _jsonable(volume.metadata),
        **result.as_dict(),
    }
    json_path = Path(args.json) if args.json else _sidecar_path(out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"Wrote {json_path}")

    if args.plots:
        paths = write_plots(args.plots, volume.data, result.mask, volume.spacing, result.thresholds)
        for path in paths:
            print(f"Wrote {path}")
    return 0


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def main() -> None:
    try:
        sys.exit(run())
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
