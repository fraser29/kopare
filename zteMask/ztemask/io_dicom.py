"""Load a bias-corrected ZTE series from DICOM or NIfTI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom


_PEAK_RE = re.compile(r"Soft-tissue peak\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass
class Volume:
    """Scalar image in array order (axis 0, axis 1, axis 2) with a RAS affine."""

    data: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    source: str
    metadata: dict = field(default_factory=dict)


def load_volume(path: str | Path) -> Volume:
    """Load a NIfTI file or a directory containing one DICOM series."""
    path = Path(path)
    if path.is_dir():
        return load_dicom_series(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input not found: {path}")
    return load_nifti(path)


def load_nifti(path: str | Path) -> Volume:
    path = Path(path)
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {data.shape}")
    affine = np.array(img.affine, dtype=float)
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    return Volume(
        data=data,
        affine=affine,
        spacing=spacing,  # type: ignore[arg-type]
        source=str(path),
        metadata={"format": "nifti"},
    )


def load_dicom_series(directory: str | Path) -> Volume:
    """Stack one DICOM series into a float volume and a NIfTI RAS affine.

    Slices are sorted along the slice normal. Voxel (0, 0, 0) is the first
    slice, row 0, column 0, and maps to that voxel's DICOM position converted
    from LPS to RAS. Axis spacing is (slice, row, column) in millimetres.
    """
    directory = Path(directory)
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and (p.suffix.lower() == ".dcm" or _looks_like_dicom(p))
    )
    if not files:
        # Some exports omit the extension.
        files = [p for p in sorted(directory.iterdir()) if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No DICOM files in {directory}")

    headers = []
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        if not hasattr(ds, "Rows") or not hasattr(ds, "PixelSpacing"):
            continue
        if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "ImageOrientationPatient"):
            continue
        headers.append((path, ds))
    if len(headers) < 2:
        raise ValueError(f"Need at least 2 DICOM slices with geometry in {directory}, found {len(headers)}")

    series_ids = {str(getattr(ds, "SeriesInstanceUID", "")) for _, ds in headers}
    series_ids.discard("")
    if len(series_ids) > 1:
        raise ValueError(
            f"{directory} contains {len(series_ids)} DICOM series. "
            "Pass a directory with a single series."
        )

    iop = np.array([float(v) for v in headers[0][1].ImageOrientationPatient], dtype=float)
    row = iop[:3]
    col = iop[3:]
    row = row / np.linalg.norm(row)
    col = col / np.linalg.norm(col)
    normal = np.cross(row, col)
    normal = normal / np.linalg.norm(normal)

    positions = []
    for path, ds in headers:
        ipp = np.array([float(v) for v in ds.ImagePositionPatient], dtype=float)
        positions.append((float(np.dot(ipp, normal)), path, ds, ipp))
    positions.sort(key=lambda item: item[0])

    projections = np.array([item[0] for item in positions], dtype=float)
    steps = np.diff(projections)
    if np.any(steps <= 0):
        raise ValueError("Duplicate or non-monotonic slice positions in the DICOM series")
    spacing_slice = float(np.median(steps))

    ds0 = positions[0][2]
    pixel_spacing = [float(v) for v in ds0.PixelSpacing]
    spacing_row, spacing_col = pixel_spacing[0], pixel_spacing[1]
    slices = []
    for _, path, _, _ in positions:
        frame = pydicom.dcmread(str(path))
        arr = frame.pixel_array.astype(np.float32)
        slope = float(getattr(frame, "RescaleSlope", 1) or 1)
        intercept = float(getattr(frame, "RescaleIntercept", 0) or 0)
        slices.append(arr * slope + intercept)
    data = np.stack(slices, axis=0)

    origin_lps = positions[0][3]
    affine_lps = np.eye(4, dtype=float)
    affine_lps[:3, 0] = normal * spacing_slice
    affine_lps[:3, 1] = row * spacing_row
    affine_lps[:3, 2] = col * spacing_col
    affine_lps[:3, 3] = origin_lps
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine = lps_to_ras @ affine_lps

    max_err = 0.0
    for index, (_, _, _, ipp) in enumerate(positions):
        predicted = origin_lps + index * normal * spacing_slice
        max_err = max(max_err, float(np.linalg.norm(predicted - ipp)))

    comment = str(getattr(ds0, "ImageComments", "") or "")
    peak_match = _PEAK_RE.search(comment)
    comment_peak = float(peak_match.group(1)) if peak_match else None

    metadata = {
        "format": "dicom",
        "n_slices": int(data.shape[0]),
        "rows": int(data.shape[1]),
        "columns": int(data.shape[2]),
        "series_description": str(getattr(ds0, "SeriesDescription", "") or ""),
        "series_number": str(getattr(ds0, "SeriesNumber", "") or ""),
        "protocol_name": str(getattr(ds0, "ProtocolName", "") or ""),
        "image_comments": comment,
        "dicom_soft_tissue_peak": comment_peak,
        "max_slice_position_error_mm": max_err,
        "orientation_row": row.tolist(),
        "orientation_col": col.tolist(),
        "orientation_normal": normal.tolist(),
    }
    return Volume(
        data=data,
        affine=affine,
        spacing=(spacing_slice, spacing_row, spacing_col),
        source=str(directory),
        metadata=metadata,
    )


def _looks_like_dicom(path: Path) -> bool:
    if path.suffix.lower() in {".nii", ".gz", ".json", ".txt", ".png", ".csv"}:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(128)
            return handle.read(4) == b"DICM"
    except OSError:
        return False


def save_nifti(path: str | Path, data: np.ndarray, affine: np.ndarray, descrip: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data, affine)
    if descrip:
        # NIfTI descrip is limited to 80 bytes.
        raw = descrip.encode("ascii", errors="ignore")[:79]
        img.header["descrip"] = raw
    nib.save(img, str(path))
