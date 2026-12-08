"""Read a bias-corrected ZTE series and write a pseudo-CT series."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


@dataclass
class Series:
    """Scalar volume in array order ``(slice, row, column)`` with a RAS affine."""

    data: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    datasets: list
    source: str
    metadata: dict = field(default_factory=dict)


def load_dicom_series(directory: str | Path) -> Series:
    """Stack one DICOM series along the slice normal.

    Voxel ``(0, 0, 0)`` is the first slice, row 0, column 0. The affine is the
    same RAS affine zteMask writes, so a mask from that tool overlays these
    voxels. Stored values already include rescale slope and intercept.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"DICOM directory not found: {directory}")

    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and (path.suffix.lower() == ".dcm" or _looks_like_dicom(path))
    )
    if not files:
        files = [path for path in sorted(directory.iterdir()) if path.is_file()]
    if not files:
        raise FileNotFoundError(f"No DICOM files in {directory}")

    headers = []
    for path in files:
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        if not hasattr(dataset, "Rows") or not hasattr(dataset, "PixelSpacing"):
            continue
        if not hasattr(dataset, "ImagePositionPatient") or not hasattr(dataset, "ImageOrientationPatient"):
            continue
        headers.append((path, dataset))
    if len(headers) < 2:
        raise ValueError(f"Need at least 2 DICOM slices with geometry in {directory}, found {len(headers)}")

    series_ids = {str(getattr(dataset, "SeriesInstanceUID", "")) for _, dataset in headers}
    series_ids.discard("")
    if len(series_ids) > 1:
        raise ValueError(
            f"{directory} contains {len(series_ids)} DICOM series. Pass a directory with a single series."
        )

    orientation = np.array([float(v) for v in headers[0][1].ImageOrientationPatient], dtype=float)
    row = orientation[:3]
    column = orientation[3:]
    row = row / np.linalg.norm(row)
    column = column / np.linalg.norm(column)
    normal = np.cross(row, column)
    normal = normal / np.linalg.norm(normal)

    ordered = []
    for path, dataset in headers:
        position = np.array([float(v) for v in dataset.ImagePositionPatient], dtype=float)
        ordered.append((float(np.dot(position, normal)), path, dataset, position))
    ordered.sort(key=lambda item: item[0])

    projections = np.array([item[0] for item in ordered], dtype=float)
    steps = np.diff(projections)
    if np.any(steps <= 0):
        raise ValueError("Duplicate or non-monotonic slice positions in the DICOM series")
    spacing_slice = float(np.median(steps))
    pixel_spacing = [float(v) for v in ordered[0][2].PixelSpacing]
    spacing_row, spacing_col = pixel_spacing[0], pixel_spacing[1]

    slices = []
    datasets = []
    for _, path, _, _ in ordered:
        frame = pydicom.dcmread(str(path))
        pixels = frame.pixel_array.astype(np.float32)
        slope = float(getattr(frame, "RescaleSlope", 1) or 1)
        intercept = float(getattr(frame, "RescaleIntercept", 0) or 0)
        slices.append(pixels * slope + intercept)
        datasets.append(frame)
    data = np.stack(slices, axis=0)

    origin_lps = ordered[0][3]
    affine_lps = np.eye(4, dtype=float)
    affine_lps[:3, 0] = normal * spacing_slice
    affine_lps[:3, 1] = row * spacing_row
    affine_lps[:3, 2] = column * spacing_col
    affine_lps[:3, 3] = origin_lps
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps

    max_error = 0.0
    for index, (_, _, _, position) in enumerate(ordered):
        predicted = origin_lps + index * normal * spacing_slice
        max_error = max(max_error, float(np.linalg.norm(predicted - position)))

    first = ordered[0][2]
    metadata = {
        "n_slices": int(data.shape[0]),
        "rows": int(data.shape[1]),
        "columns": int(data.shape[2]),
        "series_description": str(getattr(first, "SeriesDescription", "") or ""),
        "series_number": str(getattr(first, "SeriesNumber", "") or ""),
        "protocol_name": str(getattr(first, "ProtocolName", "") or ""),
        "image_comments": str(getattr(first, "ImageComments", "") or ""),
        "max_slice_position_error_mm": max_error,
    }
    return Series(
        data=data,
        affine=affine,
        spacing=(spacing_slice, spacing_row, spacing_col),
        datasets=datasets,
        source=str(directory),
        metadata=metadata,
    )


def load_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a zteMask NIfTI. Returns integer labels and the RAS affine."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask not found: {path}")
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {data.shape}")
    labels = np.rint(data).astype(np.int16)
    return labels, np.array(image.affine, dtype=float)


def save_nifti(path: str | Path, data: np.ndarray, affine: np.ndarray, descrip: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(data, affine)
    if descrip:
        image.header["descrip"] = descrip.encode("ascii", errors="ignore")[:79]
    nib.save(image, str(path))


def save_dicom_series(
    datasets: list,
    signal: np.ndarray,
    directory: str | Path,
    *,
    series_number: int,
    series_description: str,
    comment: str,
    window_center: float,
    window_width: float,
) -> Path:
    """Write one MR slice per source slice. The series is named pseudo-CT.

    Modality stays MR and the SOP class stays MR Image Storage. Stored pixels
    are signed 16-bit display units with slope 1 and intercept 0. They are not
    Hounsfield units. Geometry, frame of reference, and patient identity are
    copied from the source ZTE series. The series and instance UIDs are new.
    """
    if signal.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {signal.shape}")
    if len(datasets) != signal.shape[0]:
        raise ValueError("Dataset count does not match the pseudo-CT volume")
    if len(series_description) > 64:
        raise ValueError("Series description must be at most 64 characters")

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("IM-*.dcm"):
        stale.unlink()

    stored = _store_signal(signal)
    series_uid = generate_uid()
    for index, (source, pixels) in enumerate(zip(datasets, stored), start=1):
        if pixels.shape != (int(source.Rows), int(source.Columns)):
            raise ValueError(
                f"Slice {index} is {tuple(pixels.shape)}, source DICOM is ({int(source.Rows)}, {int(source.Columns)})"
            )
        dataset = source.copy()
        _replace_pixels(dataset, pixels)
        dataset.SeriesInstanceUID = series_uid
        dataset.SOPInstanceUID = generate_uid()
        dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
        dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset.Modality = "MR"
        dataset.SeriesNumber = int(series_number)
        dataset.SeriesDescription = series_description
        dataset.InstanceNumber = index
        dataset.ImageType = ["DERIVED", "SECONDARY"]
        dataset.ImageComments = comment[:1024]
        dataset.RescaleSlope = 1.0
        dataset.RescaleIntercept = 0.0
        if "RescaleType" in dataset:
            del dataset.RescaleType
        dataset.WindowCenter = float(window_center)
        dataset.WindowWidth = float(window_width)
        dataset.SmallestImagePixelValue = int(pixels.min())
        dataset.LargestImagePixelValue = int(pixels.max())
        filename = folder / f"IM-{int(series_number):05d}-{index:05d}.dcm"
        dataset.save_as(str(filename), implicit_vr=False, little_endian=True, enforce_file_format=True)
    return folder


def _store_signal(signal: np.ndarray) -> np.ndarray:
    stored = np.rint(np.asarray(signal, dtype=np.float64))
    if stored.min() < np.iinfo(np.int16).min or stored.max() > np.iinfo(np.int16).max:
        raise ValueError("Pseudo-CT values do not fit in signed 16-bit pixels")
    return stored.astype(np.int16)


def _replace_pixels(dataset, pixels: np.ndarray) -> None:
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    for name in ("FloatPixelData", "DoubleFloatPixelData"):
        if name in dataset:
            del dataset[name]
    dataset.PixelData = pixels.tobytes()


def _looks_like_dicom(path: Path) -> bool:
    if path.suffix.lower() in {".nii", ".gz", ".json", ".txt", ".png", ".csv"}:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(128)
            return handle.read(4) == b"DICM"
    except OSError:
        return False
