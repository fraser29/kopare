"""Read and write a ZTE series as a stack of single-frame MR DICOM slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from .correct import BiasCorrectionResult, correct_zte_bias


def load_series(directory: str | Path) -> tuple[np.ndarray, list[pydicom.Dataset], tuple[float, float, float]]:
    """Load every ``*.dcm`` in ``directory`` sorted along the slice normal.

    Returns the float volume shaped ``(slice, row, column)``, the datasets in
    that order, and voxel spacing in millimetres ``(slice, row, column)``.
    """
    folder = Path(directory)
    paths = sorted(folder.glob("*.dcm"))
    if not paths:
        raise FileNotFoundError(f"no DICOM files in {folder}")
    datasets = [pydicom.dcmread(str(path)) for path in paths]
    _check_stackable(datasets)
    order = _slice_order(datasets)
    datasets = [datasets[index] for index in order]
    volume = np.stack([ds.pixel_array.astype(np.float32) for ds in datasets], axis=0)
    spacing = _spacing(datasets)
    return volume, datasets, spacing


def save_series(
    datasets: list[pydicom.Dataset],
    result: BiasCorrectionResult,
    directory: str | Path,
    *,
    series_number: int | None = None,
    series_description: str | None = None,
    normalize: bool = False,
    store_scale: float = 1000.0,
) -> Path:
    """Write a bias-corrected series next to the source geometry.

    Stored pixels are 16-bit. With the default correction, values stay in the
    input intensity units and are rounded to integers. When ``normalize`` is
    set, soft tissue is 1 in ``result.image``, pixels are
    ``round(image * store_scale)`` and ``RescaleSlope`` is ``1 / store_scale``.
    """
    if len(datasets) != result.image.shape[0]:
        raise ValueError("dataset count does not match the corrected volume")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    slope = (1.0 / store_scale) if normalize else None
    stored = _store_pixels(result.image, store_scale if normalize else 1.0)
    source_number = int(getattr(datasets[0], "SeriesNumber", 0) or 0)
    number = int(series_number if series_number is not None else source_number + 10000)
    description = series_description or "ZTE bias corrected (hist inv-log)"
    if len(description) > 64:
        raise ValueError("series description must be at most 64 characters")
    series_uid = generate_uid()
    peak = 1.0 if normalize else result.soft_tissue_peak
    window_center = int(round(peak * (store_scale if normalize else 1.0)))
    window_width = max(int(round(2 * window_center)), 1)
    comment = (
        "Histogram-based inverse-log ZTE bias correction "
        "(Wiesinger et al., MRM 2016). "
        f"Source series {source_number}. Soft-tissue peak {result.soft_tissue_peak:.4g}."
    )
    for index, (source, pixels) in enumerate(zip(datasets, stored), start=1):
        ds = source.copy()
        _replace_pixels(ds, pixels)
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.SeriesNumber = number
        ds.SeriesDescription = description
        ds.ImageType = ["DERIVED", "SECONDARY", "OTHER"]
        ds.ImageComments = comment[:1024]
        ds.WindowCenter = window_center
        ds.WindowWidth = window_width
        ds.SmallestImagePixelValue = int(pixels.min())
        ds.LargestImagePixelValue = int(pixels.max())
        if slope is None:
            if "RescaleSlope" in ds:
                ds.RescaleSlope = 1.0
                ds.RescaleIntercept = 0.0
        else:
            ds.RescaleSlope = slope
            ds.RescaleIntercept = 0.0
        filename = folder / f"IM-{number:05d}-{index:05d}.dcm"
        ds.save_as(str(filename), write_like_original=False)
    return folder


def correct_series(
    source: str | Path,
    destination: str | Path,
    *,
    series_number: int | None = None,
    series_description: str | None = None,
    normalize: bool = False,
    sigma_mm: float = 6.0,
    levels: tuple[int, ...] = (1, 2, 4, 8, 16),
    nbins: int = 32,
    nmin: int = 80,
    factor: float = 2.5,
) -> BiasCorrectionResult:
    """Bias-correct a DICOM series directory and write a new series."""
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if source_path == destination_path:
        raise ValueError("output directory must be different from the input directory")
    volume, datasets, spacing = load_series(source_path)
    result = correct_zte_bias(
        volume,
        spacing,
        levels=levels,
        nbins=nbins,
        nmin=nmin,
        factor=factor,
        sigma_mm=sigma_mm,
        normalize=normalize,
    )
    save_series(
        datasets,
        result,
        destination_path,
        series_number=series_number,
        series_description=series_description,
        normalize=normalize,
    )
    return result


def _store_pixels(image: np.ndarray, scale: float) -> np.ndarray:
    scaled = np.rint(image * scale)
    if scaled.min() < np.iinfo(np.int16).min or scaled.max() > np.iinfo(np.int16).max:
        raise ValueError("corrected intensities do not fit in 16-bit signed pixels")
    return scaled.astype(np.int16)


def _replace_pixels(ds: pydicom.Dataset, pixels: np.ndarray) -> None:
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = pixels.tobytes()


def _check_stackable(datasets: list[pydicom.Dataset]) -> None:
    shape = (int(datasets[0].Rows), int(datasets[0].Columns))
    for ds in datasets[1:]:
        if (int(ds.Rows), int(ds.Columns)) != shape:
            raise ValueError("all slices in a series must have the same rows and columns")


def _slice_order(datasets: list[pydicom.Dataset]) -> np.ndarray:
    orientation = np.asarray(datasets[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    positions = np.asarray([ds.ImagePositionPatient for ds in datasets], dtype=np.float64)
    return np.argsort(positions @ normal)


def _spacing(datasets: list[pydicom.Dataset]) -> tuple[float, float, float]:
    row_spacing, col_spacing = (float(v) for v in datasets[0].PixelSpacing)
    if len(datasets) == 1:
        slice_spacing = float(getattr(datasets[0], "SliceThickness", row_spacing))
        return slice_spacing, row_spacing, col_spacing
    orientation = np.asarray(datasets[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise ValueError("slice orientation is degenerate")
    normal = normal / norm
    positions = np.asarray([ds.ImagePositionPatient for ds in datasets], dtype=np.float64)
    steps = np.diff(positions @ normal)
    slice_spacing = float(np.median(np.abs(steps)))
    if slice_spacing <= 0:
        raise ValueError("could not determine slice spacing")
    return slice_spacing, row_spacing, col_spacing
