"""Read and write a ZTE series as a stack of single-frame MR DICOM slices.

Series are loaded and saved with spydcmtk. The volume handed to the bias
correction is shaped ``(slice, row, column)``, which is the stack order
spydcmtk builds, transposed from its ``(column, row, slice)`` array.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.uid import generate_uid
from ztemask.io_dicom import load_dicom_volume, prepare_derived_dataset, write_dicom_slices

from .correct import BiasCorrectionResult, correct_zte_bias


def load_series(directory: str | Path) -> tuple[np.ndarray, list, tuple[float, float, float]]:
    """Load one series with spydcmtk.

    Returns the float volume shaped ``(slice, row, column)`` in stored pixel
    units (rescale slope is not applied), the datasets in that order, and
    voxel spacing in millimetres ``(slice, row, column)``.
    """
    volume, datasets, spacing, _affine, _patient_meta, _metadata = load_dicom_volume(
        directory, apply_rescale=False
    )
    return volume, datasets, spacing


def save_series(
    datasets: list,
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
    derived = []
    for index, (source, pixels) in enumerate(zip(datasets, stored), start=1):
        dataset = prepare_derived_dataset(source, pixels, series_uid=series_uid, instance=index)
        dataset.SeriesNumber = number
        dataset.SeriesDescription = description
        dataset.ImageType = ["DERIVED", "SECONDARY", "OTHER"]
        dataset.ImageComments = comment[:1024]
        dataset.WindowCenter = window_center
        dataset.WindowWidth = window_width
        if slope is None:
            dataset.RescaleSlope = 1.0
            dataset.RescaleIntercept = 0.0
        else:
            dataset.RescaleSlope = slope
            dataset.RescaleIntercept = 0.0
        derived.append(dataset)
    return write_dicom_slices(derived, directory)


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
