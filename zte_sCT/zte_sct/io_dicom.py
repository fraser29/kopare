"""Read a bias-corrected ZTE series and write a pseudo-CT series.

DICOM goes through spydcmtk. NIfTI goes through ``ngawari.fIO``. The affine
is the same RAS affine zteMask writes, so a mask from that tool overlays
these voxels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydicom.uid import generate_uid
from ztemask.io_dicom import (
    load_dicom_volume,
    prepare_derived_dataset,
    read_nifti,
    save_nifti,
    write_dicom_slices,
)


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

    Voxel ``(0, 0, 0)`` is the first slice, row 0, column 0. Stored values
    already include rescale slope and intercept.
    """
    volume, datasets, spacing, affine, _patient_meta, metadata = load_dicom_volume(
        directory, apply_rescale=True
    )
    return Series(
        data=volume,
        affine=affine,
        spacing=spacing,
        datasets=datasets,
        source=str(Path(directory)),
        metadata=metadata,
    )


def load_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a zteMask NIfTI. Returns integer labels and the RAS affine."""
    data, affine = read_nifti(path)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {data.shape}")
    labels = np.rint(np.asarray(data)).astype(np.int16)
    return labels, affine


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

    stored = _store_signal(signal)
    series_uid = generate_uid()
    derived = []
    for index, (source, pixels) in enumerate(zip(datasets, stored), start=1):
        if tuple(pixels.shape) != (int(source.Rows), int(source.Columns)):
            raise ValueError(
                f"Slice {index} is {tuple(pixels.shape)}, source DICOM is "
                f"({int(source.Rows)}, {int(source.Columns)})"
            )
        dataset = prepare_derived_dataset(source, pixels, series_uid=series_uid, instance=index)
        dataset.Modality = "MR"
        dataset.SeriesNumber = int(series_number)
        dataset.SeriesDescription = series_description
        dataset.ImageType = ["DERIVED", "SECONDARY"]
        dataset.ImageComments = comment[:1024]
        dataset.RescaleSlope = 1.0
        dataset.RescaleIntercept = 0.0
        if "RescaleType" in dataset:
            del dataset.RescaleType
        dataset.WindowCenter = float(window_center)
        dataset.WindowWidth = float(window_width)
        derived.append(dataset)
    return write_dicom_slices(derived, directory)


def _store_signal(signal: np.ndarray) -> np.ndarray:
    stored = np.rint(np.asarray(signal, dtype=np.float64))
    if stored.min() < np.iinfo(np.int16).min or stored.max() > np.iinfo(np.int16).max:
        raise ValueError("Pseudo-CT values do not fit in signed 16-bit pixels")
    return stored.astype(np.int16)
