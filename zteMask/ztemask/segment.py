"""Split a bias-corrected ZTE volume into three labels.

Intensity separates air from tissue. Bone is grouped with tissue. Air on the
two sides of the body surface is the same intensity, so internal air
(sinuses, airway, ear canal) is the air that remains inside the head after
tunnels are closed in cross-section. A dataset with no enclosed air simply
gets an empty internal class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    generate_binary_structure,
    label,
)

from ztemask.histogram import ThresholdResult

LABEL_EXTERNAL_AIR = 0
LABEL_INTERNAL_AIR = 1
LABEL_TISSUE = 2

LABEL_NAMES = {
    LABEL_EXTERNAL_AIR: "air_external",
    LABEL_INTERNAL_AIR: "air_internal",
    LABEL_TISSUE: "tissue",
}


@dataclass
class SegmentationResult:
    mask: np.ndarray
    thresholds: ThresholdResult
    volumes_ml: dict[str, float]
    internal_air_present: bool
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "labels": {str(k): v for k, v in LABEL_NAMES.items()},
            "thresholds": self.thresholds.as_dict(),
            "volumes_ml": self.volumes_ml,
            "internal_air_present": self.internal_air_present,
            "notes": list(self.notes),
        }


def segment_volume(
    volume: np.ndarray,
    spacing: tuple[float, float, float],
    thresholds: ThresholdResult | None = None,
    *,
    air_fraction: float | None = None,
    min_internal_mm3: float = 2.0,
    internal_air_present_ml: float = 0.05,
) -> SegmentationResult:
    """Label ``volume`` with the three-class mask.

    Parameters
    ----------
    spacing:
        Voxel size in millimetres along each array axis.
    air_fraction:
        Optional override of the histogram threshold, as a fraction of the
        soft-tissue peak. ``I < air`` is air. Everything brighter, including
        bone, is tissue.
    min_internal_mm3:
        Internal-air components smaller than this are relabelled tissue.
    internal_air_present_ml:
        Below this total volume the report flags internal air as absent.
    """
    from ztemask.histogram import estimate_thresholds

    data = np.asarray(volume, dtype=np.float32)
    if thresholds is None:
        thresholds = estimate_thresholds(data)
    air_fraction = thresholds.air_fraction if air_fraction is None else float(air_fraction)
    if not 0 < air_fraction < 1:
        raise ValueError(f"Air fraction must lie between 0 and 1, got {air_fraction}")

    spacing_arr = np.array(spacing, dtype=float)
    if spacing_arr.shape != (3,) or np.any(spacing_arr <= 0):
        raise ValueError("spacing must be three positive millimetre sizes")
    voxel_ml = float(np.prod(spacing_arr) / 1000.0)
    notes: list[str] = []

    normalized = data / np.float32(thresholds.soft_tissue_peak)
    solid = normalized >= np.float32(air_fraction)
    body = _largest_component(solid)
    body = _fill_cross_sectional_holes(body)
    notes.append(
        "Internal air is air below the air/tissue threshold that sits inside "
        "the head after cross-sectional hole filling. Air connected to the "
        "outside of the body is external. Bone is labelled tissue."
    )

    inside_air = body & (normalized < np.float32(air_fraction))
    inside_air, n_dropped = _drop_small_components(
        inside_air, spacing_arr, min_internal_mm3
    )
    if n_dropped:
        notes.append(
            f"Relabelled {n_dropped} internal-air components smaller than "
            f"{min_internal_mm3:.1f} mm^3 as tissue."
        )

    tissue = body & ~inside_air

    mask = np.full(data.shape, LABEL_EXTERNAL_AIR, dtype=np.uint8)
    mask[tissue] = LABEL_TISSUE
    mask[inside_air] = LABEL_INTERNAL_AIR

    volumes = {
        LABEL_NAMES[label_id]: float((mask == label_id).sum() * voxel_ml)
        for label_id in (
            LABEL_EXTERNAL_AIR,
            LABEL_INTERNAL_AIR,
            LABEL_TISSUE,
        )
    }
    present = volumes["air_internal"] >= internal_air_present_ml
    if present:
        notes.append(
            f"Internal air volume is {volumes['air_internal']:.2f} ml."
        )
    else:
        notes.append(
            f"Internal air volume is {volumes['air_internal']:.3f} ml, below "
            f"{internal_air_present_ml:.2f} ml, so internal air is reported as absent."
        )

    return SegmentationResult(
        mask=mask,
        thresholds=thresholds,
        volumes_ml=volumes,
        internal_air_present=present,
        notes=notes,
    )


def _largest_component(solid: np.ndarray) -> np.ndarray:
    structure = generate_binary_structure(3, 3)
    labels, n = label(solid, structure=structure)
    if n == 0:
        raise ValueError("No voxels are above the air threshold")
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(np.argmax(counts))


def _fill_cross_sectional_holes(body: np.ndarray) -> np.ndarray:
    """Fill holes on every 2D section, along each axis, for two passes.

    A pharynx that leaves through the bottom of the field of view is still a
    hole on an axial section, so it becomes internal. An open concavity such as
    the space under the chin is not a hole on any section and stays external.
    Two passes let a cavity sealed in one orientation close a leak in another.
    """
    filled = body.copy()
    structure = np.ones((3, 3), dtype=bool)
    for _ in range(2):
        for axis in range(3):
            sections = np.moveaxis(filled, axis, 0)
            for index in range(sections.shape[0]):
                sections[index] = binary_fill_holes(sections[index], structure=structure)
    return filled


def _drop_small_components(
    mask: np.ndarray, spacing: np.ndarray, min_mm3: float
) -> tuple[np.ndarray, int]:
    if min_mm3 <= 0 or not np.any(mask):
        return mask, 0
    structure = generate_binary_structure(3, 3)
    labels, n = label(mask, structure=structure)
    if n == 0:
        return mask, 0
    counts = np.bincount(labels.ravel())
    voxel_mm3 = float(np.prod(spacing))
    small_ids = np.flatnonzero(counts * voxel_mm3 < min_mm3)
    small_ids = small_ids[small_ids != 0]
    if small_ids.size == 0:
        return mask, 0
    drop = np.isin(labels, small_ids)
    kept = mask.copy()
    kept[drop] = False
    return kept, int(small_ids.size)
