"""Split a bias-corrected ZTE volume into three labels.

Intensity separates air from tissue. Bone is grouped with tissue. Air on the
two sides of a body surface is the same intensity, so internal air is the air
that remains inside tissue after tunnels are closed in cross-section. A field
of view may contain more than one body part, and each part that is not a small
fragment is kept. A dataset with no enclosed air simply gets an empty internal
class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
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
    min_component_fraction: float = 0.01,
    min_internal_mm3: float = 50.0,
    min_internal_width_mm: float = 4.0,
    internal_air_present_ml: float = 0.05,
    border_bone_mm: float = 16.0,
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
    min_component_fraction:
        A solid component smaller than this fraction of the largest one is
        labelled external air. The largest is always kept, and so is every
        other component of comparable size. 0.01 drops specks and keeps a
        second body part.
    min_internal_mm3:
        Internal-air components smaller than this are relabelled tissue.
        Airways and sinuses, including in infants, are larger than the
        cortical-bone islands that the air threshold otherwise calls internal.
        50 mm³ is about a 4.6 mm cube. Zero keeps every component.
    min_internal_width_mm:
        Smallest thickness an internal-air component may have. A component
        that a half-width erosion removes entirely is relabelled tissue, so a
        cortical sheet goes and a sinus or airway of at least this width
        stays whole. Zero disables the check.
    internal_air_present_ml:
        Below this total volume the report flags internal air as absent.
    border_bone_mm:
        Dark signal between the image border and the body, up to this depth,
        is cut-face bone and is labelled tissue. A black gap stops the search,
        so an open mouth or an airway that leaves the field of view stays air.
        Zero disables the reclaim.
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
    body, n_kept, n_dropped = _keep_large_components(solid, min_component_fraction)
    if n_dropped:
        kept_word = "component" if n_kept == 1 else "components"
        dropped_word = "one" if n_dropped == 1 else "ones"
        notes.append(
            f"Kept {n_kept} tissue {kept_word} and labelled {n_dropped} smaller "
            f"{dropped_word} external air (under {min_component_fraction:.1%} of the largest)."
        )
    body = _fill_cross_sectional_holes(body)
    notes.append(
        "Internal air is air below the air/tissue threshold that sits inside "
        "tissue after cross-sectional hole filling. Air connected to the "
        "outside is external. Bone is labelled tissue."
    )
    border_bone = _reclaim_border_bone(
        body,
        data,
        spacing_arr,
        noise_floor=max(2.0, 0.15 * float(thresholds.air_intensity)),
        max_mm=float(border_bone_mm),
    )
    if np.any(border_bone):
        body = body | border_bone
        notes.append(
            "Dark signal between the image border and the body, up to "
            f"{border_bone_mm:.0f} mm and with no black gap, was labelled tissue. "
            "A black opening, such as an open mouth or an airway leaving the "
            "field of view, stays air."
        )

    inside_air = body & (normalized < np.float32(air_fraction)) & ~border_bone
    inside_air, n_dropped = _drop_small_components(
        inside_air, spacing_arr, min_internal_mm3
    )
    if n_dropped:
        notes.append(
            f"Relabelled {n_dropped} internal-air components smaller than "
            f"{min_internal_mm3:.1f} mm^3 as tissue."
        )
    inside_air, n_thin = _drop_thin_components(
        inside_air, spacing_arr, min_internal_width_mm
    )
    if n_thin:
        notes.append(
            f"Relabelled {n_thin} internal-air components thinner than "
            f"{min_internal_width_mm:.1f} mm as tissue."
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


def _keep_large_components(solid: np.ndarray, min_fraction: float) -> tuple[np.ndarray, int, int]:
    """Keep every solid component that is not small next to the largest.

    The cut is a fraction of the largest component, not a single-component
    rule, so a second body part in the same field of view is kept. Fragments
    below that fraction are left as external air.
    """
    if not 0 < min_fraction <= 1:
        raise ValueError(
            f"min_component_fraction must lie between 0 and 1, got {min_fraction}"
        )
    structure = generate_binary_structure(3, 3)
    labels, n = label(solid, structure=structure)
    if n == 0:
        raise ValueError("No voxels are above the air threshold")
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    largest = int(counts.max())
    keep_ids = np.flatnonzero(counts >= largest * float(min_fraction))
    kept = np.isin(labels, keep_ids)
    return kept, int(keep_ids.size), int(n - keep_ids.size)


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


def _reclaim_border_bone(
    body: np.ndarray,
    image: np.ndarray,
    spacing: np.ndarray,
    noise_floor: float,
    max_mm: float,
) -> np.ndarray:
    """Label cut-face bone on the image border as tissue.

    From each face, walk inward. Leading black voxels are outside the body
    and are skipped. Voxels above ``noise_floor`` are kept, up to ``max_mm``,
    when the walk then meets the body. A black voxel after that signal has
    started is a real opening, and that ray is abandoned. An open mouth and
    an airway leaving the field of view are black, so they are not reclaimed.
    """
    reclaimed = np.zeros(body.shape, dtype=bool)
    if max_mm <= 0 or noise_floor <= 0 or not np.any(body):
        return reclaimed
    for axis in range(3):
        inside = np.moveaxis(body, axis, 0)
        values = np.moveaxis(image, axis, 0)
        taken = np.moveaxis(reclaimed, axis, 0)
        max_steps = max(1, int(round(max_mm / float(spacing[axis]))))
        length = inside.shape[0]
        for start, step in ((0, 1), (length - 1, -1)):
            alive = np.ones(inside.shape[1:], dtype=bool)
            hit = np.zeros(inside.shape[1:], dtype=bool)
            shell = np.zeros(inside.shape[1:], dtype=np.int16)
            candidate = np.zeros(inside.shape, dtype=bool)
            for depth in range(length):
                if not alive.any():
                    break
                index = start + step * depth
                plane_inside = inside[index]
                plane_value = values[index]
                arrived = alive & plane_inside
                hit |= arrived
                alive &= ~arrived
                take = alive & (plane_value >= noise_floor) & (shell < max_steps)
                candidate[index] = take
                shell += take.astype(np.int16)
                overflow = alive & (plane_value >= noise_floor) & ~take
                gap = alive & (plane_value < noise_floor) & (shell > 0)
                alive &= ~(overflow | gap)
            candidate &= hit
            taken |= candidate
    return reclaimed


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


def _drop_thin_components(
    mask: np.ndarray, spacing: np.ndarray, min_width_mm: float
) -> tuple[np.ndarray, int]:
    """Drop internal air that an erosion of half ``min_width_mm`` removes.

    The distance to the outside of the mask is the local half-thickness.
    A component with no voxel at least half of ``min_width_mm`` from its
    boundary is thinner than that width everywhere, which is cortex rather
    than an airway or a sinus. Components that survive are kept whole.
    """
    if min_width_mm <= 0 or not np.any(mask):
        return mask, 0
    radius = float(min_width_mm) / 2.0
    distance = distance_transform_edt(mask, sampling=tuple(float(value) for value in spacing))
    core = distance >= radius
    structure = generate_binary_structure(3, 3)
    labels, n = label(mask, structure=structure)
    if n == 0:
        return mask, 0
    keep_ids = np.unique(labels[core])
    keep_ids = keep_ids[keep_ids != 0]
    if int(keep_ids.size) == n:
        return mask, 0
    kept = np.isin(labels, keep_ids)
    return kept, int(n - keep_ids.size)
