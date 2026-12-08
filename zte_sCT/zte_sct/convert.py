"""Invert bias-corrected ZTE into a pseudo-CT, stored as an MR series.

Bone is dark on proton-density ZTE and soft tissue is bright. Air is dark
too. The inversion uses an inverse log so the dark bone tail rises well
above the soft-tissue band, while the band around the soft-tissue peak
keeps some contrast. Values are display units, not Hounsfield units.

External air meets skin, not bone, so that boundary is crushed: a wide
squared distance ramp, then a heavier blur. Internal air can meet cortex,
so its ramp is shorter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d


LABEL_EXTERNAL_AIR = 0
LABEL_INTERNAL_AIR = 1
LABEL_TISSUE = 2

# Display units. The interior bone level lands on BONE_VALUE. Soft tissue
# sits far below that. Nothing is written above BONE_VALUE * BONE_CAP.
BONE_VALUE = 1000.0
BONE_CAP = 1.5

# External air has no bone interface. The ramp is wide and then squared.
EXTERNAL_MM = 8.0
EXTERNAL_POWER = 2.0
# Internal air (sinus, airway) can face cortex, so the feather is short.
INTERNAL_MM = 2.0


@dataclass
class Levels:
    """Intensities in the same units as the bias-corrected volume."""

    soft_tissue_peak: float
    bone_level: float
    interior_mm: float
    n_interior: int

    @property
    def bone_fraction(self) -> float:
        return self.bone_level / self.soft_tissue_peak


@dataclass
class PseudoCT:
    signal: np.ndarray
    weight: np.ndarray
    distance_external: np.ndarray
    distance_internal: np.ndarray
    levels: Levels
    parameters: dict
    qc: dict = field(default_factory=dict)


def build_pseudo_ct(
    image: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    external_mm: float = EXTERNAL_MM,
    internal_mm: float = INTERNAL_MM,
    bone_value: float = BONE_VALUE,
    bone_cap: float = BONE_CAP,
    bone_percentile: float = 2.0,
    interior_mm: float = 8.0,
    smooth_mm: float = 0.0,
) -> PseudoCT:
    """Build the inverted volume in display units.

    ``image`` is the bias-corrected ZTE, shaped ``(slice, row, column)``.
    ``mask`` uses the zteMask labels: 0 external air, 1 internal air, 2 tissue
    (bone included). ``spacing`` is the voxel size in millimetres.

    The soft-tissue peak and the bone level come from tissue further than
    ``interior_mm`` from every air voxel. Inverse-log darkness is 0 at
    1.15 times the peak and is scaled so the bone level equals ``bone_value``.
    Darker than that bone level can rise further, up to ``bone_value * bone_cap``.

    The external-air ramp is a squared smoothstep over ``external_mm`` with a
    2 mm blur under the ramp. The internal-air ramp is a smoothstep over
    ``internal_mm``. The weight used at each voxel is the smaller of the two.
    Labelled air stays 0.

    ``smooth_mm`` is an optional Gaussian sigma, in millimetres, applied to
    the finished volume. Zero skips it. Labelled air is set back to 0 after
    the filter.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {image.shape}")
    labels = np.rint(np.asarray(mask)).astype(np.int16)
    if labels.shape != image.shape:
        raise ValueError(f"Mask shape {labels.shape} does not match the volume shape {image.shape}")
    spacing_mm = _spacing(spacing)
    _check_args(external_mm, internal_mm, bone_value, bone_cap, bone_percentile, interior_mm, smooth_mm)
    _check_labels(labels)

    tissue = labels == LABEL_TISSUE
    distance_external = _distance_to(labels == LABEL_EXTERNAL_AIR, spacing_mm)
    distance_internal = _distance_to(labels == LABEL_INTERNAL_AIR, spacing_mm)
    distance_air = np.minimum(distance_external, distance_internal)
    levels = _estimate_levels(
        image,
        tissue,
        distance_air,
        interior_mm=interior_mm,
        bone_percentile=bone_percentile,
    )
    body = _invert(image, levels, bone_value=bone_value, bone_cap=bone_cap)
    weight = _boundary_weight(
        distance_external,
        distance_internal,
        tissue,
        spacing_mm,
        external_mm=external_mm,
        internal_mm=internal_mm,
    )
    signal = np.where(tissue, weight * body, np.float32(0.0)).astype(np.float32, copy=False)
    ceiling = np.float32(bone_value * bone_cap)
    if float(signal.max()) > float(ceiling) + 1e-2:
        raise RuntimeError("Pseudo-CT exceeded the bone cap; the boundary weight left the unit interval")
    np.clip(signal, 0.0, ceiling, out=signal)
    signal = _smooth(signal, tissue, spacing_mm, smooth_mm, ceiling)

    parameters = {
        "external_mm": float(external_mm),
        "internal_mm": float(internal_mm),
        "external_power": EXTERNAL_POWER,
        "bone_value": float(bone_value),
        "bone_cap": float(bone_cap),
        "bone_percentile": float(bone_percentile),
        "interior_mm": float(interior_mm),
        "smooth_mm": float(smooth_mm),
    }
    qc = _quality(
        signal,
        image,
        tissue,
        distance_external,
        distance_internal,
        levels,
        parameters,
    )
    return PseudoCT(
        signal=signal,
        weight=weight,
        distance_external=distance_external,
        distance_internal=distance_internal,
        levels=levels,
        parameters=parameters,
        qc=qc,
    )


def assert_same_grid(
    shape_a: tuple[int, ...],
    affine_a: np.ndarray,
    shape_b: tuple[int, ...],
    affine_b: np.ndarray,
) -> None:
    """Raise if a mask and a volume are not on the same voxel grid."""
    if tuple(int(v) for v in shape_a) != tuple(int(v) for v in shape_b):
        raise ValueError(f"Mask shape {tuple(shape_b)} does not match the volume shape {tuple(shape_a)}")
    difference = np.max(np.abs(np.asarray(affine_a, dtype=float) - np.asarray(affine_b, dtype=float)))
    if not np.isfinite(difference) or difference > 1e-3:
        raise ValueError(
            "Mask affine does not match the DICOM geometry "
            f"(max difference {difference:.4g}). "
            "Use the zteMask mask written for this series."
        )


def _spacing(spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    values = tuple(float(v) for v in spacing)
    if len(values) != 3 or any(v <= 0 for v in values):
        raise ValueError("spacing must be three positive millimetre sizes")
    return values


def _check_args(external_mm, internal_mm, bone_value, bone_cap, bone_percentile, interior_mm, smooth_mm) -> None:
    if external_mm <= 0 or internal_mm <= 0:
        raise ValueError("Boundary widths must be positive")
    if bone_value <= 0:
        raise ValueError("Bone display value must be positive")
    if bone_cap < 1:
        raise ValueError("Bone cap must be at least 1, the bone display value")
    if interior_mm < 0:
        raise ValueError("Interior distance must be zero or positive")
    if not 0 < bone_percentile < 50:
        raise ValueError("Bone percentile must be between 0 and 50")
    if smooth_mm < 0:
        raise ValueError("Gaussian sigma must be zero or positive")


def _smooth(signal, tissue, spacing, smooth_mm, ceiling):
    """Gaussian of the finished volume. Sigma is a physical width in millimetres."""
    if smooth_mm == 0:
        return signal
    sigma = tuple(float(smooth_mm) / axis for axis in spacing)
    smoothed = gaussian_filter(signal, sigma=sigma, mode="constant", cval=0.0).astype(np.float32, copy=False)
    smoothed[~tissue] = np.float32(0.0)
    np.clip(smoothed, 0.0, ceiling, out=smoothed)
    return smoothed


def _check_labels(labels: np.ndarray) -> None:
    found = {int(v) for v in np.unique(labels)}
    unexpected = found - {0, 1, 2}
    if unexpected:
        raise ValueError(
            f"Unexpected mask labels {sorted(unexpected)}. "
            "Expected 0 external air, 1 internal air, 2 tissue."
        )
    if LABEL_TISSUE not in found:
        raise ValueError(
            "Mask has no tissue voxels (label 2). "
            "Expected the zteMask encoding: 0 external air, 1 internal air, 2 tissue."
        )


def _distance_to(target: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Distance in millimetres to the nearest True voxel. Infinite if there are none."""
    if not np.any(target):
        return np.full(target.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~target, sampling=spacing).astype(np.float32)


def _estimate_levels(image, tissue, distance_air, *, interior_mm, bone_percentile) -> Levels:
    """Soft-tissue peak and bone level from tissue well inside every air boundary."""
    used_mm = float(interior_mm)
    interior = tissue & (distance_air >= used_mm)
    while int(interior.sum()) < 5000 and used_mm > 0:
        used_mm = 0.0 if used_mm < 0.5 else used_mm * 0.5
        interior = tissue & (distance_air >= used_mm)
    values = np.asarray(image[interior], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 1000:
        raise ValueError("Not enough interior tissue to estimate the bone level")

    bone_level = float(np.percentile(values, bone_percentile))
    peak = _histogram_mode(values)
    if peak <= 0:
        raise ValueError("Soft-tissue peak is not positive; the volume cannot be scaled")
    if bone_level <= 0 or bone_level >= peak:
        raise ValueError(
            f"Bone level ({bone_level:.4g}) is not a positive intensity below the "
            f"soft-tissue peak ({peak:.4g})."
        )
    return Levels(
        soft_tissue_peak=peak,
        bone_level=bone_level,
        interior_mm=used_mm,
        n_interior=int(values.size),
    )


def _histogram_mode(values: np.ndarray) -> float:
    positive = values[values > 0]
    if positive.size < 100:
        return float(np.median(values))
    high = float(np.percentile(positive, 99.5))
    if high <= 0:
        return float(np.median(positive))
    counts, edges = np.histogram(positive, bins=256, range=(0.0, high))
    smooth = gaussian_filter1d(counts.astype(np.float64), 2.0)
    peak = int(np.argmax(smooth))
    low = edges[max(0, peak - 1)]
    high_edge = edges[min(len(edges) - 1, peak + 2)]
    band = positive[(positive >= low) & (positive < high_edge)]
    if band.size == 0:
        return float(0.5 * (edges[peak] + edges[peak + 1]))
    return float(np.median(band))


def _invert(image: np.ndarray, levels: Levels, *, bone_value: float, bone_cap: float) -> np.ndarray:
    """Inverse-log map. Bone level -> bone_value. The peak stays well below that.

    The reference is 15% above the soft-tissue peak, so both sides of the
    peak produce a small positive signal and tissue contrast is not flattened.
    """
    reference = float(levels.soft_tissue_peak) * 1.15
    ratio = np.clip(image / np.float32(reference), 1e-4, None)
    darkness = -np.log(ratio)
    bone_ratio = max(float(levels.bone_level) / reference, 1e-4)
    darkness_bone = -np.log(bone_ratio)
    signal = darkness * np.float32(bone_value / darkness_bone)
    return np.clip(signal, 0.0, bone_value * bone_cap).astype(np.float32)


def _boundary_weight(
    distance_external: np.ndarray,
    distance_internal: np.ndarray,
    tissue: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    external_mm: float,
    internal_mm: float,
) -> np.ndarray:
    """Combine a heavy external ramp with a short internal ramp.

    External air meets skin. The ramp is squared, so the outer half of an
    already wide feather stays near zero, and a 2 mm Gaussian blurs it. The
    blur is not allowed to exceed the ramp. Internal air keeps a plain
    smoothstep so cortex facing a sinus or the airway is not wiped out.
    """
    external = _ramp(
        distance_external,
        external_mm,
        spacing,
        power=EXTERNAL_POWER,
        soften_mm=min(2.0, 0.25 * float(external_mm)),
    )
    internal = _ramp(
        distance_internal,
        internal_mm,
        spacing,
        power=1.0,
        soften_mm=min(0.75, 0.25 * float(internal_mm)),
    )
    weight = np.minimum(external, internal)
    weight = np.where(tissue, weight, np.float32(0.0))
    return weight.astype(np.float32, copy=False)


def _ramp(
    distance: np.ndarray,
    width_mm: float,
    spacing: tuple[float, float, float],
    *,
    power: float,
    soften_mm: float,
) -> np.ndarray:
    width = float(width_mm)
    finite = np.where(np.isfinite(distance), distance, np.float32(width * 2.0))
    fraction = np.clip(finite / np.float32(width), 0.0, 1.0).astype(np.float32)
    ramp = fraction * fraction * (np.float32(3.0) - np.float32(2.0) * fraction)
    if power != 1.0:
        ramp = np.power(ramp, np.float32(power))
    if soften_mm > 0:
        sigma_vox = tuple(float(soften_mm) / float(size) for size in spacing)
        softened = gaussian_filter(ramp, sigma=sigma_vox, mode="constant", cval=0.0, truncate=3.0)
        ramp = np.minimum(softened, ramp)
    return np.clip(ramp, 0.0, 1.0)


def _quality(signal, image, tissue, distance_external, distance_internal, levels: Levels, parameters: dict) -> dict:
    bone_value = float(parameters["bone_value"])
    external_mm = float(parameters["external_mm"])
    internal_mm = float(parameters["internal_mm"])
    peak = float(levels.soft_tissue_peak)
    distance_air = np.minimum(distance_external, distance_internal)
    deep = tissue & (distance_air >= max(levels.interior_mm, external_mm))
    soft = deep & (image >= 0.9 * peak) & (image <= 1.1 * peak)
    bone = deep & (image <= levels.bone_level * 1.001)
    # Skin shell: closer to external air than to internal air, inside the
    # outer half of the external ramp. This is the signal the wide ramp removes.
    shell_mm = external_mm * 0.5
    external_shell = tissue & (distance_external > 0) & (distance_external <= shell_mm) & (distance_external <= distance_internal)
    internal_shell = tissue & (distance_internal > 0) & (distance_internal <= internal_mm) & (distance_internal < distance_external)

    def _median(mask: np.ndarray) -> float | None:
        if int(mask.sum()) == 0:
            return None
        return float(np.median(signal[mask]))

    def _percentile(mask: np.ndarray, q: float) -> float | None:
        if int(mask.sum()) == 0:
            return None
        return float(np.percentile(signal[mask], q))

    external_p99 = _percentile(external_shell, 99)
    suppressed = external_p99 is not None and external_p99 < 0.5 * bone_value
    soft_p10 = _percentile(soft, 10)
    soft_p90 = _percentile(soft, 90)
    return {
        "external_shell_mm": shell_mm,
        "internal_shell_mm": internal_mm,
        "n_external_shell": int(external_shell.sum()),
        "n_internal_shell": int(internal_shell.sum()),
        "n_deep_soft": int(soft.sum()),
        "n_deep_bone": int(bone.sum()),
        "air_median": _median(~tissue),
        "air_max": float(signal[~tissue].max()) if int((~tissue).sum()) else None,
        "soft_median": _median(soft),
        "soft_p10": soft_p10,
        "soft_p90": soft_p90,
        "bone_median": _median(bone),
        "external_median": _median(external_shell),
        "external_p99": external_p99,
        "external_max": float(signal[external_shell].max()) if int(external_shell.sum()) else None,
        "internal_median": _median(internal_shell),
        "internal_p99": _percentile(internal_shell, 99),
        "internal_max": float(signal[internal_shell].max()) if int(internal_shell.sum()) else None,
        "external_rim_suppressed": bool(suppressed),
        "by_external_mm": _curve(signal, tissue & (distance_external <= distance_internal), distance_external),
        "by_internal_mm": _curve(signal, tissue & (distance_internal < distance_external), distance_internal),
    }


def _curve(signal: np.ndarray, region: np.ndarray, distance: np.ndarray) -> list[dict]:
    curve = []
    edges = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0)
    for low, high in zip(edges[:-1], edges[1:]):
        band = region & (distance >= low) & (distance < high)
        count = int(band.sum())
        if count == 0:
            continue
        values = signal[band]
        curve.append(
            {
                "lo_mm": low,
                "hi_mm": high,
                "n": count,
                "median": float(np.median(values)),
                "p99": float(np.percentile(values, 99)),
                "max": float(values.max()),
            }
        )
    return curve
