"""Histogram threshold for bias-corrected ZTE intensities.

Bias-corrected ZTE is proton-density weighted. After the soft-tissue peak is
normalised to 1, air (external and internal) piles up at the origin and
everything else — soft tissue, marrow, and bone — sits above that floor.
Bone is grouped with tissue, so only one intensity cut is required.

A linear histogram hides the floor under the air spike. The log of the bin
counts shows the spike bending into the floor. The corner of that curve is
the air/tissue threshold. Inverse-log scaling of the counts,
``1 / log(count + 1)``, marks the valley that bounds the search.

The same cut is reported on the Wiesinger inverse-log intensity
``u = -log(I / I_soft)``. That transform is monotonic, so it labels the same
voxels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass
class ThresholdResult:
    """Intensities are in the original stored units. Fractions are I / soft-tissue peak."""

    soft_tissue_peak: float
    air_fraction: float
    air_intensity: float
    bin_centers: np.ndarray
    counts: np.ndarray
    log_counts: np.ndarray
    inverse_log_counts: np.ndarray
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "soft_tissue_peak": self.soft_tissue_peak,
            "air_fraction": self.air_fraction,
            "air_intensity": self.air_intensity,
            "notes": list(self.notes),
        }


def estimate_thresholds(volume: np.ndarray) -> ThresholdResult:
    """Find the soft-tissue peak and the air/tissue boundary."""
    values = np.asarray(volume, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size < 1000:
        raise ValueError("Volume has too few finite voxels to build a histogram")

    soft_tissue_peak, notes = _soft_tissue_peak(finite)
    if soft_tissue_peak <= 0:
        raise ValueError("Soft-tissue peak is not positive; the volume cannot be normalised")

    normalized = finite / soft_tissue_peak
    # Bin width is fine enough to resolve the air tail (~1% of the soft-tissue
    # peak) and coarse enough that integer-valued series do not become a comb.
    bin_width = 0.005
    bin_edges = np.arange(0.0, 1.35 + bin_width, bin_width)
    counts, edges = np.histogram(normalized, bins=bin_edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth = _smooth_counts(counts, centers)

    air_fraction, shape_notes = _boundaries(centers, smooth)
    notes.extend(shape_notes)

    # log(count + 1) stays finite on empty bins. Inverse-log scaling then
    # turns the low-count valley into the tallest peak.
    log_counts = np.log(smooth + 1.0)
    inverse_log_counts = 1.0 / np.maximum(log_counts, 1e-6)

    return ThresholdResult(
        soft_tissue_peak=float(soft_tissue_peak),
        air_fraction=float(air_fraction),
        air_intensity=float(air_fraction * soft_tissue_peak),
        bin_centers=centers,
        counts=counts.astype(np.float64),
        log_counts=log_counts,
        inverse_log_counts=inverse_log_counts,
        notes=notes,
    )


def _soft_tissue_peak(finite: np.ndarray) -> tuple[float, list[str]]:
    """Mode of the bright lobe. The air spike at zero is excluded."""
    notes: list[str] = []
    hi = float(np.percentile(finite, 99.8))
    if hi <= 0:
        raise ValueError("Volume intensities are not positive")
    n_bins = 512
    counts, edges = np.histogram(finite, bins=n_bins, range=(0.0, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    sigma = max(2.0, 0.015 * n_bins)
    smooth = gaussian_filter1d(counts.astype(np.float64), sigma=sigma)
    # Soft tissue is the right-hand mode, above the air/bone floor.
    search = centers >= 0.40 * hi
    if not np.any(search):
        search = centers >= np.median(centers)
    peak_index = np.flatnonzero(search)[int(np.argmax(smooth[search]))]
    peak = float(centers[peak_index])
    notes.append(f"Soft-tissue peak from the bright-lobe histogram mode at {peak:.4g}.")
    return peak, notes


def _smooth_counts(counts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Gaussian smooth in normalised-intensity units."""
    dx = float(centers[1] - centers[0])
    # 0.03 of the soft-tissue peak erases single-integer combs (period ~1/peak
    # when the peak is a few tens of counts) without moving a broad valley.
    sigma_bins = max(1.0, 0.03 / dx)
    return gaussian_filter1d(counts.astype(np.float64), sigma=sigma_bins)


def _boundaries(centers: np.ndarray, smooth: np.ndarray) -> tuple[float, list[str]]:
    notes: list[str] = []
    log_counts = np.log(smooth + 1.0)
    inverse_log = 1.0 / np.maximum(log_counts, 1e-6)

    # The inverse-log peak is the valley between the air floor and the
    # soft-tissue mode. It is only the right-hand end of the elbow search.
    # Bone lives on that floor and is labelled tissue, with everything else
    # above the air cut.
    valley_band = (centers >= 0.12) & (centers <= 0.85)
    if not np.any(valley_band):
        raise ValueError("Histogram does not cover the range between air and soft tissue")
    band_index = np.flatnonzero(valley_band)
    valley_index = int(band_index[int(np.argmax(inverse_log[valley_band]))])
    valley = float(centers[valley_index])

    air_fraction = _air_elbow(centers, log_counts, valley)
    if air_fraction >= valley - 0.03:
        air_fraction = max(0.02, 0.5 * valley)
        notes.append(
            "Air/tissue elbow was not clearly below the histogram valley; "
            f"using half the valley position ({air_fraction:.3f})."
        )
    else:
        notes.append(
            "Air/tissue threshold is the elbow where the log-count curve flattens "
            f"off the air spike ({air_fraction:.3f}). "
            "Bone is grouped with tissue, so everything above this cut is tissue."
        )

    air_fraction = float(np.clip(air_fraction, 0.015, 0.25))
    return air_fraction, notes


def _air_elbow(centers: np.ndarray, log_counts: np.ndarray, valley: float) -> float:
    """Knee of the log-count curve from just right of the air spike to the valley.

    The curve is L-shaped: a steep drop off the air spike, then a flat floor
    that contains bone as well as partial-volume tissue. The knee is the
    sample farthest from the chord joining the ends, after both axes are
    scaled to the unit square so the count range does not dominate.
    """
    band = (centers >= 0.01) & (centers <= valley)
    xs = centers[band]
    ys = log_counts[band]
    if xs.size < 5:
        return 0.08
    x_unit = (xs - xs[0]) / (xs[-1] - xs[0])
    y_span = float(ys.max() - ys.min())
    if y_span <= 0:
        return float(xs[len(xs) // 5])
    y_unit = (ys - ys.min()) / y_span
    # Distance from each sample to the chord between the first and last point.
    x1, y1 = float(x_unit[0]), float(y_unit[0])
    x2, y2 = float(x_unit[-1]), float(y_unit[-1])
    numer = np.abs((y2 - y1) * x_unit - (x2 - x1) * y_unit + x2 * y1 - y2 * x1)
    denom = float(np.hypot(y2 - y1, x2 - x1))
    knee = int(np.argmax(numer / denom))
    return float(xs[knee])
