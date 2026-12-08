"""Multiresolution histogram bias correction for proton-density ZTE MRI.

ZTE soft-tissue contrast is almost flat: air and cortical bone are dark, and
the soft tissues sit together in one bright peak. Receive/transmit shading
broadens that peak across the field of view but barely moves it inside a
small region. The correction used here follows Wiesinger et al., Magn Reson
Med 2016;75:107-114 ("Zero TE MR bone imaging in the head"):

1. Map the ROI with an inverse log, ``tmp = -log(intensity)``. Histogram bins
   are uniform on that axis, so they are wider at the bright soft-tissue
   intensities. The soft-tissue mode then dominates the histogram even though
   a linear histogram is dominated by the air/background spike.
2. The soft-tissue peak maps back to a linear intensity by ``exp(-tmp)``.
   That value is the local bias scale (soft tissue is the reference tissue).
3. Repeat from a single full-FOV ROI down to smaller blocks. A block is
   updated only when its soft-tissue bin has enough counts; otherwise the
   coarser estimate is kept. Air-only blocks therefore do not lock onto noise.
4. Low-pass filter the piecewise bias field to remove the block edges.
5. Divide the original image by the smoothed field. Soft tissue is left at
   the global soft-tissue peak (or at 1 when ``normalize`` is set). Bone and
   air stay dark because the field is smooth and multiplicative.

The global reference is the mode of the bright lobe, above 0.4 of the 99.8th
percentile. A background integer can be the tallest inverse-log bin on a body
series; block updates still use the inverse-log histogram, but only inside a
factor of that bright-lobe reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


@dataclass
class BiasCorrectionResult:
    """Bias-corrected volume and the field that produced it.

    ``image`` is the corrected volume, in the same units as the input unless
    ``normalize`` was set, in which case soft tissue is about 1.

    ``soft_tissue_field`` is the smoothed local soft-tissue peak in input
    units. For every positive voxel

        corrected = input * target / soft_tissue_field

    with ``target`` equal to ``soft_tissue_peak`` (or 1 when normalized).
    """

    image: np.ndarray
    soft_tissue_field: np.ndarray
    soft_tissue_peak: float
    levels_updated: list[tuple[int, int]] = field(default_factory=list)
    tissue_fraction: float = 1.0
    nmin_used: int = 0
    sigma_mm_used: float = 0.0


def correct_zte_bias(
    image: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    levels: tuple[int, ...] = (1, 2, 4, 8, 16),
    nbins: int = 32,
    nmin: int = 80,
    factor: float = 2.5,
    sigma_mm: float = 6.0,
    normalize: bool = False,
) -> BiasCorrectionResult:
    """Correct a multiplicative bias field on a 3D ZTE volume.

    Parameters
    ----------
    image:
        3D magnitude volume. Non-positive voxels are treated as background
        and stay zero in the output.
    spacing:
        Voxel size along each axis, in millimetres ``(z, y, x)``.
    levels:
        Block subdivisions per axis, coarse to fine. ``1`` is the full FOV.
    nbins:
        Inverse-log histogram bins inside each block's soft-tissue window.
    nmin:
        Minimum counts in the winning soft-tissue bin. Blocks below this keep
        the bias inherited from the coarser level.
    factor:
        A block peak is accepted only inside
        ``[soft_tissue_peak / factor, soft_tissue_peak * factor]``. This
        rejects the noise mode in air-dominated blocks.
    sigma_mm:
        Isotropic Gaussian low-pass of the bias field, in millimetres.
        Large enough to remove the finest block edges. This is the value
        used when about half the volume is tissue. A sparser field of view
        uses a tighter smooth.
    normalize:
        When True, soft tissue is scaled to 1. When False, soft tissue stays
        at the global inverse-log soft-tissue peak of the input.
    """

    volume = np.asarray(image, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {volume.shape}")
    if not np.isfinite(volume).all():
        raise ValueError("image contains non-finite values")
    spacing_mm = _spacing(spacing)
    levels_sorted = _levels(levels)
    if nbins < 8:
        raise ValueError("nbins must be at least 8")
    if nmin < 1:
        raise ValueError("nmin must be positive")
    if factor <= 1.0:
        raise ValueError("factor must be greater than 1")
    if sigma_mm <= 0:
        raise ValueError("sigma_mm must be positive")

    soft_tissue_peak = _global_soft_tissue_peak(volume, nbins=max(nbins, 128))
    levels_sorted, nmin, sigma_mm, tissue_fraction = _adapt_to_tissue_fraction(
        volume, soft_tissue_peak, levels_sorted, nmin, sigma_mm
    )
    field = np.full(volume.shape, np.float32(soft_tissue_peak), dtype=np.float32)
    y_lo = soft_tissue_peak / factor
    y_hi = soft_tissue_peak * factor
    updated: list[tuple[int, int]] = []
    for level in levels_sorted:
        n_updated = _update_level(volume, field, level, y_lo, y_hi, nbins, nmin)
        updated.append((level, n_updated))

    smooth = _lowpass(field, spacing_mm, sigma_mm)
    np.clip(smooth, y_lo, y_hi, out=smooth)

    target = 1.0 if normalize else float(soft_tissue_peak)
    corrected = np.zeros(volume.shape, dtype=np.float32)
    positive = volume > 0
    corrected[positive] = volume[positive] * (np.float32(target) / smooth[positive])
    return BiasCorrectionResult(
        image=corrected,
        soft_tissue_field=smooth,
        soft_tissue_peak=float(soft_tissue_peak),
        levels_updated=updated,
        tissue_fraction=tissue_fraction,
        nmin_used=int(nmin),
        sigma_mm_used=float(sigma_mm),
    )


def _spacing(spacing: tuple[float, float, float]) -> np.ndarray:
    values = np.asarray(spacing, dtype=np.float64)
    if values.shape != (3,) or np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError(f"spacing must be three positive millimetre sizes, got {spacing}")
    return values


def _levels(levels: tuple[int, ...]) -> tuple[int, ...]:
    parsed = tuple(sorted({int(level) for level in levels}))
    if not parsed or parsed[0] < 1:
        raise ValueError(f"levels must be positive integers, got {levels}")
    return parsed


def _edges(n: int, parts: int) -> list[int]:
    """Split ``n`` samples into ``parts`` nearly equal contiguous spans."""
    if parts > n:
        raise ValueError(f"cannot split axis of length {n} into {parts} blocks")
    base, remainder = divmod(n, parts)
    edges = [0]
    for index in range(parts):
        edges.append(edges[-1] + base + (1 if index < remainder else 0))
    return edges


def _inverse_log_mode(
    values: np.ndarray,
    nbins: int,
    y_lo: float,
    y_hi: float,
) -> tuple[float, int] | None:
    """Soft-tissue intensity from the mode of an inverse-log histogram.

    Intensities are histogrammed in ``-log`` so bin width grows with
    intensity. The soft-tissue scale is the median of the samples in the
    winning bin.
    """
    if not np.isfinite(y_lo) or not np.isfinite(y_hi) or y_hi <= y_lo or y_lo <= 0:
        return None
    window = values[(values >= y_lo) & (values <= y_hi)]
    if window.size < 5:
        return None
    log_values = -np.log(window.astype(np.float64, copy=False))
    log_lo = -np.log(y_hi)
    log_hi = -np.log(y_lo)
    if log_hi <= log_lo:
        return None
    scale = nbins / (log_hi - log_lo)
    bins = ((log_values - log_lo) * scale).astype(np.int32)
    valid = (bins >= 0) & (bins < nbins)
    bins = bins[valid]
    window = window[valid]
    if bins.size < 5:
        return None
    counts = np.bincount(bins, minlength=nbins)
    peak = int(counts.argmax())
    members = window[bins == peak]
    # Median of the modal bin. With integer ZTE pixels this is the central
    # gray level of that bin; a bin center would sit off to one side.
    return float(np.median(members)), int(counts[peak])


def _global_soft_tissue_peak(volume: np.ndarray, nbins: int) -> float:
    """Soft-tissue scale from the bright lobe, not the background floor.

    Magnitude ZTE often stores background as a single integer (commonly 1).
    On a head series the soft-tissue bin still wins an inverse-log histogram.
    On a body series the background integer can outvote it, and the bias
    field then locks to that floor. The reference used here is the mode of
    the upper part of a linear histogram, above 0.4 of the 99.8th percentile,
    which is where soft tissue sits on both.
    """
    del nbins  # the bright-lobe histogram has its own binning
    positive = volume[volume > 0]
    if positive.size < 10:
        raise ValueError("volume has too little positive signal to estimate a soft-tissue peak")
    hi = float(np.percentile(positive, 99.8))
    lo = float(np.percentile(positive, 0.1))
    if hi <= 0:
        raise ValueError("volume intensities are not positive")
    # A flat image has no histogram span; the peak is the intensity itself.
    if hi <= lo * (1.0 + 1.0e-3):
        return float(np.median(positive))

    n_bins = 512
    counts, edges = np.histogram(positive, bins=n_bins, range=(0.0, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    sigma = max(2.0, 0.015 * n_bins)
    smooth = gaussian_filter1d(counts.astype(np.float64), sigma=sigma)
    search = centers >= 0.40 * hi
    if not np.any(search) or float(smooth[search].max()) <= 0:
        raise ValueError("could not find a soft-tissue peak on the bright lobe")
    peak_index = np.flatnonzero(search)[int(np.argmax(smooth[search]))]
    peak = float(centers[peak_index])
    if peak <= 0:
        raise ValueError("could not find a soft-tissue peak on the bright lobe")
    return peak


# A volume that is about half tissue (a head filling the coil) keeps the
# requested grid, count floor, and smooth. Below that, the anatomy occupies
# fewer blocks, so those three are tightened together.
_TISSUE_REFERENCE = 0.5


def _adapt_to_tissue_fraction(
    volume: np.ndarray,
    peak: float,
    levels: tuple[int, ...],
    nmin: int,
    sigma_mm: float,
) -> tuple[tuple[int, ...], int, float, float]:
    """Tighten the grid, count floor, and smooth when tissue is a small share.

    Tissue is every voxel at or above half the soft-tissue peak. The requested
    parameters are the ones for a reference fraction of one half. For a
    fraction ``f`` below that, the count floor is multiplied by ``f / 0.5``
    and the smooth by its square root. The finest subdivision is doubled once
    for each factor of two by which ``f`` falls short of one half, and only
    while a block still has at least two voxels on the shortest axis.
    """
    if peak <= 0:
        return levels, nmin, float(sigma_mm), 1.0
    fraction = float(np.mean(volume >= np.float32(peak) * np.float32(0.5)))
    bounded = float(np.clip(fraction, 0.05, 0.95))
    shrink = min(1.0, bounded / _TISSUE_REFERENCE)
    extra = int(np.round(np.log2(1.0 / shrink))) if shrink < 1.0 else 0
    extra = min(max(extra, 0), 2)
    finest = int(levels[-1])
    cap = max(1, min(int(size) for size in volume.shape) // 2)
    added: list[int] = []
    for _ in range(extra):
        nxt = finest * 2
        if nxt > cap:
            break
        finest = nxt
        added.append(finest)
    if added:
        levels = tuple(sorted(set(levels) | set(added)))
    nmin_used = max(1, int(round(nmin * shrink)))
    sigma_used = float(sigma_mm) * float(shrink ** 0.5)
    return levels, nmin_used, sigma_used, fraction


def _update_level(
    volume: np.ndarray,
    field: np.ndarray,
    level: int,
    y_lo: float,
    y_hi: float,
    nbins: int,
    nmin: int,
) -> int:
    z_edges = _edges(volume.shape[0], level)
    y_edges = _edges(volume.shape[1], level)
    x_edges = _edges(volume.shape[2], level)
    updated = 0
    for iz in range(level):
        z0, z1 = z_edges[iz], z_edges[iz + 1]
        for iy in range(level):
            y0, y1 = y_edges[iy], y_edges[iy + 1]
            for ix in range(level):
                x0, x1 = x_edges[ix], x_edges[ix + 1]
                block = volume[z0:z1, y0:y1, x0:x1]
                found = _inverse_log_mode(block, nbins, y_lo, y_hi)
                if found is None or found[1] < nmin:
                    continue
                field[z0:z1, y0:y1, x0:x1] = np.float32(found[0])
                updated += 1
    return updated


def _lowpass(field: np.ndarray, spacing_mm: np.ndarray, sigma_mm: float) -> np.ndarray:
    """Gaussian smooth the bias field in millimetres.

    The field is block-averaged onto a grid of about three samples per
    ``sigma_mm``, filtered there, and linearly interpolated back. Averaging
    avoids the border zeros that spline resampling introduces on a constant
    field.
    """
    factors = []
    for length, spacing in zip(field.shape, spacing_mm):
        target_pitch = sigma_mm / 3.0
        factor = int(round(target_pitch / float(spacing)))
        factor = max(1, min(factor, max(1, length // 4)))
        factors.append(factor)
    cropped_shape = tuple((length // factor) * factor for length, factor in zip(field.shape, factors))
    cropped = field[tuple(slice(0, length) for length in cropped_shape)]
    reshape: list[int] = []
    for length, factor in zip(cropped_shape, factors):
        reshape.extend((length // factor, factor))
    coarse = cropped.reshape(reshape).mean(axis=(1, 3, 5)).astype(np.float32, copy=False)
    sigma_vox = tuple(
        sigma_mm / (float(spacing) * factor) for spacing, factor in zip(spacing_mm, factors)
    )
    coarse = gaussian_filter(coarse, sigma=sigma_vox, mode="nearest")
    restored = _resample_to(coarse, cropped_shape)
    if restored.shape != field.shape:
        restored = np.pad(
            restored,
            tuple((0, full - part) for full, part in zip(field.shape, restored.shape)),
            mode="edge",
        )
    return np.ascontiguousarray(restored, dtype=np.float32)


def _resample_to(coarse: np.ndarray, out_shape: tuple[int, int, int]) -> np.ndarray:
    """Linear interpolation that keeps a constant field constant."""
    data = coarse.astype(np.float32, copy=False)
    for axis, n_out in enumerate(out_shape):
        n_in = data.shape[axis]
        if n_in == n_out:
            continue
        src = (np.arange(n_in, dtype=np.float64) + 0.5) / n_in
        dst = (np.arange(n_out, dtype=np.float64) + 0.5) / n_out
        position = np.interp(dst, src, np.arange(n_in, dtype=np.float64))
        left = np.floor(position).astype(np.int32)
        right = np.minimum(left + 1, n_in - 1)
        weight = (position - left).astype(np.float32)
        moved = np.moveaxis(data, axis, -1)
        flat = np.reshape(moved, (-1, n_in))
        mixed = (1.0 - weight) * flat[:, left] + weight * flat[:, right]
        data = np.moveaxis(mixed.reshape(moved.shape[:-1] + (n_out,)), -1, axis)
    return data
