"""Optional intermediate figures for a ZTE segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ztemask.histogram import ThresholdResult
from ztemask.segment import LABEL_TISSUE

# external air, internal air, tissue (bone is included in tissue)
_COLORS = np.array(
    [
        [0.10, 0.22, 0.55],
        [0.15, 0.85, 0.95],
        [0.25, 0.72, 0.28],
    ],
    dtype=float,
)


def write_plots(
    directory: str | Path,
    volume: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    thresholds: ThresholdResult,
) -> list[Path]:
    """Write histogram and overlay figures. Returns the file paths."""
    import matplotlib

    matplotlib.use("Agg")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        _histogram(directory / "histograms.png", thresholds),
        _orthogonal(directory / "overlay_orthogonal.png", volume, mask, spacing, thresholds),
        _montage(directory / "overlay_montage.png", volume, mask, spacing, thresholds),
    ]
    return paths


def _histogram(path: Path, thresholds: ThresholdResult) -> Path:
    import matplotlib.pyplot as plt

    x = thresholds.bin_centers
    air = thresholds.air_fraction
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    axes[0, 0].plot(x, thresholds.counts, color="0.2", lw=1)
    axes[0, 0].set_title("Linear histogram")
    axes[0, 0].set_ylabel("Voxel count")

    axes[0, 1].plot(x, thresholds.log_counts, color="0.15", lw=1.2)
    axes[0, 1].set_title("Log-count histogram")
    axes[0, 1].set_ylabel("log(smoothed count)")

    axes[1, 0].plot(x, thresholds.inverse_log_counts, color="0.15", lw=1.2)
    axes[1, 0].set_title("Inverse-log scaled counts  1 / log(count)")
    axes[1, 0].set_ylabel("1 / log(count)")

    # Wiesinger inverse-log intensity. Zeros are off this axis (they are the
    # air spike already shown at the origin of the other panels).
    positive = x > 0
    inv = -np.log(np.clip(x[positive], 1e-6, None))
    axes[1, 1].plot(inv, thresholds.log_counts[positive], color="0.15", lw=1.2)
    axes[1, 1].set_title(r"Log counts vs inverse-log intensity  $-\log(I/I_{soft})$")
    axes[1, 1].set_xlabel(r"$-\log(I / I_{soft})$   (0 = soft tissue, larger = darker)")
    axes[1, 1].set_ylabel("log(smoothed count)")
    axes[1, 1].axvline(-np.log(air), color="C0", ls="--", lw=1.2, label=f"air/tissue {-np.log(air):.2f}")
    axes[1, 1].axvline(0.0, color="0.4", ls=":", lw=1, label="soft tissue peak")
    axes[1, 1].legend(fontsize=8, loc="best")
    axes[1, 1].set_xlim(-0.4, 6)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axvline(air, color="C0", ls="--", lw=1.2, label=f"air/tissue {air:.3f}")
        ax.axvline(1.0, color="0.4", ls=":", lw=1, label="soft tissue peak")
        ax.set_xlabel(r"Intensity / soft-tissue peak")
        ax.set_xlim(0, 1.3)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("ZTE histogram thresholds", fontsize=13)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _blend(image: np.ndarray, mask: np.ndarray, peak: float) -> np.ndarray:
    base = np.clip(image / peak, 0, 1.25) / 1.25
    rgb = np.stack([base, base, base], axis=-1) * 0.45
    rgb = rgb + 0.62 * _COLORS[mask]
    return np.clip(rgb, 0, 1)


def _orthogonal(
    path: Path,
    volume: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    thresholds: ThresholdResult,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    z = _section_index(mask, 0)
    y = _section_index(mask, 1)
    x = _section_index(mask, 2)
    peak = thresholds.soft_tissue_peak
    views = [
        (_blend(volume[z], mask[z], peak), spacing[1] / spacing[2], f"axis 0 = {z}"),
        (_blend(volume[:, y, :], mask[:, y, :], peak), spacing[0] / spacing[2], f"axis 1 = {y}"),
        (_blend(volume[:, :, x], mask[:, :, x], peak), spacing[0] / spacing[1], f"axis 2 = {x}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), constrained_layout=True)
    for ax, (rgb, aspect, title) in zip(axes, views):
        ax.imshow(rgb, aspect=aspect, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    axes[2].legend(
        handles=_legend(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Orthogonal overlays", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _montage(
    path: Path,
    volume: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    thresholds: ThresholdResult,
) -> Path:
    import matplotlib.pyplot as plt

    # Sections along the first axis, restricted to slices that contain tissue.
    tissue = np.where(np.any(mask == LABEL_TISSUE, axis=(1, 2)))[0]
    if tissue.size == 0:
        tissue = np.array([0, volume.shape[0] // 2, volume.shape[0] - 1])
    picks = np.unique(np.linspace(tissue[0], tissue[-1], 8).astype(int))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    aspect = spacing[1] / spacing[2]
    for ax, index in zip(axes.ravel(), picks):
        ax.imshow(_blend(volume[index], mask[index], thresholds.soft_tissue_peak), aspect=aspect, interpolation="nearest")
        ax.set_title(f"slice {index}", fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(picks) :]:
        ax.axis("off")
    fig.suptitle("Overlays along axis 0", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _section_index(mask: np.ndarray, axis: int) -> int:
    """Pick the section with the most tissue, so the view is mid-head."""
    other = tuple(i for i in range(3) if i != axis)
    counts = np.sum(mask == LABEL_TISSUE, axis=other)
    if int(counts.max()) == 0:
        return mask.shape[axis] // 2
    return int(np.argmax(counts))


def _legend():
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=_COLORS[0], label="air external"),
        Patch(facecolor=_COLORS[1], label="air internal"),
        Patch(facecolor=_COLORS[2], label="tissue"),
    ]
