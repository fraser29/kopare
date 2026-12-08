"""Figures for the pseudo-CT and the air/tissue boundary."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from zte_sct.convert import PseudoCT


def write_plots(
    directory: str | Path,
    image: np.ndarray,
    mask: np.ndarray,
    result: PseudoCT,
) -> list[Path]:
    """Write an orthogonal pair and the boundary curve. Both are PNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    orthogonal = directory / "orthogonal.png"
    boundary = directory / "boundary.png"
    _orthogonal(orthogonal, image, mask, result)
    _boundary(boundary, mask, result)
    return [orthogonal, boundary]


def _orthogonal(path: Path, image: np.ndarray, mask: np.ndarray, result: PseudoCT) -> None:
    tissue = np.rint(mask) == 2
    spacing = _spacing_from_weight(result)
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 8.0), constrained_layout=True)
    zte_max = max(float(result.levels.soft_tissue_peak) * 1.15, 1.0)
    bone_value = float(result.parameters["bone_value"])
    panels = (
        (axes[0], image, (0.0, zte_max), "Bias-corrected ZTE"),
        (axes[1], result.signal, (0.0, bone_value), "Pseudo-CT"),
    )
    for row, volume, limits, label in panels:
        for axis in range(3):
            index = _section_index(tissue, axis)
            section = np.take(volume, index, axis=axis)
            panel = row[axis]
            image_artist = panel.imshow(
                section,
                cmap="gray",
                vmin=limits[0],
                vmax=limits[1],
                aspect=_aspect(spacing, axis),
                interpolation="nearest",
            )
            panel.set_title(f"{label}\naxis {axis}, index {index}")
            panel.set_xticks([])
            panel.set_yticks([])
            figure.colorbar(image_artist, ax=panel, fraction=0.046, pad=0.04)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _boundary(path: Path, mask: np.ndarray, result: PseudoCT) -> None:
    tissue = np.rint(mask) == 2
    spacing = _spacing_from_weight(result)
    axis = 0
    index = _section_index(tissue, axis)
    weight = np.take(result.weight, index, axis=axis)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

    artist = axes[0].imshow(weight, cmap="magma", vmin=0.0, vmax=1.0, aspect=_aspect(spacing, axis), interpolation="nearest")
    axes[0].set_title(
        f"Boundary weight\naxis 0, index {index}, external ramp {result.parameters['external_mm']:g} mm"
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    figure.colorbar(artist, ax=axes[0], fraction=0.046, pad=0.04)

    _plot_curve(axes[1], result.qc["by_external_mm"], "External air", "C3")
    _plot_curve(axes[1], result.qc["by_internal_mm"], "Internal air", "C0")
    bone = float(result.parameters["bone_value"])
    axes[1].axhline(bone, color="C1", linestyle="--", label=f"Bone level {bone:g}")
    axes[1].set_xlabel("Distance inside the tissue mask (mm)")
    axes[1].set_ylabel("Pseudo-CT")
    axes[1].set_title("External rim stays far below bone")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_xlim(left=0)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _plot_curve(axis, curve: list[dict], name: str, color: str) -> None:
    if not curve:
        return
    centers = [0.5 * (item["lo_mm"] + item["hi_mm"]) for item in curve]
    axis.plot(centers, [item["median"] for item in curve], color=color, marker="o", label=f"{name} median")
    axis.plot(
        centers,
        [item["p99"] for item in curve],
        color=color,
        marker="o",
        linestyle=":",
        label=f"{name} 99th",
    )


def _section_index(tissue: np.ndarray, axis: int) -> int:
    other = tuple(index for index in range(3) if index != axis)
    counts = tissue.sum(axis=other)
    return int(np.argmax(counts))


def _aspect(spacing: tuple[float, float, float], axis: int) -> float:
    other = [index for index in range(3) if index != axis]
    return float(spacing[other[0]] / spacing[other[1]])


def _spacing_from_weight(result: PseudoCT) -> tuple[float, float, float]:
    # The CLI stores spacing on the result parameters before plotting.
    spacing = result.parameters.get("spacing_mm")
    if spacing is None:
        return (1.0, 1.0, 1.0)
    return tuple(float(value) for value in spacing)
