"""Histogram segmentation of bias-corrected ZTE MRI into tissue and air."""

from ztemask.histogram import ThresholdResult, estimate_thresholds
from ztemask.segment import (
    LABEL_EXTERNAL_AIR,
    LABEL_INTERNAL_AIR,
    LABEL_NAMES,
    LABEL_TISSUE,
    SegmentationResult,
    segment_volume,
)

__all__ = [
    "LABEL_EXTERNAL_AIR",
    "LABEL_INTERNAL_AIR",
    "LABEL_NAMES",
    "LABEL_TISSUE",
    "SegmentationResult",
    "ThresholdResult",
    "estimate_thresholds",
    "segment_volume",
]

__version__ = "1.1.0"
