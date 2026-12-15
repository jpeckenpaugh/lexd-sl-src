"""Deterministic Frame-0 coronal centerline lock and uncertainty flags.

The original notebook silently fell back to ``width / 2`` whenever it found no
dark torso rows. This module keeps the same estimate for well-formed inputs but
returns a structured result that always says whether the estimate is uncertain
and why. Nothing is silently guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# Dark torso silhouette thresholds carried over from the notebooks.
DARK_R = 75
DARK_G = 75
DARK_B = 85

# Row band (fractions of height) carried over from the notebooks.
TORSO_BAND_TOP = 0.35
TORSO_BAND_BOTTOM = 0.75

# Minimum dark pixels in a row for it to count as a torso candidate. Kept at
# the notebook value so 640x480 and 720x480 clips map to identical crops.
MIN_ROW_DARK_PIXELS = 60

# A row spanning almost the whole frame is a background, not a torso.
NEAR_FULL_WIDTH_RATIO = 0.95

# Minimum fraction of sampled rows that must produce a torso candidate.
MIN_CANDIDATE_ROW_FRACTION = 0.25
MIN_CANDIDATE_ROWS = 3

# Maximum tolerated spread (max - min) of row midpoints, relative to width.
MAX_MIDPOINT_SPREAD_FRACTION = 0.05
MIN_SPREAD_TOLERANCE_PX = 8.0

REASON_UNSUPPORTED_DIMENSIONS = "unsupported_dimensions"
REASON_NO_DARK_ROWS = "no_dark_rows"
REASON_TOO_FEW_ROWS = "too_few_rows"
REASON_HIGH_SPREAD = "high_midpoint_spread"
REASON_NEAR_FULL_WIDTH = "near_full_width_span"
REASON_CLAMPED_CROP = "clamped_crop"

REASON_PRIORITY = (
    REASON_UNSUPPORTED_DIMENSIONS,
    REASON_NO_DARK_ROWS,
    REASON_TOO_FEW_ROWS,
    REASON_NEAR_FULL_WIDTH,
    REASON_HIGH_SPREAD,
    REASON_CLAMPED_CROP,
)


@dataclass(frozen=True)
class CenterlineEstimate:
    """Structured result of the Frame-0 centerline lock.

    ``center_x`` is the estimated coronal centerline (pixels, 0-based x axis).
    ``crop_x`` is the clamped left edge of the square master slice.
    ``reason`` is the highest-priority uncertainty code (or ``None``);
    ``reasons`` lists every code that fired.
    """

    width: int
    height: int
    slice_size: int
    center_x: float | None
    crop_x: int | None
    uncertain: bool
    reason: str | None
    reasons: tuple[str, ...]
    fallback_used: bool
    row_count: int
    sampled_row_count: int
    midpoint_spread: float
    dark_pixel_ratio: float
    raw_crop_x: int | None
    clamp_shift_px: int

    @property
    def crop_offset_px(self) -> float | None:
        """Signed distance between the estimated center and the slice center."""
        if self.center_x is None or self.crop_x is None:
            return None
        return round(self.center_x - (self.crop_x + self.slice_size / 2.0), 3)

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "slice_size": self.slice_size,
            "center_x": self.center_x,
            "crop_x": self.crop_x,
            "uncertain": self.uncertain,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "fallback_used": self.fallback_used,
            "row_count": self.row_count,
            "sampled_row_count": self.sampled_row_count,
            "midpoint_spread": self.midpoint_spread,
            "dark_pixel_ratio": self.dark_pixel_ratio,
            "raw_crop_x": self.raw_crop_x,
            "clamp_shift_px": self.clamp_shift_px,
        }


def _ordered_reasons(reasons: Iterable[str]) -> tuple[str, ...]:
    found = set(reasons)
    ordered = [r for r in REASON_PRIORITY if r in found]
    ordered.extend(sorted(found - set(ordered)))
    return tuple(ordered)


def _unsupported(width: int, height: int, slice_size: int, sampled_rows: int = 0) -> CenterlineEstimate:
    return CenterlineEstimate(
        width=width,
        height=height,
        slice_size=slice_size,
        center_x=None,
        crop_x=None,
        uncertain=True,
        reason=REASON_UNSUPPORTED_DIMENSIONS,
        reasons=(REASON_UNSUPPORTED_DIMENSIONS,),
        fallback_used=False,
        row_count=0,
        sampled_row_count=sampled_rows,
        midpoint_spread=0.0,
        dark_pixel_ratio=0.0,
        raw_crop_x=None,
        clamp_shift_px=0,
    )


def compute_frame0_centerline(
    f0_raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    *,
    slice_size: int = 480,
    min_row_dark_pixels: int = MIN_ROW_DARK_PIXELS,
    min_candidate_rows: int | None = None,
    max_spread_px: float | None = None,
) -> CenterlineEstimate:
    """Estimate the anatomical coronal centerline from Frame 0 RGB24 bytes.

    Raises ``ValueError`` for nonsensical dimensions or thresholds; data that is
    merely unsuitable for a confident estimate (bright clothing, absent subject,
    dark background, tiny frame) returns an uncertain structured result instead.
    """
    if width <= 0 or height <= 0 or slice_size < 2:
        raise ValueError("width, height and slice_size must be positive")
    if min_row_dark_pixels < 1:
        raise ValueError("min_row_dark_pixels must be >= 1")

    expected_len = width * height * 3
    if len(f0_raw_bytes) != expected_len:
        return _unsupported(width, height, slice_size)
    if width < slice_size or height < slice_size:
        return _unsupported(width, height, slice_size)

    y_start = int(height * TORSO_BAND_TOP)
    y_end = int(height * TORSO_BAND_BOTTOM)
    sampled_rows = max(0, y_end - y_start)
    if sampled_rows == 0:
        return _unsupported(width, height, slice_size)

    buf = memoryview(f0_raw_bytes)
    reasons: set[str] = set()
    candidate_midpoints: list[float] = []
    candidate_spans: list[int] = []
    dark_pixels = 0
    near_full_rows = 0

    near_full_span = max(1, int(round(width * NEAR_FULL_WIDTH_RATIO)))
    for y in range(y_start, y_end):
        row_offset = y * width * 3
        first: int | None = None
        last = -1
        count = 0
        for x in range(width):
            idx = row_offset + x * 3
            if buf[idx] < DARK_R and buf[idx + 1] < DARK_G and buf[idx + 2] < DARK_B:
                if first is None:
                    first = x
                last = x
                count += 1
        dark_pixels += count
        if count <= min_row_dark_pixels or first is None:
            continue
        span = last - first + 1
        if span >= near_full_span:
            # Dark background (or a dark object spanning the frame), not a torso.
            near_full_rows += 1
            continue
        candidate_midpoints.append(0.5 * (first + last))
        candidate_spans.append(span)

    if near_full_rows:
        reasons.add(REASON_NEAR_FULL_WIDTH)

    min_rows = (
        min_candidate_rows
        if min_candidate_rows is not None
        else max(MIN_CANDIDATE_ROWS, int(sampled_rows * MIN_CANDIDATE_ROW_FRACTION))
    )
    tolerance = (
        max_spread_px
        if max_spread_px is not None
        else max(MIN_SPREAD_TOLERANCE_PX, width * MAX_MIDPOINT_SPREAD_FRACTION)
    )

    dark_ratio = round(dark_pixels / float(width * sampled_rows), 4)
    row_count = len(candidate_midpoints)
    max_crop_x = width - slice_size

    fallback = False
    if row_count == 0:
        fallback = True
        center_x = width / 2.0
        reasons.add(REASON_NO_DARK_ROWS)
        midpoint_spread = 0.0
    else:
        if row_count < min_rows:
            reasons.add(REASON_TOO_FEW_ROWS)
        midpoint_spread = round(max(candidate_midpoints) - min(candidate_midpoints), 2)
        if midpoint_spread > tolerance:
            reasons.add(REASON_HIGH_SPREAD)
        center_x = sum(candidate_midpoints) / row_count

    raw_crop_x = int(round(center_x - slice_size / 2.0))
    crop_x = max(0, min(max_crop_x, raw_crop_x))
    clamp_shift = crop_x - raw_crop_x
    if clamp_shift != 0:
        reasons.add(REASON_CLAMPED_CROP)

    ordered = _ordered_reasons(reasons)
    return CenterlineEstimate(
        width=width,
        height=height,
        slice_size=slice_size,
        center_x=round(center_x, 1),
        crop_x=crop_x,
        uncertain=bool(ordered),
        reason=ordered[0] if ordered else None,
        reasons=ordered,
        fallback_used=fallback,
        row_count=row_count,
        sampled_row_count=sampled_rows,
        midpoint_spread=midpoint_spread,
        dark_pixel_ratio=dark_ratio,
        raw_crop_x=raw_crop_x,
        clamp_shift_px=clamp_shift,
    )


def center_error_px(estimate: CenterlineEstimate, expected_center_x: float) -> float | None:
    """Signed error between the estimated centerline and a known ground truth."""
    if estimate.center_x is None:
        return None
    return round(estimate.center_x - expected_center_x, 2)


def detect_crop_drift(
    estimate: CenterlineEstimate,
    expected_center_x: float,
    *,
    tolerance_px: float = 2.0,
) -> float | None:
    """Return the absolute centerline error when it exceeds tolerance.

    Returns ``None`` when the estimate is within tolerance. An unsupported or
    unusable estimate returns ``float("inf")`` so callers cannot treat it as a
    pass. This is the synthetic ground-truth check that turns a shifted torso
    into an explicit crop-drift failure.
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be >= 0")
    error = center_error_px(estimate, expected_center_x)
    if error is None:
        return float("inf")
    error = abs(error)
    return round(error, 2) if error > tolerance_px else None
