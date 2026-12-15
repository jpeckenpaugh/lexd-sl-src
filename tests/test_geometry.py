"""Pure-Python tests for the Frame-0 centerline lock (no ffmpeg, no network)."""

from __future__ import annotations

import pytest

from lexd_sl_src.geometry import (
    REASON_CLAMPED_CROP,
    REASON_HIGH_SPREAD,
    REASON_NEAR_FULL_WIDTH,
    REASON_NO_DARK_ROWS,
    REASON_TOO_FEW_ROWS,
    REASON_UNSUPPORTED_DIMENSIONS,
    center_error_px,
    compute_frame0_centerline,
    detect_crop_drift,
)


def make_frame(
    width: int = 640,
    height: int = 480,
    *,
    center_x: float = 320,
    half_width: int = 60,
    background: tuple[int, int, int] = (190, 190, 190),
    clothing: tuple[int, int, int] = (25, 25, 30),
    top: int | None = None,
    bottom: int | None = None,
    row_shift=None,
) -> bytes:
    """Build an RGB24 frame with a rectangular torso centred at ``center_x``."""
    bg = bytes(background)
    cloth = bytes(clothing)
    top = int(height * 0.35) if top is None else top
    bottom = int(height * 0.75) if bottom is None else bottom
    buf = bytearray()
    for y in range(height):
        if top <= y < bottom:
            cx = center_x + (row_shift(y) if row_shift is not None else 0)
            left = max(0, int(round(cx - half_width)))
            right = min(width - 1, left + 2 * half_width)
            row = bg * left + cloth * (right - left + 1) + bg * (width - right - 1)
        else:
            row = bg * width
        buf += row
    return bytes(buf)


@pytest.mark.parametrize(
    ("width", "height", "center_x"),
    [(640, 480, 320), (640, 480, 250), (640, 480, 390), (720, 480, 360), (720, 480, 300)],
)
def test_known_centerline_maps_to_expected_crop(width: int, height: int, center_x: int) -> None:
    est = compute_frame0_centerline(make_frame(width, height, center_x=center_x), width, height)
    assert est.uncertain is False
    assert est.reason is None
    assert est.reasons == ()
    assert est.fallback_used is False
    assert est.center_x == pytest.approx(center_x, abs=0.1)
    assert est.crop_x == center_x - 240
    assert est.row_count == int(height * 0.75) - int(height * 0.35)
    assert est.sampled_row_count == est.row_count
    assert est.midpoint_spread == 0.0
    assert est.dark_pixel_ratio > 0.0
    assert est.crop_offset_px == pytest.approx(0.0, abs=0.1)
    assert detect_crop_drift(est, center_x, tolerance_px=2.0) is None


def test_crop_drift_is_detected_when_torso_shifts() -> None:
    baseline = compute_frame0_centerline(make_frame(center_x=320), 640, 480)
    shifted_frame = make_frame(center_x=360)
    shifted = compute_frame0_centerline(shifted_frame, 640, 480)

    # The crop follows the known torso shift exactly...
    assert shifted.crop_x - baseline.crop_x == 40
    assert center_error_px(shifted, 360) == pytest.approx(0.0, abs=0.1)

    # ...and a fixture whose torso does not match the expected centerline fails.
    drift = detect_crop_drift(shifted, expected_center_x=320, tolerance_px=2.0)
    assert drift == pytest.approx(40.0, abs=0.2)
    # An unsupported estimate can never be treated as within tolerance.
    bad = compute_frame0_centerline(b"", 640, 480)
    assert detect_crop_drift(bad, 320) == float("inf")


def test_bright_clothing_is_flagged_not_silently_centred() -> None:
    frame = make_frame(center_x=260, clothing=(225, 225, 225), background=(175, 175, 175))
    est = compute_frame0_centerline(frame, 640, 480)
    assert est.uncertain is True
    assert est.fallback_used is True
    assert REASON_NO_DARK_ROWS in est.reasons
    assert est.reason == REASON_NO_DARK_ROWS
    assert est.row_count == 0
    assert est.center_x == 320.0
    assert est.crop_x == 80
    assert est.dark_pixel_ratio == 0.0


def test_low_contrast_clothing_above_threshold_is_flagged() -> None:
    # (100,100,105) never satisfies r<75,g<75,b<85.
    frame = make_frame(center_x=300, clothing=(100, 100, 105))
    est = compute_frame0_centerline(frame, 640, 480)
    assert est.uncertain is True
    assert est.reason == REASON_NO_DARK_ROWS
    assert est.fallback_used is True


def test_low_contrast_partial_rows_flag_too_few_rows() -> None:
    # Torso is borderline: only a small bottom slice crosses the dark threshold.
    frame = bytearray(make_frame(center_x=300, clothing=(80, 80, 85)))
    width = 640
    for y in range(int(480 * 0.70), int(480 * 0.75)):
        for x in range(240, 361):
            idx = (y * width + x) * 3
            frame[idx : idx + 3] = bytes((70, 70, 75))
    est = compute_frame0_centerline(bytes(frame), 640, 480)
    assert est.uncertain is True
    assert REASON_TOO_FEW_ROWS in est.reasons
    assert est.fallback_used is False
    assert est.row_count == 24
    assert est.center_x == pytest.approx(300.0, abs=0.5)
    assert est.crop_x == 60


def test_absent_subject_flags_uncertain_and_fallback() -> None:
    frame = make_frame(center_x=320, clothing=(190, 190, 190), background=(190, 190, 190))
    est = compute_frame0_centerline(frame, 640, 480)
    assert est.uncertain is True
    assert est.reason == REASON_NO_DARK_ROWS
    assert est.fallback_used is True
    assert est.dark_pixel_ratio == 0.0
    assert est.center_x == 320.0
    assert est.crop_x == 80


def test_dark_background_flags_near_full_width_span() -> None:
    frame = make_frame(center_x=240, background=(55, 55, 60), clothing=(25, 25, 30))
    est = compute_frame0_centerline(frame, 640, 480)
    assert est.uncertain is True
    assert REASON_NEAR_FULL_WIDTH in est.reasons
    assert REASON_NO_DARK_ROWS in est.reasons
    assert est.reason == REASON_NO_DARK_ROWS
    assert est.fallback_used is True
    assert est.row_count == 0
    # Silently trusting the dark background would have produced a different crop.
    assert est.crop_x == 80


def test_high_midpoint_spread_is_flagged() -> None:
    frame = make_frame(center_x=320, row_shift=lambda y: 70 if y % 2 else -70)
    est = compute_frame0_centerline(frame, 640, 480)
    assert est.uncertain is True
    assert REASON_HIGH_SPREAD in est.reasons
    assert est.reason == REASON_HIGH_SPREAD
    assert est.fallback_used is False
    assert est.midpoint_spread == pytest.approx(140.0, abs=1.0)
    assert est.row_count == 192


@pytest.mark.parametrize(
    ("center_x", "expected_crop_x", "expected_shift"),
    [(60, 0, 180), (600, 160, -200)],
)
def test_clamped_crop_is_flagged(center_x: int, expected_crop_x: int, expected_shift: int) -> None:
    est = compute_frame0_centerline(make_frame(center_x=center_x, half_width=35), 640, 480)
    assert est.uncertain is True
    assert REASON_CLAMPED_CROP in est.reasons
    assert est.reason == REASON_CLAMPED_CROP
    assert est.fallback_used is False
    assert est.crop_x == expected_crop_x
    assert est.clamp_shift_px == expected_shift
    assert est.crop_offset_px == pytest.approx(-expected_shift, abs=1.0)
    assert 0 <= est.crop_x <= 640 - 480


def test_dark_intruder_object_shifts_estimate_but_is_visible_in_fields() -> None:
    # A dark object far from the torso expands min/max on every torso row.
    frame = make_frame(center_x=250, half_width=50)
    raw = bytearray(frame)
    width = 640
    for y in range(int(480 * 0.35), int(480 * 0.75)):
        for x in range(600, 640):
            idx = (y * width + x) * 3
            raw[idx : idx + 3] = bytes((10, 10, 10))
    est = compute_frame0_centerline(bytes(raw), 640, 480)
    # Estimate is pulled toward the midpoint of [torso-left, object-right],
    # which is why raw fields (center_x, row_count, spread) are witnessed.
    assert est.center_x == pytest.approx((200 + 639) / 2, abs=1.0)
    assert est.raw_crop_x == round(est.center_x - 240)
    assert est.crop_x == 160  # clamped at width - 480
    assert REASON_CLAMPED_CROP in est.reasons
    assert est.uncertain is True


def test_unsupported_dimensions() -> None:
    small = compute_frame0_centerline(make_frame(320, 480), 320, 480)
    assert small.uncertain is True
    assert small.reason == REASON_UNSUPPORTED_DIMENSIONS
    assert small.reasons == (REASON_UNSUPPORTED_DIMENSIONS,)
    assert small.center_x is None and small.crop_x is None
    assert small.fallback_used is False

    short = compute_frame0_centerline(make_frame(640, 400), 640, 400)
    assert short.reason == REASON_UNSUPPORTED_DIMENSIONS and short.crop_x is None

    mismatch = compute_frame0_centerline(b"\x00" * 10, 640, 480)
    assert mismatch.reason == REASON_UNSUPPORTED_DIMENSIONS


def test_estimate_is_json_friendly_and_reasons_ordered() -> None:
    frame = make_frame(center_x=60, half_width=35)
    est = compute_frame0_centerline(frame, 640, 480)
    payload = est.to_dict()
    assert payload["crop_x"] == 0
    assert payload["reasons"] == [REASON_CLAMPED_CROP]
    for key in (
        "center_x",
        "crop_x",
        "uncertain",
        "reason",
        "fallback_used",
        "row_count",
        "midpoint_spread",
        "dark_pixel_ratio",
    ):
        assert key in payload
