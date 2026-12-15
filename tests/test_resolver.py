"""Resolver tests. Local and synthetic-frame tests are ffmpeg-independent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lexd_sl_src.geometry import compute_frame0_centerline
from lexd_sl_src.resolver import (
    LocalClip,
    LocalResolver,
    ResolverError,
    SyntheticClip,
    SyntheticResolver,
    VimeoResolver,
    default_synthetic_clips,
    ffmpeg_available,
    sha256_bytes,
    sha256_file,
    synthetic_frame_bytes,
)

requires_ffmpeg = pytest.mark.skipif(
    not ffmpeg_available(), reason="ffmpeg not installed; skipping ffmpeg-backed resolver test"
)


def test_local_resolver_metadata_hash_and_copy(tmp_path: Path) -> None:
    source = tmp_path / "fixtures" / "you.mp4"
    source.parent.mkdir()
    source.write_bytes(b"fake-mp4-bytes-for-you")
    resolver = LocalResolver({"YOU": LocalClip(Path("fixtures/you.mp4"), 640, 480, 30.0)}, base_dir=tmp_path)
    dest = tmp_path / "out" / "you" / "you.mp4"
    resolved = resolver.resolve("you", None, dest)
    assert resolved.entry_id == "you"
    assert resolved.path == dest
    assert dest.read_bytes() == source.read_bytes()
    assert resolved.sha256 == hashlib.sha256(source.read_bytes()).hexdigest() == sha256_file(dest)
    assert resolved.source_bytes == source.stat().st_size
    assert (resolved.width, resolved.height, resolved.fps) == (640, 480, 30.0)
    assert resolved.resolver == "local"
    assert "you" in resolver and "me" not in resolver


def test_local_resolver_missing_entry_and_missing_file(tmp_path: Path) -> None:
    resolver = LocalResolver({"you": LocalClip(tmp_path / "absent.mp4", 640, 480)}, base_dir=tmp_path)
    with pytest.raises(ResolverError, match="does not exist"):
        resolver.resolve("you", None, tmp_path / "dest.mp4")
    with pytest.raises(ResolverError, match="no local clip"):
        resolver.resolve("unknown", None, tmp_path / "dest.mp4")


def test_local_resolver_manifest_relative_paths(tmp_path: Path) -> None:
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    (clip_dir / "a.mp4").write_bytes(b"clip-a")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"signs": {"a": {"path": "clips/a.mp4", "width": 720, "height": 480, "fps": 25}}}),
        encoding="utf-8",
    )
    resolver = LocalResolver.from_manifest(manifest)
    resolved = resolver.resolve("a", None, tmp_path / "work" / "a.mp4")
    assert (resolved.width, resolved.height, resolved.fps) == (720, 480, 25.0)
    assert resolved.sha256 == sha256_bytes(b"clip-a")


def test_local_resolver_invalid_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("not json", encoding="utf-8")
    with pytest.raises(ResolverError, match="cannot read"):
        LocalResolver.from_manifest(manifest)
    manifest.write_text(json.dumps({"signs": {"a": {"path": "x.mp4"}}}), encoding="utf-8")
    with pytest.raises(ResolverError, match="invalid local clip"):
        LocalResolver.from_manifest(manifest)


def test_synthetic_frame_bytes_has_known_centerline_without_ffmpeg() -> None:
    clip = SyntheticClip("s", 640, 480, center_x=290, torso_half_width=60)
    frame = synthetic_frame_bytes(clip)
    assert len(frame) == 640 * 480 * 3
    estimate = compute_frame0_centerline(frame, 640, 480)
    assert estimate.uncertain is False
    assert estimate.center_x == 290.0
    assert estimate.crop_x == 50


def test_default_synthetic_catalog_covers_uncertain_cases_without_ffmpeg() -> None:
    catalog = {c.entry_id: c for c in default_synthetic_clips()}
    assert len(catalog) >= 8
    asserted = SyntheticClip("bright", 640, 480, center_x=320, clothing=(225, 225, 225), background=(175, 175, 175))
    est = compute_frame0_centerline(synthetic_frame_bytes(asserted), asserted.width, asserted.height)
    assert est.uncertain is True and est.reason == "no_dark_rows"
    absent = catalog["synth_007"]
    est_absent = compute_frame0_centerline(synthetic_frame_bytes(absent), absent.width, absent.height)
    assert est_absent.uncertain is True and est_absent.fallback_used is True
    dark = catalog["synth_008"]
    est_dark = compute_frame0_centerline(synthetic_frame_bytes(dark), dark.width, dark.height)
    assert est_dark.uncertain is True and "near_full_width_span" in est_dark.reasons


@requires_ffmpeg
def test_synthetic_resolver_generates_deterministic_clip(tmp_path: Path) -> None:
    clip = SyntheticClip("synth_a", 640, 480, frames=3, center_x=300)
    resolver = SyntheticResolver([clip])
    first = resolver.resolve("synth_a", None, tmp_path / "a.mp4")
    second = resolver.resolve("synth_a", None, tmp_path / "b.mp4")
    assert first.path.is_file() and first.path.stat().st_size > 0
    assert (first.width, first.height, first.fps) == (640, 480, 30.0)
    assert first.sha256 == sha256_file(first.path) == first.sha256
    assert first.sha256 == second.sha256
    assert first.source_bytes == first.path.stat().st_size
    assert first.resolver == "synthetic"
    with pytest.raises(ResolverError, match="no synthetic clip"):
        resolver.resolve("missing", None, tmp_path / "c.mp4")


def test_vimeo_resolver_progressive_path_without_network(tmp_path: Path) -> None:
    payload = b"progressive-mp4-bytes"
    html = '<script>window.playerConfig = {"request":{"files":{"progressive":[{"url":"https://player.example/v.mp4","width":1280,"height":720,"fps":25},{"url":"https://player.example/small.mp4","width":640,"height":480,"fps":30}]}}};</script>'
    calls: list[str] = []

    def fake_fetch_bytes(url: str, headers=None) -> bytes:
        calls.append(url)
        if url == "https://vimeo.example/1":
            return html.encode("utf-8")
        assert url == "https://player.example/v.mp4"
        assert headers == {"Referer": "https://player.vimeo.com/"}
        return payload

    def fail_fetch_json(*args, **kwargs):
        raise AssertionError("progressive path must not fetch a DASH playlist")

    resolver = VimeoResolver(fetch_bytes_fn=fake_fetch_bytes, fetch_json_fn=fail_fetch_json)
    resolved = resolver.resolve("you", "https://vimeo.example/1", tmp_path / "you.mp4")
    assert (resolved.width, resolved.height, resolved.fps) == (1280, 720, 25.0)
    assert resolved.sha256 == sha256_bytes(payload)
    assert (tmp_path / "you.mp4").read_bytes() == payload
    assert calls == ["https://vimeo.example/1", "https://player.example/v.mp4"]


def test_vimeo_resolver_errors_without_network(tmp_path: Path) -> None:
    resolver = VimeoResolver(fetch_bytes_fn=lambda *a, **k: b"<html>no config</html>")
    with pytest.raises(ResolverError, match="no VimeoVideo"):
        resolver.resolve("x", None, tmp_path / "x.mp4")
    with pytest.raises(ResolverError, match="playerConfig"):
        resolver.resolve("x", "https://vimeo.example/x", tmp_path / "x.mp4")
