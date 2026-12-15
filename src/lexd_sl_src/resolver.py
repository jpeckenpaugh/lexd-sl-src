"""Video resolvers: local fixtures, deterministic synthetic clips, and Vimeo.

The processing pipeline never calls a module-global network function. It takes a
resolver object, so tests and bounded samples can run completely offline while
the original Vimeo resolver remains available for explicit upstream runs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable


class ResolverError(RuntimeError):
    """Raised when a resolver cannot produce a local video for a sign."""


@dataclass(frozen=True)
class ResolvedVideo:
    entry_id: str
    path: Path
    width: int
    height: int
    fps: float
    sha256: str
    source_bytes: int
    source_url: str
    resolver: str


@runtime_checkable
class VideoResolver(Protocol):
    def resolve(self, entry_id: str, vimeo_url: str | None, dest_mp4: Path) -> ResolvedVideo: ...


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(filepath: str | Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=16)
def _encoders(exe: str) -> str:
    try:
        proc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.decode("utf-8", errors="replace")


def _has_encoder(exe: str, name: str) -> bool:
    return any(f" {name} " in line for line in _encoders(exe).splitlines())


@lru_cache(maxsize=1)
def resolve_ffmpeg_bin(preferred: str = "ffmpeg") -> str:
    """Pick an ffmpeg binary that can encode the pipeline's WebP stills and H.264 fixtures.

    Order: ``LEXD_FFMPEG`` env override, ``preferred``/``ffmpeg`` on PATH,
    ``ffmpeg-full`` on PATH, then the Homebrew ``ffmpeg-full`` opt path. Falls
    back to the preferred binary so callers get a clear ffmpeg failure recorded.
    """
    env = os.environ.get("LEXD_FFMPEG")
    if env:
        return env
    candidates: list[str] = []
    for name in (preferred, "ffmpeg", "ffmpeg-full"):
        if name == preferred and os.sep in preferred:
            if Path(preferred).is_file():
                candidates.append(preferred)
            continue
        found = shutil.which(name)
        if found and found not in candidates:
            candidates.append(found)
    for extra in ("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", "/usr/local/opt/ffmpeg-full/bin/ffmpeg"):
        if Path(extra).is_file() and extra not in candidates:
            candidates.append(extra)
    for exe in candidates:
        if _has_encoder(exe, "libwebp") and _has_encoder(exe, "libx264"):
            return exe
    return candidates[0] if candidates else preferred


def effective_ffmpeg_bin(ffmpeg_bin: str | None = None) -> str:
    """Resolve the default ``ffmpeg`` placeholder; honor explicit custom paths."""
    if not ffmpeg_bin or ffmpeg_bin == "ffmpeg":
        return resolve_ffmpeg_bin()
    return ffmpeg_bin


def ffmpeg_available(ffmpeg_bin: str = "ffmpeg") -> bool:
    """True when the resolved ffmpeg can encode WebP stills and libx264 fixtures."""
    exe = effective_ffmpeg_bin(ffmpeg_bin)
    if shutil.which(exe) is None and not Path(exe).is_file():
        return False
    return _has_encoder(exe, "libwebp") and _has_encoder(exe, "libx264")


# ---------------------------------------------------------------------------
# Local fixture resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalClip:
    path: Path
    width: int
    height: int
    fps: float = 30.0


class LocalResolver:
    """Serve clips from local files without touching the network.

    The catalog maps ``entry_id`` (case-insensitive) to a :class:`LocalClip`.
    Metadata is supplied by the catalog rather than probed with ffprobe so the
    resolver itself is ffmpeg-independent.
    """

    name = "local"

    def __init__(self, clips: Mapping[str, LocalClip | Mapping[str, Any]], *, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        self._clips: dict[str, LocalClip] = {}
        for key, value in clips.items():
            self._clips[key.strip().lower()] = self._coerce_clip(value)

    def _coerce_clip(self, value: LocalClip | Mapping[str, Any]) -> LocalClip:
        if isinstance(value, LocalClip):
            clip = LocalClip(path=Path(value.path), width=value.width, height=value.height, fps=value.fps)
        elif isinstance(value, Mapping):
            try:
                clip = LocalClip(
                    path=Path(str(value["path"])),
                    width=int(value["width"]),
                    height=int(value["height"]),
                    fps=float(value.get("fps", 30.0)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ResolverError(f"invalid local clip entry: {value!r}") from exc
        else:
            raise ResolverError(f"invalid local clip entry: {value!r}")
        path = clip.path if clip.path.is_absolute() else (self.base_dir / clip.path)
        path = path.resolve()
        if clip.width <= 0 or clip.height <= 0 or clip.fps <= 0:
            raise ResolverError(f"invalid dimensions or fps for {path}")
        return LocalClip(path=path, width=clip.width, height=clip.height, fps=clip.fps)

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "LocalResolver":
        manifest_path = Path(manifest_path)
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResolverError(f"cannot read local resolver manifest {manifest_path}: {exc}") from exc
        signs = data.get("signs", data)
        if not isinstance(signs, dict):
            raise ResolverError("local resolver manifest must contain a 'signs' object")
        return cls(signs, base_dir=manifest_path.parent)

    def resolve(self, entry_id: str, vimeo_url: str | None, dest_mp4: Path) -> ResolvedVideo:
        key = entry_id.strip().lower()
        clip = self._clips.get(key)
        if clip is None and vimeo_url:
            clip = self._clips.get(vimeo_url.strip().lower())
        if clip is None:
            raise ResolverError(f"no local clip registered for entry '{entry_id}'")
        if not clip.path.is_file():
            raise ResolverError(f"local clip for '{entry_id}' does not exist: {clip.path}")
        dest_mp4 = Path(dest_mp4)
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)
        if clip.path != dest_mp4.resolve():
            shutil.copyfile(clip.path, dest_mp4)
        return ResolvedVideo(
            entry_id=key,
            path=dest_mp4,
            width=clip.width,
            height=clip.height,
            fps=clip.fps,
            sha256=sha256_file(dest_mp4),
            source_bytes=dest_mp4.stat().st_size,
            source_url=vimeo_url or f"local://{key}",
            resolver=self.name,
        )

    def get(self, entry_id: str) -> LocalClip | None:
        return self._clips.get(entry_id.strip().lower())

    def __contains__(self, entry_id: object) -> bool:
        return isinstance(entry_id, str) and entry_id.strip().lower() in self._clips


# ---------------------------------------------------------------------------
# Deterministic synthetic resolver (needs ffmpeg + libx264)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticClip:
    entry_id: str
    width: int = 640
    height: int = 480
    fps: float = 30.0
    frames: int = 4
    center_x: int | None = None
    torso_half_width: int = 60
    torso_top_fraction: float = 0.35
    torso_bottom_fraction: float = 0.75
    background: tuple[int, int, int] = (190, 190, 190)
    clothing: tuple[int, int, int] = (25, 25, 30)


def default_synthetic_clips() -> list[SyntheticClip]:
    """Deterministic catalog used by the bounded ``--resolver synthetic`` sample."""
    return [
        SyntheticClip("synth_001", 640, 480, center_x=320),
        SyntheticClip("synth_002", 640, 480, center_x=285),
        SyntheticClip("synth_003", 720, 480, center_x=360),
        SyntheticClip("synth_004", 640, 480, center_x=410),
        # Bright clothing: no dark torso silhouette -> flagged uncertain.
        SyntheticClip("synth_005", 640, 480, center_x=320, clothing=(225, 225, 225), background=(175, 175, 175)),
        # Low-contrast clothing: above the dark thresholds -> flagged uncertain.
        SyntheticClip("synth_006", 640, 480, center_x=300, clothing=(110, 110, 115)),
        # Absent subject: uniform frame -> flagged uncertain + fallback.
        SyntheticClip("synth_007", 640, 480, center_x=320, clothing=(190, 190, 190)),
        # Dark background: silhouette spans whole frame -> flagged uncertain.
        SyntheticClip("synth_008", 640, 480, center_x=320, clothing=(30, 30, 35), background=(55, 55, 60)),
    ]


def synthetic_frame_bytes(clip: SyntheticClip, frame_index: int = 0) -> bytes:
    """Build one deterministic RGB24 frame with a dark torso rectangle."""
    if clip.width <= 0 or clip.height <= 0:
        raise ValueError("synthetic clip dimensions must be positive")
    cx = clip.width / 2.0 if clip.center_x is None else clip.center_x
    left = max(0, int(round(cx - clip.torso_half_width)))
    # Odd span (2*half + 1) so the inclusive midpoint is exactly cx.
    right = min(clip.width - 1, left + 2 * clip.torso_half_width)
    top = int(clip.height * clip.torso_top_fraction)
    bottom = int(clip.height * clip.torso_bottom_fraction)
    bg = bytes(clip.background)
    cloth = bytes(clip.clothing)
    row_bg = bg * clip.width
    row_torso = row_bg[: left * 3] + cloth * (right - left + 1) + row_bg[(right + 1) * 3 :]
    rows = []
    for y in range(clip.height):
        rows.append(row_torso if top <= y < bottom else row_bg)
    return b"".join(rows)


class SyntheticResolver:
    """Generate short deterministic MP4 clips locally via ffmpeg.

    Colors and centerlines are known by construction, which makes this resolver
    suitable for offline crop-drift and uncertainty tests.
    """

    name = "synthetic"

    def __init__(
        self,
        clips: Mapping[str, SyntheticClip] | list[SyntheticClip] | None = None,
        *,
        ffmpeg_bin: str = "ffmpeg",
    ):
        if clips is None:
            items = default_synthetic_clips()
        elif isinstance(clips, Mapping):
            items = list(clips.values())
        else:
            items = list(clips)
        self._clips: dict[str, SyntheticClip] = {c.entry_id.strip().lower(): c for c in items}
        self.ffmpeg_bin = ffmpeg_bin

    def get(self, entry_id: str) -> SyntheticClip | None:
        return self._clips.get(entry_id.strip().lower())

    def __contains__(self, entry_id: object) -> bool:
        return isinstance(entry_id, str) and entry_id.strip().lower() in self._clips

    def entry_ids(self) -> list[str]:
        return list(self._clips)

    def resolve(self, entry_id: str, vimeo_url: str | None, dest_mp4: Path) -> ResolvedVideo:
        key = entry_id.strip().lower()
        clip = self._clips.get(key)
        if clip is None:
            raise ResolverError(f"no synthetic clip registered for entry '{entry_id}'")
        exe = effective_ffmpeg_bin(self.ffmpeg_bin)
        if not ffmpeg_available(exe):
            raise ResolverError(
                f"ffmpeg binary '{exe}' is unavailable or lacks libx264/libwebp encoders"
            )
        if clip.frames < 1:
            raise ResolverError("synthetic clip must contain at least one frame")
        frame = synthetic_frame_bytes(clip)
        raw = frame * clip.frames
        dest_mp4 = Path(dest_mp4)
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{clip.width}x{clip.height}",
            "-r",
            f"{clip.fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ]
        proc = subprocess.run(cmd, input=raw, capture_output=True)
        if proc.returncode != 0:
            raise ResolverError(
                f"ffmpeg failed generating synthetic clip '{entry_id}': "
                f"{proc.stderr.decode('utf-8', errors='replace').strip()[:400]}"
            )
        return ResolvedVideo(
            entry_id=key,
            path=dest_mp4,
            width=clip.width,
            height=clip.height,
            fps=clip.fps,
            sha256=sha256_file(dest_mp4),
            source_bytes=dest_mp4.stat().st_size,
            source_url=vimeo_url or f"synthetic://{key}",
            resolver=self.name,
        )


# ---------------------------------------------------------------------------
# Upstream Vimeo resolver (carried over from the notebooks)
# ---------------------------------------------------------------------------

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
PROPS_URL = "https://asl-lex.org/visualization/data/sign_props.json"

FetchBytes = Callable[..., bytes]
FetchJson = Callable[..., Any]


def fetch_bytes(url: str, headers: dict[str, str] | None = None) -> bytes:
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req) as resp:
        return resp.read()


def fetch_json(url: str, headers: dict[str, str] | None = None) -> Any:
    return json.loads(fetch_bytes(url, headers=headers).decode("utf-8"))


class VimeoResolver:
    """Resolve progressive MP4 or DASH streams from Vimeo with SHA-256 notary.

    Network helpers are injectable for offline unit tests; default behavior is
    the upstream fetch used by the original notebooks.
    """

    name = "vimeo"

    def __init__(
        self,
        *,
        fetch_bytes_fn: FetchBytes | None = None,
        fetch_json_fn: FetchJson | None = None,
        ffmpeg_bin: str = "ffmpeg",
    ):
        self._fetch_bytes = fetch_bytes_fn or fetch_bytes
        self._fetch_json = fetch_json_fn or fetch_json
        self.ffmpeg_bin = ffmpeg_bin

    def resolve(self, entry_id: str, vimeo_url: str | None, dest_mp4: Path) -> ResolvedVideo:
        if not vimeo_url:
            raise ResolverError(f"entry '{entry_id}' has no VimeoVideo URL")
        html = self._fetch_bytes(
            vimeo_url, headers={"Referer": "https://asl-lex.org/"}
        ).decode("utf-8", errors="replace")
        m = re.search(r"window\.playerConfig\s*=\s*(\{.*?\});?\s*</script>", html, re.S) or re.search(
            r"playerConfig\s*=\s*(\{.*\})", html
        )
        if not m:
            raise ResolverError(f"Could not locate playerConfig for {vimeo_url}")
        try:
            player_config = json.loads(m.group(1))
        except json.JSONDecodeError as exc:
            raise ResolverError(f"invalid playerConfig JSON for {vimeo_url}: {exc}") from exc
        files = player_config.get("request", {}).get("files", {})

        dest_mp4 = Path(dest_mp4)
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)
        progressive = files.get("progressive", [])
        if progressive:
            best_prog = max(progressive, key=lambda x: x.get("width", 0) * x.get("height", 0))
            data = self._fetch_bytes(best_prog["url"], headers={"Referer": "https://player.vimeo.com/"})
            dest_mp4.write_bytes(data)
            return ResolvedVideo(
                entry_id=entry_id.strip().lower(),
                path=dest_mp4,
                width=int(best_prog.get("width") or 0),
                height=int(best_prog.get("height") or 0),
                fps=float(best_prog.get("fps") or 30),
                sha256=sha256_bytes(data),
                source_bytes=len(data),
                source_url=vimeo_url,
                resolver=self.name,
            )

        dash_cdns = files.get("dash", {}).get("cdns", {})
        if not dash_cdns:
            raise ResolverError(f"no progressive or DASH files found for {vimeo_url}")
        cdn = dash_cdns.get("akfire_interconnect_quic") or next(iter(dash_cdns.values()))
        playlist_url = cdn.get("avc_url") or cdn.get("url")
        playlist = self._fetch_json(playlist_url, headers={"Referer": "https://player.vimeo.com/"})
        playlist_base = urllib.parse.urljoin(playlist_url, playlist.get("base_url", ""))
        videos = playlist.get("video", [])
        if not videos:
            raise ResolverError(f"DASH playlist has no video streams for {vimeo_url}")
        best_video = max(videos, key=lambda v: v.get("width", 0) * v.get("height", 0))
        video_base_url = urllib.parse.urljoin(playlist_base, best_video.get("base_url", ""))

        raw_mp4 = dest_mp4.with_suffix(".raw.mp4")
        with open(raw_mp4, "wb") as f:
            if best_video.get("init_segment"):
                f.write(base64.b64decode(best_video["init_segment"]))
            elif best_video.get("init_segment_url"):
                f.write(
                    self._fetch_bytes(
                        urllib.parse.urljoin(video_base_url, best_video["init_segment_url"]),
                        headers={"Referer": "https://player.vimeo.com/"},
                    )
                )
            for seg in best_video.get("segments", []):
                f.write(
                    self._fetch_bytes(
                        urllib.parse.urljoin(video_base_url, seg.get("url", "")),
                        headers={"Referer": "https://player.vimeo.com/"},
                    )
                )
        try:
            subprocess.run(
                [effective_ffmpeg_bin(self.ffmpeg_bin), "-y", "-loglevel", "error", "-i", str(raw_mp4), "-c", "copy", str(dest_mp4)],
                check=True,
                capture_output=True,
            )
        finally:
            raw_mp4.unlink(missing_ok=True)
        return ResolvedVideo(
            entry_id=entry_id.strip().lower(),
            path=dest_mp4,
            width=int(best_video.get("width") or 0),
            height=int(best_video.get("height") or 0),
            fps=float(best_video.get("fps") or 30),
            sha256=sha256_file(dest_mp4),
            source_bytes=dest_mp4.stat().st_size,
            source_url=vimeo_url,
            resolver=self.name,
        )
