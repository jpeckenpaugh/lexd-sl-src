"""Config-driven ingestion pipeline: resolve, lock, slice, verify, witness.

Extracted from the three notebooks. Notebooks and the bounded sample CLI call
:func:`run_batch`; tests call :func:`process_sign` or :func:`run_batch` with a
local or synthetic resolver and never touch the network.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .config import PipelineConfig
from .geometry import REASON_UNSUPPORTED_DIMENSIONS, CenterlineEstimate, compute_frame0_centerline
from .resolver import ResolvedVideo, VideoResolver, effective_ffmpeg_bin, sha256_file
from .witness import (
    connect,
    existing_sign_state,
    finish_run,
    init_witness_db,
    is_resumable,
    record_failure,
    sign_id_for,
    start_run,
    utc_now,
    write_sign_record,
)


class ProcessingError(RuntimeError):
    """A stage-tagged processing failure suitable for the witness failures table."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.message = message


@dataclass(frozen=True)
class SignResult:
    status: str  # "processed" or "skipped"
    entry_id: str
    sign_id: str
    frame_count: int
    estimate: CenterlineEstimate | None = None


@dataclass
class BatchSummary:
    run_id: str
    sample_size: int
    processed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    uncertain_count: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    results: list[SignResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "sample_size": self.sample_size,
            "processed_count": self.processed_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "uncertain_count": self.uncertain_count,
            "failures": self.failures,
        }


# ---------------------------------------------------------------------------
# Catalog helpers (deterministic selection shared by notebooks and CLI)
# ---------------------------------------------------------------------------


def index_props(all_props: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(p.get("EntryID", "")).strip().lower(): dict(p) for p in all_props if p.get("EntryID")}


def select_signs_desc(all_props: Iterable[Mapping[str, Any]], *, limit: int | None = None) -> list[dict[str, Any]]:
    """ORDER BY Lemma/EntryID DESCENDING, optionally bounded to ``limit`` signs."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    ordered = sorted(
        (dict(p) for p in all_props),
        key=lambda x: str(x.get("Lemma", x.get("EntryID", ""))).strip().lower(),
        reverse=True,
    )
    return ordered if limit is None else ordered[:limit]


# ---------------------------------------------------------------------------
# ffmpeg helpers and WebP dimension measurement
# ---------------------------------------------------------------------------


def webp_dimensions(data: bytes) -> tuple[int, int]:
    """Read (width, height) from a WebP container without external libraries."""
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("not a WebP RIFF container")
    chunk = data[12:16]
    if chunk == b"VP8X":
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if chunk == b"VP8 ":
        if data[23:26] != b"\x9d\x01\x2a":
            raise ValueError("invalid VP8 frame header")
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        return width, height
    if chunk == b"VP8L":
        if data[20] != 0x2F:
            raise ValueError("invalid VP8L signature")
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    raise ValueError(f"unsupported WebP chunk {chunk!r}")


def webp_dimensions_file(path: str | Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        return webp_dimensions(f.read(30))


def _run_ffmpeg(cmd: list[str], *, stage: str, input_bytes: bytes | None = None) -> bytes:
    try:
        proc = subprocess.run(cmd, input=input_bytes, capture_output=True)
    except OSError as exc:
        raise ProcessingError(stage, f"cannot execute {cmd[0]}: {exc}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()[:500]
        raise ProcessingError(stage, f"ffmpeg failed: {stderr}")
    return proc.stdout


def extract_frame0_raw(
    video_path: str | Path,
    width: int,
    height: int,
    *,
    frame_index: int = 0,
    fps: float = 30.0,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    """Extract one raw RGB24 frame for the centerline lock."""
    if frame_index < 0:
        raise ProcessingError("frame0", "frame_index must be >= 0")
    ffmpeg_bin = effective_ffmpeg_bin(ffmpeg_bin)
    cmd = [ffmpeg_bin, "-v", "error"]
    if frame_index > 0:
        cmd += ["-ss", f"{frame_index / fps:.6f}"]
    cmd += [
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = _run_ffmpeg(cmd, stage="frame0")
    expected = width * height * 3
    if len(raw) != expected:
        raise ProcessingError(
            "frame0",
            f"unexpected raw frame size {len(raw)} != {expected} for {width}x{height} RGB24",
        )
    return raw


def _clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def extract_slices(
    video_path: str | Path,
    crop_x: int,
    master_dir: Path,
    model_dir: Path,
    config: PipelineConfig,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[list[Path], list[Path]]:
    """Extract config-sized master and model WebP stills after cleaning old frames."""
    ffmpeg_bin = effective_ffmpeg_bin(ffmpeg_bin)
    _clean_dir(master_dir)
    _clean_dir(model_dir)
    master = config.master_slice_size
    model = config.model_tensor_size
    fps = config.output_fps
    common = f"fps={fps},crop={master}:{master}:{crop_x}:0"
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            common,
            "-c:v",
            "libwebp",
            "-q:v",
            str(config.master_webp_quality),
            str(master_dir / "frame_%04d.webp"),
        ],
        stage="slice_master",
    )
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"{common},scale={model}:{model}:flags=area",
            "-c:v",
            "libwebp",
            "-q:v",
            str(config.model_webp_quality),
            str(model_dir / "frame_%04d.webp"),
        ],
        stage="slice_model",
    )
    frames_480 = sorted(master_dir.glob("*.webp"))
    frames_240 = sorted(model_dir.glob("*.webp"))
    return frames_480, frames_240


# ---------------------------------------------------------------------------
# In-flight claims (fixes full-corpus check-then-act races)
# ---------------------------------------------------------------------------


class InFlightClaims:
    """Per-entry mutual exclusion so two workers never process the same sign."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active: set[str] = set()

    @contextmanager
    def claim(self, key: str) -> Iterator[None]:
        key = key.strip().lower()
        with self._cond:
            while key in self._active:
                self._cond.wait()
            self._active.add(key)
        try:
            yield
        finally:
            with self._cond:
                self._active.discard(key)
                self._cond.notify_all()

    def active(self) -> set[str]:
        with self._cond:
            return set(self._active)


# ---------------------------------------------------------------------------
# Single-sign processing
# ---------------------------------------------------------------------------


def _safe_entry_id(sign_meta: Mapping[str, Any]) -> str:
    entry_id = str(sign_meta.get("EntryID", "")).strip().lower()
    if not entry_id or Path(entry_id).name != entry_id or entry_id in {".", ".."}:
        raise ProcessingError("input", f"invalid EntryID {entry_id!r}")
    return entry_id


def process_sign(
    sign_meta: Mapping[str, Any],
    out_dir: str | Path,
    conn: Any,
    config: PipelineConfig,
    resolver: VideoResolver,
    *,
    run_id: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
    claims: InFlightClaims | None = None,
) -> SignResult:
    """Process one sign through resolve -> Frame-0 lock -> slices -> witness.

    Resume is keyed on the resolved source SHA-256 and the semantic config hash.
    Stale frame files and stale frame rows are replaced on every (re)process.
    """
    entry_id = _safe_entry_id(sign_meta)
    out_dir = Path(out_dir)
    sign_id = sign_id_for(entry_id)
    ffmpeg_bin = effective_ffmpeg_bin(ffmpeg_bin)

    def _run() -> SignResult:
        s_dir = out_dir / entry_id
        s_dir.mkdir(parents=True, exist_ok=True)
        video_path = s_dir / f"{entry_id}.mp4"
        vimeo_url = sign_meta.get("VimeoVideo")
        try:
            resolved: ResolvedVideo = resolver.resolve(entry_id, vimeo_url, video_path)
        except ProcessingError:
            raise
        except Exception as exc:  # resolver-specific failures become witness failures
            raise ProcessingError("resolve", f"{type(exc).__name__}: {exc}") from exc
        if not Path(resolved.path).is_file():
            raise ProcessingError("resolve", f"resolved path missing: {resolved.path}")

        state = existing_sign_state(conn, sign_id)
        if is_resumable(state, source_sha256=resolved.sha256, config_sha256=config.config_sha256):
            return SignResult(
                status="skipped",
                entry_id=entry_id,
                sign_id=sign_id,
                frame_count=int(state["frame_count"]),
            )

        try:
            raw = extract_frame0_raw(
                resolved.path,
                resolved.width,
                resolved.height,
                frame_index=config.frame_lock_index,
                fps=resolved.fps,
                ffmpeg_bin=ffmpeg_bin,
            )
        except ProcessingError:
            raise
        estimate = compute_frame0_centerline(
            raw,
            resolved.width,
            resolved.height,
            slice_size=config.master_slice_size,
        )
        if estimate.reason == REASON_UNSUPPORTED_DIMENSIONS or estimate.crop_x is None:
            raise ProcessingError(
                "geometry",
                f"{REASON_UNSUPPORTED_DIMENSIONS}: source {resolved.width}x{resolved.height} "
                f"slice {config.master_slice_size}",
            )
        crop_x = estimate.crop_x

        master_size = config.master_slice_size
        model_size = config.model_tensor_size
        master_dir = s_dir / f"master_{master_size}x{master_size}"
        model_dir = s_dir / f"model_{model_size}x{model_size}"
        frames_480, frames_240 = extract_slices(
            resolved.path, crop_x, master_dir, model_dir, config, ffmpeg_bin=ffmpeg_bin
        )
        if not frames_480:
            raise ProcessingError("slice_verify", "no master frames were extracted")
        if len(frames_480) != len(frames_240):
            raise ProcessingError(
                "slice_verify",
                f"frame count mismatch: master={len(frames_480)} model={len(frames_240)}",
            )

        master_dims = webp_dimensions_file(frames_480[0])
        model_dims = webp_dimensions_file(frames_240[0])
        if master_dims != (master_size, master_size) or model_dims != (model_size, model_size):
            raise ProcessingError(
                "slice_verify",
                f"slice dimensions master={master_dims} model={model_dims} "
                f"expected {master_size}x{master_size}/{model_size}x{model_size}",
            )

        frame_records: list[dict[str, Any]] = []
        for idx, (f4, f2) in enumerate(zip(frames_480, frames_240), start=1):
            d4 = webp_dimensions_file(f4)
            d2 = webp_dimensions_file(f2)
            if d4 != master_dims or d2 != model_dims:
                raise ProcessingError(
                    "slice_verify",
                    f"frame {idx} slice dimensions drifted: master={d4} model={d2}",
                )
            frame_records.append(
                {
                    "frame_idx": idx,
                    "t_ms": int(round((idx - 1) * (1000.0 / config.output_fps))),
                    "sha256_480": sha256_file(f4),
                    "sha256_240": sha256_file(f2),
                    "size_480_bytes": f4.stat().st_size,
                    "size_240_bytes": f2.stat().st_size,
                }
            )

        write_sign_record(
            conn,
            sign_meta=dict(sign_meta),
            resolved=resolved,
            config=config,
            estimate=estimate,
            crop_x=crop_x,
            run_id=run_id,
            frames=frame_records,
            slice_480_dims=master_dims,
            slice_240_dims=model_dims,
            slice_dims_verified=True,
        )

        provenance = {
            "id": sign_id,
            "entry_id": entry_id,
            "lemma": str(sign_meta.get("Lemma", entry_id)).strip(),
            "source_url": resolved.source_url,
            "source_sha256": resolved.sha256,
            "source_bytes": resolved.source_bytes,
            "resolver": resolved.resolver,
            "run_id": run_id,
            "config_sha256": config.config_sha256,
            "config_source_sha256": config.config_source_sha256,
            "provenance": {
                "source_resolution": [resolved.width, resolved.height],
                "source_fps": resolved.fps,
                "frame0_centerline_x": estimate.center_x,
                "crop_box": {
                    "x": crop_x,
                    "y": 0,
                    "w": master_size,
                    "h": master_size,
                    "interpolation": "none (direct integer crop; WebP encoding is lossy)",
                },
                "model_tensor": {
                    "w": model_size,
                    "h": model_size,
                    "downsample_factor": float(config.master_slice_size / config.model_tensor_size),
                    "filter": f"{config.decimation_factor}x{config.decimation_factor} area-average (zero phase shift)",
                },
                "centerline": estimate.to_dict(),
                "slices": {
                    "master_dims": list(master_dims),
                    "model_dims": list(model_dims),
                    "dims_verified": True,
                },
            },
            "timing_ms": {
                "onset_ms": sign_meta.get("SignOnset(ms)"),
                "offset_ms": sign_meta.get("SignOffset(ms)"),
                "duration_ms": sign_meta.get("SignDuration(ms)"),
            },
            "frame_count": len(frame_records),
            "witnessed_at": utc_now(),
        }
        (s_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

        return SignResult(
            status="processed",
            entry_id=entry_id,
            sign_id=sign_id,
            frame_count=len(frame_records),
            estimate=estimate,
        )

    if claims is not None:
        with claims.claim(entry_id):
            return _run()
    return _run()


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


def run_batch(
    signs: Sequence[Mapping[str, Any]],
    *,
    out_dir: str | Path,
    db_path: str | Path,
    config: PipelineConfig,
    resolver: VideoResolver,
    resolver_name: str | None = None,
    run_id: str | None = None,
    sample_limit: int | None = None,
    workspace: str | Path | None = None,
    workers: int = 1,
    ffmpeg_bin: str = "ffmpeg",
    command: str = "",
) -> BatchSummary:
    """Process a bounded (or full) list of signs and record one witness run."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    signs = [dict(s) for s in signs]
    out_dir = Path(out_dir)
    workspace = Path(workspace) if workspace is not None else out_dir.parent
    init_witness_db(db_path)
    main_conn = connect(db_path)
    try:
        run_id = start_run(
            main_conn,
            resolver=resolver_name or getattr(resolver, "name", type(resolver).__name__),
            config_sha256=config.config_sha256,
            config_source_sha256=config.config_source_sha256,
            config_path=config.config_path,
            sample_limit=sample_limit,
            workspace=str(workspace),
            command=command,
            ffmpeg_bin=ffmpeg_bin,
            run_id=run_id,
        )
    finally:
        main_conn.close()

    claims = InFlightClaims()
    summary = BatchSummary(run_id=run_id, sample_size=len(signs))

    def _work(sign_meta: Mapping[str, Any]) -> tuple[str, SignResult | None, dict[str, str] | None]:
        conn = connect(db_path)
        entry_id = str(sign_meta.get("EntryID", "")).strip().lower() or None
        try:
            result = process_sign(
                sign_meta,
                out_dir,
                conn,
                config,
                resolver,
                run_id=run_id,
                ffmpeg_bin=ffmpeg_bin,
                claims=claims,
            )
            return "ok", result, None
        except Exception as exc:
            stage = exc.stage if isinstance(exc, ProcessingError) else "internal"
            message = exc.message if isinstance(exc, ProcessingError) else f"{type(exc).__name__}: {exc}"
            try:
                conn.rollback()
                record_failure(conn, run_id=run_id, entry_id=entry_id, stage=stage, error=message)
            except Exception as record_exc:  # pragma: no cover - best effort
                message = f"{message} (failure record failed: {record_exc})"
            return "failed", None, {"entry_id": entry_id or "", "stage": stage, "error": message}
        finally:
            conn.close()

    if workers == 1:
        outcomes = [_work(meta) for meta in signs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_work, meta) for meta in signs]
            outcomes = [future.result() for future in as_completed(futures)]

    for kind, result, failure in outcomes:
        if kind == "ok" and result is not None:
            summary.results.append(result)
            if result.status == "skipped":
                summary.skipped_count += 1
            else:
                summary.processed_count += 1
                if result.estimate is not None and result.estimate.uncertain:
                    summary.uncertain_count += 1
        elif failure is not None:
            summary.failures.append(failure)
            summary.failed_count += 1

    finish_conn = connect(db_path)
    try:
        status = "completed_with_failures" if summary.failed_count else "completed"
        finish_run(
            finish_conn,
            run_id,
            status=status,
            sample_size=summary.sample_size,
            processed_count=summary.processed_count,
            skipped_count=summary.skipped_count,
            failed_count=summary.failed_count,
            uncertain_count=summary.uncertain_count,
        )
    finally:
        finish_conn.close()
    return summary
