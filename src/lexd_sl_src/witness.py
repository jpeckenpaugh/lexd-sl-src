"""SQLite witness: additive schema, run metadata, failures and resume keying.

The original ``signs``/``frames``/``corpora``/``signers``/``audit_meta`` tables
are kept. New columns and the ``runs``/``failures`` tables are added
additively so witness databases created by the 500-sign notebook still open.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .resolver import effective_ffmpeg_bin, sha256_file

LANG = "asl"
CORPUS = "asl-lex-2.0"
SIGNER = "signer_01"

CORPUS_NAME = "ASL-LEX 2.0: A Lexical Database for American Sign Language"
CORPUS_URL = "https://asl-lex.org/"
CORPUS_LICENSE = "CC-BY-NC-SA 4.0"
CORPUS_CITATION = "Sehyr et al. (2021). ASL-LEX 2.0. OSF Project: osf.io/zpha4/"

# Additive sign columns. Values are SQL type/default fragments for ALTER TABLE.
SIGN_EXTRA_COLUMNS: dict[str, str] = {
    "clip_480_sha256": "TEXT",
    "clip_480_bytes": "INTEGER",
    "clip_240_sha256": "TEXT",
    "clip_240_bytes": "INTEGER",
    "source_bytes": "INTEGER",
    "resolver": "TEXT",
    "run_id": "TEXT",
    "config_sha256": "TEXT",
    "config_source_sha256": "TEXT",
    "center_x": "REAL",
    "center_uncertain": "INTEGER",
    "center_reason": "TEXT",
    "center_reasons": "TEXT",
    "center_fallback": "INTEGER",
    "center_row_count": "INTEGER",
    "center_sampled_rows": "INTEGER",
    "center_midpoint_spread": "REAL",
    "dark_pixel_ratio": "REAL",
    "raw_crop_x": "INTEGER",
    "clamp_shift_px": "INTEGER",
    "slice_480_width": "INTEGER",
    "slice_480_height": "INTEGER",
    "slice_240_width": "INTEGER",
    "slice_240_height": "INTEGER",
    "slice_dims_verified": "INTEGER",
    "processed_at": "TEXT",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sign_id_for(entry_id: str, *, lang: str = LANG, corpus: str = CORPUS, signer: str = SIGNER) -> str:
    return f"{lang}:{corpus}:{signer}:{entry_id.strip().lower()}"


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _columns(cur: sqlite3.Cursor, table: str) -> set[str]:
    cur.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cur.fetchall()}


def _ensure_columns(cur: sqlite3.Cursor, table: str, defs: dict[str, str]) -> list[str]:
    existing = _columns(cur, table)
    added = []
    for name, decl in defs.items():
        if name not in existing:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
            added.append(name)
    return added


def init_witness_db(db_path: str | Path) -> None:
    """Create the witness schema or additively migrate an older witness."""
    conn = connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS corpora (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                upstream_url TEXT NOT NULL,
                license TEXT NOT NULL,
                citation TEXT
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS signers (
                id TEXT PRIMARY KEY,
                corpus_id TEXT REFERENCES corpora(id),
                stationary_camera BOOLEAN DEFAULT 1
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS signs (
                id TEXT PRIMARY KEY,
                lang TEXT NOT NULL,
                corpus_id TEXT REFERENCES corpora(id),
                signer_id TEXT REFERENCES signers(id),
                lemma TEXT NOT NULL,
                entry_id TEXT NOT NULL,
                source_url TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                fps REAL,
                duration_ms INTEGER,
                onset_ms INTEGER,
                offset_ms INTEGER,
                crop_x INTEGER,
                crop_y INTEGER,
                crop_w INTEGER,
                crop_h INTEGER,
                frame_count INTEGER
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS frames (
                sign_id TEXT REFERENCES signs(id),
                frame_idx INTEGER NOT NULL,
                t_ms INTEGER,
                sha256_480 TEXT,
                sha256_240 TEXT,
                size_480_bytes INTEGER,
                size_240_bytes INTEGER,
                PRIMARY KEY (sign_id, frame_idx)
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                command TEXT,
                resolver TEXT,
                sample_limit INTEGER,
                sample_size INTEGER,
                processed_count INTEGER DEFAULT 0,
                skipped_count INTEGER DEFAULT 0,
                failed_count INTEGER DEFAULT 0,
                uncertain_count INTEGER DEFAULT 0,
                config_path TEXT,
                config_sha256 TEXT,
                config_source_sha256 TEXT,
                script_sha256 TEXT,
                ffmpeg_version TEXT,
                ffmpeg_sha256 TEXT,
                python_version TEXT,
                package_version TEXT,
                workspace TEXT,
                host TEXT
            )"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS failures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                entry_id TEXT,
                stage TEXT NOT NULL,
                error TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            )"""
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_failures_run ON failures(run_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_frames_sign ON frames(sign_id)")
        _ensure_columns(cur, "signs", SIGN_EXTRA_COLUMNS)

        cur.execute(
            "INSERT OR IGNORE INTO corpora (id, name, upstream_url, license, citation) VALUES (?, ?, ?, ?, ?)",
            (CORPUS, CORPUS_NAME, CORPUS_URL, CORPUS_LICENSE, CORPUS_CITATION),
        )
        cur.execute(
            "INSERT OR IGNORE INTO signers (id, corpus_id, stationary_camera) VALUES (?, ?, ?)",
            (SIGNER, CORPUS, 1),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Run and failure metadata
# ---------------------------------------------------------------------------


def code_fingerprint() -> str:
    """SHA-256 over this package's Python sources (the pipeline script hash)."""
    package_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(package_dir.rglob("*.py")):
        rel = path.relative_to(package_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def ffmpeg_metadata(ffmpeg_bin: str = "ffmpeg") -> dict[str, str | None]:
    resolved = effective_ffmpeg_bin(ffmpeg_bin)
    exe = shutil.which(resolved) or (resolved if Path(resolved).is_file() else None)
    if exe is None:
        return {"path": None, "version": None, "sha256": None}
    version = None
    try:
        proc = subprocess.run([exe, "-version"], capture_output=True, timeout=15)
        if proc.returncode == 0:
            version = proc.stdout.decode("utf-8", errors="replace").splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        version = None
    try:
        digest = sha256_file(exe)
    except OSError:
        digest = None
    return {"path": exe, "version": version, "sha256": digest}


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    resolver: str
    config_sha256: str
    config_source_sha256: str
    config_path: str
    command: str


def start_run(
    conn: sqlite3.Connection,
    *,
    resolver: str,
    config_sha256: str,
    config_source_sha256: str,
    config_path: str,
    sample_limit: int | None,
    workspace: str,
    command: str = "",
    ffmpeg_bin: str = "ffmpeg",
    run_id: str | None = None,
    package_version: str | None = None,
) -> str:
    run_id = run_id or new_run_id()
    ffmeta = ffmpeg_metadata(ffmpeg_bin)
    from . import __version__

    conn.execute(
        """
        INSERT INTO runs (
            run_id, started_at, status, command, resolver, sample_limit,
            config_path, config_sha256, config_source_sha256, script_sha256,
            ffmpeg_version, ffmpeg_sha256, python_version, package_version,
            workspace, host
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            utc_now(),
            "running",
            command,
            resolver,
            sample_limit,
            config_path,
            config_sha256,
            config_source_sha256,
            code_fingerprint(),
            ffmeta["version"],
            ffmeta["sha256"],
            sys.version.split()[0],
            package_version or __version__,
            workspace,
            sys.platform,
        ),
    )
    conn.commit()
    return run_id


def finish_run(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    status: str,
    sample_size: int | None = None,
    processed_count: int = 0,
    skipped_count: int = 0,
    failed_count: int = 0,
    uncertain_count: int = 0,
) -> None:
    conn.execute(
        """
        UPDATE runs
           SET finished_at = ?, status = ?, sample_size = ?,
               processed_count = ?, skipped_count = ?, failed_count = ?,
               uncertain_count = ?
         WHERE run_id = ?
        """,
        (
            utc_now(),
            status,
            sample_size,
            processed_count,
            skipped_count,
            failed_count,
            uncertain_count,
            run_id,
        ),
    )
    conn.commit()


def record_failure(
    conn: sqlite3.Connection, *, run_id: str | None, entry_id: str | None, stage: str, error: str
) -> None:
    conn.execute(
        "INSERT INTO failures (run_id, entry_id, stage, error, occurred_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, entry_id, stage, error, utc_now()),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Sign / frame persistence
# ---------------------------------------------------------------------------


def existing_sign_state(conn: sqlite3.Connection, sign_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT source_sha256, config_sha256, frame_count FROM signs WHERE id = ?", (sign_id,)
    ).fetchone()
    return dict(row) if row is not None else None


def is_resumable(state: dict[str, Any] | None, *, source_sha256: str, config_sha256: str) -> bool:
    """Skip only when the same source bytes and same pipeline config were witnessed."""
    if not state:
        return False
    if not state.get("frame_count") or int(state["frame_count"]) <= 0:
        return False
    return state.get("source_sha256") == source_sha256 and state.get("config_sha256") == config_sha256


def delete_stale_frame_rows(cur: sqlite3.Cursor, sign_id: str, frame_count: int) -> int:
    cur.execute("DELETE FROM frames WHERE sign_id = ? AND frame_idx > ?", (sign_id, frame_count))
    return cur.rowcount


def write_sign_record(
    conn: sqlite3.Connection,
    *,
    sign_meta: dict[str, Any],
    resolved: Any,
    config: Any,
    estimate: Any,
    crop_x: int,
    run_id: str | None,
    frames: list[dict[str, Any]],
    slice_480_dims: tuple[int, int],
    slice_240_dims: tuple[int, int],
    slice_dims_verified: bool,
) -> str:
    """Atomically upsert one sign and replace its complete frame witness.

    Stale frame rows beyond the new frame count are deleted, so re-processing a
    shorter clip can never leave duplicate or orphaned witness rows.
    """
    entry_id = str(sign_meta.get("EntryID", "")).strip().lower()
    lemma = str(sign_meta.get("Lemma", entry_id)).strip() or entry_id
    sign_id = sign_id_for(entry_id)
    num_frames = len(frames)

    onset_ms = sign_meta.get("SignOnset(ms)")
    offset_ms = sign_meta.get("SignOffset(ms)")
    duration_ms = sign_meta.get("SignDuration(ms)")

    values = {
        "id": sign_id,
        "lang": LANG,
        "corpus_id": CORPUS,
        "signer_id": SIGNER,
        "lemma": lemma,
        "entry_id": entry_id,
        "source_url": resolved.source_url,
        "source_sha256": resolved.sha256,
        "width": resolved.width,
        "height": resolved.height,
        "fps": resolved.fps,
        "duration_ms": duration_ms,
        "onset_ms": onset_ms,
        "offset_ms": offset_ms,
        "crop_x": crop_x,
        "crop_y": 0,
        "crop_w": config.master_slice_size,
        "crop_h": config.master_slice_size,
        "frame_count": num_frames,
        "clip_480_sha256": None,
        "clip_480_bytes": None,
        "clip_240_sha256": None,
        "clip_240_bytes": None,
        "source_bytes": resolved.source_bytes,
        "resolver": resolved.resolver,
        "run_id": run_id,
        "config_sha256": config.config_sha256,
        "config_source_sha256": config.config_source_sha256,
        "center_x": estimate.center_x,
        "center_uncertain": int(estimate.uncertain),
        "center_reason": estimate.reason,
        "center_reasons": json.dumps(list(estimate.reasons)),
        "center_fallback": int(estimate.fallback_used),
        "center_row_count": estimate.row_count,
        "center_sampled_rows": estimate.sampled_row_count,
        "center_midpoint_spread": estimate.midpoint_spread,
        "dark_pixel_ratio": estimate.dark_pixel_ratio,
        "raw_crop_x": estimate.raw_crop_x,
        "clamp_shift_px": estimate.clamp_shift_px,
        "slice_480_width": slice_480_dims[0],
        "slice_480_height": slice_480_dims[1],
        "slice_240_width": slice_240_dims[0],
        "slice_240_height": slice_240_dims[1],
        "slice_dims_verified": int(slice_dims_verified),
        "processed_at": utc_now(),
    }
    cols = list(values)
    placeholders = ", ".join("?" for _ in cols)
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "id")
    conn.execute(
        f"INSERT INTO signs ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(id) DO UPDATE SET {updates}",
        [values[c] for c in cols],
    )
    conn.execute("DELETE FROM frames WHERE sign_id = ?", (sign_id,))
    if frames:
        conn.executemany(
            """
            INSERT INTO frames (
                sign_id, frame_idx, t_ms, sha256_480, sha256_240, size_480_bytes, size_240_bytes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    sign_id,
                    f["frame_idx"],
                    f["t_ms"],
                    f["sha256_480"],
                    f["sha256_240"],
                    f["size_480_bytes"],
                    f["size_240_bytes"],
                )
                for f in frames
            ],
        )
    conn.commit()
    return sign_id
