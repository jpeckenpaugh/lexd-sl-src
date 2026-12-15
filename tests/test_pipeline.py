"""Pipeline, witness, resume and idempotency tests.

Pure tests (WebP header parsing, selection, claims, witness migration) run
without ffmpeg. FFmpeg-backed tests are marked with a clear skip reason when
ffmpeg is unavailable.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from lexd_sl_src.config import PipelineConfig, load_config
from lexd_sl_src.pipeline import (
    InFlightClaims,
    index_props,
    run_batch,
    select_signs_desc,
    webp_dimensions,
    webp_dimensions_file,
)
from lexd_sl_src.resolver import (
    LocalClip,
    LocalResolver,
    SyntheticClip,
    SyntheticResolver,
    ffmpeg_available,
    sha256_file,
)
from lexd_sl_src.witness import (
    connect,
    delete_stale_frame_rows,
    init_witness_db,
    is_resumable,
    sign_id_for,
)

ROOT = Path(__file__).resolve().parent.parent
requires_ffmpeg = pytest.mark.skipif(
    not ffmpeg_available(), reason="ffmpeg not installed; skipping ffmpeg-backed pipeline test"
)


@pytest.fixture()
def config() -> PipelineConfig:
    return load_config(ROOT / "config" / "default.toml")


def _synthetic_meta(entry_id: str) -> dict:
    return {"EntryID": entry_id, "Lemma": entry_id, "VimeoVideo": None}


# ---------------------------------------------------------------------------
# Pure tests
# ---------------------------------------------------------------------------


def test_webp_dimensions_parser_headers() -> None:
    # Minimal VP8 lossy header: 640x480.
    vp8 = bytearray(30)
    vp8[0:4] = b"RIFF"
    vp8[8:12] = b"WEBP"
    vp8[12:16] = b"VP8 "
    vp8[23:26] = b"\x9d\x01\x2a"
    vp8[26:28] = (640).to_bytes(2, "little")
    vp8[28:30] = (480).to_bytes(2, "little")
    assert webp_dimensions(bytes(vp8)) == (640, 480)

    # VP8L lossless header: 240x240.
    vp8l = bytearray(30)
    vp8l[0:4] = b"RIFF"
    vp8l[8:12] = b"WEBP"
    vp8l[12:16] = b"VP8L"
    vp8l[20] = 0x2F
    bits = (240 - 1) | ((240 - 1) << 14)
    vp8l[21:25] = bits.to_bytes(4, "little")
    assert webp_dimensions(bytes(vp8l)) == (240, 240)

    # VP8X extended header.
    vp8x = bytearray(30)
    vp8x[0:4] = b"RIFF"
    vp8x[8:12] = b"WEBP"
    vp8x[12:16] = b"VP8X"
    vp8x[24:27] = (479).to_bytes(3, "little")
    vp8x[27:30] = (479).to_bytes(3, "little")
    assert webp_dimensions(bytes(vp8x)) == (480, 480)

    with pytest.raises(ValueError):
        webp_dimensions(b"not a webp")
    with pytest.raises(ValueError):
        webp_dimensions(b"RIFF" + b"\x00" * 4 + b"WEBP" + b"XXXX" + b"\x00" * 14)


def test_select_signs_is_deterministic_and_bounded() -> None:
    props = [
        {"EntryID": "you", "Lemma": "you"},
        {"EntryID": "zoo", "Lemma": "zoo"},
        {"EntryID": "me", "Lemma": "me"},
        {"EntryID": "no_lemma"},
    ]
    assert [p["EntryID"] for p in select_signs_desc(props)] == ["zoo", "you", "no_lemma", "me"]
    assert [p["EntryID"] for p in select_signs_desc(props, limit=2)] == ["zoo", "you"]
    assert select_signs_desc(props, limit=0) == []
    indexed = index_props(props)
    assert indexed["you"]["Lemma"] == "you"
    with pytest.raises(ValueError):
        select_signs_desc(props, limit=-1)


def test_resume_key_requires_source_and_config_match() -> None:
    state = {"source_sha256": "abc", "config_sha256": "cfg", "frame_count": 4}
    assert is_resumable(state, source_sha256="abc", config_sha256="cfg") is True
    assert is_resumable(state, source_sha256="other", config_sha256="cfg") is False
    assert is_resumable(state, source_sha256="abc", config_sha256="other") is False
    assert is_resumable({**state, "frame_count": 0}, source_sha256="abc", config_sha256="cfg") is False
    assert is_resumable(None, source_sha256="abc", config_sha256="cfg") is False


def test_in_flight_claims_are_exclusive() -> None:
    import threading

    claims = InFlightClaims()
    entered: list[str] = []
    release = threading.Event()
    started = threading.Event()

    def first() -> None:
        with claims.claim("you"):
            entered.append("first-enter")
            started.set()
            release.wait(timeout=5)
            entered.append("first-exit")

    def second() -> None:
        with claims.claim("you"):
            entered.append("second-enter")

    t1 = threading.Thread(target=first)
    t1.start()
    assert started.wait(timeout=5)
    t2 = threading.Thread(target=second)
    t2.start()
    # The second thread must block while the first holds the claim.
    import time

    time.sleep(0.05)
    assert entered == ["first-enter"]
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert entered == ["first-enter", "first-exit", "second-enter"]
    assert claims.active() == set()


def test_witness_migrates_original_500_schema_additively(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE corpora (id TEXT PRIMARY KEY, name TEXT NOT NULL, upstream_url TEXT NOT NULL, license TEXT NOT NULL, citation TEXT);
        CREATE TABLE signers (id TEXT PRIMARY KEY, corpus_id TEXT REFERENCES corpora(id), stationary_camera BOOLEAN DEFAULT 1);
        CREATE TABLE signs (
            id TEXT PRIMARY KEY, lang TEXT NOT NULL, corpus_id TEXT REFERENCES corpora(id), signer_id TEXT REFERENCES signers(id),
            lemma TEXT NOT NULL, entry_id TEXT NOT NULL, source_url TEXT NOT NULL, source_sha256 TEXT NOT NULL,
            width INTEGER, height INTEGER, fps REAL, duration_ms INTEGER, onset_ms INTEGER, offset_ms INTEGER,
            crop_x INTEGER, crop_y INTEGER, crop_w INTEGER, crop_h INTEGER, frame_count INTEGER
        );
        CREATE TABLE frames (
            sign_id TEXT REFERENCES signs(id), frame_idx INTEGER NOT NULL, t_ms INTEGER,
            sha256_480 TEXT, sha256_240 TEXT, size_480_bytes INTEGER, size_240_bytes INTEGER,
            PRIMARY KEY (sign_id, frame_idx)
        );
        CREATE TABLE audit_meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO signs (id, lang, corpus_id, signer_id, lemma, entry_id, source_url, source_sha256, frame_count)
        VALUES ('asl:asl-lex-2.0:signer_01:zoom_off', 'asl', 'asl-lex-2.0', 'signer_01', 'zoom_off', 'zoom_off', 'https://vimeo.example/1', 'deadbeef', 3);
        INSERT INTO frames (sign_id, frame_idx, t_ms, sha256_480, sha256_240) VALUES ('asl:asl-lex-2.0:signer_01:zoom_off', 1, 0, 'h4', 'h2');
        """
    )
    conn.commit()
    conn.close()

    init_witness_db(db)
    conn = connect(db)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(signs)")}
        assert {"center_x", "center_uncertain", "center_reason", "config_sha256", "slice_480_width", "config_source_sha256"} <= cols
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"runs", "failures", "signs", "frames", "corpora", "signers", "audit_meta"} <= tables
        old = conn.execute("SELECT entry_id, frame_count, source_sha256 FROM signs WHERE entry_id='zoom_off'").fetchone()
        assert (old["frame_count"], old["source_sha256"]) == (3, "deadbeef")
        assert conn.execute("SELECT count(*) FROM frames").fetchone()[0] == 1
    finally:
        conn.close()
    # Idempotent re-init.
    init_witness_db(db)


def test_unique_constraints_and_stale_frame_delete(tmp_path: Path) -> None:
    db = tmp_path / "witness.sqlite"
    init_witness_db(db)
    conn = connect(db)
    try:
        conn.execute(
            "INSERT INTO signs (id, lang, corpus_id, signer_id, lemma, entry_id, source_url, source_sha256) "
            "VALUES ('s', 'asl', 'asl-lex-2.0', 'signer_01', 'l', 'e', 'u', 'h')"
        )
        conn.executemany(
            "INSERT INTO frames (sign_id, frame_idx, sha256_480, sha256_240) VALUES ('s', ?, 'a', 'b')",
            [(1,), (2,), (3,), (4,)],
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO signs (id, lang, corpus_id, signer_id, lemma, entry_id, source_url, source_sha256) "
                         "VALUES ('s', 'asl', 'asl-lex-2.0', 'signer_01', 'l', 'e', 'u', 'h')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO frames (sign_id, frame_idx) VALUES ('s', 2)")
        removed = delete_stale_frame_rows(conn.cursor(), "s", 2)
        assert removed == 2
        assert [r[0] for r in conn.execute("SELECT frame_idx FROM frames WHERE sign_id='s' ORDER BY frame_idx")] == [1, 2]
        conn.rollback()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# FFmpeg-backed pipeline tests
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_bounded_run_records_geometry_slices_hashes_and_dimensions(tmp_path: Path, config: PipelineConfig) -> None:
    clips = [
        SyntheticClip("synth_640", 640, 480, center_x=320, frames=4),
        SyntheticClip("synth_720", 720, 480, center_x=300, frames=4),
        SyntheticClip("synth_bright", 640, 480, center_x=320, frames=4, clothing=(225, 225, 225), background=(175, 175, 175)),
    ]
    resolver = SyntheticResolver(clips)
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    summary = run_batch(
        [_synthetic_meta(c.entry_id) for c in clips],
        out_dir=out_dir,
        db_path=db,
        config=config,
        resolver=resolver,
        resolver_name="synthetic",
        sample_limit=3,
        workspace=workspace,
        command="pytest bounded sample",
    )
    assert (summary.sample_size, summary.processed_count, summary.skipped_count, summary.failed_count) == (3, 3, 0, 0)
    assert summary.uncertain_count == 1

    conn = connect(db)
    try:
        signs = {row["entry_id"]: row for row in conn.execute("SELECT * FROM signs")}
        assert set(signs) == {"synth_640", "synth_720", "synth_bright"}
        first = signs["synth_640"]
        assert (first["width"], first["height"]) == (640, 480)
        assert first["crop_x"] == 80 and first["crop_w"] == 480 and first["crop_h"] == 480
        assert first["center_x"] == pytest.approx(320.0, abs=0.5)
        assert first["center_uncertain"] == 0 and first["center_reason"] is None
        assert first["center_fallback"] == 0
        assert first["slice_480_width"] == 480 and first["slice_480_height"] == 480
        assert first["slice_240_width"] == 240 and first["slice_240_height"] == 240
        assert first["slice_dims_verified"] == 1
        assert first["config_sha256"] == config.config_sha256
        assert first["config_source_sha256"] == config.config_source_sha256
        assert first["source_sha256"] == sha256_file(workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01" / "synth_640" / "synth_640.mp4")
        assert first["frame_count"] >= 1
        assert first["resolver"] == "synthetic"

        second = signs["synth_720"]
        assert second["crop_x"] == 60 and second["crop_w"] == 480
        assert second["center_uncertain"] == 0

        bright = signs["synth_bright"]
        assert bright["center_uncertain"] == 1
        assert bright["center_reason"] == "no_dark_rows"
        assert bright["center_fallback"] == 1
        assert bright["center_row_count"] == 0
        assert bright["crop_x"] == 80  # explicit width/2 fallback, now flagged

        # Frame rows: hashes/sizes must match the emitted files and dimensions.
        for entry_id, row in signs.items():
            frames = conn.execute(
                "SELECT * FROM frames WHERE sign_id = ? ORDER BY frame_idx", (row["id"],)
            ).fetchall()
            assert len(frames) == row["frame_count"]
            sign_dir = out_dir / entry_id
            for frame in frames:
                f480 = sign_dir / "master_480x480" / f"frame_{frame['frame_idx']:04d}.webp"
                f240 = sign_dir / "model_240x240" / f"frame_{frame['frame_idx']:04d}.webp"
                assert f480.is_file() and f240.is_file()
                assert frame["sha256_480"] == sha256_file(f480)
                assert frame["sha256_240"] == sha256_file(f240)
                assert frame["size_480_bytes"] == f480.stat().st_size
                assert frame["size_240_bytes"] == f240.stat().st_size
                assert webp_dimensions_file(f480) == (480, 480)
                assert webp_dimensions_file(f240) == (240, 240)
                assert frame["t_ms"] == int(round((frame["frame_idx"] - 1) * (1000.0 / config.output_fps)))
            manifest = json.loads((sign_dir / "provenance.json").read_text(encoding="utf-8"))
            assert manifest["config_sha256"] == config.config_sha256
            assert manifest["provenance"]["centerline"]["center_x"] == row["center_x"]
            assert manifest["provenance"]["slices"]["dims_verified"] is True
            assert manifest["frame_count"] == row["frame_count"]

        runs = conn.execute("SELECT * FROM runs").fetchall()
        assert len(runs) == 1
        run = runs[0]
        assert run["run_id"] == summary.run_id
        assert run["status"] == "completed"
        assert run["resolver"] == "synthetic"
        assert run["sample_limit"] == 3 and run["sample_size"] == 3
        assert (run["processed_count"], run["skipped_count"], run["failed_count"], run["uncertain_count"]) == (3, 0, 0, 1)
        assert run["config_sha256"] == config.config_sha256
        assert run["config_source_sha256"] == config.config_source_sha256
        assert run["script_sha256"] and len(run["script_sha256"]) == 64
        assert run["ffmpeg_version"] and run["ffmpeg_version"].startswith("ffmpeg")
        assert run["ffmpeg_sha256"] and len(run["ffmpeg_sha256"]) == 64
        assert run["finished_at"] and run["started_at"]
        assert conn.execute("SELECT count(*) FROM failures").fetchone()[0] == 0
    finally:
        conn.close()


@requires_ffmpeg
def test_resume_twice_produces_no_duplicate_records(tmp_path: Path, config: PipelineConfig) -> None:
    clips = [SyntheticClip("synth_a", 640, 480, center_x=300, frames=4), SyntheticClip("synth_b", 720, 480, center_x=360, frames=4)]
    resolver = SyntheticResolver(clips)
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    meta = [_synthetic_meta(c.entry_id) for c in clips]
    kwargs = dict(out_dir=out_dir, db_path=db, config=config, resolver=resolver, resolver_name="synthetic", sample_limit=2, workspace=workspace)

    first = run_batch(meta, **kwargs)
    assert (first.processed_count, first.skipped_count, first.failed_count) == (2, 0, 0)

    conn = connect(db)
    try:
        before = conn.execute("SELECT id, source_sha256, config_sha256, frame_count, crop_x FROM signs ORDER BY id").fetchall()
        frames_before = conn.execute("SELECT sign_id, frame_idx, sha256_480, sha256_240 FROM frames ORDER BY sign_id, frame_idx").fetchall()
    finally:
        conn.close()

    second = run_batch(meta, **kwargs)
    assert (second.processed_count, second.skipped_count, second.failed_count) == (0, 2, 0)
    assert second.run_id != first.run_id

    conn = connect(db)
    try:
        after = conn.execute("SELECT id, source_sha256, config_sha256, frame_count, crop_x FROM signs ORDER BY id").fetchall()
        frames_after = conn.execute("SELECT sign_id, frame_idx, sha256_480, sha256_240 FROM frames ORDER BY sign_id, frame_idx").fetchall()
        assert [tuple(r) for r in before] == [tuple(r) for r in after]
        assert [tuple(r) for r in frames_before] == [tuple(r) for r in frames_after]
        assert len(after) == 2
        assert conn.execute("SELECT count(DISTINCT id) FROM signs").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM frames").fetchone()[0] == conn.execute(
            "SELECT count(*) FROM (SELECT DISTINCT sign_id, frame_idx FROM frames)"
        ).fetchone()[0]
        assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 2
        run2 = conn.execute(
            "SELECT processed_count, skipped_count, status FROM runs WHERE run_id = ?", (second.run_id,)
        ).fetchone()
        assert (run2["processed_count"], run2["skipped_count"], run2["status"]) == (0, 2, "completed")
    finally:
        conn.close()


@requires_ffmpeg
def test_changed_source_reprocesses_replaces_frames_and_removes_stale_files(tmp_path: Path, config: PipelineConfig) -> None:
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    meta = [_synthetic_meta("synth_x")]

    long_clip = SyntheticClip("synth_x", 640, 480, center_x=320, frames=6)
    first = run_batch(meta, out_dir=out_dir, db_path=db, config=config, resolver=SyntheticResolver([long_clip]), workspace=workspace)
    assert (first.processed_count, first.skipped_count) == (1, 0)
    conn = connect(db)
    try:
        old = conn.execute("SELECT source_sha256, frame_count, crop_x FROM signs").fetchone()
        old_frames = [r[0] for r in conn.execute("SELECT frame_idx FROM frames ORDER BY frame_idx")]
    finally:
        conn.close()
    assert old_frames == list(range(1, old["frame_count"] + 1))

    # Plant a stale higher-index frame file and a stale higher-index witness row.
    stale_file = out_dir / "synth_x" / "master_480x480" / "frame_9999.webp"
    stale_file.write_bytes((out_dir / "synth_x" / "master_480x480" / "frame_0001.webp").read_bytes())
    conn = connect(db)
    try:
        conn.execute("INSERT INTO frames (sign_id, frame_idx, sha256_480, sha256_240) VALUES (?, 9999, 'old', 'old')",
                     (sign_id_for("synth_x"),))
        conn.commit()
    finally:
        conn.close()

    short_clip = SyntheticClip("synth_x", 640, 480, center_x=360, frames=2)
    second = run_batch(meta, out_dir=out_dir, db_path=db, config=config, resolver=SyntheticResolver([short_clip]), workspace=workspace)
    assert (second.processed_count, second.skipped_count, second.failed_count) == (1, 0, 0)
    assert not stale_file.exists()
    conn = connect(db)
    try:
        new = conn.execute("SELECT source_sha256, frame_count, crop_x, center_x FROM signs").fetchone()
        assert new["source_sha256"] != old["source_sha256"]
        assert new["frame_count"] < old["frame_count"]
        assert new["crop_x"] == 120
        assert new["center_x"] == pytest.approx(360.0, abs=0.5)
        idxs = [r[0] for r in conn.execute("SELECT frame_idx FROM frames ORDER BY frame_idx")]
        assert idxs == list(range(1, new["frame_count"] + 1))
        assert conn.execute("SELECT count(*) FROM signs").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM frames").fetchone()[0] == new["frame_count"]
        manifest = json.loads((out_dir / "synth_x" / "provenance.json").read_text(encoding="utf-8"))
        assert manifest["frame_count"] == new["frame_count"]
        assert manifest["source_sha256"] == new["source_sha256"]
    finally:
        conn.close()


@requires_ffmpeg
def test_changed_config_reprocesses_same_source_without_duplicates(tmp_path: Path, config: PipelineConfig) -> None:
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    meta = [_synthetic_meta("synth_cfg")]
    resolver = SyntheticResolver([SyntheticClip("synth_cfg", 640, 480, center_x=320, frames=4)])
    first = run_batch(meta, out_dir=out_dir, db_path=db, config=config, resolver=resolver, workspace=workspace)
    assert first.processed_count == 1

    base = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    alt_path = tmp_path / "alt.toml"
    alt_path.write_text(base.replace("output_fps = 30", "output_fps = 24"), encoding="utf-8")
    alt = load_config(alt_path)
    assert alt.config_sha256 != config.config_sha256

    second = run_batch(meta, out_dir=out_dir, db_path=db, config=alt, resolver=resolver, workspace=workspace)
    assert (second.processed_count, second.skipped_count, second.failed_count) == (1, 0, 0)
    conn = connect(db)
    try:
        row = conn.execute("SELECT source_sha256, config_sha256, frame_count, crop_x FROM signs").fetchone()
        assert row["config_sha256"] == alt.config_sha256
        assert row["crop_x"] == 80
        idxs = [r[0] for r in conn.execute("SELECT frame_idx FROM frames ORDER BY frame_idx")]
        assert idxs == list(range(1, row["frame_count"] + 1))
        assert conn.execute("SELECT count(*) FROM signs").fetchone()[0] == 1
        # t_ms uses the new output_fps from config (24), not a hard-coded 30.
        t_values = [r[0] for r in conn.execute("SELECT t_ms FROM frames ORDER BY frame_idx")]
        assert t_values == [int(round((i - 1) * (1000.0 / 24))) for i in range(1, row["frame_count"] + 1)]
    finally:
        conn.close()


@requires_ffmpeg
def test_unsupported_dimensions_and_resolver_failure_are_witnessed(tmp_path: Path, config: PipelineConfig) -> None:
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    clips = [
        SyntheticClip("good", 640, 480, center_x=320, frames=2),
        SyntheticClip("too_small", 320, 480, center_x=160, frames=2),
    ]
    summary = run_batch(
        [_synthetic_meta("good"), _synthetic_meta("too_small"), _synthetic_meta("missing_entry")],
        out_dir=out_dir,
        db_path=db,
        config=config,
        resolver=SyntheticResolver(clips),
        workspace=workspace,
        sample_limit=3,
    )
    assert (summary.processed_count, summary.skipped_count, summary.failed_count) == (1, 0, 2)
    assert {f["stage"] for f in summary.failures} == {"geometry", "resolve"}
    conn = connect(db)
    try:
        assert conn.execute("SELECT count(*) FROM signs").fetchone()[0] == 1
        failures = conn.execute("SELECT entry_id, stage, error, run_id FROM failures ORDER BY entry_id").fetchall()
        by_entry = {f["entry_id"]: f for f in failures}
        assert by_entry["too_small"]["stage"] == "geometry"
        assert "unsupported_dimensions" in by_entry["too_small"]["error"]
        assert by_entry["missing_entry"]["stage"] == "resolve"
        assert all(f["run_id"] == summary.run_id for f in failures)
        run = conn.execute("SELECT status, sample_size, processed_count, failed_count FROM runs").fetchone()
        assert run["status"] == "completed_with_failures"
        assert (run["sample_size"], run["processed_count"], run["failed_count"]) == (3, 1, 2)
    finally:
        conn.close()


@requires_ffmpeg
def test_missing_local_file_records_failure_without_sign_row(tmp_path: Path, config: PipelineConfig) -> None:
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    resolver = LocalResolver({"absent": LocalClip(tmp_path / "does_not_exist.mp4", 640, 480)}, base_dir=tmp_path)
    summary = run_batch([_synthetic_meta("absent")], out_dir=out_dir, db_path=db, config=config, resolver=resolver, workspace=workspace)
    assert (summary.processed_count, summary.failed_count) == (0, 1)
    assert summary.failures[0]["stage"] == "resolve"
    conn = connect(db)
    try:
        assert conn.execute("SELECT count(*) FROM signs").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM frames").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM failures WHERE stage='resolve'").fetchone()[0] == 1
    finally:
        conn.close()


@requires_ffmpeg
def test_local_resolver_end_to_end_bounded_sample(tmp_path: Path, config: PipelineConfig) -> None:
    # Prepare a local clip by generating one with the synthetic resolver.
    generated = tmp_path / "fixtures" / "local_one.mp4"
    SyntheticResolver([SyntheticClip("local_one", 640, 480, center_x=280, frames=3)]).resolve("local_one", None, generated)
    resolver = LocalResolver({"local_one": LocalClip("local_one.mp4", 640, 480, 30.0)}, base_dir=generated.parent)
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    summary = run_batch([_synthetic_meta("local_one")], out_dir=out_dir, db_path=db, config=config, resolver=resolver, workspace=workspace)
    assert (summary.processed_count, summary.failed_count) == (1, 0)
    conn = connect(db)
    try:
        row = conn.execute("SELECT crop_x, resolver, source_sha256, center_uncertain FROM signs").fetchone()
        assert row["crop_x"] == 40
        assert row["resolver"] == "local"
        assert row["source_sha256"] == sha256_file(generated)
        assert row["center_uncertain"] == 0
    finally:
        conn.close()


@requires_ffmpeg
def test_full_corpus_concurrent_duplicate_entry_is_processed_once(tmp_path: Path, config: PipelineConfig) -> None:
    workspace = tmp_path / "workspace"
    out_dir = workspace / "v1" / "asl" / "asl-lex-2.0" / "signer_01"
    db = workspace / config.witness_db
    clips = [SyntheticClip("dup", 640, 480, center_x=320, frames=3), SyntheticClip("other", 720, 480, center_x=360, frames=3)]
    summary = run_batch(
        [_synthetic_meta("dup"), _synthetic_meta("dup"), _synthetic_meta("other")],
        out_dir=out_dir,
        db_path=db,
        config=config,
        resolver=SyntheticResolver(clips),
        workspace=workspace,
        workers=2,
        sample_limit=None,
    )
    assert (summary.processed_count, summary.skipped_count, summary.failed_count) == (2, 1, 0)
    conn = connect(db)
    try:
        assert conn.execute("SELECT count(*) FROM signs").fetchone()[0] == 2
        assert conn.execute("SELECT count(DISTINCT id) FROM signs").fetchone()[0] == 2
        dup_id = sign_id_for("dup")
        fc = conn.execute("SELECT frame_count FROM signs WHERE id=?", (dup_id,)).fetchone()[0]
        assert conn.execute("SELECT count(*) FROM frames WHERE sign_id=?", (dup_id,)).fetchone()[0] == fc
        assert conn.execute("SELECT count(*) FROM (SELECT DISTINCT sign_id, frame_idx FROM frames)").fetchone()[0] == conn.execute(
            "SELECT count(*) FROM frames"
        ).fetchone()[0]
    finally:
        conn.close()
