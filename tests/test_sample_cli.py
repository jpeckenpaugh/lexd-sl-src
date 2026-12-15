"""Bounded sample CLI tests (offline; ffmpeg-backed runs skip clearly)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from lexd_sl_src.resolver import SyntheticClip, SyntheticResolver, ffmpeg_available

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "default.toml"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "lexd_sl_src.sample", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_help_without_ffmpeg() -> None:
    proc = run_cli("--help")
    assert proc.returncode == 0
    for flag in ("--config", "--limit", "--resolver", "--workspace"):
        assert flag in proc.stdout


def test_cli_requires_valid_arguments() -> None:
    assert run_cli("--limit", "0", "--resolver", "synthetic").returncode != 0
    assert run_cli("--limit", "1", "--resolver", "local").returncode != 0
    assert run_cli("--limit", "1", "--resolver", "bogus").returncode != 0
    proc = run_cli("--limit", "1", "--resolver", "synthetic", "--config", "/nonexistent.toml")
    assert proc.returncode == 2 and "config error" in proc.stderr


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed; skipping ffmpeg-backed sample CLI test")
def test_synthetic_bounded_sample_twice_reports_actual_size_and_no_duplicates(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    args = ["--config", str(CONFIG), "--limit", "3", "--resolver", "synthetic", "--workspace", str(workspace), "--json"]

    first = run_cli(*args)
    assert first.returncode == 0, first.stderr
    out1 = json.loads(first.stdout)
    assert out1["requested_limit"] == 3 and out1["sample_size"] == 3
    assert (out1["processed_count"], out1["skipped_count"], out1["failed_count"], out1["uncertain_count"]) == (3, 0, 0, 0)
    assert out1["witness_signs_total"] == 3 and out1["witness_signs_distinct"] == 3
    assert out1["witness_frames_total"] >= 3
    assert "not a full-corpus" in out1["scope_note"]
    db = workspace / "lexd.db"
    assert Path(out1["witness_db"]) == db and db.is_file()

    def snapshot() -> tuple[list, list, list]:
        conn = sqlite3.connect(db)
        try:
            signs = conn.execute("SELECT id, source_sha256, config_sha256, frame_count, crop_x, center_uncertain FROM signs ORDER BY id").fetchall()
            frames = conn.execute("SELECT sign_id, frame_idx, sha256_480, sha256_240 FROM frames ORDER BY sign_id, frame_idx").fetchall()
            runs = conn.execute("SELECT run_id, resolver, sample_limit, sample_size, status, config_sha256, script_sha256, ffmpeg_sha256 FROM runs ORDER BY rowid").fetchall()
            return signs, frames, runs
        finally:
            conn.close()

    signs1, frames1, runs1 = snapshot()
    assert len(runs1) == 1 and runs1[0][4] == "completed"

    second = run_cli(*args)
    assert second.returncode == 0, second.stderr
    out2 = json.loads(second.stdout)
    assert out2["run_id"] != out1["run_id"]
    assert (out2["sample_size"], out2["processed_count"], out2["skipped_count"], out2["failed_count"]) == (3, 0, 3, 0)
    signs2, frames2, runs2 = snapshot()
    assert signs1 == signs2
    assert frames1 == frames2
    assert len(runs2) == 2
    assert runs2[1][0] == out2["run_id"]
    assert len({r[0] for r in signs2}) == 3
    assert conn_count_frames(db, "SELECT count(*) FROM frames") == len(frames2)
    assert len(frames2) == conn_count_frames(db, "SELECT count(*) FROM (SELECT DISTINCT sign_id, frame_idx FROM frames)")


def conn_count_frames(db: Path, query: str) -> int:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(query).fetchone()[0]
    finally:
        conn.close()


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed; skipping ffmpeg-backed sample CLI test")
def test_local_manifest_sample_reports_actual_sample_size(tmp_path: Path) -> None:
    fixture = tmp_path / "fixtures" / "only_one.mp4"
    SyntheticResolver([SyntheticClip("only_one", 640, 480, center_x=280, frames=3)]).resolve("only_one", None, fixture)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"signs": {"only_one": {"path": "fixtures/only_one.mp4", "width": 640, "height": 480, "fps": 30, "lemma": "only_one"}}}),
        encoding="utf-8",
    )
    workspace = tmp_path / "ws_local"
    proc = run_cli(
        "--config", str(CONFIG), "--limit", "5", "--resolver", "local",
        "--manifest", str(manifest), "--workspace", str(workspace), "--json",
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    # Requested 5, only 1 fixture available: report the actual sample size.
    assert out["requested_limit"] == 5 and out["sample_size"] == 1
    assert (out["processed_count"], out["skipped_count"], out["failed_count"]) == (1, 0, 0)
    assert out["witness_signs_total"] == 1
