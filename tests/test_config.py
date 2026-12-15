"""Config loading and validation tests (no ffmpeg, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lexd_sl_src.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_default_config_is_consumed_values() -> None:
    cfg = load_config(ROOT / "config" / "default.toml")
    assert cfg.name == "lexd-sl-src"
    assert cfg.master_slice_size == 480
    assert cfg.model_tensor_size == 240
    assert cfg.decimation_factor == 2
    assert cfg.output_fps == 30
    assert cfg.hash_algorithm == "sha256"
    assert cfg.frame_lock_index == 0
    assert cfg.coronal_centerline_lock is True
    # Reconciles the original mismatch (config said witness.sqlite, pipeline used lexd.db).
    assert cfg.witness_db == "lexd.db"
    assert cfg.master_webp_quality == 92
    assert cfg.model_webp_quality == 90
    assert len(cfg.config_sha256) == 64
    assert len(cfg.config_source_sha256) == 64


def test_semantic_hash_ignores_comments_but_changes_with_values(tmp_path: Path) -> None:
    base = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    cfg_a = load_config(ROOT / "config" / "default.toml")
    commented = tmp_path / "commented.toml"
    commented.write_text("# a comment\n" + base, encoding="utf-8")
    cfg_b = load_config(commented)
    assert cfg_a.config_sha256 == cfg_b.config_sha256
    assert cfg_a.config_source_sha256 != cfg_b.config_source_sha256

    changed = tmp_path / "changed.toml"
    changed.write_text(base.replace("output_fps = 30", "output_fps = 24"), encoding="utf-8")
    cfg_c = load_config(changed)
    assert cfg_c.output_fps == 24
    assert cfg_c.config_sha256 != cfg_a.config_sha256


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("model_tensor_size = 240", "model_tensor_size = 200", "model_tensor_size"),
        ("decimation_factor = 2", "decimation_factor = 3", "decimation_factor"),
        ("coronal_centerline_lock = true", "coronal_centerline_lock = false", "centerline_lock"),
        ('witness_db = "lexd.db"', 'witness_db = "../escape.db"', "witness_db"),
        ('hash_algorithm = "sha256"', 'hash_algorithm = "md5"', "hash_algorithm"),
        ("output_fps = 30", "output_fps = 0", "output_fps"),
    ],
)
def test_invalid_config_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    text = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    assert old in text
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(bad)


def test_missing_and_malformed_config_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("[pipeline\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(broken)
