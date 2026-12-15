"""Pipeline configuration loaded from ``config/default.toml``."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

def _default_config_path() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "config" / "default.toml"
    if repo_candidate.is_file():
        return repo_candidate
    return Path.cwd() / "config" / "default.toml"


DEFAULT_CONFIG_PATH = _default_config_path()


class ConfigError(ValueError):
    """Raised when a pipeline config file is missing required or sane values."""


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    master_slice_size: int
    model_tensor_size: int
    decimation_factor: int
    output_fps: int
    hash_algorithm: str
    master_webp_quality: int
    model_webp_quality: int
    frame_lock_index: int
    coronal_centerline_lock: bool
    destination: str
    witness_db: str
    config_path: str
    config_source_sha256: str
    config_sha256: str

    def semantic_dict(self) -> dict[str, Any]:
        """Values that affect pipeline output (used for skip keys and hashes)."""
        data = asdict(self)
        data.pop("config_path")
        data.pop("config_source_sha256")
        data.pop("config_sha256")
        return data


def _require_int(section: dict[str, Any], key: str, name: str, *, minimum: int = 1) -> int:
    value = section.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigError(f"{name}.{key} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_str(section: dict[str, Any], key: str, name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name}.{key} must be a non-empty string, got {value!r}")
    return value


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Read and validate ``config/default.toml``.

    ``config_sha256`` hashes the normalized semantic values so that formatting
    or comments do not invalidate cached witness rows. ``config_source_sha256``
    hashes the raw file bytes for provenance.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw = config_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"invalid TOML in {config_path}: {exc}") from exc

    pipeline = data.get("pipeline")
    encoding = data.get("encoding", {})
    geometry = data.get("geometry")
    output = data.get("output")
    if not isinstance(pipeline, dict):
        raise ConfigError("missing [pipeline] table")
    if not isinstance(encoding, dict):
        raise ConfigError("[encoding] must be a table")
    if not isinstance(geometry, dict):
        raise ConfigError("missing [geometry] table")
    if not isinstance(output, dict):
        raise ConfigError("missing [output] table")

    master = _require_int(pipeline, "master_slice_size", "pipeline")
    model = _require_int(pipeline, "model_tensor_size", "pipeline")
    decimation = _require_int(pipeline, "decimation_factor", "pipeline")
    output_fps = _require_int(pipeline, "output_fps", "pipeline")
    if master % decimation != 0 or master // decimation != model:
        raise ConfigError(
            "pipeline.model_tensor_size must equal master_slice_size // decimation_factor "
            f"({master} // {decimation} != {model})"
        )
    if decimation != 2:
        raise ConfigError("pipeline.decimation_factor must be 2 (exact 2x2 area averaging)")
    master_q = _require_int(encoding, "master_webp_quality", "encoding")
    model_q = _require_int(encoding, "model_webp_quality", "encoding")
    for qname, qvalue in (("master_webp_quality", master_q), ("model_webp_quality", model_q)):
        if qvalue > 100:
            raise ConfigError(f"encoding.{qname} must be <= 100")
    hash_algorithm = _require_str(pipeline, "hash_algorithm", "pipeline")
    if hash_algorithm != "sha256":
        raise ConfigError("pipeline.hash_algorithm must be 'sha256'")
    frame_lock_index = geometry.get("frame_lock_index")
    if not isinstance(frame_lock_index, int) or isinstance(frame_lock_index, bool) or frame_lock_index < 0:
        raise ConfigError("geometry.frame_lock_index must be an integer >= 0")
    lock = geometry.get("coronal_centerline_lock")
    if not isinstance(lock, bool):
        raise ConfigError("geometry.coronal_centerline_lock must be a boolean")
    if lock is not True:
        raise ConfigError("geometry.coronal_centerline_lock must be true (stationary Frame-0 lock)")
    destination = _require_str(output, "destination", "output")
    witness_db = _require_str(output, "witness_db", "output")
    witness_path = Path(witness_db)
    if witness_path.is_absolute() or ".." in witness_path.parts:
        raise ConfigError("output.witness_db must be a relative path inside the workspace")

    semantic = {
        "name": _require_str(pipeline, "name", "pipeline"),
        "master_slice_size": master,
        "model_tensor_size": model,
        "decimation_factor": decimation,
        "output_fps": output_fps,
        "hash_algorithm": hash_algorithm,
        "master_webp_quality": master_q,
        "model_webp_quality": model_q,
        "frame_lock_index": frame_lock_index,
        "coronal_centerline_lock": lock,
        "destination": destination,
        "witness_db": witness_db,
    }
    semantic_hash = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return PipelineConfig(
        **semantic,
        config_path=str(config_path),
        config_source_sha256=hashlib.sha256(raw).hexdigest(),
        config_sha256=semantic_hash,
    )
