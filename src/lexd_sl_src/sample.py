"""Deterministic bounded sample runner.

Examples::

    uv run python -m lexd_sl_src.sample --config config/default.toml \\
        --limit 5 --resolver synthetic --workspace /tmp/lexd-sample

    uv run python -m lexd_sl_src.sample --config config/default.toml \\
        --limit 5 --resolver local --manifest clips/manifest.json \\
        --workspace /tmp/lexd-local-sample

The sample is bounded by ``--limit`` and is never a full-corpus claim. Re-running
the same command reuses matching witness rows (source + config hash) and does
not create duplicate signs or frame records.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import ConfigError, load_config
from .pipeline import BatchSummary, run_batch
from .resolver import (
    LocalResolver,
    ResolverError,
    SyntheticClip,
    SyntheticResolver,
    default_synthetic_clips,
)
from .witness import CORPUS, LANG, SIGNER, connect


def _build_synthetic(limit: int) -> tuple[SyntheticResolver, list[dict[str, Any]]]:
    clips: list[SyntheticClip] = list(default_synthetic_clips())
    index = len(clips) + 1
    while len(clips) < limit:
        width = 640 if index % 3 else 720
        center = 280 + ((index * 37) % 120)
        clips.append(SyntheticClip(f"synth_{index:03d}", width, 480, center_x=center))
        index += 1
    selected = clips[:limit]
    resolver = SyntheticResolver(selected)
    signs = [
        {
            "EntryID": clip.entry_id,
            "Lemma": f"synthetic_{clip.entry_id}",
            "VimeoVideo": None,
            "Note": "synthetic fixture; not an ASL-LEX sign",
        }
        for clip in selected
    ]
    return resolver, signs


def _build_local(limit: int, manifest: Path) -> tuple[LocalResolver, list[dict[str, Any]]]:
    resolver = LocalResolver.from_manifest(manifest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    entries = data.get("signs", data)
    if not isinstance(entries, dict):
        raise ResolverError("local manifest must contain a 'signs' object")
    keys = sorted(entries)
    selected = keys[:limit]
    signs: list[dict[str, Any]] = []
    for key in selected:
        value = entries[key] if isinstance(entries[key], dict) else {}
        signs.append(
            {
                "EntryID": key,
                "Lemma": value.get("lemma", key),
                "VimeoVideo": value.get("vimeo_url"),
            }
        )
    return resolver, signs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lexd_sl_src.sample",
        description="Run a bounded, deterministic lexd-sl-src sample into a SQLite witness.",
    )
    parser.add_argument("--config", default=None, help="Path to pipeline TOML (default: config/default.toml)")
    parser.add_argument("--limit", type=int, required=True, help="Maximum number of signs to attempt (> 0)")
    parser.add_argument(
        "--resolver",
        choices=["local", "synthetic"],
        required=True,
        help="Offline clip source: local fixture manifest or deterministic synthetic clips",
    )
    parser.add_argument("--manifest", default=None, help="Local resolver manifest JSON (required for --resolver local)")
    parser.add_argument(
        "--workspace",
        default="lexd_workspace",
        help="Workspace directory for clips, slices and the witness DB (default: ./lexd_workspace)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (default: 1)")
    parser.add_argument("--json", action="store_true", help="Print only the JSON summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.resolver == "local" and not args.manifest:
        parser.error("--resolver local requires --manifest")

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    workspace = Path(args.workspace).expanduser()
    workspace.mkdir(parents=True, exist_ok=True)
    out_dir = workspace / "v1" / LANG / CORPUS / SIGNER
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = workspace / config.witness_db

    try:
        if args.resolver == "synthetic":
            resolver, signs = _build_synthetic(args.limit)
        else:
            resolver, signs = _build_local(args.limit, Path(args.manifest))
    except (ResolverError, OSError, json.JSONDecodeError) as exc:
        print(f"resolver error: {exc}", file=sys.stderr)
        return 2

    try:
        summary: BatchSummary = run_batch(
            signs,
            out_dir=out_dir,
            db_path=db_path,
            config=config,
            resolver=resolver,
            resolver_name=args.resolver,
            sample_limit=args.limit,
            workspace=workspace,
            workers=args.workers,
            command="python -m lexd_sl_src.sample " + shlex.join(sys.argv[1:] if argv is None else list(argv)),
        )
    except Exception as exc:
        print(f"sample run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    conn = connect(db_path)
    try:
        signs_total = conn.execute("SELECT count(*) FROM signs").fetchone()[0]
        frames_total = conn.execute("SELECT count(*) FROM frames").fetchone()[0]
        distinct_signs = conn.execute("SELECT count(DISTINCT id) FROM signs").fetchone()[0]
        uncertain_total = conn.execute("SELECT count(*) FROM signs WHERE center_uncertain = 1").fetchone()[0]
    finally:
        conn.close()

    output = {
        "run_id": summary.run_id,
        "resolver": args.resolver,
        "requested_limit": args.limit,
        "sample_size": len(signs),
        "processed_count": summary.processed_count,
        "skipped_count": summary.skipped_count,
        "failed_count": summary.failed_count,
        "uncertain_count": summary.uncertain_count,
        "failures": summary.failures,
        "witness_db": str(db_path),
        "workspace": str(workspace),
        "config_path": config.config_path,
        "config_sha256": config.config_sha256,
        "witness_signs_total": signs_total,
        "witness_signs_distinct": distinct_signs,
        "witness_frames_total": frames_total,
        "witness_uncertain_signs_total": uncertain_total,
        "scope_note": "bounded sample only; not a full-corpus reliability claim",
    }
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        print(
            f"run {summary.run_id}: resolver={args.resolver} sample_size={len(signs)} "
            f"processed={summary.processed_count} skipped={summary.skipped_count} "
            f"failed={summary.failed_count} uncertain={summary.uncertain_count}"
        )
        print(f"witness: {db_path} (signs={signs_total}, distinct={distinct_signs}, frames={frames_total})")
        for failure in summary.failures:
            print(f"  failure {failure['entry_id']} stage={failure['stage']}: {failure['error']}")
        print(output["scope_note"])
    return 0 if summary.failed_count == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
