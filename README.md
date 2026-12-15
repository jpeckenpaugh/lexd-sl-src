<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# lexd-sl-src

A reproducible upstream intake instrument for ASL-LEX. It verifies every source
video by SHA-256, locks the coronal centerline once on Frame 0 (and flags
uncertain estimates instead of silently guessing), and emits integer-cropped
480×480 master slices plus exact 2×2 dyadic 240×240 model tensors.

[![CI](https://github.com/jpeckenpaugh/lexd-sl-src/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/lexd-sl-src/actions/workflows/ci.yml)
[![Pages](https://img.shields.io/badge/pages-live-brightgreen)](https://lexd-sl-src.livive.net/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

**▶ [Run the full-corpus notebook in Colab](https://colab.research.google.com/github/jpeckenpaugh/lexd-sl-src/blob/main/lexd_asl_full_corpus.ipynb)** — ingest all 2,723 ASL-LEX signs with four parallel workers and a SQLite witness.

## What it is

- **Provenance first.** Every raw MP4 is fetched, hashed with SHA-256, and
  recorded in a relational witness before any pixel is processed.
- **Stationary geometry with explicit uncertainty.** The coronal centerline is
  derived once from the Frame-0 torso silhouette. Bright clothing, low contrast,
  absent subjects, dark backgrounds, clamped crops and unsupported dimensions
  produce an uncertain flag plus reason codes; they are never silent guesses.
- **Geometrically lossless masters.** 480×480 stills are direct integer crops
  from 640×480 or 720×480 sources — no resampling, no synthesized pixels. The
  files are encoded as WebP (`q=92`), which is *lossy compression*: "lossless"
  here refers only to the crop geometry.
- **Exact dyadic tensors.** 240×240 model inputs are pure 2×2 area averages of
  the masters (`flags=area`), with zero spatial phase shift.
- **Per-frame witness.** `lexd_sl_src` records source/frame SHA-256, measured
  slice dimensions, centerline estimate + uncertainty fields, run metadata
  (config/script/ffmpeg hashes) and failures in SQLite (`lexd.db`).

## Quick start

```sh
uv sync --locked
uv run pytest -v
```

Tests run offline: geometry/config/resolver tests use synthetic RGB frames and
local copies, and ffmpeg-backed pipeline/CLI tests use generated clips and skip
with a clear reason if ffmpeg (with libwebp and libx264 encoders) is absent.

Bounded, deterministic sample (never a full-corpus claim):

```sh
# Synthetic clips with known centerlines (including intentionally uncertain cases)
uv run python -m lexd_sl_src.sample --config config/default.toml \
  --limit 5 --resolver synthetic --workspace /tmp/lexd-sample

# Local fixture clips from a manifest
uv run python -m lexd_sl_src.sample --config config/default.toml \
  --limit 5 --resolver local --manifest clips/manifest.json \
  --workspace /tmp/lexd-local-sample
```

Both print the actual `sample_size`, `processed_count`, `skipped_count`,
`failed_count`, `uncertain_count` and witness totals. Re-running the same
command skips signs whose source SHA-256 and config hash match, and does not
create duplicate `signs` or `frames` rows. Inspect results with:

```sh
sqlite3 /tmp/lexd-sample/lexd.db \
  "SELECT run_id, sample_size, processed_count, skipped_count, failed_count, uncertain_count FROM runs ORDER BY rowid DESC LIMIT 1;
   SELECT entry_id, crop_x, center_x, center_uncertain, center_reason, slice_480_width, slice_240_width, frame_count FROM signs;
   SELECT * FROM failures;"
```

Container (Python 3.12 + ffmpeg + uv):

```sh
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml up
```

The container command prints the sample CLI help; notebooks remain usable in
Colab either from a checkout or via their pinned bootstrap clone.

## Resuming the 500-sign and full-corpus notebooks

- **Skip key.** A sign is skipped only when its `signs` row has
  `frame_count > 0` and both `source_sha256` and `config_sha256` match the
  current source bytes and `config/default.toml`. Changed sources or config
  values are reprocessed; stale frame files and stale frame rows are removed,
  so no duplicates accumulate.
- **Failures retry.** Failed signs (e.g. Vimeo 404/503, unsupported dimensions)
  get no `signs` row; the error is stored in `failures` with `run_id`,
  `entry_id`, `stage`, `error`. Rerun from the top; completed signs skip and
  failed signs retry.
- **Persistence.** `lexd_workspace/lexd.db` and `lexd_workspace/v1/...` must
  persist between attempts. Colab `/content` is ephemeral: mount Drive or
  download/upload `lexd_workspace/` before the runtime recycles and restore it
  to the same path before rerunning. The original notebooks stored the witness
  at `lexd_workspace/lexd.db`; `config/default.toml` now names that file
  explicitly (`output.witness_db = "lexd.db"`).
- **Schema.** The witness schema is extended additively (`runs`, `failures` and
  new nullable columns on `signs`), so databases created by the original
  500-sign notebook still open.
- **Scope.** The embedded notebook outputs were cleared because they predated
  this runner and were internally inconsistent. Report the actual sample size
  from `runs`/`signs` and leave full-corpus reliability open; a bounded sample
  is not evidence about all 2,723 signs.
- **Reproducibility caveats.** WebP encoding is lossy and `libwebp` output can
  vary with ffmpeg version; run metadata records the ffmpeg version and binary
  SHA-256. Recorded frame hashes are of encoded WebP bytes, not raw pixels.

## Documentation

| Doc | Contents |
| --- | --- |
| [Concept & invariants](concept.md) | provenance, Frame 0 lock, integer-crop masters, dyadic decimation |
| [Pipeline config](config/default.toml) | slice sizes, output FPS, WebP qualities, encoding, output destination, witness DB (`lexd.db`) |
| [Package](src/lexd_sl_src) | importable `config`, `geometry`, `resolver`, `witness`, `pipeline`, `sample` |
| [Primary ingestion](lexd_asl_ingestion.ipynb) | 10-sign POC (thin notebook front end, upstream Vimeo resolver) |
| [500-sign benchmark](lexd_asl_ingestion_500.ipynb) | `ORDER BY word DESC` subset, SQLite witness, resume notes |
| [Full corpus](lexd_asl_full_corpus.ipynb) | 2,723 signs, 4 workers, per-frame WebP witness |
| [Container](docker/Dockerfile) | ffmpeg + Python 3.12 image and compose wiring |

## Project layout

```
*.ipynb         Thin Colab runners (10-sign, 500-sign, full corpus) using the package
src/lexd_sl_src Importable pipeline: geometry, resolvers, slicing, witness, sample CLI
config/         default pipeline parameters (consumed by the package)
docker/         ffmpeg + Python 3.12 container
docs/           Livive banner asset
tests/          offline geometry/config/resolver tests + ffmpeg-backed pipeline/CLI tests
concept.md      architecture and conservation invariants
```

## Limitations

- Dark clothing/lighting assumptions can fail; the pipeline now flags uncertain
  centerline estimates (bright clothing, low contrast, absent subject, dark
  background, clamped crop, unsupported dimensions) rather than hiding them.
- Resolution and availability depend on ASL-LEX and Vimeo; upstream 404/503
  responses are recorded in `failures` and retried on resume.
- Full-corpus reliability is unproven; offline synthetic tests and bounded
  samples do not establish behavior on all upstream clips.

## License

MIT — see [LICENSE](LICENSE). ASL-LEX 2.0 metadata is recorded in the witness
under its own CC-BY-NC-SA 4.0 terms.

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/lexd-sl-src)](https://getaiatlas.com/projects/jpeckenpaugh/lexd-sl-src)
