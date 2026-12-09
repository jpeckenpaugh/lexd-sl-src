<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# lexd-sl-src

A reproducible upstream intake instrument for ASL-LEX. It verifies every source
video by SHA-256, locks the coronal centerline once on Frame 0, and emits
lossless 480×480 master slices plus exact 2×2 dyadic 240×240 model tensors.

[![CI](https://github.com/jpeckenpaugh/lexd-sl-src/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/lexd-sl-src/actions/workflows/ci.yml)
[![Pages](https://img.shields.io/badge/pages-live-brightgreen)](https://lexd-sl-src.livive.net/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

**▶ [Run the full-corpus notebook in Colab](https://colab.research.google.com/github/jpeckenpaugh/lexd-sl-src/blob/main/lexd_asl_full_corpus.ipynb)** — ingest all 2,723 ASL-LEX signs with four parallel workers and a SQLite witness.

## What it is

- **Provenance first.** Every raw MP4 is fetched, hashed with SHA-256, and
  recorded in a relational witness before any pixel is processed.
- **Stationary geometry.** The coronal centerline is derived once from the
  Frame 0 torso silhouette, so torso lean and reach stay semantic signal
  instead of camera drift.
- **Lossless masters.** 480×480 stills are direct integer crops from 640×480
  or 720×480 sources — no resampling, no synthesized pixels.
- **Exact dyadic tensors.** 240×240 model inputs are pure 2×2 area averages of
  the masters, with zero spatial phase shift.
- **Compact sequences.** The full-corpus runner packages temporal
  `clip_480.webp` / `clip_240.webp` containers and ships a queryable
  `lexd.db` witness.

## Quick start

```sh
uv sync --locked
uv run pytest -v
```

Container (Python 3.12 + ffmpeg + uv):

```sh
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml up
```

The notebooks are Colab-ready and use only the Python standard library plus
the system `ffmpeg`; the 10-sign demo also plots with Pillow and matplotlib,
which Colab preinstalls.

## Documentation

| Doc | Contents |
| --- | --- |
| [Concept & invariants](concept.md) | provenance, Frame 0 lock, lossless slices, dyadic decimation |
| [Pipeline config](config/default.toml) | slice sizes, hash algorithm, output destination, witness DB |
| [Primary ingestion](lexd_asl_ingestion.ipynb) | 10-sign POC: resolve, download, lock, slice, benchmark |
| [500-sign benchmark](lexd_asl_ingestion_500.ipynb) | `ORDER BY word DESC` subset plus SQLite witness |
| [Full corpus](lexd_asl_full_corpus.ipynb) | 2,723 signs, 4 workers, temporal WebP sequences |
| [Container](docker/Dockerfile) | ffmpeg + Python 3.12 image and compose wiring |

## Project layout

```
*.ipynb     Colab ingestion runners (10-sign, 500-sign, full corpus)
config/     default pipeline parameters
docker/     ffmpeg + Python 3.12 container
docs/       Livive banner asset
tests/      config, notebook JSON, and asset/link checks
concept.md  architecture and conservation invariants
```

## License

MIT — see [LICENSE](LICENSE).

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/lexd-sl-src)](https://getaiatlas.com/projects/jpeckenpaugh/lexd-sl-src)
