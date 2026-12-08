[![Livive](docs/assets/livive-banner.png)](https://www.livive.net/)

# lexd-sl-src

Reproducible upstream source provenance and tensor ingestion for ASL-LEX: SHA-256 stream verification, Frame 0 coronal centerline locking, lossless 480×480 slices, and exact 2×2 dyadic model tensors.

## Notebooks

- [`lexd_asl_ingestion.ipynb`](lexd_asl_ingestion.ipynb) — Primary ASL-LEX ingestion pipeline
- [`lexd_asl_ingestion_500.ipynb`](lexd_asl_ingestion_500.ipynb) — 500-sign subset ingestion
- [`lexd_asl_full_corpus.ipynb`](lexd_asl_full_corpus.ipynb) — Full corpus ingestion

## Documentation & Config

- Architecture & invariants: [`concept.md`](concept.md)
- Default pipeline configuration: [`config/default.toml`](config/default.toml)
- Container setup: [`docker/Dockerfile`](docker/Dockerfile), [`docker/compose.yaml`](docker/compose.yaml)

## Verification

```bash
uv sync --locked
uv run pytest -v
```

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/lexd-sl-src)](https://getaiatlas.com/projects/jpeckenpaugh/lexd-sl-src)
