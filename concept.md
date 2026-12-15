# CONCEPT: The Observable Source Engine (`lexd-sl-src`)

> *"The map is not the territory; the lens is not the light."*

`lexd-sl-src` is the reproducible computational instrument that connects upstream sign language media to downstream scientific models. It exists to observe and capture without unexamined distortion.

---

## 1. The Intent
Upstream research datasets (such as ASL-LEX 2.0 hosted via OSF/Vimeo) are living academic artifacts. They were recorded under real-world experimental protocols with stationary cameras, natural lighting variations, and human signers.

Rather than treating data preparation as a black-box preprocessing script that silently mutates pixels, `lexd-sl-src` treats ingestion as an **auditable, reproducible experiment**.

---

## 2. Guiding Invariants (The Working Temperature)
We do not freeze the pipeline into immutable stone, but we hold fast to four conservation principles:

1. **Provenance Over Assumptions**:
   - Every raw stream fetched from upstream has its exact bytes, headers, and SHA-256 hash recorded.
   - If upstream changes, the hash detects the divergence immediately.
2. **Stationary Geometry (Frame 0 Lock)**:
   - When a camera is stationary, signer motion is semantic signal, not camera drift.
   - We lock the coronal symmetry line once at resting neutral stance ($S_0$) rather than dynamically cropping per-frame, preserving natural torso lean and reach.
3. **Geometrically Lossless Master Slices**:
   - $480 \times 480$ is a direct integer pixel slice from the source ($640 \times 480$ or $720 \times 480$). No pixels are resampled or synthesized at this stage.
   - The emitted WebP files use lossy compression ($q=92$); "lossless" describes the crop geometry only. Frame hashes are over encoded WebP bytes and can vary with ffmpeg/libwebp version.
4. **Dyadic Integer Decimation**:
   - Downsampling to model shape ($240 \times 240$) is strictly $2 \times 2$ area averaging ($0.5\times$). No fractional interpolation smearing.
5. **Explicit Uncertainty Over Silent Guessing**:
   - The Frame-0 centerline lock returns a structured estimate with `uncertain`, `reason(s)`, `fallback_used`, row counts, midpoint spread and dark-pixel ratio. Bright clothing, low contrast, absent subjects, dark backgrounds, clamped crops and unsupported dimensions are flagged and witnessed, never silently accepted.

---

## 3. Operational Surface
- **The Vehicle**: An importable package (`src/lexd_sl_src`) driven by `config/default.toml`, with thin Colab notebooks and a deterministic bounded sample CLI. Offline tests use local/synthetic resolvers and never touch the network.
- **The Destination**: Outputs are pushed downstream to `lexd.livive.net` as verified training tensors and a relational SQLite witness (`lexd.db`) recording source/frame hashes, centerline fields, measured slice dimensions, run metadata and failures.
- **Resume**: Skip decisions key on source SHA-256 plus config hash; stale frame files/rows are replaced; failures are recorded and retried. Bounded samples are not full-corpus claims.

---

## 4. Open Horizons (Fluidity)
- This notebook currently speaks the ASL-LEX dialect.
- When new corpora (SignBank, WLASL, SpreadTheSign) are introduced, they become parallel input adaptors sharing the same geometrical and cryptographic invariants.
