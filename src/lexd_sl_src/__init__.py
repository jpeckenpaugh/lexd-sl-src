"""lexd-sl-src: reproducible ASL-LEX ingestion geometry, slicing and witness.

The notebooks in this repository are thin front ends over this package.
"""

from .config import ConfigError, PipelineConfig, load_config
from .geometry import (
    REASON_CLAMPED_CROP,
    REASON_HIGH_SPREAD,
    REASON_NEAR_FULL_WIDTH,
    REASON_NO_DARK_ROWS,
    REASON_TOO_FEW_ROWS,
    REASON_UNSUPPORTED_DIMENSIONS,
    CenterlineEstimate,
    center_error_px,
    compute_frame0_centerline,
    detect_crop_drift,
)
from .resolver import (
    LocalClip,
    LocalResolver,
    ResolvedVideo,
    ResolverError,
    SyntheticClip,
    SyntheticResolver,
    VimeoResolver,
    sha256_bytes,
    sha256_file,
)

__version__ = "0.2.0"

__all__ = [
    "CenterlineEstimate",
    "ConfigError",
    "LocalClip",
    "LocalResolver",
    "PipelineConfig",
    "REASON_CLAMPED_CROP",
    "REASON_HIGH_SPREAD",
    "REASON_NEAR_FULL_WIDTH",
    "REASON_NO_DARK_ROWS",
    "REASON_TOO_FEW_ROWS",
    "REASON_UNSUPPORTED_DIMENSIONS",
    "ResolvedVideo",
    "ResolverError",
    "SyntheticClip",
    "SyntheticResolver",
    "VimeoResolver",
    "__version__",
    "center_error_px",
    "compute_frame0_centerline",
    "detect_crop_drift",
    "load_config",
    "sha256_bytes",
    "sha256_file",
]
