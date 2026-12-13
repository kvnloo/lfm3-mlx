"""lfm3-mlx — Apple Silicon MLX + Metal 4 engine for PLE-free LFM3 hybrid ShortConv+GQA models.

Top-level imports are pure Python stdlib and never import `mlx`. Import `lfm3_mlx.model` only when ready to run on GPU.
"""
from .config import (
    BATCH_LADDER,
    BF16,
    REVISION,
    Lfm3Config,
    V13Config,
    check_weight_keys,
    expected_weight_keys,
    load_config,
    parse_config,
)
from .octave_metrics import REQUIRED_METRICS, emit, failure_payload, success_payload

__all__ = [
    "BATCH_LADDER",
    "BF16",
    "REVISION",
    "Lfm3Config",
    "V13Config",
    "check_weight_keys",
    "expected_weight_keys",
    "load_config",
    "parse_config",
    "REQUIRED_METRICS",
    "emit",
    "failure_payload",
    "success_payload",
]
