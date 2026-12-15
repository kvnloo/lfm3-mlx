"""octave CommandTargetAdapter stdout contract for the LFM3 MLX bench (stdlib only, no mlx).

octave reads the LAST non-empty stdout line as a JSON object:
  {"ok": bool, "value": <number, lower wins>, "detail": str, "descriptor": {...}, "metrics": {name: number}}
`value` is ms per generated token at B=1 (same convention as engram.octave_bridge); guards judge `metrics`.
"""
from __future__ import annotations

import json
import math

REQUIRED_METRICS = ("tok_s_b1", "tok_s_b64", "peak_rss_gb", "quantum_p99_ms", "greedy_mismatches", "vram_gb")


def success_payload(metrics: dict, descriptor: dict, detail: str = "ok") -> dict:
    missing = [k for k in REQUIRED_METRICS if k not in metrics]
    if missing:
        raise ValueError(f"missing metrics: {missing}")
    bad = [k for k, v in metrics.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)]
    if bad:
        raise ValueError(f"non-finite or non-numeric metrics: {bad}")
    if metrics["tok_s_b1"] <= 0:
        raise ValueError("tok_s_b1 must be > 0")
    return {
        "ok": True,
        "value": 1000.0 / metrics["tok_s_b1"],
        "detail": detail,
        "descriptor": dict(descriptor),
        "metrics": {k: float(v) for k, v in metrics.items()},
    }


def summary_payload(value: float, metrics: dict, descriptor: dict, detail: str = "ok") -> dict:
    """Generic CommandTargetAdapter summary (any bench): `value` is the primary number, lower wins; fail closed on NaN."""
    bad = [k for k, v in metrics.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)]
    if bad or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"non-finite or non-numeric value/metrics: {bad or ['value']}")
    return {"ok": True, "value": float(value), "detail": detail, "descriptor": dict(descriptor),
            "metrics": {k: float(v) for k, v in metrics.items()}}


def failure_payload(detail: str) -> dict:
    """Fail closed: no value, no metrics. octave treats ok=false as a rejection."""
    return {"ok": False, "detail": detail, "descriptor": {}, "metrics": {}}


def emit(payload: dict, out=None) -> None:
    import sys

    (out or sys.stdout).write(json.dumps(payload, sort_keys=True) + "\n")
    (out or sys.stdout).flush()
