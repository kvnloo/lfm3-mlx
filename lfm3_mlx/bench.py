#!/usr/bin/env python3
"""Fail-closed Apple Silicon bench for PLE-free LFM3 MLX (`octave` CommandTargetAdapter target).

Exit codes:
  0  measured + emitted
  3  REFUSED by gate (swap >= --max-swap-gib, pressure != ADMIT, gate unreadable, no lease)
  4  lease lost mid-run
  5  measured but a hard check failed (still emits ok=false)
  78 forbidden env or invalid CLI config

Safety order: (1) forbidden env, (2) swap, (3) llm_gate verdict + engram lease (skipped only with --standalone)
— and ONLY THEN `import mlx` / weight load. Any error in 1-3 is a refusal. Last stdout line is octave JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time

from .octave_metrics import emit, failure_payload, success_payload

TRAP = "MLX_DSPARK_FORCE_SMALL_M"
RC_OK, RC_REFUSED, RC_LEASE_LOST, RC_CHECK_FAILED, RC_CONFIG = 0, 3, 4, 5, 78


def swap_used_gib() -> float:
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"used = ([\d.]+)([MGK])", out)
        if not m:
            raise RuntimeError(f"cannot parse vm.swapusage: {out!r}")
        v = float(m.group(1))
        return v / 1024 if m.group(2) == "M" else v / 1048576 if m.group(2) == "K" else v
    if os.path.isfile("/proc/meminfo"):
        kv = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("SwapTotal:", "SwapFree:"):
                    kv[parts[0]] = int(parts[1])
        if "SwapTotal:" in kv and "SwapFree:" in kv:
            return max(0, kv["SwapTotal:"] - kv["SwapFree:"]) / (1024 * 1024)
    raise RuntimeError(f"unsupported platform for swap inspection: {sys.platform}")


def gate_verdict(expect_gb: float, gate_py: str) -> dict:
    if not gate_py:
        raise RuntimeError("LLM_GATE_PY is unset (set LLM_GATE_PY or pass --standalone)")
    p = subprocess.run(
        [sys.executable, "-I", gate_py, "--check-only", "--role", "batch", "--expect-gb", str(expect_gb)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    try:
        return json.loads(p.stdout)
    except ValueError as exc:
        raise RuntimeError(f"llm_gate unreadable (rc={p.returncode}): {p.stdout[:200]!r} {p.stderr[:200]!r}") from exc


def preflight(a) -> tuple:
    """-> (rc, detail). rc 0 means ADMIT by every layer checkable without touching the GPU."""
    if os.environ.get(TRAP):
        return RC_CONFIG, f"{TRAP} is set; refusing (hangs on applegpu_g17s)"
    try:
        swap = swap_used_gib()
    except Exception as e:  # fail closed
        return RC_REFUSED, f"swap unreadable: {e}"
    if swap >= a.max_swap_gib:
        return RC_REFUSED, f"swap {swap:.2f} GiB >= {a.max_swap_gib} GiB"
    if a.standalone:
        return RC_OK, f"STANDALONE swap={swap:.2f} GiB"
    gate_py = os.environ.get("LLM_GATE_PY", "")
    try:
        g = gate_verdict(a.expect_gb, gate_py)
    except Exception as e:
        return RC_REFUSED, f"gate unreadable: {e}"
    tier = g.get("pressure_tier") or (g.get("pressure") or {}).get("tier")
    if tier != "ADMIT" or g.get("verdict") == "refuse":
        return RC_REFUSED, f"llm_gate tier={tier} verdict={g.get('verdict')}: {g.get('reason')}"
    return RC_OK, f"ADMIT swap={swap:.2f} GiB"


class LeaseKeeper(threading.Thread):
    """Renews the batch lease every 2 s (TTL 5 s). Sets `lost` the moment the broker revokes or is unreachable."""

    def __init__(self, gate, lease):
        super().__init__(daemon=True)
        self.gate, self.lease, self.lost, self._stop_evt = gate, lease, None, threading.Event()

    def run(self):
        while not self._stop_evt.wait(2.0):
            try:
                self.lease = self.gate.renew(self.lease)
            except Exception as e:
                self.lost = str(e)
                return

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)
        if self.lost is None:
            try:
                self.gate.release(self.lease)
            except Exception:
                pass


class _NoopKeeper:
    lost = None

    def stop(self):
        return None


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30)  # bytes on macOS


def measure(a, keeper) -> tuple[dict, dict]:
    import mlx.core as mx  # noqa: PLC0415  (only after preflight + lease)
    from .model import Dec13, build  # noqa: PLC0415

    def check():
        if keeper.lost:
            raise RuntimeError(f"lease lost: {keeper.lost}")

    prompt = [1] + list(range(100, 100 + a.prompt_len - 1))
    t0 = time.perf_counter()
    m, cfg = build(a.snap, maxT=a.max_t, bits=None if a.bf16 else 4, gs=64, q3_w2=a.q3_w2)
    load_s = time.perf_counter() - t0
    check()

    def run(dec, n):
        t = dec.start(prompt)
        outs = [t]
        for _ in range(n - 1):
            t = dec.step(t)
            outs.append(t)
        mx.eval(outs)
        return [[int(x) for x in o.tolist()] for o in outs]  # [n][B]

    def toks_per_s(B, fuse, reps):
        dec = Dec13(m, B, fuse)
        run(dec, 8)  # compile + warm
        rates = []
        for _ in range(reps):
            check()
            t = dec.start(prompt)
            mx.eval(t)
            t0 = time.perf_counter()
            for _ in range(a.new_tokens):
                t = dec.step(t)
                mx.async_eval(t)
            mx.eval(t)
            rates.append(B * a.new_tokens / (time.perf_counter() - t0))
        rates.sort()
        return rates[len(rates) // 2], rates

    fuse = ("sconv", "attn")
    ref = [r[0] for r in run(Dec13(m, 1, ()), a.parity_tokens)]
    fus = [r[0] for r in run(Dec13(m, 1, fuse), a.parity_tokens)]
    mism = sum(1 for x, y in zip(ref, fus) if x != y)
    check()
    wide = run(Dec13(m, a.wide, fuse), a.parity_tokens)
    lane_mism = sum(1 for i, step in enumerate(wide) for t in step if t != fus[i])

    b1, b1_all = toks_per_s(1, fuse, a.reps)
    ladder = {1: b1}
    for B in (8, 16, 32, a.wide):
        if B != 1 and B <= a.wide:
            mx.clear_cache()
            ladder[B], _ = toks_per_s(B, fuse, max(2, a.reps - 2))
    mx.clear_cache()
    dec = Dec13(m, 1, fuse)
    dec.start(prompt)
    run(dec, 4)
    t = dec.start(prompt)
    lat = []
    for _ in range(a.quantum_steps):
        s = time.perf_counter()
        t = dec.step(t)
        mx.eval(t)
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()
    p99 = lat[min(len(lat) - 1, int(0.99 * len(lat)))]
    metrics = {
        "tok_s_b1": b1,
        "tok_s_b1_lo": b1_all[0],
        "tok_s_b1_hi": b1_all[-1],
        "tok_s_b64": ladder.get(64, ladder[a.wide]),
        "peak_rss_gb": rss_gb(),
        "quantum_p99_ms": p99,
        "greedy_mismatches": float(mism),
        "vram_gb": mx.get_peak_memory() / (1 << 30),
        "lane_mismatches_wide": float(lane_mism),
        "load_s": load_s,
    }
    for B, v in ladder.items():
        metrics[f"tok_s_agg_b{B}"] = v
    desc = {
        "quant": "bf16" if a.bf16 else ("q4g64+q3w2" if a.q3_w2 else "q4g64"),
        "fuse": "sconv,attn",
        "wide": a.wide,
        "layers": cfg.n_layers,
        "prompt_len": a.prompt_len,
        "new_tokens": a.new_tokens,
    }
    return metrics, desc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", help="local dir with config.json + model.safetensors (never downloaded here)")
    ap.add_argument("--out")
    ap.add_argument("--standalone", action="store_true", help="skip llm_gate/engram lease (still checks swap and forbidden env)")
    ap.add_argument("--max-swap-gib", type=float, default=4.0)
    ap.add_argument("--expect-gb", type=float, default=8.0, help="gate footprint: ~4 GB bf16 load transient + ~2 GB Q4 + KV")
    ap.add_argument("--check-gate", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--q3-w2", action="store_true", help="selective Q3 g64 on FFN down_proj (layers 0,1,22,23 stay Q4)")
    ap.add_argument("--wide", type=int, default=64, choices=(8, 16, 32, 64))
    ap.add_argument("--max-t", type=int, default=1280)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--parity-tokens", type=int, default=48)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quantum-steps", type=int, default=200)
    a = ap.parse_args(argv)

    rc, detail = preflight(a)
    if rc != RC_OK:
        print(f"REFUSED rc={rc}: {detail}", file=sys.stderr)
        emit(failure_payload(f"refused: {detail}"))
        return rc
    if a.check_gate:
        print(detail, file=sys.stderr)
        return RC_OK
    if not a.snap or not os.path.isfile(os.path.join(a.snap, "model.safetensors")):
        emit(failure_payload("--snap with model.safetensors required"))
        return RC_CONFIG

    if a.standalone:
        keeper = _NoopKeeper()
    else:
        engram_repo = os.environ.get("ENGRAM_REPO", "")
        if engram_repo and engram_repo not in sys.path:
            sys.path.insert(0, engram_repo)
        try:
            from engram import GateClient, require_gpu_free  # noqa: PLC0415

            gate = GateClient()
            lease = require_gpu_free(gate, expect_gb=a.expect_gb)
        except Exception as e:  # GPUBusy, GateRefused, ImportError: all refusals
            print(f"REFUSED rc=3: no lease: {e}", file=sys.stderr)
            emit(failure_payload(f"refused: no lease: {e}"))
            return RC_REFUSED
        keeper = LeaseKeeper(gate, lease)
        keeper.start()

    try:
        metrics, desc = measure(a, keeper)
        if keeper.lost:
            raise RuntimeError(f"lease lost: {keeper.lost}")
        payload = success_payload(metrics, desc)
        if metrics["greedy_mismatches"] > 0:
            payload["detail"] = f"fused!=unfused greedy ({int(metrics['greedy_mismatches'])} tokens)"
    except Exception as e:
        payload = failure_payload(f"{type(e).__name__}: {e}")
    finally:
        keeper.stop()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=True)
    emit(payload)
    if keeper.lost:
        return RC_LEASE_LOST
    return RC_OK if payload["ok"] and payload["metrics"].get("greedy_mismatches", 1) == 0 else RC_CHECK_FAILED


if __name__ == "__main__":
    sys.exit(main())
