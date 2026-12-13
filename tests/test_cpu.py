"""CPU-only tests (stdlib unittest; run with `pytest -q` or `python3 -m unittest discover -s tests`). No mlx, no GPU."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lfm3_mlx import config as vc
from lfm3_mlx import octave_metrics as om

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "fixtures" / "voltron_1_3_config.json"
ENGRAM = os.environ.get("ENGRAM_REPO", "")
OCTAVE = os.environ.get("OCTAVE_REPO", "")


def run_bench(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("MLX_DSPARK_FORCE_SMALL_M", "LLM_GATE_PY")}
    e["PYTHONPATH"] = str(ROOT) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.update(env or {})
    return subprocess.run(
        [sys.executable, "-m", "lfm3_mlx.bench", *args],
        capture_output=True,
        text=True,
        env=e,
        timeout=120,
    )


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.c = vc.load_config(str(FIX))

    def test_exact_voltron_1_3_mini_shape(self):
        c = self.c
        self.assertEqual((c.n_layers, c.count("conv"), c.count("sliding_attention"), c.count("full_attention")), (24, 13, 5, 6))
        self.assertEqual((c.conv_k, c.window, c.vocab, c.hidden, c.ff), (7, 256, 128000, 2048, 7680))
        self.assertEqual((c.heads, c.kv_heads, c.head_dim), (16, 4, 128))
        self.assertFalse(c.tie_word_embeddings)
        self.assertEqual(c.rope["full_attention"]["partial"], 0.5)
        self.assertEqual(c.rope["sliding_attention"]["partial"], 1.0)
        self.assertEqual((c.rope_angles("full_attention"), c.rope_angles("sliding_attention")), (32, 64))
        self.assertEqual(len(c.attn_ids), 11)

    def test_zero_ple_anywhere(self):
        with open(FIX, encoding="utf-8") as f:
            raw = json.load(f)
        self.assertEqual([k for k in raw if "ple" in k.lower()], [])
        self.assertIsNone(vc.check_weight_keys(vc.expected_weight_keys(self.c), self.c))
        self.assertEqual(len(vc.expected_weight_keys(self.c)), 3 + 24 * 7 + 13 * 3 + 11 * 7)  # 287
        self.assertFalse([k for k in vc.expected_weight_keys(self.c) if "ple" in k.lower()])

    def test_rejects_ple_and_wrong_models(self):
        with open(FIX, encoding="utf-8") as f:
            raw = json.load(f)
        for bad in ({"ple_hidden_size": 256}, {"model_type": "llama"}, {"layer_types": ["conv"]}):
            with self.assertRaises(ValueError, msg=str(bad)):
                vc.parse_config({**raw, **bad})

    def test_weight_key_contract_fails_closed(self):
        keys = set(vc.expected_weight_keys(self.c))
        k0 = sorted(keys)[0]
        self.assertIn("missing", vc.check_weight_keys(keys - {k0}, self.c))
        self.assertIn("unexpected", vc.check_weight_keys(keys | {"model.layers.0.extra.weight"}, self.c))
        self.assertIn("PLE", vc.check_weight_keys(keys | {"model.layers.3.ple.table.weight"}, self.c))

    def test_state_bytes_and_engram_layout_compat(self):
        c = self.c
        self.assertEqual(c.conv_bytes(), 13 * 6 * 2048 * 2)
        self.assertEqual(c.kv_bytes(1000), 2 * 4 * 128 * 2 * (6 * 1000 + 5 * 256))
        self.assertEqual(c.kv_bytes(100), 2 * 4 * 128 * 2 * 11 * 100)
        self.assertEqual(c.batch_state_bytes(64, 1000), 64 * (c.conv_bytes() + c.kv_bytes(1000)))
        if ENGRAM and ENGRAM not in sys.path:
            sys.path.insert(0, ENGRAM)
        try:
            from engram.mlx.state import HybridStateLayout
            from engram.prefix_cache import HybridLayout
        except Exception as e:
            self.skipTest(f"engram not importable: {e}")
        lay = HybridStateLayout(HybridLayout(**c.engram_layout_kwargs()))
        for n in (1, 100, 256, 1000):
            self.assertEqual(lay.stream_bytes(n), c.conv_bytes() + c.kv_bytes(n))
        self.assertEqual(lay.batch_bytes(8, 500), c.batch_state_bytes(8, 500))


class OctaveSchemaTests(unittest.TestCase):
    M = {
        "tok_s_b1": 290.0,
        "tok_s_b64": 4000.0,
        "peak_rss_gb": 3.5,
        "quantum_p99_ms": 3.4,
        "greedy_mismatches": 0,
        "vram_gb": 5.0,
    }

    def test_roundtrip_through_real_octave_parser(self):
        p = om.success_payload(self.M, {"quant": "q4g64"})
        line = json.dumps(p, sort_keys=True)
        if OCTAVE and OCTAVE not in sys.path:
            sys.path.insert(0, OCTAVE)
        try:
            from octave.adapter import _numeric_metrics, parse_json_line
        except Exception as e:
            self.skipTest(f"octave not importable: {e}")
        obj = parse_json_line("noise\n" + line + "\n")
        self.assertTrue(obj["ok"])
        self.assertAlmostEqual(obj["value"], 1000.0 / 290.0)
        got = _numeric_metrics(obj["metrics"])
        self.assertEqual(set(om.REQUIRED_METRICS) - set(got), set())
        self.assertEqual(got["tok_s_b64"], 4000.0)

    def test_fail_closed_payloads(self):
        for bad in (
            {**self.M, "tok_s_b1": float("nan")},
            {**self.M, "tok_s_b1": 0},
            {**self.M, "vram_gb": True},
            {k: v for k, v in self.M.items() if k != "quantum_p99_ms"},
        ):
            with self.assertRaises(ValueError):
                om.success_payload(bad, {})
        f = om.failure_payload("refused")
        self.assertEqual((f["ok"], f["metrics"], "value" in f), (False, {}, False))


class GateRefusalTests(unittest.TestCase):
    def fake_gate(self, tier: str, verdict: str) -> str:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "fake_gate.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"import json;print(json.dumps({{'pressure_tier':'{tier}','verdict':'{verdict}','reason':'fake'}}))\n")
        return p

    def test_swap_refusal_is_rc3_and_emits_failure_json(self):
        r = run_bench("--max-swap-gib", "0")
        self.assertEqual(r.returncode, 3, r.stderr)
        last = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(last["ok"])
        self.assertIn("swap", last["detail"])

    def test_unset_gate_fails_closed(self):
        r = run_bench("--max-swap-gib", "1e9")
        self.assertEqual(r.returncode, 3, r.stderr)
        last = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(last["ok"])

    def test_non_admit_tier_refuses(self):
        for tier in ("HOLD", "SHED", "EMERGENCY"):
            r = run_bench("--max-swap-gib", "1e9", "--snap", "/x", env={"LLM_GATE_PY": self.fake_gate(tier, "refuse")})
            self.assertEqual(r.returncode, 3, (tier, r.stderr))
            self.assertIn(tier, r.stdout)

    def test_garbage_gate_fails_closed(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "g.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("print('not json')\n")
        r = run_bench("--max-swap-gib", "1e9", env={"LLM_GATE_PY": p})
        self.assertEqual(r.returncode, 3, r.stderr)
        r = run_bench("--max-swap-gib", "1e9", env={"LLM_GATE_PY": "/nonexistent/gate.py"})
        self.assertEqual(r.returncode, 3, r.stderr)

    def test_forbidden_env_is_rc78(self):
        r = run_bench("--max-swap-gib", "1e9", env={"MLX_DSPARK_FORCE_SMALL_M": "1"})
        self.assertEqual(r.returncode, 78)

    def test_admit_without_snap_stops_before_any_gpu_import(self):
        r = run_bench("--max-swap-gib", "1e9", env={"LLM_GATE_PY": self.fake_gate("ADMIT", "admit")})
        self.assertEqual(r.returncode, 78, r.stderr)
        self.assertIn("--snap", r.stdout)

    def test_standalone_without_snap_stops_cleanly(self):
        r = run_bench("--standalone", "--max-swap-gib", "1e9")
        self.assertEqual(r.returncode, 78, r.stderr)
        self.assertIn("--snap", r.stdout)

    def test_importing_package_and_bench_does_not_import_mlx(self):
        out = subprocess.run(
            [sys.executable, "-c", f"import sys;sys.path.insert(0,{str(ROOT)!r});import lfm3_mlx,lfm3_mlx.bench;print('mlx' in sys.modules)"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


class StaticModelTests(unittest.TestCase):
    """The MLX module is never imported or run here; check it parses and keeps its safety/feature invariants."""

    def setUp(self):
        self.src = (ROOT / "lfm3_mlx" / "model.py").read_text(encoding="utf-8")
        self.tree = ast.parse(self.src)

    def test_no_ple_no_force_small_m(self):
        code = "\n".join(l for l in self.src.splitlines() if not l.strip().startswith(("#", '"""')))
        self.assertNotIn("FORCE_SMALL_M", code)
        for bad in ("PAD_", "EOS_", "ple_post", "VoltronNgramPLE", "hooks"):
            self.assertNotIn(bad, code)

    def test_required_pieces_present(self):
        names = {n.name for n in ast.walk(self.tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        for n in ("Dec13", "Dec13Adapter", "BDec13Adapter", "fused_sconv", "fused_qkprep", "fused_gate", "build", "snapshot", "restore"):
            self.assertIn(n, names)
        self.assertIn("mx.compile(self._step)", self.src)
        self.assertIn('("D", D), ("K", K)', self.src)
        self.assertIn("bits: Optional[int] = 4", self.src)

    def test_adapters_require_batch_lease(self):
        self.assertGreaterEqual(self.src.count('getattr(lease, "role", None) != "batch"'), 2)

    def test_batch_ladder_constant(self):
        self.assertEqual(vc.BATCH_LADDER, (1, 8, 16, 32, 64))


if __name__ == "__main__":
    unittest.main()
