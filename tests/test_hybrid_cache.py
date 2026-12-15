"""CPU-only tests for the hybrid prefix cache (FlashStates + EvolvingInfra) and its Octave certification."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lfm3_mlx.hybrid_cache import Lfm3HybridPrefixCache, PrefillCostModel, state_bytes, tokens_to_segments
from lfm3_mlx.octave_prefix import (Lfm3PrefixParams, ablation_ladder, default_config, evaluate_lfm3_prefix,
                                    run_lfm3_octave_certification)

ROOT = Path(__file__).resolve().parent.parent
OCTAVE = os.environ.get("OCTAVE_REPO", "")
CFG = default_config()
MB = 1 << 20


def mk(budget=10**12, **kw):
    t = [0.0]
    kw.setdefault("clock", lambda: t[0])
    c = Lfm3HybridPrefixCache(CFG, budget, **kw)
    c.t = t
    return c


def S(*parts):
    return [(k, n) for k, n in parts]


class CostAndBytes(unittest.TestCase):
    def test_cost_formula(self):
        m = PrefillCostModel()
        a, b = 1000, 9000
        self.assertAlmostEqual(m.seconds(a, b), (b - a) * 1.862e-5 + 3.33e-6 * (b * b - a * a) / 2e5)
        self.assertEqual(m.seconds(5, 5), 0.0)
        self.assertEqual(m.seconds(9, 3), 0.0)

    def test_layout(self):
        self.assertEqual((CFG.count("conv"), CFG.count("sliding_attention"), CFG.count("full_attention")), (13, 5, 6))

    def test_byte_accounting_exact(self):
        c = mk()
        c.insert(S(("a", 700), ("b", 300)), scope="s", session="x")
        self.assertEqual(c.used_bytes, state_bytes(CFG, 1000))
        self.assertEqual(c.used_bytes, c.recount_bytes())
        self.assertEqual(state_bytes(CFG, 1000), CFG.conv_bytes() + CFG.kv_bytes(1000))

    def test_tokens_to_segments(self):
        segs = tokens_to_segments(list(range(40)), chunk=16)
        self.assertEqual([n for _, n in segs], [16, 16, 8])


class Lookup(unittest.TestCase):
    def test_exact_boundary_only(self):
        c = mk()
        c.insert(S(("a", 500)), scope="s")
        self.assertIsNone(c.get_longest(S(("a", 499)), scope="s"))  # shorter than the checkpoint: unusable
        self.assertEqual(c.get_longest(S(("a", 500), ("b", 10)), scope="s").length, 500)
        self.assertEqual(c.get_longest(S(("a", 900)), scope="s").length, 500)  # longer request, same content id

    def test_frontier_vs_block(self):
        f, b = mk(frontier_checkpoint=True), mk(frontier_checkpoint=False, block_size=64)
        segs = S(("a", 1000), ("t", 77))
        self.assertEqual(f.insert(segs, scope="s"), [1077])
        self.assertEqual(b.insert(segs, scope="s"), [1024])
        self.assertEqual(f.get_longest(segs, scope="s").length, 1077)
        self.assertEqual(b.get_longest(segs, scope="s").length, 1024)

    def test_shared_boundary_checkpoint(self):
        c = mk()
        c.insert(S(("sys", 1100), ("u1", 300)), scope="s", checkpoints=[1100])
        self.assertEqual(c.get_longest(S(("sys", 1100), ("u2", 50)), scope="s").length, 1100)

    def test_lineage_and_reparent(self):
        c = mk()
        c.insert(S(("a", 100)), scope="s")
        c.insert(S(("a", 100), ("b", 100)), scope="s")
        c.insert(S(("a", 100), ("b", 100), ("c", 100)), scope="s")
        mid = c._entries[("s", (("a", 100), ("b", 100)))]
        top = c._entries[("s", (("a", 100), ("b", 100), ("c", 100)))]
        self.assertIs(top.parent, mid)
        c._remove(mid)  # fallback ancestor
        self.assertIs(top.parent, c._entries[("s", (("a", 100),))])
        self.assertEqual(c.used_bytes, c.recount_bytes())

    def test_late_ancestor_adopts_child(self):
        c = mk()
        c.insert(S(("a", 100), ("b", 100)), scope="s")
        c.insert(S(("a", 100)), scope="s")
        child = c._entries[("s", (("a", 100), ("b", 100)))]
        self.assertEqual(child.parent.length, 100)


class Eviction(unittest.TestCase):
    def test_budget_never_exceeded_and_oversize(self):
        budget = state_bytes(CFG, 2000) * 3
        c = mk(budget)
        for i in range(30):
            c.insert(S((f"x{i}", 1500)), scope="s")
            self.assertLessEqual(c.recount_bytes(), budget)
            self.assertEqual(c.used_bytes, c.recount_bytes())
        self.assertEqual(c.insert(S(("big", 10**7)), scope="s"), [])
        self.assertEqual(c.stats["rejected_oversize"], 1)

    def test_lru_order(self):
        c = mk(state_bytes(CFG, 1000) * 2 + 1)
        c.insert(S(("a", 1000)), scope="s")
        c.t[0] = 1
        c.insert(S(("b", 1000)), scope="s")
        c.t[0] = 2
        c.get_longest(S(("a", 1000)), scope="s")
        c.t[0] = 3
        c.insert(S(("c", 1000)), scope="s")
        self.assertIsNotNone(c.get_longest(S(("a", 1000)), scope="s"))
        self.assertIsNone(c.get_longest(S(("b", 1000)), scope="s"))

    def test_gds_keeps_expensive_dense_entry(self):
        c = mk(state_bytes(CFG, 4000) + state_bytes(CFG, 100) + 10, eviction="gds")
        c.insert(S(("big", 4000)), scope="s")
        c.insert(S(("tiny", 100)), scope="s")
        c.insert(S(("tiny2", 100)), scope="s")
        self.assertIsNotNone(c.get_longest(S(("big", 4000)), scope="s"))

    def test_tiers_and_branch_protection(self):
        c = mk(leaf_last=True)
        c.insert(S(("a", 100)), scope="s", session="p")
        c.insert(S(("a", 100), ("b", 50)), scope="s", session="p")
        c.insert(S(("a", 100), ("c", 50)), scope="s", session="q")
        root = c._entries[("s", (("a", 100),))]
        leaf = c._entries[("s", (("a", 100), ("b", 50)))]
        now = c.clock()
        self.assertEqual(c._live_children(root), 2)
        self.assertEqual(c._tier(root, now), 2)  # branch point is protected like a leaf
        self.assertEqual(c._tier(leaf, now), 2)
        c.insert(S(("a", 100), ("b", 50), ("d", 20)), scope="s", session="p")
        self.assertEqual(c._tier(leaf, now), 1)  # now an inner node
        c.t[0] = 1000
        for e in c._entries.values():
            if not e.children:
                self.assertEqual(c._tier(e, c.clock()), 1)  # idle leaf demoted

    def test_no_leaf_last_is_flat(self):
        c = mk(leaf_last=False)
        c.insert(S(("a", 100)), scope="s", session="p")
        c.mark_dead("p", scope="s")
        self.assertTrue(all(c._tier(e, 0) == 1 for e in c._entries.values()))

    def test_leaf_only_clock_monotone(self):
        budget = state_bytes(CFG, 2500) * 4
        for leaf_last in (False, True):
            c = mk(budget, eviction="gds", leaf_last=leaf_last)
            last = 0.0
            for i in range(60):
                c.t[0] += 1
                c.insert(S(("sys", 800), (f"u{i}", 300 + i * 7)), scope="s", session=f"s{i % 5}", checkpoints=[800])
                self.assertGreaterEqual(c.L, last)
                last = c.L
            self.assertGreater(c.stats["evictions"], 0)

    def test_leaf_clock_ignores_inner_and_dead(self):
        c = mk(eviction="gds", leaf_last=True)
        c.insert(S(("a", 100)), scope="s", session="p")
        c.insert(S(("a", 100), ("b", 900)), scope="s", session="p")
        inner = c._entries[("s", (("a", 100),))]
        inner.h = 99.0
        c._remove(inner)
        self.assertEqual(c.L, 0.0)
        c2 = mk(eviction="gds", leaf_last=False)
        c2.insert(S(("a", 100)), scope="s", session="p")
        c2.insert(S(("a", 100), ("b", 900)), scope="s", session="p")
        e = c2._entries[("s", (("a", 100),))]
        e.h = 99.0
        c2._remove(e)
        self.assertEqual(c2.L, 99.0)


class Hooks(unittest.TestCase):
    def test_dead_branch_preserves_shared_ancestor(self):
        c = mk(leaf_last=True)
        c.insert(S(("sys", 500), ("p", 100)), scope="s", session="parent", checkpoints=[500])
        c.insert(S(("sys", 500), ("p", 100), ("sub", 80)), scope="s", session="sub")
        freed = c.evict_session("sub", scope="s")
        self.assertEqual(freed, state_bytes(CFG, 680))
        self.assertIsNotNone(c.get_longest(S(("sys", 500), ("p", 100), ("zz", 5)), scope="s"))
        self.assertEqual(c.used_bytes, c.recount_bytes())

    def test_finished_only_owner_frees_chain(self):
        c = mk(leaf_last=True)
        c.insert(S(("a", 300), ("b", 100)), scope="s", session="x", checkpoints=[300])
        c.evict_session("x", scope="s")
        self.assertEqual((len(c), c.used_bytes), (0, 0))

    def test_compaction_releases_long_entries(self):
        c = mk(leaf_last=True)
        c.insert(S(("sys", 500), ("t", 1000)), scope="s", session="x", checkpoints=[500])
        self.assertEqual(c.on_compaction("x", 500, scope="s"), 1)
        self.assertEqual(c.n_dead(), 1)
        self.assertEqual(c.evict_session("x", scope="s"), state_bytes(CFG, 1500) + state_bytes(CFG, 500))

    def test_hit_revives_dead(self):
        c = mk(leaf_last=True)
        c.insert(S(("a", 300)), scope="s", session="x")
        c.mark_dead("x", scope="s")
        self.assertEqual(c.n_dead(), 1)
        c.get_longest(S(("a", 300)), scope="s", session="y")
        self.assertEqual(c.n_dead(), 0)

    def test_dead_evicted_first(self):
        c = mk(state_bytes(CFG, 1000) * 2 + 1, leaf_last=True)
        c.insert(S(("old", 1000)), scope="s", session="x")
        c.t[0] = 5
        c.insert(S(("new", 1000)), scope="s", session="y")
        c.mark_dead("y", scope="s")  # newer but dead
        c.t[0] = 6
        c.insert(S(("z", 1000)), scope="s", session="z")
        self.assertIsNotNone(c.get_longest(S(("old", 1000)), scope="s", touch=False))
        self.assertIsNone(c.get_longest(S(("new", 1000)), scope="s", touch=False))


class Isolation(unittest.TestCase):
    def test_scopes_strictly_isolated(self):
        c = mk(leaf_last=True)
        c.insert(S(("a", 400)), scope="A", session="same")
        self.assertIsNone(c.get_longest(S(("a", 400)), scope="B"))
        c.insert(S(("a", 400)), scope="B", session="same")
        c.evict_session("same", scope="A")
        self.assertEqual(c.entry_lengths("A"), [])
        self.assertEqual(c.entry_lengths("B"), [400])
        self.assertEqual(c.get_longest(S(("a", 400)), scope="B").scope, "B")


class Trace(unittest.TestCase):
    def test_deterministic_and_clean(self):
        p = Lfm3PrefixParams(leaf_last=True, eviction="gds", frontier=True, hooks=True)
        a, b = evaluate_lfm3_prefix(p, 3), evaluate_lfm3_prefix(p, 3)
        self.assertEqual(a, b)
        m = a["metrics"]
        self.assertEqual((m["scope_leaks"], m["over_budget_bytes"], m["byte_mismatches"], m["leaf_clock_regressions"]),
                         (0.0, 0.0, 0.0, 0.0))
        self.assertGreater(m["requests"], 300)
        self.assertNotEqual(a["value"], evaluate_lfm3_prefix(p, 4)["value"])

    def test_policy_ordering(self):
        base, ll, hk = ablation_ladder()[0], None, None
        lad = {p.label: p for p in ablation_ladder()}
        v = lambda p: sum(evaluate_lfm3_prefix(p, s)["value"] for s in range(3))
        self.assertLess(v(lad["GDS_leaflast"]), v(base))
        self.assertLess(v(lad["GDS_leaflast_compaction"]), v(lad["GDS_leaflast"]))

    def test_faults_detected(self):
        champ = lad = {p.label: p for p in ablation_ladder()}["GDS_leaflast_compaction"]
        leak = evaluate_lfm3_prefix(replace(champ, fault="leak"), 0)["metrics"]
        over = evaluate_lfm3_prefix(replace(champ, fault="overbudget"), 0)["metrics"]
        self.assertGreater(leak["scope_leaks"], 0)
        self.assertGreater(over["over_budget_bytes"], 0)

    def test_params_validation(self):
        with self.assertRaises(ValueError):
            Lfm3PrefixParams.from_source(b'{"eviction": "fifo"}')
        with self.assertRaises(ValueError):
            Lfm3PrefixParams.from_source(b'{"nope": 1}')
        p = Lfm3PrefixParams(leaf_last=True)
        self.assertEqual(Lfm3PrefixParams.from_source(p.to_source()), p)

    def test_cli_json_line(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            f.write_bytes(Lfm3PrefixParams().to_source())
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            r = subprocess.run([sys.executable, "-m", "lfm3_mlx.octave_prefix", "--artifact", str(f), "--seed", "1"],
                               capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertTrue(out["ok"])
            self.assertAlmostEqual(out["value"], evaluate_lfm3_prefix(Lfm3PrefixParams(), 1)["value"])
            bad = subprocess.run([sys.executable, "-m", "lfm3_mlx.octave_prefix", "--artifact", str(f) + ".missing"],
                                 capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(json.loads(bad.stdout.strip().splitlines()[-1])["ok"], False)


class OctaveCertification(unittest.TestCase):
    def setUp(self):
        if not OCTAVE:
            self.skipTest("OCTAVE_REPO not set")
        if OCTAVE not in sys.path:
            sys.path.insert(0, OCTAVE)
        try:
            import octave  # noqa: F401
        except Exception as e:  # pragma: no cover
            self.skipTest(f"octave not importable: {e}")

    def test_ladder_keep_and_negative_controls_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_lfm3_octave_certification(d, n_blocks=16, master_seed=7)
        rows = {x["label"]: x for x in r["rows"]}
        for k in ("GDS_leaflast", "GDS_leaflast_compaction"):
            self.assertIn("KEEP", rows[k]["verdict"], rows[k])
            self.assertTrue(rows[k]["promoted"])
            self.assertGreater(rows[k]["ci_low"], 0.0)
        self.assertEqual(r["champion"], "GDS_leaflast_compaction")
        self.assertTrue(r["fail_closed"], r["controls"])
        for c in r["controls"]:
            self.assertEqual(c["stage"], "guard")
            self.assertFalse(c["promoted"])


if __name__ == "__main__":
    unittest.main()
