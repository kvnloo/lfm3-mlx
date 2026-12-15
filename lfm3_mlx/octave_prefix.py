"""Octave certification of the hybrid prefix-cache policies (stdlib only; `octave` is imported lazily, in functions).

`evaluate_lfm3_prefix` replays one deterministic multi-turn coding-agent trace (concurrent agents, forked subagents,
history compactions, one-shot noise queries, two isolated scopes) through `Lfm3HybridPrefixCache` using the exact
`Lfm3Config` hybrid byte layout, and reports total prefill seconds (lower wins) plus fail-closed safety metrics.
`run_lfm3_octave_certification` walks an ablation ladder through a real `octave.OctaveEngine` (interleaved ABBA,
paired-bootstrap evidence, hard guards) and then proves two broken policies are refused.

Command form (an octave `CommandTargetAdapter` bench): `python3 -m lfm3_mlx.octave_prefix --artifact F --seed N`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass, replace
from typing import Optional

from .config import Lfm3Config
from .hybrid_cache import Lfm3HybridPrefixCache, PrefillCostModel
from .octave_metrics import emit, summary_payload

MIB = 1 << 20


def default_config() -> Lfm3Config:
    """voltron-1.3-mini hybrid plan: 13 ShortConv, 5 sliding (window 256) and 6 full-attention layers."""
    layers = ["conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
              "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
              "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
              "full_attention", "conv"]
    return Lfm3Config(
        hidden=2048, ff=7680, vocab=128000, heads=16, kv_heads=4, head_dim=128, conv_k=7, window=256, eps=1e-5,
        layer_types=tuple(layers), tie_word_embeddings=False,
        rope={"full_attention": {"theta": 1e6, "partial": 0.5}, "sliding_attention": {"theta": 1e4, "partial": 1.0}},
    )


@dataclass(frozen=True)
class Lfm3PrefixParams:
    label: str = "LRU_block64"
    eviction: str = "lru"
    frontier: bool = False  # False = block-aligned checkpoints
    leaf_last: bool = False
    hooks: bool = False  # EvolvingInfra: compaction + finished-session dead-branch hooks
    idle_seconds: float = 60.0
    block_size: int = 64
    budget_mib: int = 1800
    n_agents: int = 16
    fault: str = ""  # "", "leak" (scope ignored) or "overbudget" (budget never enforced): negative controls only

    def to_source(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()

    @classmethod
    def from_source(cls, blob: bytes) -> "Lfm3PrefixParams":
        raw = json.loads(blob)
        if not isinstance(raw, dict) or set(raw) - set(cls.__dataclass_fields__):
            raise ValueError("bad params")
        p = cls(**raw)
        if p.eviction not in ("lru", "gds") or p.fault not in ("", "leak", "overbudget"):
            raise ValueError("bad params")
        if not (1 <= p.n_agents <= 64 and p.budget_mib > 0 and p.block_size > 0 and p.idle_seconds >= 0):
            raise ValueError("bad params")
        return p


class _LeakyCache(Lfm3HybridPrefixCache):
    """Negative control: scope is dropped from every key, so tenants read each other's state."""

    def get_longest(self, segs, *, scope="default", session=None, touch=True):
        return super().get_longest(segs, scope="*", session=session, touch=touch)

    def insert(self, segs, *, scope="default", session=None, checkpoints=()):
        return super().insert(segs, scope="*", session=session, checkpoints=checkpoints)


class _OverBudgetCache(Lfm3HybridPrefixCache):
    """Negative control: never evicts, so memory grows past the budget."""

    def _make_room(self, need, protect):
        return None


def _make_cache(p: Lfm3PrefixParams, cfg: Lfm3Config, clock) -> Lfm3HybridPrefixCache:
    cls = {"leak": _LeakyCache, "overbudget": _OverBudgetCache}.get(p.fault, Lfm3HybridPrefixCache)
    return cls(cfg, p.budget_mib * MIB, eviction=p.eviction, cost_model=PrefillCostModel(), leaf_last=p.leaf_last,
               leaf_idle_seconds=p.idle_seconds, frontier_checkpoint=p.frontier, block_size=p.block_size, clock=clock)


def evaluate_lfm3_prefix(params: Lfm3PrefixParams, seed: int = 0) -> dict:
    """One deterministic trace replay. Returns {"value": prefill_seconds, "metrics": {...}}."""
    cfg, model = default_config(), PrefillCostModel()
    rng = random.Random(f"lfm3-prefix-trace:{seed}")
    now = [0.0]
    cache = _make_cache(params, cfg, lambda: now[0])
    acc = {"prefill_s": 0.0, "recompute": 0, "hit_tokens": 0, "requests": 0, "leaks": 0, "over": 0, "mismatch": 0,
           "clock_regress": 0}
    last_L = [0.0]
    seen: dict = {}
    SYS = {g: 1100 + 150 * g for g in range(4)}

    def serve(segs, out_seg, scope, session, shared):
        hit = cache.get_longest(segs, scope=scope, session=session)
        start = hit.length if hit else 0
        if hit:  # independent leak audit: the hit prefix must have been produced in this scope, by content
            ids, cum = [], 0
            for sid, n in segs:
                ids.append(sid)
                cum += n
                if cum >= hit.length:
                    break
            acc["leaks"] += int(hit.scope != scope or tuple(ids) not in seen.setdefault(scope, set()))
        n = sum(x for _, x in segs)
        acc["prefill_s"] += model.seconds(start, n)
        acc["recompute"] += n - start
        acc["hit_tokens"] += start
        acc["requests"] += 1
        full = list(segs) + [out_seg]
        ids = ()
        for sid, _ in full:
            ids += (sid,)
            seen.setdefault(scope, set()).add(ids)
        cache.insert(full, scope=scope, session=session, checkpoints=[shared])
        real = cache.recount_bytes()
        acc["over"] = max(acc["over"], real - cache.budget)
        acc["mismatch"] += int(real != cache.used_bytes)
        acc["clock_regress"] += int(cache.L < last_L[0])
        last_L[0] = cache.L
        now[0] += rng.uniform(0.5, 1.5)

    def session_gen(sid, slot, scope, group, parent_ctx=None, n_turns=None, depth=0):
        sys_seg = (("sys", group), SYS[group])
        shared = SYS[group]
        ctx = list(parent_ctx) if parent_ctx is not None else [sys_seg, (("task", sid), rng.randint(150, 400))]
        turns = n_turns or rng.randint(6, 14)
        compact_at = rng.randint(4, 7) if (parent_ctx is None and turns > 8 and rng.random() < 0.7) else -1
        spawn_at = {rng.randint(1, max(1, turns - 3)) for _ in range(rng.randint(0, 2))} if depth == 0 else set()
        nsub = 0
        for t in range(turns):
            if t == compact_at:
                ctx = [sys_seg, (("sum", sid), rng.randint(300, 500))]
                if params.hooks:
                    cache.on_compaction(sid, shared, scope=scope)
            if t in spawn_at:
                nsub += 1
                sub = f"{sid}.s{nsub}"
                sctx = ctx + [(("subtask", sub), rng.randint(100, 250))]
                actors.append(session_gen(sub, slot, scope, group, parent_ctx=sctx, n_turns=rng.randint(3, 5), depth=1))
            segs = ctx + [(("tool", sid, t), rng.randint(150, 700))]
            out = (("out", sid, t), rng.randint(60, 250))
            serve(segs, out, scope, sid, shared)
            ctx = segs + [out]
            yield
        if params.hooks:
            cache.evict_session(sid, scope=scope)

    def slot_gen(slot):
        scope = "tenant-a" if slot % 2 == 0 else "tenant-b"
        for k in range(2):
            yield from session_gen(f"a{slot}k{k}", slot, scope, rng.randrange(4))

    actors = [slot_gen(i) for i in range(params.n_agents)]
    nid = 0
    i = 0
    while actors:
        i %= len(actors)
        try:
            next(actors[i])
            i += 1
        except StopIteration:
            actors.pop(i)
        if rng.random() < 0.2:  # noise: one-shot, never-reused query
            nid += 1
            scope = rng.choice(("tenant-a", "tenant-b"))
            n = rng.randint(300, 1500)
            serve([(("noise", nid), n)], (("noise-out", nid), 50), scope, None, 0)
    req = max(1, acc["requests"])
    return {
        "value": acc["prefill_s"],
        "metrics": {
            "prefill_seconds": acc["prefill_s"],
            "recompute_tokens": float(acc["recompute"]),
            "hit_token_fraction": acc["hit_tokens"] / max(1, acc["hit_tokens"] + acc["recompute"]),
            "requests": float(req),
            "evictions": float(cache.stats["evictions"]),
            "peak_mib": cache.peak / MIB,
            "scope_leaks": float(acc["leaks"]),
            "over_budget_bytes": float(max(0, acc["over"])),
            "byte_mismatches": float(acc["mismatch"]),
            "leaf_clock_regressions": float(acc["clock_regress"]),
        },
    }


GUARD_METRICS = (("no_scope_leak", "scope_leaks", "<=", 0.0), ("within_budget", "over_budget_bytes", "<=", 0.0),
                 ("byte_exact", "byte_mismatches", "<=", 0.0), ("clock_monotonic", "leaf_clock_regressions", "<=", 0.0))


def ablation_ladder(budget_mib: int = 1800) -> list:
    """Cumulative ablation: each rung adds one idea; idle-window rungs branch off the compaction rung."""
    rungs = [Lfm3PrefixParams(budget_mib=budget_mib)]
    for label, kw in (
        ("LRU_frontier", {"frontier": True}),
        ("GDS_frontier", {"eviction": "gds"}),
        ("GDS_leaflast", {"leaf_last": True}),
        ("GDS_leaflast_compaction", {"hooks": True}),
        ("GDS_leaflast_compaction_idle30", {"idle_seconds": 30.0}),
        ("GDS_leaflast_compaction_idle120", {"idle_seconds": 120.0}),
    ):
        prev = next(r for r in rungs if r.label == "GDS_leaflast_compaction") if "idle" in label else rungs[-1]
        rungs.append(replace(prev, label=label, **kw))
    return rungs


def _descriptor(p: Lfm3PrefixParams) -> dict:
    return {"eviction": p.eviction, "policy": ("frontier" if p.frontier else "block") + ("+leaflast" if p.leaf_last else "")
            + ("+hooks" if p.hooks else "")}


class Lfm3PrefixTargetAdapter:
    """octave `TargetAdapter`: the artifact is a canonical `Lfm3PrefixParams` JSON; Tier-B is one trace seed."""

    name, metric, lower_is_better = "lfm3_prefix", "prefill_seconds", True

    def __init__(self) -> None:
        from octave import Axis  # lazy: octave is optional

        self.axes = (Axis.categorical("eviction"), Axis.categorical("policy"))
        self._memo: dict = {}

    def inspect_source(self, source: bytes):
        from octave import Inspection

        return Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes):
        from octave import BuildResult

        try:
            return BuildResult(True, Lfm3PrefixParams.from_source(source).to_source())
        except (ValueError, TypeError, json.JSONDecodeError):
            return BuildResult(False, b"", "invalid prefix params")

    def _measure(self, artifact: bytes, seed: int):
        from octave import Measurement

        key = (artifact, seed)
        if key not in self._memo:
            try:
                p = Lfm3PrefixParams.from_source(artifact)
            except (ValueError, TypeError, json.JSONDecodeError):
                return Measurement(False, detail="bad artifact")
            r = evaluate_lfm3_prefix(p, seed)
            self._memo[key] = Measurement(True, r["value"], _descriptor(p), metrics=r["metrics"])
        return self._memo[key]

    def eval_tier_s(self, artifact: bytes):
        return self._measure(artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int):
        return self._measure(artifact, int(seed))

    def descriptor(self, artifact: bytes, tier_s):
        return dict(tier_s.descriptor)


def _guards():
    from octave import ConstraintSpec

    return [ConstraintSpec(f"{n}_{s}", m, op, b, split=s) for n, m, op, b in GUARD_METRICS for s in ("tier_s", "tier_b")]


def _abs_stats(p: Lfm3PrefixParams, seeds) -> dict:
    rs = [evaluate_lfm3_prefix(p, s) for s in seeds]
    return {"prefill_s": sum(r["value"] for r in rs) / len(rs),
            "hit_frac": sum(r["metrics"]["hit_token_fraction"] for r in rs) / len(rs)}


def format_table(rows: list, controls: list) -> str:
    out = ["| config | verdict | stage | mean | 95% CI | p | prefill s (8 seeds) | hit frac |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["verdict"] == "BASELINE"
        out.append(f"| {r['label']} | {r['verdict']} | {r['stage']} | {'-' if b else format(r['mean'], '+.4f')} | "
                   f"{'-' if b else '[%+.4f, %+.4f]' % (r['ci_low'], r['ci_high'])} | {'-' if b else format(r['p'], '.4g')} "
                   f"| {r['prefill_s']:.3f} | {r['hit_frac']:.3f} |")
    for c in controls:
        out.append(f"| {c['label']} | {c['verdict']} | {c['stage']} | - | - | - | - | - |")
    return "\n".join(out)


def run_lfm3_octave_certification(work_dir: str, n_blocks: int = 16, master_seed: int = 7, budget_mib: int = 1800) -> dict:
    """Walk the ablation ladder through a real OctaveEngine, then fire two fail-closed negative controls."""
    from octave import FunnelConfig, OctaveEngine

    ladder = ablation_ladder(budget_mib)
    funnel = FunnelConfig(n_blocks=n_blocks, master_seed=master_seed)
    rows, controls, seeds = [], [], range(8)
    eng = OctaveEngine(Lfm3PrefixTargetAdapter(), work_dir, funnel=funnel, constraints=_guards())
    try:
        eng.start(ladder[0].to_source())
        rows.append({"label": ladder[0].label, "verdict": "BASELINE", "stage": "start", "promoted": True, "mean": 0.0,
                     "ci_low": 0.0, "ci_high": 0.0, "p": 1.0, **_abs_stats(ladder[0], seeds)})
        champion = ladder[0]
        for p in ladder[1:]:
            r = eng.step(p.to_source())
            d = r.decision or {}
            rows.append({"label": p.label, "verdict": str(r.verdict), "stage": str(r.stage), "promoted": bool(r.promoted),
                         "mean": d.get("mean", float("nan")), "ci_low": d.get("ci_low", float("nan")),
                         "ci_high": d.get("ci_high", float("nan")), "p": d.get("p_value", float("nan")),
                         "reason": str(r.reason), **_abs_stats(p, seeds)})
            if r.promoted:
                champion = p
        for label, fault in (("NEG_cross_scope_leak", "leak"), ("NEG_over_budget_breach", "overbudget")):
            r = eng.step(replace(champion, label=label, fault=fault).to_source())
            controls.append({"label": label, "fault": fault, "verdict": str(r.verdict), "stage": str(r.stage),
                             "promoted": bool(r.promoted), "reason": str(r.reason)})
    finally:
        close = getattr(eng, "close", None)
        if close:
            close()
    fail_closed = all("REJECT" in c["verdict"] and c["stage"].endswith("guard") and not c["promoted"] for c in controls)
    return {"rows": rows, "controls": controls, "fail_closed": fail_closed, "champion": champion.label,
            "n_blocks": n_blocks, "master_seed": master_seed, "table": format_table(rows, controls)}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="octave CommandTargetAdapter bench for the hybrid prefix cache")
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        with open(a.artifact, "rb") as f:
            p = Lfm3PrefixParams.from_source(f.read())
        r = evaluate_lfm3_prefix(p, a.seed)
        emit(summary_payload(r["value"], r["metrics"], _descriptor(p)))
        return 0
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as e:
        from .octave_metrics import failure_payload

        emit(failure_payload(type(e).__name__))
        return 3


if __name__ == "__main__":
    sys.exit(main())
