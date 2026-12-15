"""Hybrid (ShortConv + attention) prefix-state cache policy simulator. Pure stdlib, no mlx, no GPU.

A hybrid LFM3 state cannot be sliced: the rolling ShortConv window only exists at the exact token where it was
captured, so a cached prefix is usable only at an *exact checkpoint boundary*, and every checkpoint is a full copy of
the conv state plus the (sliding/full) attention KV at that length. This module models that cache with exact bytes
from `Lfm3Config` and implements two published policy ideas:

* FlashStates: arbitrary frontier checkpointing, a `PrefillCostModel`, atomic unit-GDS eviction (a whole checkpoint is
  the unit), prefix lineage with fallback-ancestor reparenting, and 3-tier leaf-last protection
  (`_DEAD < _INNER < _LEAF`) with branch-point protection, idle-leaf demotion and a leaf-only GDS `L` clock.
* EvolvingInfra: `mark_dead`, `evict_session` (finished subagent) and `on_compaction` hooks that retire a dead branch
  without touching ancestors still shared with a live session. Every key, hook and lookup is `scope`-isolated.

Sequences are run-length segment lists `[(segment_id, n_tokens), ...]` (content-addressed: the same id always means the
same tokens). `tokens_to_segments` converts a plain token list.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Callable, Hashable, Optional, Sequence

from .config import Lfm3Config

_DEAD, _INNER, _LEAF = 0, 1, 2  # eviction tiers: lower is evicted first

Segments = Sequence[tuple]  # (segment_id, n_tokens)
Path = tuple  # ((segment_id, tokens_taken), ...) the last entry may be a partial segment


@dataclass(frozen=True)
class PrefillCostModel:
    """Seconds to prefill tokens [a, b): linear term plus a quadratic attention term (per 100k tokens)."""

    per_token: float = 1.862e-5
    per_token_per_100k: float = 3.33e-6

    def seconds(self, a: int, b: int) -> float:
        if b <= a:
            return 0.0
        return (b - a) * self.per_token + self.per_token_per_100k * (b * b - a * a) / 2e5


def state_bytes(cfg: Lfm3Config, length: int) -> int:
    """Exact bytes of one atomic checkpoint at `length` tokens: ShortConv rolling state + sliding/full attention KV."""
    return cfg.conv_bytes() + cfg.kv_bytes(length)


def tokens_to_segments(tokens: Sequence[Hashable], chunk: int = 16) -> list:
    """Run-length a plain token list into content-addressed segments of at most `chunk` tokens."""
    out = []
    for i in range(0, len(tokens), chunk):
        part = tokens[i : i + chunk]
        out.append((hashlib.sha256(repr(tuple(part)).encode()).hexdigest()[:16], len(part)))
    return out


def _total(segs: Segments) -> int:
    return sum(n for _, n in segs)


def _cut(segs: Segments, pos: int) -> Optional[Path]:
    """Path of the first `pos` tokens of `segs` (None when pos is out of range)."""
    if pos <= 0:
        return None
    out, left = [], pos
    for sid, n in segs:
        take = min(n, left)
        out.append((sid, take))
        left -= take
        if left == 0:
            return tuple(out)
    return None


class _Entry:
    __slots__ = ("scope", "path", "length", "size", "parent", "children", "owners", "freq", "last", "h", "cost", "dead", "seq")

    def __init__(self, scope, path, length, size, seq):
        self.scope, self.path, self.length, self.size, self.seq = scope, path, length, size, seq
        self.parent: Optional[_Entry] = None
        self.children: set = set()
        self.owners: set = set()
        self.freq, self.last, self.h, self.cost, self.dead = 0, 0.0, 0.0, 0.0, False


@dataclass(frozen=True)
class Hit:
    length: int
    scope: str  # scope the entry was stored under (callers can assert it equals the lookup scope)
    size: int


def _is_prefix(e: _Entry, x: _Entry) -> bool:
    k = len(e.path)
    return (
        x is not e
        and len(x.path) >= k
        and x.path[: k - 1] == e.path[: k - 1]
        and x.path[k - 1][0] == e.path[-1][0]
        and x.path[k - 1][1] >= e.path[-1][1]
        and (x.length > e.length)
    )


class Lfm3HybridPrefixCache:
    def __init__(
        self,
        cfg: Lfm3Config,
        budget_bytes: int,
        *,
        eviction: str = "lru",
        cost_model: Optional[PrefillCostModel] = None,
        leaf_last: bool = False,
        leaf_idle_seconds: float = 60.0,
        frontier_checkpoint: bool = True,
        block_size: int = 64,
        clock: Optional[Callable[[], float]] = None,
    ):
        if eviction not in ("lru", "gds"):
            raise ValueError("eviction must be 'lru' or 'gds'")
        if budget_bytes <= 0 or block_size <= 0 or leaf_idle_seconds < 0:
            raise ValueError("budget_bytes and block_size must be > 0, leaf_idle_seconds >= 0")
        self.cfg, self.budget = cfg, int(budget_bytes)
        self.eviction, self.model = eviction, cost_model or PrefillCostModel()
        self.leaf_last, self.leaf_idle = leaf_last, float(leaf_idle_seconds)
        self.frontier, self.block = frontier_checkpoint, block_size
        self.clock = clock or time.monotonic
        self.L = 0.0  # GDS inflation clock
        self.used = 0
        self.peak = 0
        self._seq = 0
        self._entries: dict = {}  # (scope, path) -> entry
        self._offs: dict = {}  # (scope, prefix_path, segment_id) -> {offset}
        self._roots: dict = {}  # scope -> set of parentless entries
        self._by_owner: dict = {}  # (scope, session) -> set of entries
        self.stats = {"hits": 0, "misses": 0, "inserts": 0, "evictions": 0, "evict_dead": 0, "evict_inner": 0,
                      "evict_leaf": 0, "rejected_oversize": 0, "dead_marked": 0, "clock_updates": 0}

    # ------------------------------------------------------------------ accounting
    def __len__(self) -> int:
        return len(self._entries)

    @property
    def used_bytes(self) -> int:
        return self.used

    def recount_bytes(self) -> int:
        """Independent byte total recomputed from the config (never trusts the running counter)."""
        return sum(state_bytes(self.cfg, e.length) for e in self._entries.values())

    def entry_lengths(self, scope: str = "default") -> list:
        return sorted(e.length for e in self._entries.values() if e.scope == scope)

    def n_dead(self) -> int:
        return sum(1 for e in self._entries.values() if e.dead)

    # ------------------------------------------------------------------ lookup
    def get_longest(self, segs: Segments, *, scope: str = "default", session: Optional[str] = None,
                    touch: bool = True) -> Optional[Hit]:
        """Longest cached checkpoint that is an exact-boundary prefix of `segs`, within `scope` only."""
        best = None
        prefix: Path = ()
        for sid, n in segs:
            offs = self._offs.get((scope, prefix, sid))
            if offs:
                ok = [o for o in offs if o <= n]
                if ok:
                    best = self._entries[(scope, prefix + ((sid, max(ok)),))]
            prefix = prefix + ((sid, n),)
        if best is None:
            if touch:
                self.stats["misses"] += 1
            return None
        if touch:
            self.stats["hits"] += 1
            self._touch(best, session)
        return Hit(best.length, best.scope, best.size)

    def _touch(self, e: _Entry, session: Optional[str]) -> None:
        e.freq += 1
        e.last = self.clock()
        e.dead = False
        self._own(e, session)
        self._refresh_h(e)

    def _own(self, e: _Entry, session: Optional[str]) -> None:
        if session is None:
            return
        key = (e.scope, session)
        node = e
        while node is not None and key not in node.owners:
            node.owners.add(key)
            node.dead = False
            self._by_owner.setdefault(key, set()).add(node)
            node = node.parent

    def _refresh_h(self, e: _Entry) -> None:
        e.cost = self.model.seconds(e.parent.length if e.parent else 0, e.length)
        e.h = self.L + e.freq * e.cost / e.size

    # ------------------------------------------------------------------ insert
    def checkpoint_positions(self, total: int, extra: Sequence[int] = ()) -> list:
        """Token positions actually stored: exact in frontier mode, floored to `block_size` otherwise."""
        pos = {total, *(p for p in extra if 0 < p <= total)}
        if not self.frontier:
            pos = {p - p % self.block for p in pos}
        return sorted(p for p in pos if p > 0)

    def insert(self, segs: Segments, *, scope: str = "default", session: Optional[str] = None,
               checkpoints: Sequence[int] = ()) -> list:
        """Store checkpoints at the sequence frontier (+ optional shared-boundary positions). Returns stored lengths."""
        stored = []
        protect = set()
        for p in self.checkpoint_positions(_total(segs), checkpoints):
            path = _cut(segs, p)
            e = self._entries.get((scope, path))
            if e is not None:
                self._touch(e, session)
                protect.add(e)
                stored.append(p)
                continue
            size = state_bytes(self.cfg, p)
            if size > self.budget:
                self.stats["rejected_oversize"] += 1
                continue
            self._make_room(size, protect)
            self._seq += 1
            e = _Entry(scope, path, p, size, self._seq)
            self._link(e)
            e.freq, e.last = 1, self.clock()
            self._own(e, session)
            self._refresh_h(e)
            self.stats["inserts"] += 1
            protect.add(e)
            stored.append(p)
        return stored

    def _link(self, e: _Entry) -> None:
        scope = e.scope
        parent = self._parent_for(e)
        e.parent = parent
        sibs = parent.children if parent else self._roots.setdefault(scope, set())
        for c in [c for c in sibs if _is_prefix(e, c)]:  # an existing deeper checkpoint now descends from e
            sibs.discard(c)
            c.parent = e
            e.children.add(c)
            self._refresh_h(c)
            for key in c.owners:  # ancestors of an owned entry are owned too
                self._own(e, key[1])
        sibs.add(e)
        self._entries[(scope, e.path)] = e
        self._offs.setdefault((scope, e.path[:-1], e.path[-1][0]), set()).add(e.path[-1][1])
        self.used += e.size
        self.peak = max(self.peak, self.used)

    def _parent_for(self, e: _Entry) -> Optional[_Entry]:
        best, prefix = None, ()
        for i, (sid, n) in enumerate(e.path):
            offs = self._offs.get((e.scope, prefix, sid))
            if offs:
                lim = n if i < len(e.path) - 1 else n - 1  # strictly shorter than e itself
                ok = [o for o in offs if o <= lim]
                if ok:
                    best = self._entries[(e.scope, prefix + ((sid, max(ok)),))]
            prefix = prefix + ((sid, n),)
        return best

    # ------------------------------------------------------------------ eviction
    def _live_children(self, e: _Entry) -> int:
        return sum(1 for c in e.children if not c.dead)

    def _tier(self, e: _Entry, now: float) -> int:
        if not self.leaf_last:
            return _INNER
        if e.dead:
            return _DEAD
        if self._live_children(e) >= 2:
            return _LEAF  # branch point: shared by several continuations, protected like a leaf
        if e.children:
            return _INNER
        return _INNER if now - e.last > self.leaf_idle else _LEAF  # idle leaf is demoted

    def _victim(self, protect: set) -> Optional[_Entry]:
        now = self.clock()
        best, best_key = None, None
        for e in self._entries.values():
            if e in protect:
                continue
            pri = e.h if self.eviction == "gds" else e.last
            key = (self._tier(e, now), pri, e.seq)
            if best_key is None or key < best_key:
                best, best_key = e, key
        return best

    def _make_room(self, need: int, protect: set) -> None:
        while self.used + need > self.budget:
            v = self._victim(protect)
            if v is None:
                break
            self._remove(v)

    def _remove(self, e: _Entry) -> None:
        tier = self._tier(e, self.clock())
        structural_leaf = not e.children and not e.dead
        self.stats["evictions"] += 1
        self.stats["evict_" + ("dead" if tier == _DEAD else "inner" if tier == _INNER else "leaf")] += 1
        if self.eviction == "gds" and (not self.leaf_last or structural_leaf):
            if e.h > self.L:  # leaf-only clock: dead/inner victims never move L when leaf_last is on
                self.L = e.h
                self.stats["clock_updates"] += 1
        parent = e.parent
        sibs = parent.children if parent else self._roots.get(e.scope, set())
        sibs.discard(e)
        kids = list(e.children)
        for c in kids:  # fallback-ancestor reparenting
            c.parent = parent
            sibs.add(c)
        e.children = set()
        for key in e.owners:
            self._by_owner.get(key, set()).discard(e)
        self._entries.pop((e.scope, e.path), None)
        offs = self._offs.get((e.scope, e.path[:-1], e.path[-1][0]))
        if offs is not None:
            offs.discard(e.path[-1][1])
            if not offs:
                del self._offs[(e.scope, e.path[:-1], e.path[-1][0])]
        self.used -= e.size
        for c in kids:
            self._refresh_h(c)  # its fallback ancestor moved up, so its recompute cost grew

    # ------------------------------------------------------------------ EvolvingInfra hooks
    def _release(self, session: str, scope: str, keep_len: int) -> int:
        key = (scope, session)
        n = 0
        for e in list(self._by_owner.get(key, ())):
            if e.length > keep_len:
                e.owners.discard(key)
                self._by_owner[key].discard(e)
                if not e.owners and not e.dead:
                    e.dead = True
                    n += 1
        self.stats["dead_marked"] += n
        return n

    def mark_dead(self, session: str, *, scope: str = "default") -> int:
        """Session finished: entries no other live session owns become `_DEAD` (shared ancestors stay live)."""
        return self._release(session, scope, 0)

    def on_compaction(self, session: str, keep_len: int, *, scope: str = "default") -> int:
        """The session rewrote its history: checkpoints longer than the kept prefix lose this owner."""
        return self._release(session, scope, max(0, int(keep_len)))

    def evict_session(self, session: str, *, scope: str = "default") -> int:
        """Eagerly free a finished subagent's dead branch. Returns bytes freed; shared ancestors are untouched."""
        self.mark_dead(session, scope=scope)
        before = self.used
        for e in sorted((e for e in self._entries.values() if e.scope == scope and e.dead), key=lambda x: -x.length):
            if self._live_children(e) == 0:
                self._remove(e)
        return before - self.used
