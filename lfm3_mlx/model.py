"""PLE-free LFM3 MLX decoder (24 layers: 13 conv k=7, 5 sliding w=256, 6 full attn rope 0.5).

Features:
  * fused ShortConv Metal kernel (split, b*x, K-tap conv, state shift, c*y), generalized to K and batch B
  * fused attn q/k RMSNorm+RoPE kernel and fused gate*out kernel (11 attention layers)
  * whole-step mx.compile with fixed shapes (array offset, slice_update KV, masked full KV / fixed 256 window)
  * one class (`Dec13`) for B=1 and the B=8/16/32/64 width ladder (shared offset, equal-length prompts)
  * pure Q4 g64 default (dense + lm_head; attn gate_proj and ShortConv taps stay bf16); optional selective Q3 on w2
  * engram-compatible adapters: `Dec13Adapter` (B=1) and `BDec13Adapter` (batched lane runtime)

Importing this module imports `mlx`; nothing here touches the GPU until `build()` / `Dec13` is called.
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .config import Lfm3Config, check_weight_keys, parse_config

Q3_SKIP_EDGE = (0, 1, 22, 23)  # Q4 on edge layers' w2, Q3 elsewhere


# ----------------------------------------------------------------------------------------------- modules
class RMS(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class ShortConv(nn.Module):
    def __init__(self, d: int, k: int):
        super().__init__()
        self.k = k
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.conv_w = mx.zeros((d, k), dtype=mx.bfloat16)  # [C, K]

    def __call__(self, x, state):
        B, L, D = x.shape
        b, c, xx = mx.split(self.in_proj(x), 3, axis=-1)
        h = b * xx
        if state is None:
            state = mx.zeros((B, self.k - 1, D), dtype=h.dtype)
        full = mx.concatenate([state, h], axis=1)
        self.full = full
        new_state = full[:, -(self.k - 1):, :]
        if L == 1:
            y = (full.astype(mx.float32) * self.conv_w.T.astype(mx.float32)[None]).sum(axis=1, keepdims=True).astype(h.dtype)
        else:
            y = mx.conv1d(full, self.conv_w[:, :, None], stride=1, padding=0, groups=D)
        return self.out_proj(c * y), new_state


def rope(x, cos, sin):
    xf = x.astype(mx.float32)
    half = xf.shape[-1] // 2
    rot = mx.concatenate([-xf[..., half:], xf[..., :half]], axis=-1)
    return (xf * cos + rot * sin).astype(x.dtype)


class Attn(nn.Module):
    def __init__(self, c: Lfm3Config, sliding: bool):
        super().__init__()
        d, H, KV, hd = c.hidden, c.heads, c.kv_heads, c.head_dim
        self.H, self.KV, self.hd = H, KV, hd
        self.win = c.window if sliding else None
        self.q_proj = nn.Linear(d, H * hd, bias=False)
        self.k_proj = nn.Linear(d, KV * hd, bias=False)
        self.v_proj = nn.Linear(d, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, d, bias=False)
        self.gate_proj = nn.Linear(d, H, bias=False)
        self.q_norm = RMS(hd, c.eps)
        self.k_norm = RMS(hd, c.eps)
        self.scale = hd ** -0.5

    def __call__(self, x, cos, sin, cache, off):
        """Prefill / unfused path (L>=1, python int offset, preallocated [B,KV,maxT,hd] cache)."""
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.H, self.hd)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.KV, self.hd)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.KV, self.hd).transpose(0, 2, 1, 3)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        kb, vb = cache
        kb[:, :, off:off + L, :] = k
        vb[:, :, off:off + L, :] = v
        T = off + L
        lo = max(0, T - self.win - L + 1) if self.win else 0
        ks, vs = kb[:, :, lo:T, :], vb[:, :, lo:T, :]
        if L == 1:
            mask = None
            if self.win:
                lo = max(0, T - self.win)
                ks, vs = kb[:, :, lo:T, :], vb[:, :, lo:T, :]
        else:
            qi, kj = mx.arange(off, T)[:, None], mx.arange(lo, T)[None, :]
            mask = (kj <= qi) & ((qi - kj < self.win) if self.win else True)
        o = mx.fast.scaled_dot_product_attention(q, ks, vs, scale=self.scale, mask=mask).transpose(0, 2, 1, 3)
        g = mx.sigmoid(self.gate_proj(x))[..., None]
        return self.o_proj((o * g).reshape(B, L, self.H * self.hd))


class Layer(nn.Module):
    def __init__(self, c: Lfm3Config, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "conv":
            self.conv = ShortConv(c.hidden, c.conv_k)
        else:
            self.self_attn = Attn(c, kind == "sliding_attention")
        self.feed_forward = MLP(c.hidden, c.ff)
        self.operator_norm = RMS(c.hidden, c.eps)
        self.post_operator_norm = RMS(c.hidden, c.eps)
        self.ffn_norm = RMS(c.hidden, c.eps)
        self.post_ffn_norm = RMS(c.hidden, c.eps)

    def __call__(self, x, ctx, cache, off):
        hn = self.operator_norm(x)
        if self.kind == "conv":
            o, ns = self.conv(hn, cache)
        else:
            cos, sin = ctx["full"] if self.kind == "full_attention" else ctx["slide"]
            o, ns = self.self_attn(hn, cos, sin, cache, off), cache
        x = self.post_operator_norm(o) + x
        return x + self.post_ffn_norm(self.feed_forward(self.ffn_norm(x))), ns


def rope_tables(c: Lfm3Config, maxT: int):
    """fp32 cos/sin [maxT, hd], bf16-rounded like the reference. Partial rotary: trailing freqs are 0 (identity)."""
    hd, out = c.head_dim, {}
    for name, key in (("full", "full_attention"), ("slide", "sliding_attention")):
        n = c.rope_angles(key)
        inv = 1.0 / (c.rope[key]["theta"] ** (mx.arange(0, 2 * n, 2, dtype=mx.float32) / hd))
        inv = mx.concatenate([inv, mx.zeros((hd // 2 - n,), dtype=mx.float32)])
        fr = mx.arange(maxT, dtype=mx.float32)[:, None] * inv[None, :]
        emb = mx.concatenate([fr, fr], axis=-1)
        out[name] = tuple(f(emb).astype(mx.bfloat16).astype(mx.float32) for f in (mx.cos, mx.sin))
    return out


class Lfm3V13(nn.Module):
    def __init__(self, c: Lfm3Config, maxT: int = 1280):
        super().__init__()
        self.c, self.maxT = c, maxT
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = [Layer(c, t) for t in c.layer_types]
        self.embedding_norm = RMS(c.hidden, c.eps)
        self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False)
        self.rt = rope_tables(c, maxT)

    def new_cache(self, B: int):
        shp = (B, self.c.kv_heads, self.maxT, self.c.head_dim)
        return {
            "layers": [
                None if l.kind == "conv" else (mx.zeros(shp, dtype=mx.bfloat16), mx.zeros(shp, dtype=mx.bfloat16))
                for l in self.layers
            ],
            "off": 0,
        }

    def __call__(self, ids, cache, all_logits: bool = False):
        B, L = ids.shape
        off = cache["off"]
        ctx = {k: (self.rt[k][0][off:off + L], self.rt[k][1][off:off + L]) for k in ("full", "slide")}
        x = self.embed_tokens(ids)
        for i, l in enumerate(self.layers):
            x, cache["layers"][i] = l(x, ctx, cache["layers"][i], off)
        cache["off"] = off + L
        x = self.embedding_norm(x)
        return self.lm_head(x if all_logits else x[:, -1:, :])


# ----------------------------------------------------------------------------------------------- loading
def build(
    snap_dir: str,
    maxT: int = 1280,
    bits: Optional[int] = 4,
    gs: int = 64,
    q3_w2: bool = False,
    q3_skip: Sequence[int] = Q3_SKIP_EDGE,
):
    """Load bf16 weights from a local snapshot dir (config.json + model.safetensors), validate keys, quantize.

    bits=None keeps BF16. q3_w2=True makes FFN down_proj (w2) Q3 g64 except layers in q3_skip (Q4). Never downloads.
    """
    with open(os.path.join(snap_dir, "config.json"), encoding="utf-8") as f:
        c = parse_config(json.load(f))
    w = mx.load(os.path.join(snap_dir, "model.safetensors"))
    why = check_weight_keys(w.keys(), c)
    if why:
        raise ValueError(f"checkpoint does not match PLE-free LFM3 layout: {why}")
    new = []
    for k, v in w.items():
        k2 = k[len("model."):] if k.startswith("model.") else k
        if k2.endswith("conv.conv.weight"):
            k2, v = k2.replace("conv.conv.weight", "conv.conv_w"), v[:, 0, :]
        new.append((k2, v))
    m = Lfm3V13(c, maxT)
    m.load_weights(new, strict=True)
    if bits is not None:
        def pred(path, mod):
            if not isinstance(mod, nn.Linear) or (path.endswith("gate_proj") and ".self_attn." in path):
                return False  # attn gate_proj (out=16) stays bf16
            if q3_w2 and path.endswith("feed_forward.w2"):
                idx = int(path.split(".")[1])
                return {"bits": 4 if idx in q3_skip else 3, "group_size": gs}
            return {"bits": bits, "group_size": gs}

        nn.quantize(m, group_size=gs, bits=bits, class_predicate=pred)
    mx.eval(m.parameters())
    return m, c


# ----------------------------------------------------------------------------------------------- kernels
_K = {}


def _kern(name: str, **kw):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name=name, **kw)
    return _K[name]


def fused_sconv(bcx, state, cw):
    """bcx [B,1,3D], state [B,K-1,D], cw [D,K] -> (c*y [B,1,D], new_state [B,K-1,D]). One thread per (channel, batch row)."""
    B, _, _D3 = bcx.shape
    D, K = cw.shape
    src = """
    uint c = thread_position_in_grid.x; uint b = thread_position_in_grid.y;
    if (c >= D) return;
    float hnew = (float)(bfloat16_t)((float)bcx[b*3*D + c]*(float)bcx[b*3*D + 2*D + c]);
    float acc = 0;
    for (int j=0;j<K-1;j++) acc += (float)st[(b*(K-1)+j)*D + c]*(float)cw[c*K+j];
    acc += hnew*(float)cw[c*K+K-1];
    float y = (float)(bfloat16_t)acc;
    cy[b*D + c] = (bfloat16_t)((float)bcx[b*3*D + D + c]*y);
    for (int j=0;j<K-2;j++) nst[(b*(K-1)+j)*D + c] = st[(b*(K-1)+j+1)*D + c];
    nst[(b*(K-1)+K-2)*D + c] = (bfloat16_t)hnew;
    """
    k = _kern("v13_sconv", input_names=["bcx", "st", "cw"], output_names=["cy", "nst"], source=src)
    cy, nst = k(
        inputs=[bcx, state, cw],
        template=[("D", D), ("K", K)],
        output_shapes=[(B, 1, D), (B, K - 1, D)],
        output_dtypes=[bcx.dtype, bcx.dtype],
        grid=(D, B, 1),
        threadgroup=(256, 1, 1),
    )
    return cy, nst


def fused_qkprep(qp, kp, qw, kw, cos, sin, eps, H: int, KV: int, B: int):
    """q/k RMSNorm (bf16-rounded) + RoPE. qp [B,1,H*128], kp [B,1,KV*128] -> q [B,H,1,128], k [B,KV,1,128]. hd fixed 128."""
    src = """
    uint hd_ = thread_position_in_threadgroup.x; uint head = threadgroup_position_in_grid.x; uint b = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sa[4]; threadgroup float xs[128];
    bool isq = head < NH;
    float x = isq ? (float)qp[(b*NH+head)*128+hd_] : (float)kp[(b*NKV+(head-NH))*128+hd_];
    float ss = simd_sum(x*x);
    if (lane==0) sa[sg]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::rsqrt((sa[0]+sa[1]+sa[2]+sa[3])/128.0f + eps[0]);
    float w = isq ? (float)qw[hd_] : (float)kw[hd_];
    float xn = (float)(bfloat16_t)(w*(x*inv));
    xs[hd_] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rot = hd_ < 64 ? -xs[hd_+64] : xs[hd_-64];
    float o = (float)(bfloat16_t)(xn*cos_[hd_] + rot*sin_[hd_]);
    if (isq) qo[(b*NH+head)*128+hd_] = (bfloat16_t)o; else ko[(b*NKV+(head-NH))*128+hd_] = (bfloat16_t)o;
    """
    k = _kern("v13_qkprep", input_names=["qp", "kp", "qw", "kw", "cos_", "sin_", "eps"], output_names=["qo", "ko"], source=src)
    return k(
        inputs=[qp, kp, qw, kw, cos.reshape(-1), sin.reshape(-1), eps],
        template=[("NH", H), ("NKV", KV)],
        output_shapes=[(B, H, 1, 128), (B, KV, 1, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
        grid=((H + KV) * 128, B, 1),
        threadgroup=(128, 1, 1),
    )


def fused_gate(o, gp, n: int):
    """sigmoid(gate)*o, bf16-rounded gate. o flat [B*H*128], gp [B,1,H]; gate index = i/128."""
    src = """
    uint i = thread_position_in_grid.x;
    float g = (float)(bfloat16_t)(1.0f/(1.0f+metal::exp(-(float)gp[i/128])));
    out[i] = (bfloat16_t)((float)o[i]*g);
    """
    k = _kern("v13_gate", input_names=["o", "gp"], output_names=["out"], source=src)
    return k(inputs=[o, gp], output_shapes=[(n,)], output_dtypes=[mx.bfloat16], grid=(n, 1, 1), threadgroup=(128, 1, 1))[0]


# ----------------------------------------------------------------------------------------------- decoder
class Dec13:
    """Whole-step compiled decoder, B lanes sharing one offset. fuse subset of {"sconv","attn"}; () is unfused reference."""

    def __init__(self, m: Lfm3V13, B: int = 1, fuse=("sconv", "attn")):
        self.m, self.B, self.maxT, self.fuse = m, B, m.maxT, set(fuse)
        c = m.c
        self.attn_ids, self.conv_ids = list(c.attn_ids), list(c.conv_ids)
        self._eps = mx.array([c.eps], dtype=mx.float32)
        self.step_c = mx.compile(self._step)

    def start(self, ids):
        """ids: list[int] (replicated across B lanes) or [B,T] mx.array. Returns first greedy tokens [B] int32 (evaluated)."""
        m, B = self.m, self.B
        x = ids if isinstance(ids, mx.array) else mx.array([list(ids)] * B)
        c = m.new_cache(B)
        lg = m(x, c)
        self.off = c["off"]
        self.kv = [c["layers"][i] for i in self.attn_ids]
        self.cs = [c["layers"][i] for i in self.conv_ids]
        t = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.int32)
        mx.eval(t, self.kv, self.cs)
        return t

    def _step(self, tok, off, kv, cs, limit=None, start=0, end=None):
        m, B = self.m, self.B
        ragged = limit is not None
        x = tok if start else m.embed_tokens(tok.reshape(B, 1))
        pos = off.reshape(-1)
        if ragged:
            cs = [mx.where((pos == 0)[:, None, None], mx.zeros_like(s), s) for s in cs]
        cf, sf = mx.take(m.rt["full"][0], pos, axis=0), mx.take(m.rt["full"][1], pos, axis=0)
        cs_, ss_ = mx.take(m.rt["slide"][0], pos, axis=0), mx.take(m.rt["slide"][1], pos, axis=0)
        kv2, cs2, ai, ci = [], [], 0, 0
        for layer_id, l in enumerate(m.layers[start:end], start):
            hn = l.operator_norm(x)
            if l.kind == "conv":
                if "sconv" in self.fuse:
                    cy, ns = fused_sconv(l.conv.in_proj(hn), cs[ci], l.conv.conv_w)
                    o = l.conv.out_proj(cy)
                else:
                    o, ns = l.conv(hn, cs[ci])
                cs2.append(ns)
                ci += 1
            else:
                a = l.self_attn
                qp, kp, vp = a.q_proj(hn), a.k_proj(hn), a.v_proj(hn)
                cos, sin = (cf, sf) if l.kind == "full_attention" else (cs_, ss_)
                if ragged:
                    cos, sin = cos[:, None, None, :], sin[:, None, None, :]
                if "attn" in self.fuse:
                    q, k = fused_qkprep(qp, kp, a.q_norm.weight, a.k_norm.weight, cos, sin, self._eps, a.H, a.KV, B)
                else:
                    q = a.q_norm(qp.reshape(B, 1, a.H, a.hd)).transpose(0, 2, 1, 3)
                    k = a.k_norm(kp.reshape(B, 1, a.KV, a.hd)).transpose(0, 2, 1, 3)
                    q, k = rope(q, cos, sin), rope(k, cos, sin)
                v = vp.reshape(B, 1, a.KV, a.hd).transpose(0, 2, 1, 3)
                o, state = self._attend(a, q, k, v, pos if ragged else off, kv[ai], limit, layer_id)
                kv2.append(state)
                ai += 1
                if "attn" in self.fuse:
                    o = a.o_proj(fused_gate(o, a.gate_proj(hn), B * a.H * a.hd).reshape(B, 1, a.H * a.hd))
                else:
                    g = mx.sigmoid(a.gate_proj(hn))[..., None]
                    o = a.o_proj((o.transpose(0, 2, 1, 3) * g).reshape(B, 1, a.H * a.hd))
            x = l.post_operator_norm(o) + x
            x = x + l.post_ffn_norm(l.feed_forward(l.ffn_norm(x)))
        if end is not None:
            return x, kv2, cs2
        lg = m.lm_head(m.embedding_norm(x))[:, -1, :]
        return (lg if ragged else mx.argmax(lg, axis=-1).astype(mx.int32)), kv2, cs2

    def _attend(self, a, q, k, v, off, cache, limit, layer_id):
        kb, vb = cache
        pos = off.reshape(1)
        kb, vb = mx.slice_update(kb, k, pos, [2]), mx.slice_update(vb, v, pos, [2])
        if a.win:
            st = mx.minimum(mx.maximum(off + 1 - a.win, 0), self.maxT - a.win)
            shape = (self.B, a.KV, a.win, a.hd)
            ks, vs = (mx.slice(x, st.reshape(1), [2], shape) for x in (kb, vb))
            kj = (st + mx.arange(a.win, dtype=mx.int32))[None, :]
            mask = (kj <= off) & (off - kj < a.win)
        else:
            ks, vs = kb, vb
            mask = mx.arange(self.maxT, dtype=mx.int32)[None, :] <= off
        return mx.fast.scaled_dot_product_attention(q, ks, vs, scale=a.scale, mask=mask), (kb, vb)

    def step(self, tok):
        """tok [B] int32 -> next tok [B] int32 (lazy; the host never syncs inside a decode loop)."""
        t, self.kv, self.cs = self.step_c(tok, mx.array(self.off, dtype=mx.int32), self.kv, self.cs)
        self.off += 1
        return t

    def snapshot(self) -> dict:
        n = self.off
        kv = [(mx.array(k[:, :, :n, :]), mx.array(v[:, :, :n, :])) for k, v in self.kv]
        cs = [mx.array(c) for c in self.cs]
        mx.eval([t for p in kv for t in p] + cs)
        return {"n": n, "kv": kv, "cs": cs}

    def restore(self, payload: dict) -> None:
        fresh = self.m.new_cache(self.B)
        kv = []
        for (k, v), i in zip(payload["kv"], self.attn_ids):
            kb, vb = fresh["layers"][i]
            kb[:, :, :payload["n"], :] = k
            vb[:, :, :payload["n"], :] = v
            kv.append((kb, vb))
        self.kv, self.cs, self.off = kv, [mx.array(c) for c in payload["cs"]], payload["n"]


class RaggedDecoder(Dec13):
    """One input per slot per tick. Position zero resets a slot, including conv history."""

    def __init__(self, model, width, bits=None, *, layers_per_quantum=None, sync=None,
                 kv_bits_by_layer: dict[int, int] | None = None):
        if bits not in (None, 4, 8) or width < 1:
            raise ValueError('invalid cache bits or width')
        self.cache_bits = model.c.cache_bits(bits, kv_bits_by_layer)
        super().__init__(model, width, fuse=('sconv',))
        self.bits = bits
        c = model.c
        self.cs = [mx.zeros((width, c.conv_k - 1, c.hidden), mx.bfloat16) for _ in self.conv_ids]
        self.kv = []
        for i in self.attn_ids:
            a = model.layers[i].self_attn
            shape = (width, a.KV, a.win or model.maxT)
            bits = self.cache_bits[i]
            pair = []
            for _ in range(2):
                if a.win or not bits:
                    pair.append((mx.zeros((*shape, a.hd), mx.bfloat16),))
                else:
                    pair.append((mx.zeros((*shape, a.hd * bits // 32), mx.uint32),
                                 mx.zeros((*shape, a.hd // 64), mx.bfloat16),
                                 mx.zeros((*shape, a.hd // 64), mx.bfloat16)))
            self.kv.append(tuple(pair))
        self.sync = sync
        self.blocks = []
        stride = layers_per_quantum or c.n_layers
        if stride < 1:
            raise ValueError('invalid layer count')
        for start in range(0, c.n_layers, stride):
            stop = min(start + stride, c.n_layers)
            end = stop if layers_per_quantum else None
            fn = mx.compile(lambda *args, i=start, j=end: self._step(*args, start=i, end=j))
            na = sum(start <= i < stop for i in self.attn_ids)
            self.blocks.append((fn, na, stop - start - na))
        self.project = mx.compile(lambda x: model.lm_head(model.embedding_norm(x))[:, -1, :]) if layers_per_quantum else None

    def _attend(self, a, q, k, v, off, cache, limit, layer_id):
        pos = off
        bits = self.cache_bits[layer_id]
        index = (pos % a.win if a.win else pos)[:, None, None, None]
        state = []
        for arrays, value in zip(cache, (k, v)):
            parts = mx.quantize(value, group_size=64, bits=bits) if bits else (value,)
            state.append(tuple(mx.put_along_axis(buf, mx.broadcast_to(index, part.shape), part, axis=2)
                               for buf, part in zip(arrays, parts)))
        length = a.win or limit
        mask = mx.arange(length) <= pos[:, None, None, None]
        keys, values = [tuple(x[:, :, :length] for x in entry) for entry in state]
        if bits:
            q = q.reshape(self.B, a.KV, a.H // a.KV, a.hd)
            scores = mx.quantized_matmul(q * a.scale, *keys, transpose=True, group_size=64, bits=bits)
            p = mx.softmax(mx.where(mask, scores, -float('inf')), axis=-1, precise=True)
            out = mx.quantized_matmul(p, *values, transpose=False, group_size=64, bits=bits)
            out = out.reshape(self.B, a.H, 1, a.hd)
        else:
            out = mx.fast.scaled_dot_product_attention(q, keys[0], values[0], scale=a.scale, mask=mask)
        return out, tuple(state)

    def logits(self, tokens, positions):
        if len(tokens) != self.B or len(positions) != self.B or min(positions) < 0 or max(positions) >= self.maxT:
            raise ValueError('invalid batch or context exceeded')
        x, pos = mx.array(tokens), mx.array(positions)
        limit = min(self.maxT, (max(positions) // 1024 + 1) * 1024)
        ai = ci = 0
        for fn, na, nc in self.blocks:
            x, self.kv[ai:ai+na], self.cs[ci:ci+nc] = fn(x, pos, self.kv[ai:ai+na], self.cs[ci:ci+nc], limit)
            if self.sync:
                self.sync(x, self.kv[ai:ai+na], self.cs[ci:ci+nc])
            ai += na
            ci += nc
        if self.project:
            x = self.project(x)
            if self.sync:
                self.sync(x)
        return x


class Dec13Adapter:
    """engram single-stream runtime protocol (B=1): start(ids)->int, step(tok)->int, snapshot()/restore(), bind()."""

    model_id = "voltron-1.3-mini-lfm3-v13"

    def __init__(self, dec: Dec13):
        assert dec.B == 1
        self.dec = dec

    @classmethod
    def load(cls, lease, snap_dir: str, maxT: int = 1280, fuse=("sconv", "attn"), **quant) -> "Dec13Adapter":
        if lease is None or getattr(lease, "role", None) != "batch":
            raise PermissionError("Dec13Adapter.load requires a granted batch lease")
        m, _ = build(snap_dir, maxT, **quant)
        return cls(Dec13(m, 1, fuse))

    def start(self, ids: Sequence[int]) -> int:
        return int(self.dec.start(list(ids)).item())

    def step(self, tok: int) -> int:
        t = self.dec.step(mx.array([int(tok)], dtype=mx.int32))
        mx.eval(t)
        return int(t.item())

    def bind(self, cartridge_set: tuple, epoch: int) -> None:
        if cartridge_set:
            raise NotImplementedError("cartridge composition is not wired into Dec13 yet; refusing rather than ignoring it")

    def snapshot(self) -> dict:
        return self.dec.snapshot()

    def restore(self, payload: dict) -> None:
        self.dec.restore(payload)


class BDec13Adapter:
    """Lane-indexed batched runtime adapter over Dec13 for equal-length lockstep cohorts (e.g. shared-prefix B=8..64)."""

    model_id = "voltron-1.3-mini-lfm3-v13-bdec"

    def __init__(self, model: Lfm3V13, fuse=("sconv", "attn")):
        self.model = model
        self.fuse = tuple(fuse)
        self._decs: dict[int, Dec13] = {}
        self._lanes: list[str] = []
        self._active: Optional[Dec13] = None

    @classmethod
    def load(cls, lease, snap_dir: str, maxT: int = 1280, fuse=("sconv", "attn"), **quant) -> "BDec13Adapter":
        if lease is None or getattr(lease, "role", None) != "batch":
            raise PermissionError("BDec13Adapter.load requires a granted batch lease")
        m, _ = build(snap_dir, maxT, **quant)
        return cls(m, fuse=fuse)

    def _dec(self, batch_size: int) -> Dec13:
        if batch_size not in self._decs:
            self._decs[batch_size] = Dec13(self.model, batch_size, self.fuse)
        return self._decs[batch_size]

    def start(self, prompts: Mapping[str, Sequence[int]]) -> dict[str, int]:
        if not prompts:
            return {}
        lanes = list(prompts.keys())
        rows = [list(prompts[k]) for k in lanes]
        lengths = {len(r) for r in rows}
        if len(lengths) != 1:
            raise ValueError(f"BDec13Adapter requires equal-length prompts per cohort (got lengths {sorted(lengths)})")
        dec = self._dec(len(lanes))
        toks = dec.start(mx.array(rows, dtype=mx.int32))
        self._lanes = lanes
        self._active = dec
        return {lane: int(tok) for lane, tok in zip(lanes, toks.tolist())}

    def step(self, tokens: Mapping[str, int]) -> dict[str, int]:
        if self._active is None or set(tokens.keys()) != set(self._lanes):
            raise ValueError("BDec13Adapter.step requires the exact active lane cohort from start()")
        vec = mx.array([int(tokens[lane]) for lane in self._lanes], dtype=mx.int32)
        nxt = self._active.step(vec)
        mx.eval(nxt)
        return {lane: int(tok) for lane, tok in zip(self._lanes, nxt.tolist())}

    def snapshot(self, lane: str) -> dict[str, Any]:
        if self._active is None or lane not in self._lanes:
            raise KeyError(f"unknown lane {lane!r}")
        idx = self._lanes.index(lane)
        n = self._active.off
        kv = [(mx.array(k[idx:idx + 1, :, :n, :]), mx.array(v[idx:idx + 1, :, :n, :])) for k, v in self._active.kv]
        cs = [mx.array(c[idx:idx + 1]) for c in self._active.cs]
        mx.eval([t for p in kv for t in p] + cs)
        return {"n": n, "kv": kv, "cs": cs}

    def restore(self, lane: str, payload: dict[str, Any]) -> None:
        if self._active is None or lane not in self._lanes:
            raise KeyError(f"unknown lane {lane!r}")
        idx = self._lanes.index(lane)
        n = int(payload["n"])
        if n != self._active.off:
            raise ValueError(f"lockstep restore requires matching offset {self._active.off}, got {n}")
        for ai, (k, v) in enumerate(payload["kv"]):
            kb, vb = self._active.kv[ai]
            kb[idx:idx + 1, :, :n, :] = k
            vb[idx:idx + 1, :, :n, :] = v
        for ci, c in enumerate(payload["cs"]):
            self._active.cs[ci][idx:idx + 1] = c
