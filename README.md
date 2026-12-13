# lfm3-mlx

Apple Silicon MLX + Metal 4 inference engine for PLE-free LFM3 hybrid ShortConv + GQA checkpoints (such as `Akahsizrr/voltron-1.3-mini` and `LiquidAI/LFM3-1.7B`).

## Highlights
- **Fused Metal 4 decode kernels** (`lfm3_mlx/model.py`):
  - `fused_sconv`: single-pass gated `b*x`, generalized `K`-tap `ShortConv` (`K=7` on `voltron-1.3-mini`), rolling state shift, and `c*y` across batch `B`
  - `fused_qkprep`: fused `q`/`k` RMSNorm + partial/full RoPE (`head_dim=128`)
  - `fused_gate`: fused `sigmoid(gate_proj) * attn_out`
- **Whole-step `mx.compile` static-shape decode (`Dec13`)**: supports `B=1` and the `B=8/16/32/64` width ladder with preallocated KV buffers (`slice_update`), fixed sliding windows (`w=256`), and zero host sync inside the decode loop.
- **Quantization**: pure Q4 `g64` default (dense projections + untied `lm_head`; attention `gate_proj` and `ShortConv` taps remain BF16), plus optional selective Q3 `w2` (`Q3_SKIP_EDGE = (0, 1, 22, 23)`).
- **Exact-boundary state snapshots**: `Dec13.snapshot()` / `restore()` expose exact-boundary KV + rolling `ShortConv` states matching `engram.mlx.state.HybridStateLayout`.
- **Zero-dependency CPU core**: importing `lfm3_mlx`, `lfm3_mlx.config`, `lfm3_mlx.octave_metrics`, or `lfm3_mlx.bench` requires only Python 3.10+ stdlib and never imports `mlx`.

## Install

```bash
pip install -e ".[mlx]"
```

## Benchmark

Standalone Apple Silicon run (no `llm_gate` / `engram` required; still checks `MLX_DSPARK_FORCE_SMALL_M` and `--max-swap-gib`):

```bash
python3 -m lfm3_mlx.bench --standalone --snap /path/to/voltron-1.3-mini --out result.json
```

Gated host run (requires `LLM_GATE_PY` and `engram` batch lease):

```bash
ENGRAM_ALLOW_GPU=1 LLM_GATE_PY=/path/to/llm_gate.py \
  python3 -m lfm3_mlx.bench --snap /path/to/voltron-1.3-mini --out result.json
```

The final stdout line is a single JSON object matching the `octave` `CommandTargetAdapter` contract (`ok`, `value` in ms/tok at `B=1`, `descriptor`, and `metrics`).

## Integration with `engram`

`Dec13Adapter` (`B=1`) and `BDec13Adapter` (`B=1..64`) implement the lease-gated runtime contract consumed lazily by `kvnloo/engram`'s `engram.mlx.lfm3_adapter`.

## Tests (CPU-only, offline)

```bash
pytest -q
python3 -m unittest discover -s tests
```
