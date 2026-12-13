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

## Measured Apple Silicon Benchmarks (`voltron-1.3-mini`)

Measured on Apple M5 Max (36 GB UMA, `mlx 0.32.5`, `Akahsizrr/voltron-1.3-mini` rev `e764b6c2`, `prompt_len=128`, `new_tokens=64`, `maxT=1280`, fused `sconv,attn` kernels). Every row verified **`0 / 48` fused-vs-unfused greedy mismatches**, **`0 / 3,072` `B=64` lane mismatches**, and **`0` swap growth** across `B=1..64`.

| Precision | Weights | `B=1` (`tok/s`, median [lo–hi]) | `B=8` | `B=16` | `B=32` | `B=64` (`tok/s`) | Sync `p99` (`ms`) | Peak RSS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** (`--bf16`, 5 reps) | `3.98 GB` | `85.3` `[84.6–85.5]` | `561` | `979` | `2,033` | **`3,246`** | `12.89` | `3.80 GiB` | `10.01 GiB` |
| **Q4 `g64`** (default, 7 reps, warm GPU) | `1.50 GB` | `277.3` `[271.6–285.3]` | `1,757` | `3,289` | `4,244` | **`6,146`** | `3.78` | `3.79 GiB` | `7.70 GiB` |
| **Q4 `g64` + Q3 `w2`** (`--q3-w2`, 7 reps) | `1.46 GB` | **`317.7`** `[312.8–318.9]` | `1,808` | `3,511` | `4,536` | **`6,121`** | **`3.56`** | `3.79 GiB` | `7.66 GiB` |

*Limiters (`measured`):* `B=1` is weight-bandwidth bound (`~0.97 GB` active Q4 weights read per step; cold GPU P-state before warmup runs lower at `~180 tok/s`). Peak aggregate throughput sits at **`B=64`** (`6,121–6,146 tok/s`); testing `B=128` regressed `-17%` (`4,937 tok/s`, `13.62 GiB` VRAM) due to compute/cache saturation and paging pressure on 36 GB UMA.

## Integration with `engram`

`Dec13Adapter` (`B=1`) and `BDec13Adapter` (`B=1..64`) implement the lease-gated runtime contract consumed lazily by `kvnloo/engram`'s `engram.mlx.lfm3_adapter`.

## Tests (CPU-only, offline)

```bash
pytest -q
python3 -m unittest discover -s tests
```
