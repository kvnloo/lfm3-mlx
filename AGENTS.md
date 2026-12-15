# lfm3-mlx — AGENTS.md

## Scope & Boundaries
- **Owns:** Apple Silicon MLX + Metal 4 inference runtime and fused kernels for PLE-free LFM3 hybrid ShortConv + GQA checkpoints (`Akahsizrr/voltron-1.3-mini`, `LFM3-1.7B`, and compatible descendants):
  - `lfm3_mlx/config.py`: stdlib-only checkpoint config & safetensors weight-key contract (`Lfm3Config` / `V13Config`), byte-level hybrid state accounting matching `engram.mlx.state.HybridStateLayout`
  - `lfm3_mlx/model.py`: `Lfm3V13` module, fused Metal 4 kernels (`fused_sconv`, `fused_qkprep`, `fused_gate`), whole-step `mx.compile` decoder (`Dec13`) for `B=1..64`, pure Q4 `g64` default + optional selective Q3 `w2`, and `engram`-compatible adapters (`Dec13Adapter`, `BDec13Adapter`)
  - `lfm3_mlx/bench.py`: fail-closed M5/Apple Silicon benchmark CLI (supports gated `llm_gate`/`engram` leases and `--standalone` local runs)
  - `lfm3_mlx/octave_metrics.py`: stdlib-only `octave` `CommandTargetAdapter` JSON stdout contract (+ `summary_payload`)
  - `lfm3_mlx/hybrid_cache.py`: stdlib-only hybrid (ShortConv+KV) prefix-cache policy simulator: exact bytes, `PrefillCostModel`, frontier checkpoints, unit-GDS, 3-tier leaf-last, EvolvingInfra hooks, strict scope isolation
  - `lfm3_mlx/octave_prefix.py`: deterministic agent-trace evaluator + `OctaveEngine` certification ladder with fail-closed negative controls (`octave` imported lazily inside functions only)
- **Not here:** the production L1 response/verified cache (this repo only models hybrid-state prefix policy), cartridge routing, or inference governance (`kvnloo/engram`), multi-timescale search/promotion (`kvnloo/octave`), benchmark datasets, evaluation traces, or cloud runners (`kvnloo/z0-hillclimb` / `kvnloo/z0evals`), model weights, or machine daemons (`kvnloo/home`).

## Rules
- **Lazy `mlx` only:** Importing `lfm3_mlx`, `lfm3_mlx.config`, `lfm3_mlx.octave_metrics`, `lfm3_mlx.hybrid_cache`, `lfm3_mlx.octave_prefix`, or `lfm3_mlx.bench` must NEVER import `mlx` or touch the GPU. Only `lfm3_mlx.model` imports `mlx`.
- **Fail closed:** In gated mode, refuse before importing `mlx` if `MLX_DSPARK_FORCE_SMALL_M` is set, swap exceeds `--max-swap-gib`, `llm_gate` is not `ADMIT`, or no `engram` batch lease is granted.
- **Hygiene:** Never commit local machine paths, credentials, weights, private traces, or competition datasets. `tests/test_hygiene.py` must stay green.

## Verification
```bash
pytest -q
python3 -m unittest discover -s tests
```
All tests run offline on CPU with zero `mlx` imports and zero GPU access.
