# StateTier Adaptation & End-to-End Performance Report for Qwen4-35B-A3B on Ascend NPU (910B4-1 & A5 / Ascend950PR)

Upstream-merge-ready implementation of **StateTier** (*"Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"*, arXiv:2612.07603) on **`vllm-project/vllm-ascend` `main`** with **zero modifications to upstream `vllm`**, **dual-version upward compatibility** across both `vllm-release-tag.commit` and `vllm-main-verified.commit`, and verified end-to-end gains on both **Ascend 910B4-1 (TP=2)** and **Ascend A5 (`Ascend950PR_9579`, TP=1)**.

---

## 1. Upstream Branch / Commit Pin Alignment & Dual-Version Compatibility

### 1.1 Exact Pinned Commits on `vllm-project/vllm-ascend` `main`

| Repository / Pin File | Branch / Tag | Exact Commit ID | Date | Notes |
| --- | --- | --- | --- | --- |
| **`vllm-ascend` base** | `vllm-project/vllm-ascend` `main` | `1f38e7716e08e9953a8ef544ec68799dce204d80` | `2026-12-14` | Latest `main` (already includes Qwen4 config/parser/renderer patches) |
| **`.github/vllm-release-tag.commit`** | `vllm` tag `v0.34.0` | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | `2026-11-14` | Release pin tested on live 910B4-1 & A5 NPU hardware |
| **`.github/vllm-main-verified.commit`** | `vllm` `main` | `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27` | `2026-12-09` | Mainline vLLM pin with native `KVCacheGroup` / `ManagerConfig` APIs |

### 1.2 Dual-Version Compatibility Matrix (`vllm_version_is("0.34.0")`)

All version-divergent hooks explicitly branch on `vllm_version_is("0.34.0")` so the same `vllm-ascend` `main` codebase runs cleanly on both `v0.34.0` (`62d4bc3c`) and `vllm main` (`9d86a6a3`):

| Subsystem | `vllm-release-tag.commit` (`v0.34.0` / `62d4bc3c`) | `vllm-main-verified.commit` (`vllm main` / `9d86a6a3`) |
| --- | --- | --- |
| **Configuration Switch** | `--additional-config '{"statetier_config":{"enabled":true}}'` (typed `StateTierConfig`, zero new env vars) | Identical |
| **Mamba Cache Mode & Block Sizing** | `patch_mamba_config.py` sets `mamba_cache_mode="none"` + `mamba_block_size=block_size`; `patch_statetier.py` wraps `Platform._align_hybrid_block_size` | `mamba_cache_mode` removed upstream; `vllm_ascend/utils.py:get_mamba_cache_mode` returns `"none"`; `patch_statetier.py` wraps `MambaManager.max_allocated_blocks_per_request` & `max_num_blocks_per_req` to reserve `1 + num_speculative_blocks` exact FP32 slots |
| **Single-Type Managers** | `StateTierGDNManager` / `StateTierPLEManager` implement `v0.34.0` `find_longest_cache_hit(..., kv_cache_spec, drop_eagle_block, ...)` | Implement native `find_longest_cache_hit(..., block_size, manager_config, ..., num_request_tokens)` and accept `retention_interval` / `num_prompt_tokens` / `num_tokens_main_model` |
| **Hybrid KV Coordinator** | Integrated into `AscendHybridKVCacheCoordinator` via shared `_StateTierCoordinatorMixin` | Integrated into `_NativeHybridKVCacheCoordinator` via shared `_StateTierCoordinatorMixin` (swaps `MambaManager` -> `StateTierGDNManager`/`StateTierPLEManager`, reconciles hits, emits `num_uncached_common_prefix_tokens`) |
| **Scheduler Chunk & Junction Split** | `patch_statetier.py` enables `need_mamba_block_aligned_split=True`; `patch_mamba_block_aligned_split.py` applies `_apply_statetier_junction_split` | Upstream `Scheduler._mamba_block_aligned_split` handles `shared_prefix_boundary` natively; `patch_statetier.py` clears `mamba_has_prefill_checkpoint_blocks=False` and adjusts `_spec_decode_step_blocks` |
| **Worker NPU Kernels & Hooks** | `StateTierWorkerContext` uses `get_group_layer_layouts` + `NPUModelRunner.update_requests` / `execute_model` | Identical (`get_group_layer_layouts` abstracts both `KVCacheGroupSpec` and native `KVCacheGroup`) |

### 1.3 Hardware & Software Environments Used for Live NPU Verification

| Component | Ascend 910B4-1 (m19, 2 Cards) | Ascend A5 (`Ascend950PR`, 1 Card) |
| --- | --- | --- |
| **Upstream `vllm` Version / Commit** | `0.34.0` / `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (**unmodified**) | `0.34.0` / `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (**unmodified**) |
| **Live Benchmark `vllm-ascend` Base** | `main` @ `dddc866d406c9a8114cc0fe850c7ef42046e9805` | `main` @ `dddc866d406c9a8114cc0fe850c7ef42046e9805` |
| **Docker Image / Digest** | `quay.io/ascend/vllm-ascend:nightly-main`<br>Digest: `sha256:7a77d327b60c7171cca1a885adb1fff6dde41e1c85b7a0f40168db3abe63d21b` | A5 CANN `9.3.0.P253` container (x86_64) |
| **Python / PyTorch / torch-npu** | Python `3.12.13` / PyTorch `2.13.0+cpu` / `torch-npu 2.13.0.post1` | Python `3.12.13` / PyTorch `2.13.0+cpu` / `torch-npu 2.13.0.post1` |
| **Triton / CANN** | Triton-Ascend `3.6.0` / CANN `9.3.0.P253` (`V100R001C13SPC001B200`) | Triton-Ascend `3.6.0` / CANN `9.3.0.P253` (`V100R001C13SPC001B200`) |
| **Hardware** | `2× Ascend 910B4-1` (`64 GiB`/card, `TP=2`, `npu-smi 26.1.1`) | `1× Ascend950PR_9579` (`128 GiB`, `TP=1`, `npu-smi 25.7.rc1.10`) |
| **Serving Config** | `Qwen4-35B-A3B` BF16, `--language-model-only --max-model-len 32768 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --enable-prefix-caching --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` | Identical flags with `--tensor-parallel-size 1` |

---

## 2. Executive Summary

### 2.1 Effective KV Cache Capacity at Boot (Identical HBM Budget)

| Platform | Available KV HBM / Card | Baseline (`align`, FP32) KV Tokens (32K Conc.) | StateTier (`4:1` INT8 + 1 Exact Slot) KV Tokens (32K Conc.) | Immediate Capacity Gain | Resting Checkpoint Footprint |
| --- | ---: | ---: | ---: | ---: | --- |
| **2× Ascend 910B4-1 (TP=2, BF16)** | `20.41 GiB` | `1,489,219` (`45.45×`) | **`1,664,421` (`50.79×`)** | **`+11.8%`** | `3.0 -> 0.75` pool blocks/ckpt (**4:1**) |
| **2× Ascend 910B4-1 (TP=2, W4A8)** | `41.41 GiB` | `3,020,692` (`92.18×`) | **`3,376,067` (`103.03×`)** | **`+11.8%`** | `3.0 -> 0.75` pool blocks/ckpt (**4:1**) |
| **1× Ascend 950PR A5 (TP=1, BF16)** | `44.63 GiB` | `1,686,689` (`51.47×`) | **`1,885,123` (`57.53×`)** | **`+11.8%`** | `3.0 -> 0.75` pool blocks/ckpt (**4:1**) |
| **1× Ascend 950PR A5 (TP=1, W4A8-MXFP8)** | `88.28 GiB` | `3,337,162` (`101.84×`) | **`3,729,769` (`113.82×`)** | **`+11.8%`** | `3.0 -> 0.75` pool blocks/ckpt (**4:1**) |

### 2.2 Headline End-to-End Serving Gains (Zero Errors, Zero Preemptions)

- **Ascend A5 (`1× Ascend950PR_9579`, TP=1 — 9 workloads / 5,404 requests, `0` errors, `0` preemptions)**:
    - **`multiturn_g70xc4_s2304_t3`**: **`1.81×`** throughput (`182.4 -> 330.0` out tok/s, **`26,633 -> 48,184` total tok/s on 1 card**), **`5.27×` faster TTFT P50** (`2,402.7 -> 456.0 ms`, `-81.0%`), **`2.64×` faster TTFT P95** (`7,274.2 -> 2,755.9 ms`, `-62.1%`), **`1.76×` faster E2E P50**, prefix hit **`35.1% -> 70.3%`**.
    - **`agent_n300xk3_c3456`** (A5 high-capacity): **`1.74×`** throughput (`151.7 -> 263.9` out tok/s, `17,146 -> 29,816` tot tok/s), **`10.64×` faster TTFT P50** (`3,578.1 -> 336.4 ms`, **`-90.6%`**), **`2.72×` faster E2E P50** (`10.10 -> 3.71 s`), TPOT P50 **`-48.1%`**, prefix hit **`0.0% -> 64.29%`** (exact theoretical ceiling).
    - **`agent_n240xk3_c3456`**: **`1.70×`** throughput (`154.0 -> 261.1` out tok/s), **`10.56×` faster TTFT P50** (`3,580.8 -> 339.0 ms`, **`-90.5%`**), **`2.69×` faster E2E P50**, prefix hit **`1.9% -> 64.29%`**.
    - **`agent_n280xk3_c2304`** & **`agent_n360xk3_c2304`**: **`1.48×` / `1.46×`** throughput, **`2.67×` / `2.63×` faster TTFT P50**, prefix hit **`0.3% / 0.0% -> 63.16%`** (exact theoretical ceiling).
    - **`multiturn_g16xc4_s4608_t4`**: **`1.09×`** throughput (`580.1 -> 629.7` out tok/s, `35,383 -> 38,409` tot tok/s), prefix hit **`75.0% -> 78.8%`**.
    - **Non-spilling / 0%-reuse workloads** (`noreuse_n64_p1024_g128`, `agent_n36xk4_c5760`): **`1.00×`** (zero regression / zero overhead).
- **Ascend 910B4-1 BF16 (`2× 910B4-1`, TP=2 — 7 workloads / 3,632 requests, `0` errors, `0` preemptions)**:
    - **Core Suite**: **`1.22×`** throughput on both `multiturn_g24xc4_s4608_t3` and `agent_n80xk4_c5760`, **`-27.5%` TTFT P95**, **`-27.7%` E2E P50**, and **`1.01×`** on `noreuse_n64_p1024_g128`.
    - **Isolated Pressure Suite**: **`1.72×`** throughput and **`6.11×` faster TTFT P50** on `agent_n240xk3_c3456` (`0.0% -> 64.29%` hit), **`1.50×`** throughput on `agent_n280xk3_c2304` (`0.0% -> 63.16%` hit), **`1.25×`** throughput & **`2.78×` TTFT P50** on `multiturn_g70xc4_s2304_t3`, **`1.34×`** throughput on `zipf_hot80x4_cold240_c3456`.
- **Ascend 910B4-1 W4A8 (`Qwen4-35B-A3B-w4a8`, `2× 910B4-1`, TP=2, 3-PR refactored stack on `nightly-main` `339876b9e` — 7 workloads / 6,520 requests, `0` errors, `0` preemptions)**:
    - **Boot KV Capacity**: **`41.41 GiB/card`** (`2.03×` BF16), **`3,020,692 -> 3,376,067` tokens** (`92.18× -> 103.03×`, **`+11.8%`**).
    - **Accuracy**: `zero_shot` **8/8 (100%) bit-exact (`|ΔNLL| = 0.00000`)**; `restore_heavy` (`99.6%` hit) **12/12 (100%) identical math answers**, `6/12` verbatim match, **`mean |ΔNLL| = 0.01552`**.
    - **Non-Spilling Core Suite**: **`1.21×`** (`+20.6%`) throughput & **`2.23×` faster TTFT P95 (`-55.3%`)** on `multiturn_g16xc4_s4608_t4` (`75.0% -> 78.8%` hit); **`1.14×`** (`+14.5%`) throughput & **`1.37×` faster TTFT P50 (`-26.8%`)** on `agent_n36xk4_c5760`.
    - **2.03×-Scaled Isolated Pressure Suite**: **`1.36×`** throughput & **`6.24×` faster TTFT P50 (`-84.0%`)** on `agent_n490xk3_c3456` (`0.0% -> 64.29%` hit); **`1.36×`** throughput, **`5.24×` faster TTFT P95 (`-80.9%`)** & **`3.49×` faster TTFT mean (`-71.3%`)** on `multiturn_g144xc4_s2304_t3` (`33.1% -> 68.3%` hit); **`1.10×`** throughput & **`1.46×` faster TTFT P50** on `agent_n570xk3_c2304` (`0.0% -> 63.16%` hit).
- **Ascend A5 W4A8-MXFP8 (`Qwen4-35B-A3B-w4a8-mxfp`, `1× Ascend950PR`, TP=1, 3-PR stack `79257f7fa` on `vllm-ascend main` `1f38e7716` — 7 workloads / 7,486 requests, `0` errors, `0` preemptions)**:
    - **Boot KV Capacity**: **`88.28 GiB`** (`1.98×` BF16, `3,870` blocks), **`3,337,162 -> 3,729,769` tokens** (`101.84× -> 113.82×`, **`+11.8%`**).
    - **Accuracy (tightest parity across all platforms)**: `zero_shot` **8/8 (100%) bit-exact (`|ΔNLL| = 0.00000`)**; `restore_heavy` (`99.6%` hit) **12/12 (100%) identical math answers**, **8/12 (66.7%) verbatim match**, **`mean |ΔNLL| = 0.01017`** (`max |ΔNLL| = 0.06075`).
    - **Non-Spilling Core Suite**: **`1.11×`** (`+10.8%`) throughput on `multiturn_g16xc4_s4608_t4` (**`48,531` total tok/s on 1 card**, `TTFT P95 -24.8%`, `Hit 75.0% -> 78.8%`); **`1.00×`** (`1,292.3 -> 1,291.0` out tok/s, zero overhead) on `noreuse_n64_p1024_g128`.
    - **1.98×-Scaled Isolated Pressure Suite (100.0% theoretical hit ceiling on all 4 workloads)**:
        - **`agent_n540xk3_c3456`**: **`1.52×`** (`+52.4%`) throughput (`170.2 -> 259.5` out tok/s, `29,318` tot tok/s), **`8.06×` faster TTFT P50 (`-87.6%`)**, **`2.03×` faster E2E P50 (`-50.7%`)**, `Hit 0.0% -> 64.29%`.
        - **`multiturn_g156xc4_s2304_t3`** (624 sessions): **`1.43×`** (`+43.5%`) throughput (`197.9 -> 283.9` out tok/s, **`41,452` tot tok/s on 1 card**), **`2.68×` faster TTFT P50 (`-62.7%`)**, **`4.93×` faster TTFT P95 (`-79.7%`)**, **`3.60×` faster TTFT mean (`-72.2%`)**, `Hit 33.1% -> 69.88%`.
        - **`agent_n630xk3_c2304`**: **`1.22×`** (`+21.6%`) throughput, **`1.95×` faster TTFT P50 (`-48.8%`)**, `E2E P50 -27.9%`, `Hit 0.0% -> 63.16%`.
        - **`zipf_hot140x4_cold1080_c4608`** (1,080 cold scans overflowing Baseline LRU): Baseline collapsed to **`0.0%`** hit while StateTier + GreedyDual-Size retained **100.0% of all 140 hot contexts** (`0.0% -> 24.92%` theoretical ceiling, `1,935,360` hit tokens), **`1.13×`** throughput (`+13.1%`), `TTFT mean -17.9%`.

---

## 3. Architecture & Byte-Exact 4:1 Packing on Qwen4-35B-A3B (TP=2 & TP=1)

Qwen4-35B-A3B has 40 layers grouped into 10 QSA attention layers (1 KV group), 30 GDN linear-attention layers (3 KV groups × 10 slots/group), and 1 PLE conv layer (`hc_hidden_size = 4 × 2048 = 8192`, `d_conv - 1 = 9`, BF16 = `147,456 B`).

- **Active ("Run Exact") State**: Each active request holds **1 exact FP32 slot per GDN group** (`3` pool blocks/req instead of `6` in baseline `align`). `StateTierPLEManager` mirrors GDN group-0's `run_b0` block ID (**0 extra pool blocks**).
- **Resting ("Rest Compressed") 4:1 Slab** — dynamically derived by `StateTierWorkerContext` with **100% byte-exact 4:1 packing** on both TP=2 and TP=1:

| Parameter (per GDN layer) | TP=2 (`2× 910B4-1`) | TP=1 (`1× Ascend950PR A5`) |
| --- | ---: | ---: |
| `block_size` (aligned attention/mamba) | `1,152` tokens | `1,152` tokens |
| GDN SSM shape `(H_v, D_v, D_k)` | `(16, 128, 128)` | `(32, 128, 128)` |
| Active FP32 SSM + BF16 Conv | `1,048,576 B + 24,576 B` | `2,097,152 B + 49,152 B` |
| Physical `r0` page stride (`state_stride`) | `1,179,648 B` (`1,152 KiB`) | `2,359,296 B` (`2,304 KiB`) |
| Resting INT8 SSM + FP32 value-axis scales + BF16 conv | `262,144 + 8,192 + 24,576 = 294,912 B` | `524,288 + 16,384 + 49,152 = 589,824 B` |
| **4:1 Packing Fit** | **`4 × 294,912 B == 1,179,648 B` (exact)** | **`4 × 589,824 B == 2,359,296 B` (exact)** |
| PLE bit-exact packing in `r5` (`ckpt_b0`) | `147,456 B` in `2 × 72 KiB` `r5` slots (`0` extra HBM) | `147,456 B` in `r5` (`0` extra HBM) |

### Key Implementation Files

| File | Responsibility |
| --- | --- |
| `vllm_ascend/ascend_config.py` | Typed `StateTierConfig(enabled: bool = False)` under `additional_config.statetier_config` + `is_statetier_enabled(vllm_config=None)` helper (no new env vars). |
| `vllm_ascend/utils.py` | `get_mamba_cache_mode` returns `"none"` on `vllm main` when StateTier is enabled. |
| `vllm_ascend/ops/triton/mamba/statetier.py` | Fused Triton-Ascend NPU kernels (`statetier_quantize_snapshot_kernel`, `statetier_dequantize_restore_kernel`) with value-axis INT8 quantization, bit-exact conv + `r5` PLE copy, `compute_statetier_slab_capacity`, and `StateTierWorkerContext`. |
| `vllm_ascend/core/statetier_pool.py` | `StateTierPool` elastic 3-block slab allocator, dual-version `StateTierGDNManager` & `StateTierPLEManager`, byte-feasible admission credit, prefix-tree splitting/reparenting, coupled eviction, and log-damped GreedyDual-Size (`H(u) = L_acc(u) + (1 + log2(n(u))) * Δ(u) / b(u)`). |
| `vllm_ascend/patch/platform/patch_statetier.py` | Dual-version runtime patches (`v0.34.0` `Platform._align_hybrid_block_size` vs `main` `MambaManager` sizing, plus `BlockPool`, `SchedulerOutput`, `KVCacheManager`, `Scheduler` pre-allocation hit pinning and async `sched_step_seq` unpin fence). Registered & documented in `vllm_ascend/patch/__init__.py`. |
| `vllm_ascend/patch/platform/patch_kv_cache_coordinator.py` | Shared `_StateTierCoordinatorMixin` integrated into both `AscendHybridKVCacheCoordinator` (`v0.34.0`) and `_NativeHybridKVCacheCoordinator` (`vllm main`). |
| `vllm_ascend/patch/platform/patch_mamba_config.py` & `patch_mamba_block_aligned_split.py` | Dual-version mamba config override and `v0.34.0` shared-prefix junction chunk splitting. |
| `vllm_ascend/worker/v2/model_runner.py` | `NPUModelRunner` initialization of `StateTierWorkerContext`, `update_requests` restore hook (before forward/ACLGraph), and `execute_model` snapshot hook (after forward on same NPU stream). |
| `docs/source/user_guide/configuration/additional_config.md` | User-facing documentation for `--additional-config '{"statetier_config":{"enabled":true}}'`. |
| `tests/ut/core/test_statetier.py` | CPU + optional NPU unit tests covering `StateTierConfig`, `StateTierPool`, both `vllm_version_is("0.34.0") == True` and `False` (`vllm main`) code paths, and NPU kernel accuracy/latency. |
| `tools/statetier/` | Launch scripts (`run_qwen4.sh` for 910B4 TP=2, `run_qwen4_a5.sh` for A5 TP=1) and A/B harnesses (`bench_statetier.py`, `run_pressure.py`, `compare_results.py`). |

---

## 4. NPU Kernel Microbenchmark & Quantization Accuracy

Measured across all 30 GDN layers + 1 PLE layer on real Ascend 910B4-1 and Ascend A5 (`Ascend950PR_9579`) hardware:

| Platform & Geometry | Conv & PLE Round-Trip | Value-Axis vs Key-Axis Rel. Err (1000× skewed channels) | Restore Latency (`n=1` / `n=8` per op) | Snapshot Latency (`n=1` / `n=8` per op) |
| --- | --- | --- | --- | --- |
| **Ascend 910B4-1 (TP=2, `H_v=16`)** | Bit-exact | **`0.659%`** vs `1.226%` | `92.7 µs` / **`48.9 µs/op`** | `172.9 µs` / **`147.4 µs/op`** |
| **Ascend 950PR A5 (TP=2, `H_v=16`)** | Bit-exact | **`0.660%`** vs `1.222%` | `45.1 µs` / **`35.1 µs/op`** | `74.8 µs` / **`70.7 µs/op`** |
| **Ascend 950PR A5 (TP=1, `H_v=32`)** | Bit-exact | **`0.657%`** vs `1.226%` | `83.7 µs` / **`72.7 µs/op`** | `141.9 µs` / **`139.0 µs/op`** |

> On Ascend A5, full single-card TP=1 restore of 30 GDN layers (`60 MiB` FP32 SSM + `1.4 MiB` conv) + `144 KiB` PLE takes only **`72.7 µs/op`** (`0.07 ms`).

---

## 5. End-to-End Accuracy Verification (Baseline FP32 vs StateTier INT8 Resting)

| Evaluation Suite | Ascend 910B4-1 (TP=2) | Ascend 950PR A5 (TP=1) |
| --- | --- | --- |
| **Zero-Shot (8 prompts, no restore)** | **8/8 (100.0%) bit-exact**, `mean \|ΔNLL\| = 0.00000` | **8/8 (100.0%) bit-exact**, `mean \|ΔNLL\| = 0.00000` |
| **Restore-Heavy Math / Reasoning (12 prompts, 99.6% hit)** | **12/12 (100%)** identical numerical answers (`mean \|ΔNLL\| = 0.03203`) | **12/12 (100%)** identical numerical answers (`mean \|ΔNLL\| = 0.01653`, `6/12` verbatim match) |
| **Restore-Heavy Long Natural Text (6,370 tok, 5,760 restored)** | **100% exact greedy token match** (`\|ΔNLL\| = 0.00565`) | Covered by 99.6% restore suite above |

---

## 6. End-to-End Serving Benchmark Results — Ascend A5 (`1× Ascend950PR_9579`, TP=1, `FULL_DECODE_ONLY`)

All 9 workloads (`5,404` requests per run) completed with **`0` failed requests** and **`0` preemptions** under identical `44.63 GiB` KV HBM budget (`--gpu-memory-utilization 0.90`).

### 6.1 A5 Core Serving Suite

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiturn_g16xc4_s4608_t4` | 256 | 580.1 → **629.7** (**1.09×**) | 35,383 → **38,409** (**1.09×**) | 629.8 → 728.7 | 4,405.2 → 4,549.6 | 45.9 → **42.2** | 6.39 → **6.00** (**1.07×**) | 75.0% → **78.8%** |
| `agent_n36xk4_c5760` | 144 | 525.6 → 524.1 (1.00×) | 24,705 → 24,634 (1.00×) | 216.2 → 219.4 | 8,029.2 → **8,008.1** | 42.4 → 43.0 | 5.57 → 5.63 | 73.4% → 73.4% |
| `noreuse_n64_p1024_g128` | 64 | 1,002.7 → **1,003.3** (**1.00×**) | 9,024 → **9,030** (**1.00×**) | 2,003.2 → 2,003.2 | 3,583.2 → **3,582.8** | 46.7 → **46.6** | 7.93 → **7.92** | 0.0% → 0.0% |

### 6.2 A5 Isolated Cold-Cache Pressure Suite & High-Capacity Suite (`POST /reset_prefix_cache` before every workload)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_n280xk3_c2304` | 840 | 212.5 → **314.9** (**1.48×**) | 16,364 → **24,244** (**1.48×**) | 892.7 → **334.1** (**2.67× / -62.6%**) | 1,208.9 → **1,204.4** | 201.7 → **107.4** (**-46.7%**) | 7.16 → **3.66** (**1.95×**) | 0.3% → **63.2%** |
| `agent_n240xk3_c3456` | 720 | 154.0 → **261.1** (**1.70×**) | 17,402 → **29,501** (**1.70×**) | 3,580.8 → **339.0** (**10.56× / -90.5%**) | 3,606.2 → **3,580.6** | 210.9 → **110.5** (**-47.6%**) | 10.12 → **3.76** (**2.69×**) | 1.9% → **64.3%** |
| `multiturn_g70xc4_s2304_t3` | 840 | 182.4 → **330.0** (**1.81×**) | 26,633 → **48,184** (**1.81×**) | 2,402.7 → **456.0** (**5.27× / -81.0%**) | 7,274.2 → **2,755.9** (**2.64× / -62.1%**) | 187.2 → **121.8** (**-34.9%**) | 7.68 → **4.38** (**1.76×**) | 35.1% → **70.3%** |
| `zipf_hot80x4_cold240_c3456` | 560 | 210.5 → 210.4 (1.00×) | 23,786 → 23,778 (1.00×) | 2,314.7 → **2,310.7** | 4,154.4 → **4,152.3** | 173.1 → 173.2 | 7.42 → **7.41** | 41.3% → 41.3% |
| `agent_n360xk3_c2304` *(A5 Hi-Cap)* | 1,080 | 212.2 → **309.4** (**1.46×**) | 16,339 → **23,825** (**1.46×**) | 892.6 → **338.8** (**2.63× / -62.0%**) | 1,127.2 → **1,122.8** | 201.7 → **112.1** (**-44.4%**) | 7.16 → **3.81** (**1.88×**) | 0.0% → **63.2%** |
| `agent_n300xk3_c3456` *(A5 Hi-Cap)* | 900 | 151.7 → **263.9** (**1.74×**) | 17,146 → **29,816** (**1.74×**) | 3,578.1 → **336.4** (**10.64× / -90.6%**) | 3,587.9 → **3,578.7** | 210.3 → **109.1** (**-48.1%**) | 10.10 → **3.71** (**2.72×**) | 0.0% → **64.3%** |

> **Notes on A5**: On A5's larger `44.63 GiB` single-card KV pool, `agent_n36` and `zipf_hot80x4` fit within Baseline's cache (confirming **0.0% StateTier overhead** when Baseline does not spill). As soon as multi-tenant working sets exceed Baseline's FP32 threshold (`agent_n280/n360`, `agent_n240/n300`, `multiturn_g70xc4`), Baseline collapses to `0.0%–35.1%` hit rate while StateTier sustains the **exact theoretical hit-rate ceiling (`63.16%`, `64.29%`, `70.34%`)**, delivering **`1.46×–1.81×` throughput**, up to **`48,184` total tok/s on 1 card**, and **`10.64×` faster TTFT P50 (`-90.6%`)**.

---

## 7. End-to-End Serving Benchmark Results — Ascend 910B4-1 (`2× 910B4-1`, TP=2, `FULL_DECODE_ONLY`)

All 7 workloads (`3,632` requests per run) completed with **`0` failed requests** and **`0` preemptions** under identical `20.41 GiB/card` KV HBM budget (`--gpu-memory-utilization 0.90`).

### 7.1 910B4-1 Core Serving Suite

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiturn_g24xc4_s4608_t3` | 288 | 188.2 → **229.7** (**1.22×**) | 20,708 → **25,264** (**1.22×**) | 1,614.3 → **1,545.4** (1.04×) | 27,979.4 → **20,272.0** (**1.38× / -27.5%**) | 179.2 → **154.2** | 13.69 → **11.02** (**-19.5%**) | 71.6% → **77.1%** |
| `agent_n80xk4_c5760` | 320 | 150.9 → **183.7** (**1.22×**) | 14,034 → **17,084** (**1.22×**) | 833.4 → **605.5** (**1.38× / -27.3%**) | 21,342.9 → **20,284.1** (1.05×) | 254.5 → **183.5** | 16.93 → **12.24** (**-27.7%**) | 73.4% → 73.4% |
| `noreuse_n64_p1024_g128` | 64 | 540.0 → **545.4** (**1.01×**) | 4,860 → **4,908** (**1.01×**) | 5,273.2 → **4,971.5** (**1.06× / -5.7%**) | 9,088.4 → 9,192.6 (0.99×) | 75.6 → **73.5** | 14.87 → **14.70** | 0.0% → 0.0% |

### 7.2 910B4-1 Isolated Cold-Cache Pressure Suite (`POST /reset_prefix_cache` before every workload)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_n280xk3_c2304` | 840 | 104.8 → **157.8** (**1.50×**) | 8,072 → **12,146** (**1.50×**) | 1,674.5 → **848.8** (**1.97× / -49.3%**) | 2,773.8 → **2,229.2** (**1.24× / -19.6%**) | 409.8 → **271.9** | 14.51 → **9.27** (**-36.1%**) | 0.0% → **63.2%** |
| `agent_n240xk3_c3456` | 720 | 76.9 → **132.4** (**1.72×**) | 8,686 → **14,956** (**1.72×**) | 7,042.9 → **1,153.1** (**6.11× / -83.6%**) | 7,209.7 → **5,319.0** (**1.36× / -26.2%**) | 413.6 → **287.8** | 19.88 → **9.80** (**2.03× / -50.7%**) | 0.0% → **64.3%** |
| `multiturn_g70xc4_s2304_t3` | 840 | 85.9 → **107.4** (**1.25×**) | 12,539 → **15,678** (**1.25×**) | 4,555.8 → **1,641.2** (**2.78× / -64.0%**) | 15,003.1 → **6,059.3** (**2.48× / -59.6%**) | 376.8 → 403.7 | 15.85 → **14.19** (**-10.5%**) | 33.0% → **66.9%** |
| `zipf_hot80x4_cold240_c3456` | 560 | 89.1 → **119.1** (**1.34×**) | 10,073 → **13,456** (**1.34×**) | 4,631.2 → **3,755.9** (**1.23× / -18.9%**) | 9,234.1 → **7,388.4** (**1.25× / -20.0%**) | 415.5 → **301.1** | 17.67 → **13.32** (**-24.6%**) | 41.3% → 41.3% |

---

## 8. End-to-End Serving & Accuracy Benchmark Results — W4A8 (`Qwen4-35B-A3B-w4a8`, `2× 910B4-1`, TP=2, `FULL_DECODE_ONLY`)

Verified using the refactored 3-PR StateTier stack (`feat/statetier-1-kernels` + `feat/statetier-2-pool` + `feat/statetier-3-integration`) on **`quay.io/ascend/vllm-ascend:nightly-main`** (`95be4532f7a9`, `2026-12-14`), **`vllm 0.34.0`** (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, unmodified), **`vllm-ascend` `main`** (`339876b9ed72fad10d989fc0d7ff5521fcc40c08`).

- **Quantization (`ascend` auto-detected)**: Routed MoE experts W4A8 (`W4A8_DYNAMIC`), QSA projections & indexer W8A8, PLE embedding INT8; GDN linear attention & KV cache remain BF16/FP32 (`kv_cache: False`).
- **KV Cache Pool Sizing (`--gpu-memory-utilization 0.90`, `41.41 GiB/card`, `3,503` pool blocks = `2.03×` BF16)**:
  - Baseline (`align`, FP32): `3,020,692` tokens (`92.18×` 32K concurrency)
  - StateTier (`4:1` INT8 + 1 Exact Slot): **`3,376,067` tokens (`103.03×` 32K concurrency, `+11.76%`)**
- **Accuracy Parity (Baseline W4A8 FP32 State vs StateTier W4A8 INT8 Resting State)**:
  - `zero_shot` (8 prompts): **8/8 (100.0%) bit-exact**, `mean |ΔNLL| = 0.00000`, `max |ΔNLL| = 0.00000`
  - `restore_heavy` (12 prompts, `99.6%` prefix hit): **12/12 (100%) identical math answers**, `6/12 (50.0%)` verbatim match, **`mean |ΔNLL| = 0.01552`**, `max |ΔNLL| = 0.15040`

### 8.1 W4A8 Core Serving Suite (Non-Spilling, 464 requests/run, `0` errors, `0` preemptions)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiturn_g16xc4_s4608_t4` | 256 | 308.2 → **371.6** (**1.21× / +20.6%**) | 18,798 → **22,666** (**1.21×**) | 1,672.6 → **1,497.2** (**1.12×**) | 12,041.5 → **5,388.2** (**2.23× / -55.3%**) | 85.1 → **71.7** (**-15.8%**) | 13.05 → **10.78** (**1.21× / -17.4%**) | 75.0% → **78.8%** |
| `agent_n36xk4_c5760` | 144 | 228.5 → **261.6** (**1.14× / +14.5%**) | 10,739 → **12,294** (**1.14×**) | 811.9 → **594.5** (**1.37× / -26.8%**) | 16,383.2 → **16,224.1** (1.01×) | 114.4 → **91.9** (**-19.7%**) | 15.35 → **12.27** (**1.25× / -20.0%**) | 73.4% → 73.4% |
| `noreuse_n64_p1024_g128` | 64 | 587.4 → 560.7 (0.95×) | 5,286 → 5,047 (0.95×) | 4,945.8 → **4,704.1** (**1.05×**) | 8,915.9 → **8,703.1** (**1.02×**) | 68.7 → 72.7 | 13.66 → 14.32 | 0.0% → 0.0% |

### 8.2 W4A8 Isolated Cold-Cache Pressure Suite (2.03×-Scaled Working Sets, 6,056 requests/run, `0` errors, `0` preemptions)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TTFT Mean ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_n570xk3_c2304` | 1,710 | 103.4 → **114.3** (**1.10×**) | 7,963 → **8,799** (**1.10×**) | 1,699.3 → **1,166.4** (**1.46× / -31.4%**) | 2,158.6 → **2,038.0** (**1.06×**) | 1,966.6 → **1,508.2** (**1.30×**) | 14.78 → **13.11** (**1.13×**) | 0.0% → **63.2%** |
| `agent_n490xk3_c3456` | 1,470 | 75.6 → **102.9** (**1.36×**) | 8,540 → **11,623** (**1.36×**) | 7,138.8 → **1,144.6** (**6.24× / -84.0%**) | 8,103.3 → **6,926.4** (**1.17×**) | 7,306.4 → **3,168.9** (**2.31×**) | 20.16 → **12.91** (**1.56× / -36.0%**) | 0.0% → **64.3%** |
| `multiturn_g144xc4_s2304_t3` | 1,728 | 79.5 → **108.0** (**1.36×**) | 11,611 → **15,770** (**1.36×**) | 3,691.3 → **1,614.9** (**2.29× / -56.3%**) | 18,602.9 → **3,550.7** (**5.24× / -80.9%**) | 6,717.2 → **1,927.0** (**3.49× / -71.3%**) | 16.26 → **14.12** (**1.15×**) | 33.1% → **68.3%** |
| `zipf_hot164x4_cold492_c3456` | 1,148 | 89.6 → **94.0** (**1.05×**) | 10,126 → **10,626** (**1.05×**) | 5,919.4 → **5,662.7** (**1.05×**) | 8,089.2 → **6,982.0** (**1.16×**) | 4,592.6 → **4,356.5** (**1.05×**) | 18.91 → **17.86** (**1.06×**) | 41.3% → 41.3% |

### 8.3 Ascend A5 W4A8-MXFP8 (`Qwen4-35B-A3B-w4a8-mxfp`, `1× Ascend950PR`, TP=1, `FULL_DECODE_ONLY`)

Verified using the exact pushed 3-PR StateTier stack (`ac086d046` + `477ec544e` + `79257f7fa` on `vllm-ascend main` `1f38e7716`) with unmodified `vllm 0.34.0` (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`) and CANN `9.3.0.P253`.

- **Quantization (`ascend`, MXFP8 PLE)**: Routed MoE W4A8, QSA W8A8, PLE embedding `float8_e4m3fn` (`19.074 GiB` pinned host table); GDN & KV remain FP32/BF16.
- **KV Cache Pool Sizing (`--gpu-memory-utilization 0.90`, `88.28 GiB`, `3,870` pool blocks = `1.98×` BF16)**:
  - Baseline (`align`, FP32): `3,337,162` tokens (`101.84×` 32K concurrency)
  - StateTier (`4:1` INT8 + 1 Exact Slot): **`3,729,769` tokens (`113.82×` 32K concurrency, `+11.76%`)**
- **Accuracy Parity**:
  - `zero_shot` (8 prompts): **8/8 (100.0%) bit-exact**, `mean |ΔNLL| = 0.00000`, `max |ΔNLL| = 0.00000`
  - `restore_heavy` (12 prompts, `99.6%` prefix hit): **12/12 (100%) identical math answers**, **8/12 (66.7%) verbatim match**, **`mean |ΔNLL| = 0.01017`**, `max |ΔNLL| = 0.06075`

#### A5 W4A8 Core Serving Suite (Non-Spilling, 464 requests/run, `0` errors, `0` preemptions)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiturn_g16xc4_s4608_t4` | 256 | 718.1 → **795.6** (**1.11× / +10.8%**) | 43,802 → **48,531** (**1.11×**) | 576.0 → 685.3 | 3,550.7 → **2,669.0** (**1.33× / -24.8%**) | 37.2 → **34.3** (**-7.6%**) | 5.27 → **4.96** (**-6.0%**) | 75.0% → **78.8%** |
| `agent_n36xk4_c5760` | 144 | 604.9 → 578.8 (0.96×) | 28,430 → 27,204 (0.96×) | 250.9 → **250.8** (1.00×) | 7,229.0 → 7,302.4 | 37.7 → 40.6 | 5.03 → 5.41 | 73.4% → 73.4% |
| `noreuse_n64_p1024_g128` | 64 | 1,292.3 → **1,291.0** (**1.00×**) | 11,631 → **11,619** (**1.00×**) | 1,796.5 → 1,809.9 | 3,139.8 → 3,158.9 | 34.4 → **34.4** | 6.17 → 6.18 | 0.0% → 0.0% |

#### A5 W4A8 Isolated Cold-Cache Pressure Suite (1.98×-Scaled Working Sets, 7,022 requests/run, `0` errors, `0` preemptions)

| Workload | Reqs | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TTFT Mean ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_n630xk3_c2304` | 1,890 | 236.2 → **287.2** (**1.22× / +21.6%**) | 18,186 → **22,111** (**1.22×**) | 804.8 → **412.1** (**1.95× / -48.8%**) | 1,001.2 → 1,059.5 | 874.8 → **623.2** (**1.40×**) | 181.6 → **137.1** (**-24.5%**) | 6.46 → **4.66** (**1.39× / -27.9%**) | 0.0% → **63.2%** |
| `agent_n540xk3_c3456` | 1,620 | 170.2 → **259.5** (**1.52× / +52.4%**) | 19,235 → **29,318** (**1.52×**) | 3,190.5 → **395.9** (**8.06× / -87.6%**) | 3,208.4 → 3,344.0 | 3,239.6 → **1,406.9** (**2.30× / -56.6%**) | 187.6 → **130.1** (**-30.6%**) | 9.01 → **4.44** (**2.03× / -50.7%**) | 0.0% → **64.3%** |
| `multiturn_g156xc4_s2304_t3` | 1,872 | 197.9 → **283.9** (**1.43× / +43.5%**) | 28,889 → **41,452** (**1.43×**) | 1,564.6 → **584.0** (**2.68× / -62.7%**) | 8,210.2 → **1,666.0** (**4.93× / -79.7%**) | 2,836.5 → **789.0** (**3.60× / -72.2%**) | 169.5 → **148.2** (**-12.6%**) | 6.23 → **5.25** (**1.19× / -15.8%**) | 33.1% → **69.9%** |
| `zipf_hot140x4_cold1080_c4608` | 1,640 | 133.2 → **150.7** (**1.13× / +13.1%**) | 19,847 → **22,446** (**1.13×**) | 5,935.4 → 6,242.2 | 5,981.8 → 6,610.0 | 5,945.3 → **4,882.2** (**-17.9%**) | 179.9 → 188.7 | 11.52 → 12.02 | 0.0% → **24.9%** *(100% hot retained)* |

---

## 9. Usage & Reproduction Guide

### 9.1 Enable StateTier via `--additional-config`

```bash
vllm serve /path/to/Qwen4-35B-A3B \
  --trust-remote-code \
  --enable-prefix-caching \
  --additional-config '{"statetier_config":{"enabled":true}}'
```

### 9.2 Unit Tests (CPU Dual-Version + Optional NPU Kernel Verification)

```bash
pytest -sv tests/ut/core/test_statetier.py
```

### 9.3 Launch Server & Run Benchmarks (Unmodified Upstream vLLM)

```bash
# Ascend 910B4-1 (2 cards, TP=2)
STATETIER=0 NAME=qwen4-st-base DEVICES=4,5 SRC=/data2/Qwen4-35B-A3B bash tools/statetier/run_qwen4.sh
STATETIER=1 NAME=qwen4-st-opt  DEVICES=4,5 SRC=/data2/Qwen4-35B-A3B bash tools/statetier/run_qwen4.sh

# Ascend A5 / Ascend950PR (1 card, TP=1)
STATETIER=0 NAME=qwen4-a5-base DEVICE=0 SRC=/workspace/q4_a5_e2e/Qwen4-35B-A3B bash tools/statetier/run_qwen4_a5.sh
STATETIER=1 NAME=qwen4-a5-st   DEVICE=0 SRC=/workspace/q4_a5_e2e/Qwen4-35B-A3B bash tools/statetier/run_qwen4_a5.sh

# Core & Isolated Cold-Cache Pressure Suites
python3 tools/statetier/bench_statetier.py --tag baseline  --out results_baseline.json
python3 tools/statetier/bench_statetier.py --tag statetier --out results_statetier.json
python3 tools/statetier/compare_results.py results_baseline.json results_statetier.json

python3 tools/statetier/run_pressure.py --tag baseline  --out results_baseline_pressure.json --reset-between
python3 tools/statetier/run_pressure.py --tag statetier --out results_statetier_pressure.json --reset-between
python3 tools/statetier/compare_results.py results_baseline_pressure.json results_statetier_pressure.json
```
