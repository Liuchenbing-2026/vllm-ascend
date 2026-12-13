# StateTier Adaptation & End-to-End Performance Report for Qwen4-35B-A3B on Ascend NPU

Adaptation of **StateTier** (*"Run Exact, Rest Compressed"*, arXiv:2612.07603) for **Qwen4-35B-A3B** (hybrid QSA + 30× GDN linear-attention + PLE architecture) on **2× Ascend 910B4-1** using the `vllm-ascend` `main` image (`quay.io/ascend/vllm-ascend:nightly-main`) with **zero modifications to upstream `vllm`**.

---

## 1. Software Versions, Commits & Hardware Environment

| Component | Exact Version / Identifier |
| --- | --- |
| **Upstream `vllm` Version** | `0.34.0` (**unmodified**) |
| **Upstream `vllm` Commit ID** | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| **Base `vllm-ascend` Branch** | `main` |
| **Base `vllm-ascend` Commit ID** | `dddc866d406c9a8114cc0fe850c7ef42046e9805` |
| **Docker Base Image** | `quay.io/ascend/vllm-ascend:nightly-main` |
| **Docker Image ID** | `sha256:7c14ce1a31327da9948f550469e97dd84fa912ee9e24575000ba723465d402c2` |
| **Docker Image Repo Digest** | `quay.io/ascend/vllm-ascend@sha256:7a77d327b60c7171cca1a885adb1fff6dde41e1c85b7a0f40168db3abe63d21b` |
| **Python / PyTorch / torch-npu** | Python `3.12.13` / PyTorch `2.13.0+cpu` / `torch-npu 2.13.0.post1` |
| **Triton / CANN** | Triton-Ascend `3.6.0` / CANN `9.3.0.P253` (`V100R001C13SPC001B200`) |
| **Hardware** | `2× Ascend 910B4-1` (`64 GiB` HBM/card, TP=2, `ASCEND_VISIBLE_DEVICES=4,5`, `npu-smi 26.1.1`) |
| **Model** | `Qwen4-35B-A3B` (BF16, 40 layers: 10 QSA + 30 GDN + 1 PLE, `--language-model-only`) |
| **Serving Configuration** | `--tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --enable-prefix-caching --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` |

---

## 2. Executive Summary

- **Effective KV Cache Capacity (same 20.41 GiB/card HBM budget)**:
  - **Baseline** (`STATETIER_ENABLED=0`, `mamba_cache_mode="align"`): `1,489,219` tokens (`45.45×` max concurrency at 32K), `3.0` pool blocks per resting checkpoint.
  - **StateTier** (`STATETIER_ENABLED=1`): **`1,664,421` tokens (`50.79×` max concurrency, `+11.8%` immediately at boot)** plus **4:1 resting checkpoint packing (`0.75` pool blocks per checkpoint)** and **0 extra HBM/blocks for PLE**.
- **End-to-End Serving Gains (all 7 workloads, 3,632 requests total, `0` errors, `0` preemptions)**:
  - **Core Serving Suite**: **`1.22×`** output & total throughput on both `multiturn_g24xc4_s4608_t3` and `agent_n80xk4_c5760`, **`-27.5%` TTFT P95** (`27.98 s -> 20.27 s`), **`-27.7%` E2E P50** (`16.93 s -> 12.24 s`), and **`1.01×`** (zero overhead) on 0%-reuse workload `noreuse_n64_p1024_g128`.
  - **Isolated Cold-Cache Pressure Suite** (`/reset_prefix_cache` before every workload):
    - **`agent_n240xk3_c3456`**: **`1.72×`** throughput (`76.9 -> 132.4` out tok/s, `8,686 -> 14,956` tot tok/s), **`6.11×` faster TTFT P50** (`7,042.9 -> 1,153.1 ms`, `-83.6%`), **`2.03×` faster E2E P50** (`19.88 -> 9.80 s`), prefix hit rate **`0.0% -> 64.29%`** (exact theoretical ceiling).
    - **`agent_n280xk3_c2304`**: **`1.50×`** throughput (`104.8 -> 157.8` out tok/s), **`1.97×` faster TTFT P50** (`1,674.5 -> 848.8 ms`, `-49.3%`), prefix hit rate **`0.0% -> 63.16%`** (exact theoretical ceiling).
    - **`multiturn_g70xc4_s2304_t3`**: **`1.25×`** throughput (`85.9 -> 107.4` out tok/s), **`2.78×` faster TTFT P50** (`4,555.8 -> 1,641.2 ms`, `-64.0%`), **`2.48×` faster TTFT P95** (`15,003.1 -> 6,059.3 ms`, `-59.6%`), prefix hit rate **`33.0% -> 66.9%`**.
    - **`zipf_hot80x4_cold240_c3456`**: **`1.34×`** throughput (`89.1 -> 119.1` out tok/s), **`-20.0%` TTFT P95**, **`-24.6%` E2E P50**.
- **Accuracy Preserved**:
  - Zero-shot (no restore): **8/8 (100.0%) bit-exact** (`|ΔNLL| = 0.00000`).
  - Restore-heavy long natural text (6,370 tokens, 5,760 tokens restored from INT8): **100% exact greedy text match** (`|ΔNLL| = 0.00565`).
  - Restore-heavy 12-question reasoning/math suite: **12/12 (100%)** identical numerical answers.
- **Self-Contained `vllm-ascend` Packaging**: All scheduler, block-pool, KV-cache-manager, and model-runner hooks live inside `vllm-ascend` (`vllm_ascend/core/statetier_pool.py`, `vllm_ascend/patch/platform/patch_statetier.py`, `vllm_ascend/worker/v2/model_runner.py`), requiring **zero edits to upstream `vllm`**.

---

## 3. Architecture & Qwen4-35B-A3B Ascend NPU Design

### 3.1 Byte-Exact 4:1 Packing on Qwen4-35B-A3B (TP=2)

Qwen4-35B-A3B has 40 layers grouped into 10 QSA attention layers (1 KV group), 30 GDN linear-attention layers (3 KV groups × 10 slots/group), and 1 PLE conv layer (`hc_hidden_size = 4 × 2048 = 8192`, `d_conv - 1 = 9`, BF16).

- **Active ("Run Exact") State**: Each active request holds only **1 exact FP32 slot per GDN group** (`mamba_cache_mode="none"`, `3` pool blocks/req instead of `6` in baseline `align` mode). `StateTierPLEManager` mirrors GDN group-0's `run_b0` physical block ID in the dedicated PLE tensor bank, consuming **0 extra pool blocks**.
- **Resting ("Rest Compressed") 4:1 Slab**: Per GDN layer at TP=2 (`H_v = 16`, `D_v = 128`, `D_k = 128`):
  - Exact FP32 SSM state: `16 × 128 × 128 × 4 B = 1,048,576 B` (1 MiB)
  - Exact BF16 conv state: `4,096 × 3 × 2 B = 24,576 B` (24 KiB)
  - Physical `r0` page stride: `1,179,648 B` (`1,152 KiB`)
  - **Value-axis INT8 packed checkpoint slot**:
    $$\text{INT8 SSM } (262{,}144\text{ B}) + \text{FP32 per-value-channel scales } (8{,}192\text{ B}) + \text{bit-exact BF16 conv } (24{,}576\text{ B}) = 294{,}912\text{ B}$$
    $$4 \times 294{,}912\text{ B} = 1{,}179{,}648\text{ B} \quad (\text{100\% exact fit inside one } r_0 \text{ page!})$$
  - **PLE state (`147,456 B = 144 KiB`)**: Packed bit-exact across `PLE_R5_SLOTS = 2` of the 10 available `72 KiB` `r5` slots on `ckpt_b0` (`4 sub_slots × 2 = 8 <= 10` slots), consuming **0 extra HBM**.
  - **Slab cost**: 4 resting checkpoints share 1 dynamically borrowed 3-block slab (`0.75` pool blocks/checkpoint vs `3.0` in baseline — **4× capacity**).

### 3.2 Key Components

| File | Responsibility |
| --- | --- |
| `vllm_ascend/ops/triton/mamba/statetier.py` | Fused Triton-Ascend NPU kernels (`statetier_quantize_snapshot_kernel`, `statetier_dequantize_restore_kernel`) doing symmetric value-axis INT8 quantization (`scale = max(|S_{h,v,:}|)/127`), bit-exact conv + 2-slot `r5` PLE copy, and `StateTierWorkerContext` (compatible with `FULL_DECODE_ONLY` ACLGraph). |
| `vllm_ascend/core/statetier_pool.py` | `StateTierPool` elastic 3-block slab allocator, `StateTierGDNManager`, `StateTierPLEManager`, byte-feasible admission (`num_evictable_blocks()`), prefix-tree splitting/reparenting, coupled QSA+state eviction, and log-damped GreedyDual-Size priority `H(u) = L_acc(u) + (1 + log2(n(u))) * Δ(u) / b(u)`. |
| `vllm_ascend/patch/platform/patch_statetier.py` | Self-contained runtime patches for upstream `Platform._align_hybrid_block_size`, `BlockPool`, `SchedulerOutput`, `KVCacheManager`, and `Scheduler` (pre-allocation hit pinning + async `sched_step_seq` unpin fence). No edits to `vllm` repo. |
| `vllm_ascend/patch/platform/patch_kv_cache_coordinator.py` | `Qwen4KVCacheCoordinator` integration: prefix matching via resting `StateTierPool`, hit pinning/restore emission, block-boundary snapshot emission, and shared-prefix junction tracking. |
| `vllm_ascend/patch/platform/patch_mamba_config.py` & `patch_mamba_block_aligned_split.py` | Configures `mamba_cache_mode="none"` + `mamba_block_size=block_size` when `STATETIER_ENABLED=1`, and splits prefills at shared-prefix junctions. |
| `vllm_ascend/worker/v2/model_runner.py` | Initializes `StateTierWorkerContext` in `NPUModelRunner.initialize_kv_cache`, executes `run_restores` in `update_requests` (after zeroing, before forward/ACLGraph), and executes `run_snapshots` in `execute_model` (immediately after forward on same NPU stream). |
| `tests/ut/ops/test_statetier.py` | CPU + NPU unit test suite (runtime patches, pickle IPC, `StateTierPool` invariants, Triton-Ascend kernel exactness & latency). |
| `tools/statetier/` | Reproducible 2-card launch script (`run_qwen4.sh`) and A/B benchmark harnesses (`bench_statetier.py`, `run_pressure.py`, `compare_results.py`). |

---

## 4. NPU Kernel Microbenchmark & Quantization Accuracy

Measured on Ascend 910B4-1 via `tests/ut/ops/test_statetier.py` on exact Qwen4-35B-A3B TP=2 geometry (30 GDN layers + 1 PLE layer):

| Metric | Measured Result |
| --- | --- |
| Reference Match (`max |kernel - PyTorch ref|`) | `0.00e+00` |
| Conv1D & PLE Round-Trip | **Bit-exact** across all 4 `sub_slots` (`0..3`) |
| Relative Error under 1000× Skewed Value Channels | **Value-axis INT8: `0.659%`** vs Key-axis INT8: `1.226%` (1.86× lower error) |
| Restore Kernel Latency (`n_ops = 1` / `n_ops = 8`) | **`92.7 µs`** (`92.7 µs/op`) / **`391.2 µs`** (`48.9 µs/op`) |
| Snapshot Kernel Latency (`n_ops = 1` / `n_ops = 8`) | **`172.9 µs`** (`172.9 µs/op`) / **`1,179.2 µs`** (`147.4 µs/op`) |

---

## 5. End-to-End Accuracy Verification (Live 2-Card Qwen4-35B-A3B)

| Evaluation Suite | Result (Baseline FP32 vs StateTier INT8 Resting) |
| --- | --- |
| **Zero-Shot (8 prompts, no restore)** | **8/8 (100.0%) bit-exact text match**, `mean |ΔNLL| = 0.00000`, `max |ΔNLL| = 0.00000` |
| **Restore-Heavy Long Natural Text (6,370 tok prompt, 5,760 tok restored)** | **100% exact greedy token match**, `mean |ΔNLL| = 0.00565` |
| **Restore-Heavy Math / Reasoning (12 prompts, 99.6% prefix hit)** | **12/12 (100%)** identical correct numerical answers |

---

## 6. End-to-End Serving Benchmark Results (2× Ascend 910B4-1, TP=2, FULL_DECODE_ONLY)

All runs used identical hardware (`ASCEND_VISIBLE_DEVICES=4,5`), model (`/data2/Qwen4-35B-A3B`), memory budget (`--gpu-memory-utilization 0.90`, `20.41 GiB` KV cache/card), and `FULL_DECODE_ONLY` ACLGraph. Every single workload completed with **`0` failed requests** and **`0` preemptions**.

### 6.1 Core Serving Suite

| Workload | Requests | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiturn_g24xc4_s4608_t3` | 288 | 188.2 → **229.7** (**1.22×**) | 20,708 → **25,264** (**1.22×**) | 1,614.3 → **1,545.4** (1.04×) | 27,979.4 → **20,272.0** (**1.38× / -27.5%**) | 179.2 → **154.2** | 13.69 → **11.02** (**-19.5%**) | 71.6% → **77.1%** |
| `agent_n80xk4_c5760` | 320 | 150.9 → **183.7** (**1.22×**) | 14,034 → **17,084** (**1.22×**) | 833.4 → **605.5** (**1.38× / -27.3%**) | 21,342.9 → **20,284.1** (1.05×) | 254.5 → **183.5** | 16.93 → **12.24** (**-27.7%**) | 73.4% → 73.4% |
| `noreuse_n64_p1024_g128` | 64 | 540.0 → **545.4** (**1.01×**) | 4,860 → **4,908** (**1.01×**) | 5,273.2 → **4,971.5** (**1.06× / -5.7%**) | 9,088.4 → 9,192.6 (0.99×) | 75.6 → **73.5** | 14.87 → **14.70** | 0.0% → 0.0% |

> **Why `agent_n80xk4_c5760` gains 1.22× even at identical 73.4% hit rate**: Running active requests with 1 exact FP32 slot instead of 2 frees `3` pool blocks per active request (`+11.8%` KV token capacity at boot), eliminating scheduling backpressure and cutting decode TPOT P50 from `254.5 ms` to `183.5 ms` (`-27.9%`).
> **Zero-reuse overhead**: On `noreuse_n64_p1024_g128` (0% prefix hit), StateTier achieves `1.01×` throughput (`-5.7%` TTFT P50), confirming negligible snapshot overhead.

### 6.2 Isolated Cold-Cache Pressure Suite

Each workload begins after an explicit `POST /reset_prefix_cache` (HTTP 200, verified zero block leaks across all 5 resets) to isolate cache-capacity behavior under heavy prefix working sets:

| Workload | Requests | Out tok/s (B → ST) | Tot tok/s (B → ST) | TTFT P50 ms (B → ST) | TTFT P95 ms (B → ST) | TPOT P50 ms (B → ST) | E2E P50 s (B → ST) | Hit% (B → ST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_n280xk3_c2304` | 840 | 104.8 → **157.8** (**1.50×**) | 8,072 → **12,146** (**1.50×**) | 1,674.5 → **848.8** (**1.97× / -49.3%**) | 2,773.8 → **2,229.2** (**1.24× / -19.6%**) | 409.8 → **271.9** | 14.51 → **9.27** (**-36.1%**) | 0.0% → **63.2%** |
| `agent_n240xk3_c3456` | 720 | 76.9 → **132.4** (**1.72×**) | 8,686 → **14,956** (**1.72×**) | 7,042.9 → **1,153.1** (**6.11× / -83.6%**) | 7,209.7 → **5,319.0** (**1.36× / -26.2%**) | 413.6 → **287.8** | 19.88 → **9.80** (**2.03× / -50.7%**) | 0.0% → **64.3%** |
| `multiturn_g70xc4_s2304_t3` | 840 | 85.9 → **107.4** (**1.25×**) | 12,539 → **15,678** (**1.25×**) | 4,555.8 → **1,641.2** (**2.78× / -64.0%**) | 15,003.1 → **6,059.3** (**2.48× / -59.6%**) | 376.8 → 403.7 | 15.85 → **14.19** (**-10.5%**) | 33.0% → **66.9%** |
| `zipf_hot80x4_cold240_c3456` | 560 | 89.1 → **119.1** (**1.34×**) | 10,073 → **13,456** (**1.34×**) | 4,631.2 → **3,755.9** (**1.23× / -18.9%**) | 9,234.1 → **7,388.4** (**1.25× / -20.0%**) | 415.5 → **301.1** | 17.67 → **13.32** (**-24.6%**) | 41.3% → 41.3% |

> **Capacity-wall breakthrough**: In `agent_n280xk3_c2304` (280 unique contexts × 2,304 shared tokens) and `agent_n240xk3_c3456` (240 unique contexts × 3,456 shared tokens), baseline FP32 checkpoints (`3` pool blocks/ckpt) exceed the working-set threshold and thrash completely (**`0.0%` hit rate**). StateTier's 4:1 packed slabs (`0.75` pool blocks/ckpt) fit the entire working set in HBM, achieving the **exact theoretical hit-rate ceiling** (`(2/3) × 2304 / 2432 = 63.16%` and `(2/3) × 3456 / 3584 = 64.29%`) with up to **`1.72×` throughput** and **`6.11×` TTFT P50 speedup**.

---

## 7. Reproduction Guide

### 7.1 Unit Test (CPU + Ascend NPU Kernels)

```bash
docker run --rm --net=host --ipc=host --runtime ascend \
  -e ASCEND_VISIBLE_DEVICES=4 \
  -v "$(pwd):/vllm-workspace/vllm-ascend" \
  quay.io/ascend/vllm-ascend:nightly-main \
  python3 /vllm-workspace/vllm-ascend/tests/ut/ops/test_statetier.py
```

### 7.2 Launch 2-Card Qwen4-35B-A3B Server (Unmodified Upstream vLLM)

```bash
# 1. Baseline (FP32 align mode)
STATETIER=0 NAME=qwen4-st-base DEVICES=4,5 SRC=/data2/Qwen4-35B-A3B \
  bash tools/statetier/run_qwen4.sh

# 2. StateTier (Run Exact FP32, Rest Compressed 4:1 INT8)
STATETIER=1 NAME=qwen4-st-opt DEVICES=4,5 SRC=/data2/Qwen4-35B-A3B \
  bash tools/statetier/run_qwen4.sh
```

### 7.3 Run Core & Pressure A/B Suites

```bash
# Core suite (accuracy + multiturn + agent + noreuse)
python3 tools/statetier/bench_statetier.py --tag baseline --out results_baseline.json
python3 tools/statetier/bench_statetier.py --tag statetier --out results_statetier.json
python3 tools/statetier/compare_results.py results_baseline.json results_statetier.json

# Isolated cold-cache pressure suite
python3 tools/statetier/run_pressure.py --tag baseline --out results_baseline_pressure.json
python3 tools/statetier/run_pressure.py --tag statetier --out results_statetier_pressure_isolated.json
python3 tools/statetier/compare_results.py results_baseline_pressure.json results_statetier_pressure_isolated.json
```
