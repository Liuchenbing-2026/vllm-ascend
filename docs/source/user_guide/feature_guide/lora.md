# LoRA Adapters

This document describes how to enable and configure LoRA adapters for vLLM-Ascend serving, covering supported hardware, LoRA parameters, the single-slot fast path, and base and LoRA request examples. It applies to users deploying LoRA adapters on Atlas A2, Atlas A3, and Atlas A5.

## Feature Introduction

LoRA serves a frozen base model together with low-rank adapters. The client selects an adapter by setting `model` to the `name` registered in `--lora-modules`. The base weights stay loaded.

Argument semantics and adapter file layout follow the [vLLM LoRA guide](https://docs.vllm.ai/en/latest/features/lora/). In the launch command, `...` stands for the other flags of that deployment.

## Supported Hardware

LoRA on vLLM-Ascend is supported on Atlas 300I Duo, Atlas A2, Atlas A3, and Atlas A5.

LoRA applies to both dense models and mixture-of-experts (MoE) models. The base model stays frozen. Each request selects an adapter by the `name` registered at startup. The current MoE support status is as follows:

| MoE mode | Tensor parallel (AllGather) | Expert parallelism (AlltoAllV or AllGather) |
| --- | --- | --- |
| Non-quantized | Supported | Supported |
| W8A8 dynamic quantization | Supported | Supported |
| W4A8 dynamic quantization (per-channel) | Supported | Supported (AllGather in FULL graph mode, AlltoAllV in eager/piecewise mode) |

Other MoE quantization methods (including per-group W4A8 and weights with antiquant offsets), routed-expert MoE LoRA under data parallelism (`data_parallel_size > 1`), uneven expert parallelism (`global_num_experts % ep_size != 0`), or `--fully-sharded-loras` with MoE tensor parallelism (`tp_size > 1`), Fused MC2, and EPLB are not supported with LoRA (`data_parallel_size > 1`, uneven EP, and TP-sharded `--fully-sharded-loras` skip MoE expert wrapping so attention and shared-expert adapters can still run while rejecting expert adapter weights on load). On recent vLLM main, MoE DP LoRA additionally requires internal load balancing, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=0`, and `max_cpu_loras == max_loras`.

### LoRA with expert parallelism

With `--enable-lora` and `--enable-expert-parallel`, expert parallelism (EP) uses AlltoAllV for eager and piecewise execution. Batches that run in `FULL` mode automatically use AllGather to avoid a host wait during graph capture. For example, `FULL_DECODE_ONLY` keeps AlltoAllV for eager prefill and uses AllGather for captured decode.

For full-graph expert LoRA, use the following settings.

- Set `--expert-placement-strategy linear` and leave `additional_config.mix_placement` disabled. Choose an EP size that divides the number of routed experts evenly.
- Set the prefill context parallelism (PCP) size to 1 with `--prefill-context-parallel-size 1`.
- Disable MoE sequence parallelism by leaving `additional_config.enable_flashcomm1` unset. If your environment sets `VLLM_ASCEND_ENABLE_FLASHCOMM1`, unset it as well.
- Leave `--fully-sharded-loras` off.
- Set `--data-parallel-size 1`. With one data parallel (DP) rank, tensor parallel (TP) ranks share the same token rows and combine expert contributions with AllReduce.

For example, use `--tensor-parallel-size 2 --data-parallel-size 1 --enable-expert-parallel` for two EP ranks. Full-graph expert LoRA currently rejects multiple DP ranks because each rank knows only its own token-to-adapter mapping. Applying a local adapter slot to a remote token could select the wrong adapter.

## LoRA Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--enable-lora` | flag | off | Enables LoRA and loads the adapters given by `--lora-modules`. |
| `--lora-modules` | JSON | none | Registers an adapter. Fields are `name`, `path`, and `base_model_name`. A MoE adapter may also set `is_3d_lora_weight`. |
| `--max-loras` | int | 1 | Maximum number of adapters active in one batch. |
| `--max-lora-rank` | int | 16 | Upper bound on the adapter rank `r`. Upstream allows `{1, 8, 16, 32, 64, 128, 256, 320, 512}` (`>= 128` uses the Torch ops fallback on Ascend); Ascend's custom kernels and single-slot fast path are validated for `{8, 16, 32, 64}`. Must be `>= r`. |
| `--fully-sharded-loras` | flag | off | Shards the full LoRA computation across tensor-parallel ranks. By default only part of that computation is sharded. |

### --enable-lora

`--enable-lora` turns LoRA serving on. Adapters listed in `--lora-modules` are loaded only when this flag is set. Runtime load and unload also require it.

### --lora-modules

`name` is the value the client sends as `model`. `path` is the PEFT adapter directory, which contains `adapter_config.json` and the weight file. `base_model_name` records the base checkpoint the adapter was trained on. The client does not send `base_model_name`.

For a fused PEFT MoE adapter, set `is_3d_lora_weight` to `true`. In vLLM's 3D-to-2D mixed MoE loader (`_convert_3d_to_2d_moe_lora`), stacked expert adapters use `experts.base_layer` (gate/up) and `experts` (down) module keys. Per-expert 2D keys use `false`. Non-MoE models ignore this field. Layout rules are in the upstream [vLLM LoRA guide](https://docs.vllm.ai/en/latest/features/lora/).

### --max-loras and --max-lora-rank

`--max-lora-rank` accepts vLLM's allowed ranks `{1, 8, 16, 32, 64, 128, 256, 320, 512}` (must be at least `r` in `adapter_config.json`). Ranks `{8, 16, 32, 64}` are the validated hardware-accelerated range on Atlas A2, Atlas A3, and Atlas A5; ranks `>= 128` fall back to Torch ops. `--max-loras 1` keeps a single device slot. That is the setting used by the fast path in the next section.

### --fully-sharded-loras

Without this flag, tensor parallelism shards only part of the LoRA computation. `--fully-sharded-loras` shards the rest as well. Use it when the sequence is long, the rank is high, or the tensor-parallel size is large. It does not change the request `model` name. The checked launches in this page leave it off.

## Performance

**Single-slot fast path.** On Atlas A2 and Atlas A3 during graph capture, `--max-loras 1`, `--fully-sharded-loras` left off, contiguous BF16 inputs/outputs/weights, a rank in {8, 16, 32, 64}, and width/rank token thresholds (output width `< 5120`: `<= 128` tokens; `[5120, 8192)`: `<= 128` for rank 8 and `<= 64` for ranks 16/32/64; `>= 8192`: `<= 32` for ranks 8/16 and `<= 64` for ranks 32/64) select two Triton kernels. Shrink splits the long input dimension (split-K) so more compute units work on a small token count. Expand is fused: it reduces those partials, applies the adapter mask and scale, multiplies by B, and adds the delta into the base output in one launch. On Atlas A2 (and other non-Triton-SGMV SoCs), other single-slot non-fully-sharded packed linear shapes and narrow single-slot slices (`output_slice < max_lora_rank` when the single-slot mask is available) fall back to the masked matmul path; on Atlas A3, same-dtype unpadded single-slot packed linears (`add_inputs=True`, `output_slice >= rank`, with Triton available) that miss the specialized fast-path thresholds also fall back to masked matmul, while on Atlas A3/A5 mismatched dtypes, padded outputs, overwrite (`add_inputs=False`), narrow slices, multiple active adapters, `--fully-sharded-loras`, and unpacked linears route through the general Triton SGMV/BGMV backend (with Torch fallback for unsupported shapes/ranks), and Atlas A2 / other SoCs use Ascend custom ops (or Torch ops when `--max-lora-rank >= 128` or custom LoRA ops are unavailable).

**Fully sharded LoRA.** Add `--fully-sharded-loras` when partial sharding is the limiter. This path does not use the fused single-slot kernels above.

## Usage Example

### Qwen3.5-27B

```bash
vllm serve /path/to/Qwen3.5-27B \
    ... \
    --enable-lora \
    --max-loras 1 \
    --max-lora-rank 8 \
    --lora-modules '{"name": "mix-lora", "path": "/path/to/Qwen3.5-27B-lora", "base_model_name": "Qwen/Qwen3.5-27B"}'
```

To use the fully sharded path, add `--fully-sharded-loras` on the same command.

### DeepSeek-V4.1

This path enables language-model LoRA projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, router `gate`, `gate_up_proj`, `down_proj`, and shared experts) on DeepSeek-V4.1:

- HF text-backbone `.attn.`, `.ffn.`, `.w1.`, `.w2.`, and `.w3.` names map onto `self_attn`, `mlp`, `gate_proj`, `down_proj`, and `up_proj` under `language_model.`. Vision and aligner modules stay frozen.
- **MoE adapter formats**:
    - **2D per-expert keys (default)**: e.g. `model.layers.<L>.mlp.experts.<E>.{gate_proj,up_proj,down_proj}.lora_{A,B}.weight` or HF-spelled `model.layers.<L>.ffn.experts.<E>.{w1,w2,w3}.lora_{A,B}.weight`.
    - **3D fused expert keys**: requires `--enable-mixed-moe-lora-format` and `"is_3d_lora_weight": true` in `--lora-modules` (or the dynamic load request), using vLLM's `experts.base_layer` / `experts` 3D layout.
- **Graph capture & parallel mode**:
    - LoRA + EP uses AllGather during `FULL` graph execution (including captured decode under `FULL_DECODE_ONLY`) and AlltoAllV for eager and piecewise execution (MC2/Fused MC2 are unsupported).
    - Set `VLLM_USE_BREAKABLE_CUDAGRAPH=1` when running LoRA under `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
- **Quantization & constraints**:
    - W4A8 MoE LoRA requires per-channel weight scales without antiquant offsets or EPLB. On 8-way TP, W4A8 MoE checkpoints require `--enable-expert-parallel`.
    - Active `wo_a` adapters require `n_local_groups == 1`, no fine-grained o_proj TP, and `--fully-sharded-loras` disabled. Active `wo_b` adapters also require fine-grained o_proj TP disabled. Under unsupported topologies, Ascend skips wrapping `wo_a` (and `wo_b` under fine-grained o_proj TP) at startup so unaffected adapters can still start and serve while rejecting unsupported target weights on load with `NotImplementedError`.
    - Routed-expert MoE LoRA requires `data_parallel_size=1` (TP and evenly divisible TP + EP with `global_num_experts % ep_size == 0` are supported) and `--fully-sharded-loras` disabled with both `--enable-expert-parallel` (mutually exclusive upstream) and MoE TP > 1. Under `data_parallel_size > 1`, uneven EP (`global_num_experts % ep_size != 0`), or TP-sharded `--fully-sharded-loras`, Ascend skips wrapping `MoERunner` layers so attention and shared-expert adapters can run while rejecting routed-expert adapter weights on load with `NotImplementedError` (explicitly listing an unwrapped module in `--lora-target-modules` fails fast at startup with `ValueError`). For `data_parallel_size > 1` on recent vLLM main, also use internal load balancing, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=0`, and `max_cpu_loras == max_loras`.

Set `WEIGHTS_DIR` and `ADAPTER_ROOT` to compatible local artifacts before launching:

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve "${WEIGHTS_DIR}" \
    --served-model-name deepseek-lora \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --quantization ascend --enable-lora --max-loras 1 --max-lora-rank 8 \
    --lora-modules "adapter=${ADAPTER_ROOT}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_fused_mc2":0}'
```

For eager validation, replace `--compilation-config ...` with `--enforce-eager`.

### Request

The two calls differ only in `model`. A base request uses the served model name and runs the frozen base weights only. A LoRA request uses the `name` from `--lora-modules` and adds that adapter on top of the same base. `base_model_name` inside `--lora-modules` is not a request name.

Base:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3.5-27B",
        "messages": [
            {"role": "user", "content": "Introduce LoRA in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0
    }'
```

LoRA:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mix-lora",
        "messages": [
            {"role": "user", "content": "Introduce LoRA in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0
    }'
```

`Qwen3.5-27B` is the served base name from this example. If the launch sets `--served-model-name`, use that string instead. A successful call returns HTTP 200 and a non-empty `choices[0].message.content`.

## Dynamic LoRA

The server can load and unload adapters after startup. Start it with `--enable-lora`, and set:

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
```

Load an adapter. `lora_name` is the `model` value used by later requests. `lora_path` is the adapter directory.

```bash
curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
    -H "Content-Type: application/json" \
    -d '{"lora_name": "mix-lora", "lora_path": "/path/to/lora"}'
```

Unload that adapter:

```bash
curl -X POST http://127.0.0.1:8000/v1/unload_lora_adapter \
    -H "Content-Type: application/json" \
    -d '{"lora_name": "mix-lora"}'
```

A successful load returns `Success: LoRA adapter 'mix-lora' added successfully.` A successful unload returns `Success: LoRA adapter 'mix-lora' removed successfully.` After unload, requests with `"model": "mix-lora"` no longer select that adapter. The base model remains available.
