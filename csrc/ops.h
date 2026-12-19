/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <optional>
#include <torch/library.h>

#include <vector>
#include "kernels/types.h"
#include "torch_npu/csrc/aten/common/from_blob.h"

namespace vllm_ascend {
  extern void bgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y, 
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void bgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

    extern void bgmv_fused_shrink_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight_a,
        void *weight_b,
        void *indices_a,
        void *indices_b,
        uint32_t indices_size,
        void *y_in,
        void *y_out,
        void *routed_weights,
        uint32_t batch_size,
        uint32_t aiv_num,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t weight_b_stride_rows,
        uint64_t num_slots_a,
        uint64_t num_slots_b,
        uint32_t slice_offset,
        uint32_t output_full_dim,
        float scale,
        bool add_inputs,
        bool has_routed_weights);

    extern void bgmv_fused_shrink_expand_2slice_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight_a0,
        void *weight_a1,
        void *weight_b0,
        void *weight_b1,
        void *indices_a,
        void *indices_b,
        uint32_t indices_size,
        void *y_in,
        void *y_out,
        void *routed_weights,
        uint32_t batch_size,
        uint32_t aiv_num,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        uint32_t slice_size0,
        uint32_t slice_size1,
        uint64_t weight_a_slot_stride0,
        uint64_t weight_a_slot_stride1,
        uint64_t weight_b_slot_stride0,
        uint64_t weight_b_slot_stride1,
        uint64_t num_slots_a,
        uint64_t num_slots_b,
        uint32_t slice_offset,
        uint32_t output_full_dim,
        float scale,
        bool add_inputs,
        bool has_routed_weights);

    extern void sgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void sgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

}
