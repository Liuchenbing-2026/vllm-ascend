/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "kernel_operator.h"
#include "types.h"

template <typename scalar_t>
class BGMVFusedShrinkExpand {
public:
    using X_T = scalar_t;
    using W_T = scalar_t;
    using Y_T = scalar_t;

    static constexpr uint32_t LORA_RANK_8 = 8;
    static constexpr uint32_t LORA_RANK_16 = 16;
    static constexpr uint32_t LORA_RANK_32 = 32;
    static constexpr uint32_t LORA_RANK_64 = 64;
    static constexpr uint32_t MAX_LORA_RANK = LORA_RANK_64;
    static constexpr int32_t BUFFER_NUM = 2;

    static constexpr int32_t NUM_BYTES_PER_REPEAT = 256;
    static constexpr int32_t NUM_BLOCKS_PER_REPEAT = 8;
    static constexpr int32_t NUM_ELEMENTS_PER_REPEAT = NUM_BYTES_PER_REPEAT / sizeof(float);
    static constexpr int32_t MASK_COUNT = NUM_BYTES_PER_REPEAT / sizeof(float);

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    // Compact UB tiles (~76 KB total) for Atlas 300I DUO.
    static constexpr uint32_t SHRINK_TILE_K = 2048;
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 4096;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 2048;
#else
    // Total static UB footprint on Atlas A2/A3/A5:
    //   inQueueX_      : 1 * 8192 * 2B =  16.00 KB (single-tile K <= 8192, e.g. DS-V4.1 7168)
    //   inQueueW_      : 2 * 8192 * 2B =  32.00 KB (double-buffered Wa & Wb)
    //   inQueueY_      : 2 * 4096 * 2B =  16.00 KB (double-buffered Yin)
    //   outQueueY_     : 2 * 4096 * 2B =  16.00 KB (double-buffered Yout)
    //   tmpBufferW_    :     8192 * 4B =  32.00 KB (reused across Shrink/Expand)
    //   inBufferY_     :     8192 * 4B =  32.00 KB (xFp32 in Shrink, yInFp32 in Expand)
    //   tmpBufferY_    :     4096 * 4B =  16.00 KB (ReduceSum work in Shrink, yLocal in Expand)
    //   dupBufferX_    :       64 * 4B =   0.25 KB (UB-resident broadcast shrink)
    //   shrinkBuf_     :  64 *  8 * 4B =   2.00 KB (32B-aligned per-rank slots)
    //   tileAccBuf_    :  64 *  8 * 4B =   2.00 KB (multi-tile K > 8192 accumulator)
    //   TOTAL          :               = 164.25 KB (27.75 KB below 192 KB UB)
    static constexpr uint32_t SHRINK_TILE_K = 8192;
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 8192;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 4096;
#endif
    static constexpr uint32_t IN_BUFFER_Y_ELEMENTS =
        SHRINK_TILE_K > static_cast<uint32_t>(Y_OUT_TILE_NUM_ELEMENTS)
            ? SHRINK_TILE_K
            : static_cast<uint32_t>(Y_OUT_TILE_NUM_ELEMENTS);
    static_assert(SHRINK_TILE_K <= static_cast<uint32_t>(W_IN_TILE_NUM_ELEMENTS),
                  "SHRINK_TILE_K must fit inside inQueueW_ and tmpBufferW_");

    static constexpr uint32_t SHRINK_SLOT_STRIDE = 8;  // 32-byte aligned per-rank fp32 slot
    static constexpr int32_t BLOCK_REDUCE_NUM_REPEATS = W_IN_TILE_NUM_ELEMENTS / NUM_ELEMENTS_PER_REPEAT;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_16 =
        (BLOCK_REDUCE_NUM_REPEATS * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1) / NUM_ELEMENTS_PER_REPEAT;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_32 = (PAIR_REDUCE_NUM_REPEATS_16 + 1) / 2;

public:
    __aicore__ inline BGMVFusedShrinkExpand(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* x, __gm__ void* weightA, __gm__ void* weightB,
                                __gm__ void* indicesA, __gm__ void* indicesB, uint32_t indicesSize,
                                __gm__ void* yIn, __gm__ void* yOut, __gm__ void* routedWeights,
                                uint32_t batchSize, uint32_t activeBlocks, uint32_t inputHiddenDim,
                                uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t weightBStrideRows,
                                uint32_t sliceOffset, uint32_t outputFullDim,
                                float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)
    {
        batchSize_ = batchSize;
        activeBlocks_ = activeBlocks;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        outputHiddenDim_ = outputHiddenDim;
        sliceOffset_ = sliceOffset;
        outputFullDim_ = outputFullDim;
        scale_ = scale;
        addInputs_ = (addInputsFlag != 0);
        hasRoutedWeights_ = (hasRoutedWeightsFlag != 0);

        singleLoRAWeightALen_ = static_cast<uint64_t>(inputHiddenDim_) * maxLoRARank_;
        singleLoRAWeightBLen_ = static_cast<uint64_t>(weightBStrideRows) * maxLoRARank_;

        xGm_.SetGlobalBuffer((__gm__ X_T*)x);
        wAGm_.SetGlobalBuffer((__gm__ W_T*)weightA);
        wBGm_.SetGlobalBuffer((__gm__ W_T*)weightB);
        yInGm_.SetGlobalBuffer((__gm__ Y_T*)yIn);
        yOutGm_.SetGlobalBuffer((__gm__ Y_T*)yOut);
        indicesAGm_.SetGlobalBuffer((__gm__ int64_t*)indicesA, indicesSize);
        indicesBGm_.SetGlobalBuffer((__gm__ int64_t*)indicesB, indicesSize);
        if (hasRoutedWeights_) {
            routedWeightsGm_.SetGlobalBuffer((__gm__ float*)routedWeights, batchSize_);
        }

        pipe_->InitBuffer(inQueueX_, 1, SHRINK_TILE_K * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, BUFFER_NUM, W_IN_TILE_NUM_ELEMENTS * sizeof(W_T));
        pipe_->InitBuffer(inQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));
        pipe_->InitBuffer(outQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));

        pipe_->InitBuffer(tmpBufferW_, W_IN_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(inBufferY_, IN_BUFFER_Y_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(tmpBufferY_, Y_OUT_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(dupBufferX_, NUM_ELEMENTS_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(shrinkBuf_, MAX_LORA_RANK * SHRINK_SLOT_STRIDE * sizeof(float));
        pipe_->InitBuffer(tileAccBuf_, MAX_LORA_RANK * SHRINK_SLOT_STRIDE * sizeof(float));

        numOutputElementsPerInputTile_ = BLOCK_REDUCE_NUM_REPEATS * (NUM_ELEMENTS_PER_REPEAT / maxLoRARank_);
        numStreamInPerOutputTile_ = Y_OUT_TILE_NUM_ELEMENTS / numOutputElementsPerInputTile_;
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = AscendC::GetBlockIdx();
        if (coreIdx >= activeBlocks_) {
            return;
        }
        uint32_t baseTokens = batchSize_ / activeBlocks_;
        uint32_t remTokens = batchSize_ % activeBlocks_;
        uint32_t startIdx = coreIdx * baseTokens + (coreIdx < remTokens ? coreIdx : remTokens);
        uint32_t endIdx = startIdx + baseTokens + (coreIdx < remTokens ? 1 : 0);

        for (uint32_t idx = startIdx; idx < endIdx; ++idx) {
            int64_t idxA = indicesAGm_.GetValue(idx);
            int64_t idxB = indicesBGm_.GetValue(idx);
            if (idxA < 0 || idxB < 0) {
                continue;
            }
            reqLoRAWeightAOffset_ = static_cast<uint64_t>(idxA) * singleLoRAWeightALen_;
            reqLoRAWeightBOffset_ = static_cast<uint64_t>(idxB) * singleLoRAWeightBLen_;
            yOffset_ = static_cast<uint64_t>(outputFullDim_) * idx + sliceOffset_;

            ComputeShrinkAndBroadcast(idx);
            ComputeExpandToken();
        }
    }

private:
    __aicore__ inline void CopyInX(uint32_t idx, uint32_t colOffset, uint32_t numElements)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        DataCopy(xLocal, xGm_[static_cast<uint64_t>(inputHiddenDim_) * idx + colOffset], numElements);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInWa(uint32_t rowIdx, uint32_t colOffset, uint32_t numElements)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = reqLoRAWeightAOffset_ + static_cast<uint64_t>(rowIdx) * inputHiddenDim_ + colOffset;
        DataCopy(wLocal, wAGm_[offset], numElements);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInWb(int32_t tileIdx, int32_t numElements = W_IN_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = reqLoRAWeightBOffset_ + static_cast<uint64_t>(tileIdx) * W_IN_TILE_NUM_ELEMENTS;
        DataCopy(wLocal, wBGm_[offset], numElements);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.AllocTensor<Y_T>();
        DataCopy(yInLocal, yInGm_[yOffset_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS], numElements);
        inQueueY_.EnQue(yInLocal);
    }

    __aicore__ inline void CopyOutY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        DataCopy(yOutGm_[yOffset_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS], yOutLocal, numElements);
        outQueueY_.FreeTensor(yOutLocal);
    }

    __aicore__ inline void ComputeShrinkAndBroadcast(uint32_t idx)
    {
        AscendC::LocalTensor<float> xFp32 = inBufferY_.Get<float>();
        AscendC::LocalTensor<float> wFp32 = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> shrinkLocal = shrinkBuf_.Get<float>();
        AscendC::LocalTensor<float> tileAccLocal = tileAccBuf_.Get<float>();
        // tmpBufferY_ (Y_OUT_TILE_NUM_ELEMENTS >= SHRINK_TILE_K floats) is idle during Shrink,
        // giving ReduceSum a full-length disjoint workspace without adding UB footprint.
        AscendC::LocalTensor<float> reduceWork = tmpBufferY_.Get<float>();
        if (inputHiddenDim_ > SHRINK_TILE_K) {
            uint32_t slotElems = maxLoRARank_ * SHRINK_SLOT_STRIDE;
            AscendC::Duplicate<float>(shrinkLocal, 0.0f, slotElems);
            AscendC::Duplicate<float>(tileAccLocal, 0.0f, slotElems);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Outer loop over K tiles reads x[idx] from GM exactly once regardless of rank,
        // while double-buffering Wa across rank rows with zero V->S stalls inside the loop.
        for (uint32_t colOffset = 0; colOffset < inputHiddenDim_; colOffset += SHRINK_TILE_K) {
            uint32_t curLen = inputHiddenDim_ - colOffset;
            if (curLen > SHRINK_TILE_K) {
                curLen = SHRINK_TILE_K;
            }
            bool isFirstTile = (colOffset == 0);

            CopyInX(idx, colOffset, curLen);
            CopyInWa(0, colOffset, curLen);

            AscendC::LocalTensor<X_T> xLocal = inQueueX_.DeQue<X_T>();
            Cast(xFp32, xLocal, AscendC::RoundMode::CAST_NONE, curLen);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueX_.FreeTensor(xLocal);

            for (uint32_t r = 0; r < maxLoRARank_; ++r) {
                if (r + 1 < maxLoRARank_) {
                    CopyInWa(r + 1, colOffset, curLen);
                }
                AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
                Cast(wFp32, wLocal, AscendC::RoundMode::CAST_NONE, curLen);
                AscendC::PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(wLocal);

                Mul(wFp32, xFp32, wFp32, curLen);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<float> dstSlot =
                    isFirstTile ? shrinkLocal[r * SHRINK_SLOT_STRIDE] : tileAccLocal[r * SHRINK_SLOT_STRIDE];
                ReduceSum<float>(dstSlot, wFp32, reduceWork, curLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!isFirstTile) {
                Add(shrinkLocal, shrinkLocal, tileAccLocal, maxLoRARank_ * SHRINK_SLOT_STRIDE);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // Order all vector writes to shrinkLocal before scalar reads.
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();

        float effScale = scale_;
        if (hasRoutedWeights_) {
            effScale *= routedWeightsGm_.GetValue(idx);
        }

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        for (uint32_t j = 0; j < maxLoRARank_; ++j) {
            xScalar_[j] = shrinkLocal.GetValue(j * SHRINK_SLOT_STRIDE) * effScale;
        }
#else
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();
        for (uint32_t j = 0; j < maxLoRARank_; ++j) {
            float val = shrinkLocal.GetValue(j * SHRINK_SLOT_STRIDE) * effScale;
            for (uint32_t i = j; i < NUM_ELEMENTS_PER_REPEAT; i += maxLoRARank_) {
                xDup.SetValue(i, val);
            }
        }
        // Order scalar writes to dupBufferX_ before vector Mul in Expand.
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#endif
    }

    __aicore__ inline void ComputeExpandToken()
    {
        int32_t numStreamOut = static_cast<int32_t>(outputHiddenDim_) / Y_OUT_TILE_NUM_ELEMENTS;
        for (int32_t i = 0; i < numStreamOut; ++i) {
            if (addInputs_) {
                CopyInY(i);
            }
            int32_t baseTile = i * static_cast<int32_t>(numStreamInPerOutputTile_);
            CopyInWb(baseTile);
            for (int32_t j = 0; j < static_cast<int32_t>(numStreamInPerOutputTile_); ++j) {
                if (j + 1 < static_cast<int32_t>(numStreamInPerOutputTile_)) {
                    CopyInWb(baseTile + j + 1);
                }
                ComputeExpandTile(j * static_cast<int32_t>(numOutputElementsPerInputTile_));
            }
            FinalizeOutputTile(Y_OUT_TILE_NUM_ELEMENTS);
            CopyOutY(i);
        }
        ComputeExpandLastIteration(numStreamOut);
    }

    __aicore__ inline void ComputeExpandLastIteration(int32_t numStreamOut)
    {
        int32_t remainingY = static_cast<int32_t>(outputHiddenDim_) % Y_OUT_TILE_NUM_ELEMENTS;
        if (remainingY == 0) {
            return;
        }
        int32_t remainingW = remainingY * static_cast<int32_t>(maxLoRARank_);
        int32_t numCompleteWTiles = remainingW / W_IN_TILE_NUM_ELEMENTS;
        int32_t remainingWForLastRepeat = remainingW % W_IN_TILE_NUM_ELEMENTS;
        int32_t baseTile = numStreamOut * static_cast<int32_t>(numStreamInPerOutputTile_);

        if (addInputs_) {
            CopyInY(numStreamOut, remainingY);
        }

        if (numCompleteWTiles > 0) {
            CopyInWb(baseTile);
            for (int32_t t = 0; t < numCompleteWTiles; ++t) {
                if (t + 1 < numCompleteWTiles) {
                    CopyInWb(baseTile + t + 1);
                } else if (remainingWForLastRepeat != 0) {
                    CopyInWb(baseTile + numCompleteWTiles, remainingWForLastRepeat);
                }
                ComputeExpandTile(t * static_cast<int32_t>(numOutputElementsPerInputTile_));
            }
        } else if (remainingWForLastRepeat != 0) {
            CopyInWb(baseTile, remainingWForLastRepeat);
        }

        if (remainingWForLastRepeat != 0) {
            int32_t lastRepeatCount = remainingWForLastRepeat / NUM_ELEMENTS_PER_REPEAT;
            int32_t pairReduceRepeat16 =
                (lastRepeatCount * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1) / NUM_ELEMENTS_PER_REPEAT;
            int32_t pairReduceRepeat32 = (pairReduceRepeat16 + 1) / 2;
            int32_t lastComputeOutputOffset = numCompleteWTiles * static_cast<int32_t>(numOutputElementsPerInputTile_);
            ComputeExpandTile(lastComputeOutputOffset, lastRepeatCount, pairReduceRepeat16, pairReduceRepeat32);
        }

        FinalizeOutputTile(remainingY);
        CopyOutY(numStreamOut, remainingY);
    }

    __aicore__ inline void ComputeExpandTile(int32_t progress,
                                             int32_t blockReduceRepeatCount = BLOCK_REDUCE_NUM_REPEATS,
                                             int32_t pairReduceRepeat16 = PAIR_REDUCE_NUM_REPEATS_16,
                                             int32_t pairReduceRepeat32 = PAIR_REDUCE_NUM_REPEATS_32)
    {
        AscendC::LocalTensor<float> yLocal = tmpBufferY_.Get<float>();
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
        AscendC::LocalTensor<float> wTmpTensor = tmpBufferW_.Get<float>();

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        int32_t tileElements = blockReduceRepeatCount * NUM_ELEMENTS_PER_REPEAT;
        int32_t rank = static_cast<int32_t>(maxLoRARank_);
        int32_t groups = tileElements / rank;
        Cast(wTmpTensor, wLocal, AscendC::RoundMode::CAST_NONE, tileElements);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wLocal);
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
        for (int32_t g = 0; g < groups; ++g) {
            int32_t base = g * rank;
            float acc = 0.0f;
            for (int32_t r = 0; r < rank; ++r) {
                acc += xScalar_[r] * wTmpTensor.GetValue(base + r);
            }
            yLocal.SetValue(progress + g, acc);
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#else
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();

        Cast(wTmpTensor, wLocal, AscendC::RoundMode::CAST_NONE, MASK_COUNT, blockReduceRepeatCount, castParams_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wLocal);

        Mul(wTmpTensor, xDup, wTmpTensor, MASK_COUNT, blockReduceRepeatCount, dotProductParams_);
        AscendC::PipeBarrier<PIPE_V>();

        if (maxLoRARank_ == LORA_RANK_8) {
            BlockReduceSum(yLocal[progress], wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                           reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_16) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                           reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                          reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_32) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                           reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(wTmpTensor, wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                          reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            PairReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat32, MASK_COUNT,
                          reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                          reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (maxLoRARank_ == LORA_RANK_64) {
            BlockReduceSum(wTmpTensor, wTmpTensor, blockReduceRepeatCount, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                           reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
            BlockReduceSum(yLocal[progress], wTmpTensor, pairReduceRepeat16, MASK_COUNT,
                           reduceSumParams_.dstRepStride, reduceSumParams_.srcBlkStride,
                           reduceSumParams_.srcRepStride);
            AscendC::PipeBarrier<PIPE_V>();
        }
#endif
    }

    __aicore__ inline void FinalizeOutputTile(int32_t numElements)
    {
        AscendC::LocalTensor<float> yLocal = tmpBufferY_.Get<float>();
        if (addInputs_) {
            AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.DeQue<Y_T>();
            AscendC::LocalTensor<float> yInFp32 = inBufferY_.Get<float>();
            Cast(yInFp32, yInLocal, AscendC::RoundMode::CAST_NONE, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueY_.FreeTensor(yInLocal);

            Add(yLocal, yLocal, yInFp32, numElements);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.AllocTensor<Y_T>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        Cast(yOutLocal, yLocal, AscendC::RoundMode::CAST_NONE, numElements);
#else
        Cast(yOutLocal, yLocal, AscendC::RoundMode::CAST_RINT, numElements);
#endif
        AscendC::PipeBarrier<PIPE_V>();

        outQueueY_.EnQue<Y_T>(yOutLocal);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueW_, inQueueY_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBufferW_, inBufferY_, tmpBufferY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> dupBufferX_, shrinkBuf_, tileAccBuf_;

    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<W_T> wAGm_;
    AscendC::GlobalTensor<W_T> wBGm_;
    AscendC::GlobalTensor<Y_T> yInGm_;
    AscendC::GlobalTensor<Y_T> yOutGm_;
    AscendC::GlobalTensor<int64_t> indicesAGm_;
    AscendC::GlobalTensor<int64_t> indicesBGm_;
    AscendC::GlobalTensor<float> routedWeightsGm_;

    uint32_t batchSize_;
    uint32_t activeBlocks_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    uint32_t outputHiddenDim_;
    uint32_t sliceOffset_;
    uint32_t outputFullDim_;
    float scale_;
    bool addInputs_;
    bool hasRoutedWeights_;

    uint64_t singleLoRAWeightALen_;
    uint64_t singleLoRAWeightBLen_;
    uint64_t reqLoRAWeightAOffset_;
    uint64_t reqLoRAWeightBOffset_;
    uint64_t yOffset_;
    uint32_t numOutputElementsPerInputTile_;
    uint32_t numStreamInPerOutputTile_;

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    float xScalar_[MAX_LORA_RANK];
#endif

    AscendC::UnaryRepeatParams castParams_ = {1, 1, 8, 4};
    AscendC::UnaryRepeatParams reduceSumParams_ = {1, 1, 1, 8};
    AscendC::BinaryRepeatParams dotProductParams_ = {1, 1, 1, 8, 0, 8};
};

#define BGMV_FUSED_SHRINK_EXPAND_TYPE_DECLARE(TYPE)                                                                  \
    extern "C" __global__ __aicore__ void bgmv_fused_shrink_expand_##TYPE(                                           \
        __gm__ void* x, __gm__ void* weightA, __gm__ void* weightB,                                                  \
        __gm__ void* indicesA, __gm__ void* indicesB, uint32_t indicesSize,                                          \
        __gm__ void* yIn, __gm__ void* yOut, __gm__ void* routedWeights,                                             \
        uint32_t batchSize, uint32_t activeBlocks, uint32_t inputHiddenDim, uint32_t maxLoRARank,                    \
        uint32_t outputHiddenDim, uint32_t weightBStrideRows,                                                        \
        uint32_t sliceOffset, uint32_t outputFullDim,                                                                \
        float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)                                          \
    {                                                                                                                \
        AscendC::TPipe pipe;                                                                                         \
        BGMVFusedShrinkExpand<TYPE> op(&pipe);                                                                       \
        op.Init(x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,                      \
                batchSize, activeBlocks, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,            \
                sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);                             \
        op.Process();                                                                                                \
    }

BGMV_FUSED_SHRINK_EXPAND_TYPE_DECLARE(half)
#if defined(ASCEND_PLATFORM_310P)
    // Skip bf16 instantiation on Atlas 300I DUO.
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    BGMV_FUSED_SHRINK_EXPAND_TYPE_DECLARE(bfloat16_t)
#endif

namespace vllm_ascend {
extern void bgmv_fused_shrink_expand_impl(
    AscendType type, void* stream, void* x, void* weightA, void* weightB,
    void* indicesA, void* indicesB, uint32_t indicesSize,
    void* yIn, void* yOut, void* routedWeights,
    uint32_t batchSize, uint32_t aivNum, uint32_t inputHiddenDim, uint32_t maxLoRARank,
    uint32_t outputHiddenDim, uint32_t weightBStrideRows,
    uint32_t sliceOffset, uint32_t outputFullDim,
    float scale, bool addInputs, bool hasRoutedWeights)
{
    if (batchSize == 0 || aivNum == 0) {
        return;
    }
    uint32_t blockDim = batchSize < aivNum ? batchSize : aivNum;
    uint32_t addInputsFlag = addInputs ? 1U : 0U;
    uint32_t hasRoutedWeightsFlag = hasRoutedWeights ? 1U : 0U;
    if (type == AscendType::FP16) {
        bgmv_fused_shrink_expand_half<<<blockDim, nullptr, stream>>>(
            x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
    } else if (type == AscendType::BF16) {
#if defined(ASCEND_PLATFORM_310P)
        // Skip bf16 dispatch on Atlas 300I DUO.
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        bgmv_fused_shrink_expand_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
#endif
    }
}

}  // namespace vllm_ascend
