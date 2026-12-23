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
                                uint32_t batchSize, uint32_t activeBlocks, uint32_t nSplits,
                                uint32_t inputHiddenDim, uint32_t maxLoRARank,
                                uint32_t outputHiddenDim, uint32_t weightBStrideRows,
                                uint64_t numSlotsA, uint64_t numSlotsB,
                                uint32_t sliceOffset, uint32_t outputFullDim,
                                float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)
    {
        batchSize_ = batchSize;
        activeBlocks_ = activeBlocks;
        nSplits_ = nSplits > 0 ? nSplits : 1;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        outputHiddenDim_ = outputHiddenDim;
        numSlotsA_ = numSlotsA;
        numSlotsB_ = numSlotsB;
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
        if (nSplits_ > 1) {
            uint32_t idx = coreIdx / nSplits_;
            uint32_t splitIdx = coreIdx % nSplits_;
            if (idx >= batchSize_) {
                return;
            }
            uint32_t nBlocks16 = outputHiddenDim_ / 16;
            uint32_t baseB = nBlocks16 / nSplits_;
            uint32_t remB = nBlocks16 % nSplits_;
            uint32_t startB = splitIdx * baseB + (splitIdx < remB ? splitIdx : remB);
            uint32_t lenB = baseB + (splitIdx < remB ? 1 : 0);
            if (lenB == 0) {
                return;
            }
            int64_t idxA = indicesAGm_.GetValue(idx);
            int64_t idxB = indicesBGm_.GetValue(idx);
            if (idxA < 0 || idxB < 0 || static_cast<uint64_t>(idxA) >= numSlotsA_ ||
                static_cast<uint64_t>(idxB) >= numSlotsB_) {
                return;
            }
            reqLoRAWeightAOffset_ = static_cast<uint64_t>(idxA) * singleLoRAWeightALen_;
            reqLoRAWeightBOffset_ = static_cast<uint64_t>(idxB) * singleLoRAWeightBLen_;
            yOffset_ = static_cast<uint64_t>(outputFullDim_) * idx + sliceOffset_;

            ComputeShrinkAndBroadcast(idx);
            ComputeExpandRange(startB * 16, lenB * 16);
            return;
        }

        // Cyclic strided assignment distributes prefix-active EP AllGather rows
        // (e.g. first ~12.5% active on EP8, remaining 87.5% sentinel -1) evenly
        // across all AIV cores instead of concentrating them on cores 0..5.
        for (uint32_t idx = coreIdx; idx < batchSize_; idx += activeBlocks_) {
            int64_t idxA = indicesAGm_.GetValue(idx);
            int64_t idxB = indicesBGm_.GetValue(idx);
            if (idxA < 0 || idxB < 0 || static_cast<uint64_t>(idxA) >= numSlotsA_ ||
                static_cast<uint64_t>(idxB) >= numSlotsB_) {
                continue;
            }
            reqLoRAWeightAOffset_ = static_cast<uint64_t>(idxA) * singleLoRAWeightALen_;
            reqLoRAWeightBOffset_ = static_cast<uint64_t>(idxB) * singleLoRAWeightBLen_;
            yOffset_ = static_cast<uint64_t>(outputFullDim_) * idx + sliceOffset_;

            ComputeShrinkAndBroadcast(idx);
            ComputeExpandRange(0, outputHiddenDim_);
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
        uint64_t offset = expandWbBase_ + static_cast<uint64_t>(tileIdx) * W_IN_TILE_NUM_ELEMENTS;
        DataCopy(wLocal, wBGm_[offset], numElements);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.AllocTensor<Y_T>();
        DataCopy(yInLocal, yInGm_[expandYBase_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS],
                 numElements);
        inQueueY_.EnQue(yInLocal);
    }

    __aicore__ inline void CopyOutY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        DataCopy(yOutGm_[expandYBase_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS], yOutLocal,
                 numElements);
        outQueueY_.FreeTensor(yOutLocal);
    }

    __aicore__ inline void ComputeShrinkAndBroadcast(uint32_t idx)
    {
        AscendC::LocalTensor<float> xFp32 = inBufferY_.Get<float>();
        AscendC::LocalTensor<float> wFp32 = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> shrinkLocal = shrinkBuf_.Get<float>();
        AscendC::LocalTensor<float> tileAccLocal = tileAccBuf_.Get<float>();
        // tmpBufferY_ is idle during Shrink, giving ReduceSum a disjoint workspace.
        AscendC::LocalTensor<float> reduceWork = tmpBufferY_.Get<float>();
        if (inputHiddenDim_ > SHRINK_TILE_K) {
            uint32_t slotElems = maxLoRARank_ * SHRINK_SLOT_STRIDE;
            AscendC::Duplicate<float>(shrinkLocal, 0.0f, slotElems);
            AscendC::Duplicate<float>(tileAccLocal, 0.0f, slotElems);
            AscendC::PipeBarrier<PIPE_V>();
        }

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
                AscendC::ReduceSum<float>(dstSlot, wFp32, reduceWork, curLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!isFirstTile) {
                Add(shrinkLocal, shrinkLocal, tileAccLocal, maxLoRARank_ * SHRINK_SLOT_STRIDE);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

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
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#endif
    }

    __aicore__ inline void ComputeExpandRange(uint32_t nStart, uint32_t nLen)
    {
        expandWbBase_ = reqLoRAWeightBOffset_ + static_cast<uint64_t>(nStart) * maxLoRARank_;
        expandYBase_ = yOffset_ + nStart;
        int32_t numStreamOut = static_cast<int32_t>(nLen) / Y_OUT_TILE_NUM_ELEMENTS;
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
        ComputeExpandLastIteration(numStreamOut, nLen);
    }

    __aicore__ inline void ComputeExpandLastIteration(int32_t numStreamOut, uint32_t nLen)
    {
        int32_t remainingY = static_cast<int32_t>(nLen) % Y_OUT_TILE_NUM_ELEMENTS;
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
    uint32_t nSplits_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    uint32_t outputHiddenDim_;
    uint64_t numSlotsA_;
    uint64_t numSlotsB_;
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
    uint64_t expandWbBase_;
    uint64_t expandYBase_;
    uint32_t numOutputElementsPerInputTile_;
    uint32_t numStreamInPerOutputTile_;

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    float xScalar_[MAX_LORA_RANK];
#endif

    AscendC::UnaryRepeatParams castParams_ = {1, 1, 8, 4};
    AscendC::UnaryRepeatParams reduceSumParams_ = {1, 1, 1, 8};
    AscendC::BinaryRepeatParams dotProductParams_ = {1, 1, 1, 8, 0, 8};
};

// =============================================================================
// 2-Slice UB-Resident Fused BGMV Kernel (MoE w13 gate+up & Dense gate_up_proj)
// =============================================================================
// When sliceParallel == 0 (large/medium M, e.g. MoE w13 M=36..288):
//   Each core reads x[idx] from GM ONCE per K-tile into UB FP32, computes both
//   slice-0 and slice-1 shrink vectors in UB (2 * rank fp32 slots, 4 KB), then
//   expands slice 0 into y[sliceOffset : sliceOffset + sliceSize0] and slice 1
//   into y[sliceOffset + sliceSize0 : sliceOffset + sliceSize0 + sliceSize1].
// When sliceParallel == 1 (small M where 2 * batchSize <= aivNum, e.g. dense
//   shared_experts.gate_up_proj M=1..24):
//   Cores parallelize across (token, sliceId in {0, 1}, nSplit) so all AIV
//   cores stay busy with zero write conflicts.
// Total static UB on Atlas A2/A3/A5: 168.25 KB (23.75 KB below 192 KB UB).
template <typename scalar_t>
class BGMVFusedShrinkExpand2Slice {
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
    static constexpr uint32_t SHRINK_TILE_K = 2048;
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 4096;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 2048;
#else
    static constexpr uint32_t SHRINK_TILE_K = 8192;
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 8192;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 4096;
#endif
    static constexpr uint32_t IN_BUFFER_Y_ELEMENTS =
        SHRINK_TILE_K > static_cast<uint32_t>(Y_OUT_TILE_NUM_ELEMENTS)
            ? SHRINK_TILE_K
            : static_cast<uint32_t>(Y_OUT_TILE_NUM_ELEMENTS);
    static constexpr uint32_t SHRINK_SLOT_STRIDE = 8;
    static constexpr int32_t BLOCK_REDUCE_NUM_REPEATS = W_IN_TILE_NUM_ELEMENTS / NUM_ELEMENTS_PER_REPEAT;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_16 =
        (BLOCK_REDUCE_NUM_REPEATS * NUM_BLOCKS_PER_REPEAT + NUM_ELEMENTS_PER_REPEAT - 1) / NUM_ELEMENTS_PER_REPEAT;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_32 = (PAIR_REDUCE_NUM_REPEATS_16 + 1) / 2;

public:
    __aicore__ inline BGMVFusedShrinkExpand2Slice(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* x, __gm__ void* weightA0, __gm__ void* weightA1,
                                __gm__ void* weightB0, __gm__ void* weightB1,
                                __gm__ void* indicesA, __gm__ void* indicesB, uint32_t indicesSize,
                                __gm__ void* yIn, __gm__ void* yOut, __gm__ void* routedWeights,
                                uint32_t batchSize, uint32_t activeBlocks,
                                uint32_t sliceParallelFlag, uint32_t nSplitsPerSlice,
                                uint32_t inputHiddenDim, uint32_t maxLoRARank,
                                uint32_t sliceSize0, uint32_t sliceSize1,
                                uint64_t weightASlotStride0, uint64_t weightASlotStride1,
                                uint64_t weightBSlotStride0, uint64_t weightBSlotStride1,
                                uint64_t numSlotsA, uint64_t numSlotsB,
                                uint32_t sliceOffset, uint32_t outputFullDim,
                                float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)
    {
        batchSize_ = batchSize;
        activeBlocks_ = activeBlocks;
        sliceParallel_ = (sliceParallelFlag != 0);
        nSplitsPerSlice_ = nSplitsPerSlice > 0 ? nSplitsPerSlice : 1;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        sliceSize0_ = sliceSize0;
        sliceSize1_ = sliceSize1;
        weightASlotStride0_ = weightASlotStride0;
        weightASlotStride1_ = weightASlotStride1;
        weightBSlotStride0_ = weightBSlotStride0;
        weightBSlotStride1_ = weightBSlotStride1;
        numSlotsA_ = numSlotsA;
        numSlotsB_ = numSlotsB;
        sliceOffset_ = sliceOffset;
        outputFullDim_ = outputFullDim;
        scale_ = scale;
        addInputs_ = (addInputsFlag != 0);
        hasRoutedWeights_ = (hasRoutedWeightsFlag != 0);

        xGm_.SetGlobalBuffer((__gm__ X_T*)x);
        wA0Gm_.SetGlobalBuffer((__gm__ W_T*)weightA0);
        wA1Gm_.SetGlobalBuffer((__gm__ W_T*)weightA1);
        wB0Gm_.SetGlobalBuffer((__gm__ W_T*)weightB0);
        wB1Gm_.SetGlobalBuffer((__gm__ W_T*)weightB1);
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
        pipe_->InitBuffer(shrinkBuf_, 2 * MAX_LORA_RANK * SHRINK_SLOT_STRIDE * sizeof(float));
        pipe_->InitBuffer(tileAccBuf_, 2 * MAX_LORA_RANK * SHRINK_SLOT_STRIDE * sizeof(float));

        numOutputElementsPerInputTile_ = BLOCK_REDUCE_NUM_REPEATS * (NUM_ELEMENTS_PER_REPEAT / maxLoRARank_);
        numStreamInPerOutputTile_ = Y_OUT_TILE_NUM_ELEMENTS / numOutputElementsPerInputTile_;
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = AscendC::GetBlockIdx();
        if (coreIdx >= activeBlocks_) {
            return;
        }
        if (sliceParallel_) {
            uint32_t coresPerToken = 2 * nSplitsPerSlice_;
            uint32_t idx = coreIdx / coresPerToken;
            uint32_t rem = coreIdx % coresPerToken;
            uint32_t sliceId = rem / nSplitsPerSlice_;
            uint32_t splitIdx = rem % nSplitsPerSlice_;
            if (idx >= batchSize_) {
                return;
            }
            uint32_t sliceLen = (sliceId == 0) ? sliceSize0_ : sliceSize1_;
            uint32_t nBlocks16 = sliceLen / 16;
            uint32_t baseB = nBlocks16 / nSplitsPerSlice_;
            uint32_t remB = nBlocks16 % nSplitsPerSlice_;
            uint32_t startB = splitIdx * baseB + (splitIdx < remB ? splitIdx : remB);
            uint32_t lenB = baseB + (splitIdx < remB ? 1 : 0);
            if (lenB == 0) {
                return;
            }
            int64_t idxA = indicesAGm_.GetValue(idx);
            int64_t idxB = indicesBGm_.GetValue(idx);
            if (idxA < 0 || idxB < 0 || static_cast<uint64_t>(idxA) >= numSlotsA_ ||
                static_cast<uint64_t>(idxB) >= numSlotsB_) {
                return;
            }
            uint64_t wAOff = static_cast<uint64_t>(idxA) * (sliceId == 0 ? weightASlotStride0_ : weightASlotStride1_);
            uint64_t wBOff = static_cast<uint64_t>(idxB) * (sliceId == 0 ? weightBSlotStride0_ : weightBSlotStride1_);
            uint64_t yBase =
                static_cast<uint64_t>(outputFullDim_) * idx + sliceOffset_ + (sliceId == 0 ? 0 : sliceSize0_);

            ComputeShrinkSingleSlice(idx, sliceId, wAOff);
            float effScale = scale_;
            if (hasRoutedWeights_) {
                effScale *= routedWeightsGm_.GetValue(idx);
            }
            BroadcastShrinkSlots(0, effScale);
            ComputeExpandRange(sliceId, wBOff, yBase, startB * 16, lenB * 16);
            return;
        }

        // Cyclic strided assignment distributes prefix-active EP AllGather rows
        // (e.g. first ~12.5% active on EP8, remaining 87.5% sentinel -1) evenly
        // across all AIV cores instead of concentrating them on cores 0..5.
        for (uint32_t idx = coreIdx; idx < batchSize_; idx += activeBlocks_) {
            int64_t idxA = indicesAGm_.GetValue(idx);
            int64_t idxB = indicesBGm_.GetValue(idx);
            if (idxA < 0 || idxB < 0 || static_cast<uint64_t>(idxA) >= numSlotsA_ ||
                static_cast<uint64_t>(idxB) >= numSlotsB_) {
                continue;
            }
            uint64_t wA0Off = static_cast<uint64_t>(idxA) * weightASlotStride0_;
            uint64_t wA1Off = static_cast<uint64_t>(idxA) * weightASlotStride1_;
            uint64_t wB0Off = static_cast<uint64_t>(idxB) * weightBSlotStride0_;
            uint64_t wB1Off = static_cast<uint64_t>(idxB) * weightBSlotStride1_;
            uint64_t yBase0 = static_cast<uint64_t>(outputFullDim_) * idx + sliceOffset_;
            uint64_t yBase1 = yBase0 + sliceSize0_;

            ComputeShrinkBothSlices(idx, wA0Off, wA1Off);

            float effScale = scale_;
            if (hasRoutedWeights_) {
                effScale *= routedWeightsGm_.GetValue(idx);
            }
            BroadcastShrinkSlots(0, effScale);
            ComputeExpandRange(0, wB0Off, yBase0, 0, sliceSize0_);

            // Ensure all vector reads of dupBufferX_ in slice 0 complete before scalar overwrite.
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
            BroadcastShrinkSlots(maxLoRARank_, effScale);
            ComputeExpandRange(1, wB1Off, yBase1, 0, sliceSize1_);
        }
    }

private:
    __aicore__ inline void CopyInX(uint32_t idx, uint32_t colOffset, uint32_t numElements)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        DataCopy(xLocal, xGm_[static_cast<uint64_t>(inputHiddenDim_) * idx + colOffset], numElements);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInWaSlice(uint32_t sliceId, uint64_t wAOff, uint32_t rowIdx, uint32_t colOffset,
                                         uint32_t numElements)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = wAOff + static_cast<uint64_t>(rowIdx) * inputHiddenDim_ + colOffset;
        if (sliceId == 0) {
            DataCopy(wLocal, wA0Gm_[offset], numElements);
        } else {
            DataCopy(wLocal, wA1Gm_[offset], numElements);
        }
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInWb(uint32_t sliceId, int32_t tileIdx, int32_t numElements = W_IN_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = expandWbBase_ + static_cast<uint64_t>(tileIdx) * W_IN_TILE_NUM_ELEMENTS;
        if (sliceId == 0) {
            DataCopy(wLocal, wB0Gm_[offset], numElements);
        } else {
            DataCopy(wLocal, wB1Gm_[offset], numElements);
        }
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yInLocal = inQueueY_.AllocTensor<Y_T>();
        DataCopy(yInLocal, yInGm_[expandYBase_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS],
                 numElements);
        inQueueY_.EnQue(yInLocal);
    }

    __aicore__ inline void CopyOutY(int32_t progress, int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        DataCopy(yOutGm_[expandYBase_ + static_cast<uint64_t>(progress) * Y_OUT_TILE_NUM_ELEMENTS], yOutLocal,
                 numElements);
        outQueueY_.FreeTensor(yOutLocal);
    }

    __aicore__ inline void BroadcastShrinkSlots(uint32_t slotBase, float effScale)
    {
        AscendC::LocalTensor<float> shrinkLocal = shrinkBuf_.Get<float>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        for (uint32_t j = 0; j < maxLoRARank_; ++j) {
            xScalar_[j] = shrinkLocal.GetValue((slotBase + j) * SHRINK_SLOT_STRIDE) * effScale;
        }
#else
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();
        for (uint32_t j = 0; j < maxLoRARank_; ++j) {
            float val = shrinkLocal.GetValue((slotBase + j) * SHRINK_SLOT_STRIDE) * effScale;
            for (uint32_t i = j; i < NUM_ELEMENTS_PER_REPEAT; i += maxLoRARank_) {
                xDup.SetValue(i, val);
            }
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#endif
    }

    __aicore__ inline void ComputeShrinkSingleSlice(uint32_t idx, uint32_t sliceId, uint64_t wAOff)
    {
        AscendC::LocalTensor<float> xFp32 = inBufferY_.Get<float>();
        AscendC::LocalTensor<float> wFp32 = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> shrinkLocal = shrinkBuf_.Get<float>();
        AscendC::LocalTensor<float> tileAccLocal = tileAccBuf_.Get<float>();
        AscendC::LocalTensor<float> reduceWork = tmpBufferY_.Get<float>();
        if (inputHiddenDim_ > SHRINK_TILE_K) {
            uint32_t slotElems = maxLoRARank_ * SHRINK_SLOT_STRIDE;
            AscendC::Duplicate<float>(shrinkLocal, 0.0f, slotElems);
            AscendC::Duplicate<float>(tileAccLocal, 0.0f, slotElems);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (uint32_t colOffset = 0; colOffset < inputHiddenDim_; colOffset += SHRINK_TILE_K) {
            uint32_t curLen = inputHiddenDim_ - colOffset;
            if (curLen > SHRINK_TILE_K) {
                curLen = SHRINK_TILE_K;
            }
            bool isFirstTile = (colOffset == 0);

            CopyInX(idx, colOffset, curLen);
            CopyInWaSlice(sliceId, wAOff, 0, colOffset, curLen);

            AscendC::LocalTensor<X_T> xLocal = inQueueX_.DeQue<X_T>();
            Cast(xFp32, xLocal, AscendC::RoundMode::CAST_NONE, curLen);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueX_.FreeTensor(xLocal);

            for (uint32_t r = 0; r < maxLoRARank_; ++r) {
                if (r + 1 < maxLoRARank_) {
                    CopyInWaSlice(sliceId, wAOff, r + 1, colOffset, curLen);
                }
                AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
                Cast(wFp32, wLocal, AscendC::RoundMode::CAST_NONE, curLen);
                AscendC::PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(wLocal);

                Mul(wFp32, xFp32, wFp32, curLen);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<float> dstSlot =
                    isFirstTile ? shrinkLocal[r * SHRINK_SLOT_STRIDE] : tileAccLocal[r * SHRINK_SLOT_STRIDE];
                AscendC::ReduceSum<float>(dstSlot, wFp32, reduceWork, curLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!isFirstTile) {
                Add(shrinkLocal, shrinkLocal, tileAccLocal, maxLoRARank_ * SHRINK_SLOT_STRIDE);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
    }

    __aicore__ inline void ComputeShrinkBothSlices(uint32_t idx, uint64_t wA0Off, uint64_t wA1Off)
    {
        AscendC::LocalTensor<float> xFp32 = inBufferY_.Get<float>();
        AscendC::LocalTensor<float> wFp32 = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> shrinkLocal = shrinkBuf_.Get<float>();
        AscendC::LocalTensor<float> tileAccLocal = tileAccBuf_.Get<float>();
        AscendC::LocalTensor<float> reduceWork = tmpBufferY_.Get<float>();
        uint32_t totalRank = 2 * maxLoRARank_;
        if (inputHiddenDim_ > SHRINK_TILE_K) {
            uint32_t slotElems = totalRank * SHRINK_SLOT_STRIDE;
            AscendC::Duplicate<float>(shrinkLocal, 0.0f, slotElems);
            AscendC::Duplicate<float>(tileAccLocal, 0.0f, slotElems);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Load x[idx] ONCE per K-tile and reuse across both slice-0 and slice-1 Wa rows.
        for (uint32_t colOffset = 0; colOffset < inputHiddenDim_; colOffset += SHRINK_TILE_K) {
            uint32_t curLen = inputHiddenDim_ - colOffset;
            if (curLen > SHRINK_TILE_K) {
                curLen = SHRINK_TILE_K;
            }
            bool isFirstTile = (colOffset == 0);

            CopyInX(idx, colOffset, curLen);
            CopyInWaSlice(0, wA0Off, 0, colOffset, curLen);

            AscendC::LocalTensor<X_T> xLocal = inQueueX_.DeQue<X_T>();
            Cast(xFp32, xLocal, AscendC::RoundMode::CAST_NONE, curLen);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueX_.FreeTensor(xLocal);

            for (uint32_t sr = 0; sr < totalRank; ++sr) {
                if (sr + 1 < totalRank) {
                    uint32_t nextSlice = (sr + 1) < maxLoRARank_ ? 0U : 1U;
                    uint32_t nextRow = (sr + 1) < maxLoRARank_ ? (sr + 1) : (sr + 1 - maxLoRARank_);
                    CopyInWaSlice(nextSlice, nextSlice == 0 ? wA0Off : wA1Off, nextRow, colOffset, curLen);
                }
                AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
                Cast(wFp32, wLocal, AscendC::RoundMode::CAST_NONE, curLen);
                AscendC::PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(wLocal);

                Mul(wFp32, xFp32, wFp32, curLen);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<float> dstSlot =
                    isFirstTile ? shrinkLocal[sr * SHRINK_SLOT_STRIDE] : tileAccLocal[sr * SHRINK_SLOT_STRIDE];
                AscendC::ReduceSum<float>(dstSlot, wFp32, reduceWork, curLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!isFirstTile) {
                Add(shrinkLocal, shrinkLocal, tileAccLocal, totalRank * SHRINK_SLOT_STRIDE);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
    }

    __aicore__ inline void ComputeExpandRange(uint32_t sliceId, uint64_t wBOff, uint64_t yBase,
                                              uint32_t nStart, uint32_t nLen)
    {
        expandWbBase_ = wBOff + static_cast<uint64_t>(nStart) * maxLoRARank_;
        expandYBase_ = yBase + nStart;
        int32_t numStreamOut = static_cast<int32_t>(nLen) / Y_OUT_TILE_NUM_ELEMENTS;
        for (int32_t i = 0; i < numStreamOut; ++i) {
            if (addInputs_) {
                CopyInY(i);
            }
            int32_t baseTile = i * static_cast<int32_t>(numStreamInPerOutputTile_);
            CopyInWb(sliceId, baseTile);
            for (int32_t j = 0; j < static_cast<int32_t>(numStreamInPerOutputTile_); ++j) {
                if (j + 1 < static_cast<int32_t>(numStreamInPerOutputTile_)) {
                    CopyInWb(sliceId, baseTile + j + 1);
                }
                ComputeExpandTile(j * static_cast<int32_t>(numOutputElementsPerInputTile_));
            }
            FinalizeOutputTile(Y_OUT_TILE_NUM_ELEMENTS);
            CopyOutY(i);
        }
        ComputeExpandLastIteration(sliceId, numStreamOut, nLen);
    }

    __aicore__ inline void ComputeExpandLastIteration(uint32_t sliceId, int32_t numStreamOut, uint32_t nLen)
    {
        int32_t remainingY = static_cast<int32_t>(nLen) % Y_OUT_TILE_NUM_ELEMENTS;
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
            CopyInWb(sliceId, baseTile);
            for (int32_t t = 0; t < numCompleteWTiles; ++t) {
                if (t + 1 < numCompleteWTiles) {
                    CopyInWb(sliceId, baseTile + t + 1);
                } else if (remainingWForLastRepeat != 0) {
                    CopyInWb(sliceId, baseTile + numCompleteWTiles, remainingWForLastRepeat);
                }
                ComputeExpandTile(t * static_cast<int32_t>(numOutputElementsPerInputTile_));
            }
        } else if (remainingWForLastRepeat != 0) {
            CopyInWb(sliceId, baseTile, remainingWForLastRepeat);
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
    AscendC::GlobalTensor<W_T> wA0Gm_;
    AscendC::GlobalTensor<W_T> wA1Gm_;
    AscendC::GlobalTensor<W_T> wB0Gm_;
    AscendC::GlobalTensor<W_T> wB1Gm_;
    AscendC::GlobalTensor<Y_T> yInGm_;
    AscendC::GlobalTensor<Y_T> yOutGm_;
    AscendC::GlobalTensor<int64_t> indicesAGm_;
    AscendC::GlobalTensor<int64_t> indicesBGm_;
    AscendC::GlobalTensor<float> routedWeightsGm_;

    uint32_t batchSize_;
    uint32_t activeBlocks_;
    bool sliceParallel_;
    uint32_t nSplitsPerSlice_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    uint32_t sliceSize0_;
    uint32_t sliceSize1_;
    uint64_t weightASlotStride0_;
    uint64_t weightASlotStride1_;
    uint64_t weightBSlotStride0_;
    uint64_t weightBSlotStride1_;
    uint64_t numSlotsA_;
    uint64_t numSlotsB_;
    uint32_t sliceOffset_;
    uint32_t outputFullDim_;
    float scale_;
    bool addInputs_;
    bool hasRoutedWeights_;

    uint64_t expandWbBase_;
    uint64_t expandYBase_;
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
        uint32_t batchSize, uint32_t activeBlocks, uint32_t nSplits,                                                 \
        uint32_t inputHiddenDim, uint32_t maxLoRARank,                                                               \
        uint32_t outputHiddenDim, uint32_t weightBStrideRows,                                                        \
        uint64_t numSlotsA, uint64_t numSlotsB,                                                                      \
        uint32_t sliceOffset, uint32_t outputFullDim,                                                                \
        float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)                                          \
    {                                                                                                                \
        AscendC::TPipe pipe;                                                                                         \
        BGMVFusedShrinkExpand<TYPE> op(&pipe);                                                                       \
        op.Init(x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,                      \
                batchSize, activeBlocks, nSplits, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,   \
                numSlotsA, numSlotsB,                                                                                \
                sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);                             \
        op.Process();                                                                                                \
    }                                                                                                                \
                                                                                                                     \
    extern "C" __global__ __aicore__ void bgmv_fused_shrink_expand_2slice_##TYPE(                                    \
        __gm__ void* x, __gm__ void* weightA0, __gm__ void* weightA1,                                                \
        __gm__ void* weightB0, __gm__ void* weightB1,                                                                \
        __gm__ void* indicesA, __gm__ void* indicesB, uint32_t indicesSize,                                          \
        __gm__ void* yIn, __gm__ void* yOut, __gm__ void* routedWeights,                                             \
        uint32_t batchSize, uint32_t activeBlocks, uint32_t sliceParallelFlag, uint32_t nSplitsPerSlice,             \
        uint32_t inputHiddenDim, uint32_t maxLoRARank, uint32_t sliceSize0, uint32_t sliceSize1,                     \
        uint64_t weightASlotStride0, uint64_t weightASlotStride1,                                                    \
        uint64_t weightBSlotStride0, uint64_t weightBSlotStride1,                                                    \
        uint64_t numSlotsA, uint64_t numSlotsB,                                                                      \
        uint32_t sliceOffset, uint32_t outputFullDim,                                                                \
        float scale, uint32_t addInputsFlag, uint32_t hasRoutedWeightsFlag)                                          \
    {                                                                                                                \
        AscendC::TPipe pipe;                                                                                         \
        BGMVFusedShrinkExpand2Slice<TYPE> op(&pipe);                                                                 \
        op.Init(x, weightA0, weightA1, weightB0, weightB1, indicesA, indicesB, indicesSize, yIn, yOut,               \
                routedWeights, batchSize, activeBlocks, sliceParallelFlag, nSplitsPerSlice,                          \
                inputHiddenDim, maxLoRARank, sliceSize0, sliceSize1,                                                 \
                weightASlotStride0, weightASlotStride1, weightBSlotStride0, weightBSlotStride1,                      \
                numSlotsA, numSlotsB,                                                                                \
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
    uint64_t numSlotsA, uint64_t numSlotsB,
    uint32_t sliceOffset, uint32_t outputFullDim,
    float scale, bool addInputs, bool hasRoutedWeights)
{
    if (batchSize == 0 || aivNum == 0 || numSlotsA == 0 || numSlotsB == 0) {
        return;
    }
    constexpr uint32_t kMinChunkN = 1024;
    uint32_t nSplits = 1;
    if (batchSize < aivNum && outputHiddenDim > kMinChunkN) {
        uint32_t maxByCores = aivNum / batchSize;
        uint32_t maxByN = (outputHiddenDim + kMinChunkN - 1) / kMinChunkN;
        nSplits = maxByCores < maxByN ? maxByCores : maxByN;
        if (nSplits < 1) {
            nSplits = 1;
        }
    }
    uint32_t blockDim = (nSplits > 1) ? (batchSize * nSplits) : (batchSize < aivNum ? batchSize : aivNum);
    uint32_t addInputsFlag = addInputs ? 1U : 0U;
    uint32_t hasRoutedWeightsFlag = hasRoutedWeights ? 1U : 0U;
    if (type == AscendType::FP16) {
        bgmv_fused_shrink_expand_half<<<blockDim, nullptr, stream>>>(
            x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, nSplits, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,
            numSlotsA, numSlotsB,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
    } else if (type == AscendType::BF16) {
#if defined(ASCEND_PLATFORM_310P)
        // Skip bf16 dispatch on Atlas 300I DUO.
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        bgmv_fused_shrink_expand_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weightA, weightB, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, nSplits, inputHiddenDim, maxLoRARank, outputHiddenDim, weightBStrideRows,
            numSlotsA, numSlotsB,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
#endif
    }
}

extern void bgmv_fused_shrink_expand_2slice_impl(
    AscendType type, void* stream, void* x,
    void* weightA0, void* weightA1, void* weightB0, void* weightB1,
    void* indicesA, void* indicesB, uint32_t indicesSize,
    void* yIn, void* yOut, void* routedWeights,
    uint32_t batchSize, uint32_t aivNum, uint32_t inputHiddenDim, uint32_t maxLoRARank,
    uint32_t sliceSize0, uint32_t sliceSize1,
    uint64_t weightASlotStride0, uint64_t weightASlotStride1,
    uint64_t weightBSlotStride0, uint64_t weightBSlotStride1,
    uint64_t numSlotsA, uint64_t numSlotsB,
    uint32_t sliceOffset, uint32_t outputFullDim,
    float scale, bool addInputs, bool hasRoutedWeights)
{
    if (batchSize == 0 || aivNum == 0 || numSlotsA == 0 || numSlotsB == 0) {
        return;
    }
    constexpr uint32_t kMinChunkN = 1024;
    uint32_t sliceParallelFlag = 0;
    uint32_t nSplitsPerSlice = 1;
    uint32_t blockDim = batchSize < aivNum ? batchSize : aivNum;
    if (batchSize * 2 <= aivNum) {
        sliceParallelFlag = 1;
        uint32_t maxSub = aivNum / (batchSize * 2);
        uint32_t maxSliceN = sliceSize0 > sliceSize1 ? sliceSize0 : sliceSize1;
        if (maxSub > 1 && maxSliceN > kMinChunkN) {
            uint32_t maxByN = (maxSliceN + kMinChunkN - 1) / kMinChunkN;
            nSplitsPerSlice = maxSub < maxByN ? maxSub : maxByN;
            if (nSplitsPerSlice < 1) {
                nSplitsPerSlice = 1;
            }
        }
        blockDim = batchSize * 2 * nSplitsPerSlice;
    }
    uint32_t addInputsFlag = addInputs ? 1U : 0U;
    uint32_t hasRoutedWeightsFlag = hasRoutedWeights ? 1U : 0U;
    if (type == AscendType::FP16) {
        bgmv_fused_shrink_expand_2slice_half<<<blockDim, nullptr, stream>>>(
            x, weightA0, weightA1, weightB0, weightB1, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, sliceParallelFlag, nSplitsPerSlice,
            inputHiddenDim, maxLoRARank, sliceSize0, sliceSize1,
            weightASlotStride0, weightASlotStride1, weightBSlotStride0, weightBSlotStride1,
            numSlotsA, numSlotsB,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
    } else if (type == AscendType::BF16) {
#if defined(ASCEND_PLATFORM_310P)
        // Skip bf16 dispatch on Atlas 300I DUO.
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        bgmv_fused_shrink_expand_2slice_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weightA0, weightA1, weightB0, weightB1, indicesA, indicesB, indicesSize, yIn, yOut, routedWeights,
            batchSize, blockDim, sliceParallelFlag, nSplitsPerSlice,
            inputHiddenDim, maxLoRARank, sliceSize0, sliceSize1,
            weightASlotStride0, weightASlotStride1, weightBSlotStride0, weightBSlotStride1,
            numSlotsA, numSlotsB,
            sliceOffset, outputFullDim, scale, addInputsFlag, hasRoutedWeightsFlag);
#endif
    }
}

}  // namespace vllm_ascend
