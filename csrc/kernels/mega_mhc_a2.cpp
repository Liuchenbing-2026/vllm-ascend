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
#include "kernel_operator_intf.h"

#if defined(ASCEND_PLATFORM_310P)
// BF16 vector instructions are unavailable on Atlas 310P.
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

using namespace AscendC;

namespace {
constexpr int32_t NUM_CORES = 40;
constexpr int32_t H = 4;
constexpr int32_t D = 5120;
constexpr int32_t DC = 128;
constexpr int32_t HC_MIX = 24;
constexpr int32_t MAX_M = 64;
constexpr int32_t WS_STRIDE = 32;
constexpr int32_t WS_Y_SS_STRIDE = 64;
constexpr int32_t TILE_M = 8;

__aicore__ inline void DoSigmoidVec(const LocalTensor<float>& dst,
                                    const LocalTensor<float>& src,
                                    const LocalTensor<float>& ones,
                                    int32_t count)
{
    Muls(dst, src, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(dst, dst, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(dst, ones, dst, count);
    PipeBarrier<PIPE_V>();
}

// Phase 1: optional HcPost + y_coll + partial HC dot products + partial y_ss / res_ss.
// Zero cross-core barrier: communicates with Phase 2 strictly through GM + stream ordering,
// eliminating hardware co-scheduling deadlocks when concurrent side streams hold AIV cores.
class MegaMhcA2P1Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR pre_mix, GM_ADDR post_mix, GM_ADDR comb_mix,
        GM_ADDR hc_fn_packed, GM_ADDR ws_partial, GM_ADDR ws_y_ss,
        GM_ADDR new_residual, GM_ADDR y_norm,
        int32_t M, int32_t do_hc_post, TPipe* pipe)
    {
        coreIdx_ = static_cast<int32_t>(GetBlockIdx());
        M_ = M;
        doHcPost_ = do_hc_post;
        col0_ = coreIdx_ * DC;
        pipe_ = pipe;

        xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        resGm_.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
        preMixGm_.SetGlobalBuffer((__gm__ float*)pre_mix);
        postMixGm_.SetGlobalBuffer((__gm__ float*)post_mix);
        combMixGm_.SetGlobalBuffer((__gm__ float*)comb_mix);
        wGm_.SetGlobalBuffer((__gm__ float*)hc_fn_packed);
        wsPartialGm_.SetGlobalBuffer((__gm__ float*)ws_partial);
        wsYSsGm_.SetGlobalBuffer((__gm__ float*)ws_y_ss);
        newResGm_.SetGlobalBuffer((__gm__ bfloat16_t*)new_residual);
        yNormGm_.SetGlobalBuffer((__gm__ bfloat16_t*)y_norm);

        pipe_->InitBuffer(wBuf_, H * HC_MIX * DC * sizeof(float));
        pipe_->InitBuffer(yCollBuf_, MAX_M * DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(preMixBuf_, MAX_M * H * sizeof(float));
        pipe_->InitBuffer(postMixBuf_, MAX_M * H * sizeof(float));
        pipe_->InitBuffer(combMixBuf_, MAX_M * H * H * sizeof(float));
        pipe_->InitBuffer(resBf16Buf_, TILE_M * H * DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(xBf16Buf_, TILE_M * DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(newResBf16Buf_, TILE_M * H * DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(resF32Buf_, H * DC * sizeof(float));
        pipe_->InitBuffer(resOutF32Buf_, H * DC * sizeof(float));
        pipe_->InitBuffer(xF32Buf_, DC * sizeof(float));
        pipe_->InitBuffer(yF32Buf_, DC * sizeof(float));
        pipe_->InitBuffer(tmpF32Buf_, H * DC * sizeof(float));
        pipe_->InitBuffer(dotTmpBuf_, HC_MIX * DC * sizeof(float));
        pipe_->InitBuffer(reduceOutBuf_, MAX_M * WS_STRIDE * sizeof(float));
        pipe_->InitBuffer(resSsTmpBuf_, MAX_M * 8 * sizeof(float));
        pipe_->InitBuffer(ySsTmpBuf_, MAX_M * 8 * sizeof(float));
        pipe_->InitBuffer(ySsLocalBuf_, MAX_M * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (M_ <= 0 || M_ > MAX_M || coreIdx_ >= NUM_CORES) {
            return;
        }
        LocalTensor<float> wUb = wBuf_.Get<float>();
        LocalTensor<bfloat16_t> yCollUb = yCollBuf_.Get<bfloat16_t>();
        LocalTensor<float> preMixUb = preMixBuf_.Get<float>();
        LocalTensor<float> postMixUb = postMixBuf_.Get<float>();
        LocalTensor<float> combMixUb = combMixBuf_.Get<float>();
        LocalTensor<bfloat16_t> resBf16Ub = resBf16Buf_.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> xBf16Ub = xBf16Buf_.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> newResBf16Ub = newResBf16Buf_.Get<bfloat16_t>();
        LocalTensor<float> resF32 = resF32Buf_.Get<float>();
        LocalTensor<float> resOutF32 = resOutF32Buf_.Get<float>();
        LocalTensor<float> xF32 = xF32Buf_.Get<float>();
        LocalTensor<float> yF32 = yF32Buf_.Get<float>();
        LocalTensor<float> tmpF32 = tmpF32Buf_.Get<float>();
        LocalTensor<float> dotTmp = dotTmpBuf_.Get<float>();
        LocalTensor<float> reduceOut = reduceOutBuf_.Get<float>();
        LocalTensor<float> resSsTmp = resSsTmpBuf_.Get<float>();
        LocalTensor<float> ySsTmp = ySsTmpBuf_.Get<float>();
        LocalTensor<float> ySsLocal = ySsLocalBuf_.Get<float>();

        DataCopy(wUb, wGm_[coreIdx_ * (H * HC_MIX * DC)], H * HC_MIX * DC);
        {
            DataCopyExtParams pPre{1, static_cast<uint32_t>(M_ * H * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(preMixUb, preMixGm_, pPre, pad);
            if (doHcPost_) {
                DataCopyPad(postMixUb, postMixGm_, pPre, pad);
                DataCopyExtParams pComb{1, static_cast<uint32_t>(M_ * H * H * sizeof(float)), 0, 0, 0};
                DataCopyPad(combMixUb, combMixGm_, pComb, pad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        BinaryRepeatParams gemvParams{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams foldParams{1, 1, 1, 16, 16, 16};

        for (int32_t m0 = 0; m0 < M_; m0 += TILE_M) {
            int32_t tileLen = M_ - m0;
            if (tileLen > TILE_M) tileLen = TILE_M;
            DataCopyParams cpRes;
            cpRes.blockCount = static_cast<uint16_t>(tileLen * H);
            cpRes.blockLen = (DC * sizeof(bfloat16_t)) / 32;
            cpRes.srcStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
            cpRes.dstStride = 0;
            DataCopy(resBf16Ub, resGm_[m0 * H * D + col0_], cpRes);
            if (doHcPost_) {
                DataCopyParams cpX;
                cpX.blockCount = static_cast<uint16_t>(tileLen);
                cpX.blockLen = (DC * sizeof(bfloat16_t)) / 32;
                cpX.srcStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
                cpX.dstStride = 0;
                DataCopy(xBf16Ub, xGm_[m0 * D + col0_], cpX);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (int32_t t = 0; t < tileLen; ++t) {
                int32_t m = m0 + t;
                Cast(resF32, resBf16Ub[t * H * DC], RoundMode::CAST_NONE, H * DC);
                if (doHcPost_) {
                    Cast(xF32, xBf16Ub[t * DC], RoundMode::CAST_NONE, DC);
                    PipeBarrier<PIPE_V>();
                    Muls(resOutF32[0 * DC], xF32, postMixUb.GetValue(m * H + 0), DC);
                    Muls(resOutF32[1 * DC], xF32, postMixUb.GetValue(m * H + 1), DC);
                    Muls(resOutF32[2 * DC], xF32, postMixUb.GetValue(m * H + 2), DC);
                    Muls(resOutF32[3 * DC], xF32, postMixUb.GetValue(m * H + 3), DC);
                    PipeBarrier<PIPE_V>();
                    for (int32_t k = 0; k < H; ++k) {
                        int32_t rk = k * DC;
                        int32_t ck = m * H * H + k * H;
                        Axpy(resOutF32[0 * DC], resF32[rk], combMixUb.GetValue(ck + 0), DC);
                        Axpy(resOutF32[1 * DC], resF32[rk], combMixUb.GetValue(ck + 1), DC);
                        Axpy(resOutF32[2 * DC], resF32[rk], combMixUb.GetValue(ck + 2), DC);
                        Axpy(resOutF32[3 * DC], resF32[rk], combMixUb.GetValue(ck + 3), DC);
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(newResBf16Ub[t * H * DC], resOutF32, RoundMode::CAST_RINT, H * DC);
                    PipeBarrier<PIPE_V>();
                    Cast(resF32, newResBf16Ub[t * H * DC], RoundMode::CAST_NONE, H * DC);
                }
                PipeBarrier<PIPE_V>();

                Muls(yF32, resF32[0 * DC], preMixUb.GetValue(m * H + 0), DC);
                Mul(tmpF32, resF32, resF32, H * DC);
                Mul(dotTmp[0], wUb[0], resF32[0], 64, HC_MIX, gemvParams);
                Mul(dotTmp[64], wUb[64], resF32[64], 64, HC_MIX, gemvParams);
                PipeBarrier<PIPE_V>();

                Axpy(yF32, resF32[1 * DC], preMixUb.GetValue(m * H + 1), DC);
                Add(tmpF32[0], tmpF32[0], tmpF32[256], 256);
                MulAddDst(dotTmp[0], wUb[1 * HC_MIX * DC], resF32[1 * DC], 64, HC_MIX, gemvParams);
                MulAddDst(dotTmp[64], wUb[1 * HC_MIX * DC + 64], resF32[1 * DC + 64], 64, HC_MIX, gemvParams);
                PipeBarrier<PIPE_V>();

                Axpy(yF32, resF32[2 * DC], preMixUb.GetValue(m * H + 2), DC);
                Add(tmpF32[0], tmpF32[0], tmpF32[128], 128);
                MulAddDst(dotTmp[0], wUb[2 * HC_MIX * DC], resF32[2 * DC], 64, HC_MIX, gemvParams);
                MulAddDst(dotTmp[64], wUb[2 * HC_MIX * DC + 64], resF32[2 * DC + 64], 64, HC_MIX, gemvParams);
                PipeBarrier<PIPE_V>();

                Axpy(yF32, resF32[3 * DC], preMixUb.GetValue(m * H + 3), DC);
                Add(tmpF32[0], tmpF32[0], tmpF32[64], 64);
                MulAddDst(dotTmp[0], wUb[3 * HC_MIX * DC], resF32[3 * DC], 64, HC_MIX, gemvParams);
                MulAddDst(dotTmp[64], wUb[3 * HC_MIX * DC + 64], resF32[3 * DC + 64], 64, HC_MIX, gemvParams);
                PipeBarrier<PIPE_V>();

                Cast(yCollUb[m * DC], yF32, RoundMode::CAST_RINT, DC);
                WholeReduceSum(resSsTmp[m * 8], tmpF32[0], 64, 1, 1, 1, 8);
                Add(dotTmp[0], dotTmp[0], dotTmp[64], 64, HC_MIX, foldParams);
                PipeBarrier<PIPE_V>();

                Cast(yF32, yCollUb[m * DC], RoundMode::CAST_NONE, DC);
                WholeReduceSum(reduceOut[m * WS_STRIDE], dotTmp[0], 64, HC_MIX, 1, 1, 16);
                PipeBarrier<PIPE_V>();

                Mul(yF32, yF32, yF32, DC);
                PipeBarrier<PIPE_V>();
                Add(yF32[0], yF32[0], yF32[64], 64);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(ySsTmp[m * 8], yF32[0], 64, 1, 1, 1, 8);
            }

            if (doHcPost_) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyParams cpOutRes;
                cpOutRes.blockCount = static_cast<uint16_t>(tileLen * H);
                cpOutRes.blockLen = (DC * sizeof(bfloat16_t)) / 32;
                cpOutRes.srcStride = 0;
                cpOutRes.dstStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
                DataCopy(newResGm_[m0 * H * D + col0_], newResBf16Ub, cpOutRes);
            }
            if (m0 + TILE_M < M_) {
                if (doHcPost_) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        // Pack scalar reductions and flush y_coll (reusing yNormGm_ in L2), wsPartialGm_, wsYSsGm_.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int32_t m = 0; m < M_; ++m) {
            reduceOut.SetValue(m * WS_STRIDE + HC_MIX, resSsTmp.GetValue(m * 8));
            ySsLocal.SetValue(m, ySsTmp.GetValue(m * 8));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopyParams cpOutYColl;
        cpOutYColl.blockCount = static_cast<uint16_t>(M_);
        cpOutYColl.blockLen = (DC * sizeof(bfloat16_t)) / 32;
        cpOutYColl.srcStride = 0;
        cpOutYColl.dstStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
        DataCopy(yNormGm_[col0_], yCollUb, cpOutYColl);

        DataCopyParams cpPart;
        cpPart.blockCount = static_cast<uint16_t>(M_);
        cpPart.blockLen = (WS_STRIDE * sizeof(float)) / 32;
        cpPart.srcStride = 0;
        cpPart.dstStride = ((NUM_CORES - 1) * WS_STRIDE * sizeof(float)) / 32;
        DataCopy(wsPartialGm_[coreIdx_ * WS_STRIDE], reduceOut, cpPart);

        int32_t mPad = ((M_ + 7) / 8) * 8;
        DataCopyParams cpYSs;
        cpYSs.blockCount = 1;
        cpYSs.blockLen = (mPad * sizeof(float)) / 32;
        cpYSs.srcStride = 0;
        cpYSs.dstStride = 0;
        DataCopy(wsYSsGm_[coreIdx_ * WS_Y_SS_STRIDE], ySsLocal, cpYSs);
    }

private:
    TPipe* pipe_;
    int32_t coreIdx_, M_, col0_, doHcPost_;
    GlobalTensor<bfloat16_t> xGm_, resGm_, newResGm_, yNormGm_;
    GlobalTensor<float> preMixGm_, postMixGm_, combMixGm_, wGm_, wsPartialGm_, wsYSsGm_;
    TBuf<QuePosition::VECCALC> wBuf_, yCollBuf_, preMixBuf_, postMixBuf_, combMixBuf_;
    TBuf<QuePosition::VECCALC> resBf16Buf_, xBf16Buf_, newResBf16Buf_;
    TBuf<QuePosition::VECCALC> resF32Buf_, resOutF32Buf_, xF32Buf_, yF32Buf_, tmpF32Buf_;
    TBuf<QuePosition::VECCALC> dotTmpBuf_, reduceOutBuf_, resSsTmpBuf_, ySsTmpBuf_, ySsLocalBuf_;
};

// Phase 2: reduce y_ss -> RMSNorm(y_coll) -> yNormGm_, and reduce HC partials + Sinkhorn -> newPre/newPost/newComb.
class MegaMhcA2P2Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR hc_scale, GM_ADDR hc_base, GM_ADDR gamma,
        GM_ADDR ws_partial, GM_ADDR ws_y_ss,
        GM_ADDR y_norm, GM_ADDR new_post, GM_ADDR new_comb, GM_ADDR new_pre,
        int32_t M, float norm_eps, float hc_eps, int32_t sinkhorn_iters, TPipe* pipe)
    {
        coreIdx_ = static_cast<int32_t>(GetBlockIdx());
        M_ = M;
        normEps_ = norm_eps;
        hcEps_ = hc_eps;
        sinkhornIters_ = sinkhorn_iters;
        col0_ = coreIdx_ * DC;
        pipe_ = pipe;

        hcScaleGm_.SetGlobalBuffer((__gm__ float*)hc_scale);
        hcBaseGm_.SetGlobalBuffer((__gm__ float*)hc_base);
        gammaGm_.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
        wsPartialGm_.SetGlobalBuffer((__gm__ float*)ws_partial);
        wsYSsGm_.SetGlobalBuffer((__gm__ float*)ws_y_ss);
        yNormGm_.SetGlobalBuffer((__gm__ bfloat16_t*)y_norm);
        newPostGm_.SetGlobalBuffer((__gm__ float*)new_post);
        newCombGm_.SetGlobalBuffer((__gm__ float*)new_comb);
        newPreGm_.SetGlobalBuffer((__gm__ float*)new_pre);

        pipe_->InitBuffer(wBuf_, NUM_CORES * WS_Y_SS_STRIDE * sizeof(float));
        pipe_->InitBuffer(yCollBuf_, MAX_M * DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(gammaBuf_, DC * sizeof(float));
        pipe_->InitBuffer(gammaBf16Buf_, DC * sizeof(bfloat16_t));
        pipe_->InitBuffer(yF32Buf_, DC * sizeof(float));
        pipe_->InitBuffer(yRsqrtBuf_, MAX_M * sizeof(float));
        pipe_->InitBuffer(hcBaseBuf_, 32 * sizeof(float));
        pipe_->InitBuffer(hcScaleBuf_, 8 * sizeof(float));
        pipe_->InitBuffer(onesBuf_, 32 * sizeof(float));
        pipe_->InitBuffer(sTmpBuf_, 32 * sizeof(float));
        pipe_->InitBuffer(sOutBuf_, 40 * sizeof(float));
        pipe_->InitBuffer(yOutBf16Buf_, TILE_M * DC * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        if (M_ <= 0 || M_ > MAX_M || coreIdx_ >= NUM_CORES) {
            return;
        }
        LocalTensor<float> wUb = wBuf_.Get<float>();
        LocalTensor<bfloat16_t> yCollUb = yCollBuf_.Get<bfloat16_t>();
        LocalTensor<float> gammaUb = gammaBuf_.Get<float>();
        LocalTensor<bfloat16_t> gammaBf16Ub = gammaBf16Buf_.Get<bfloat16_t>();
        LocalTensor<float> yF32 = yF32Buf_.Get<float>();
        LocalTensor<float> yRsqrt = yRsqrtBuf_.Get<float>();
        LocalTensor<float> hcBaseUb = hcBaseBuf_.Get<float>();
        LocalTensor<float> hcScaleUb = hcScaleBuf_.Get<float>();
        LocalTensor<float> onesUb = onesBuf_.Get<float>();
        LocalTensor<float> sTmp = sTmpBuf_.Get<float>();
        LocalTensor<float> sOut = sOutBuf_.Get<float>();
        LocalTensor<bfloat16_t> yOutBf16 = yOutBf16Buf_.Get<bfloat16_t>();

        int32_t mPad = ((M_ + 7) / 8) * 8;
        DataCopy(gammaBf16Ub, gammaGm_[col0_], DC);

        DataCopyParams cpInY;
        cpInY.blockCount = static_cast<uint16_t>(M_);
        cpInY.blockLen = (DC * sizeof(bfloat16_t)) / 32;
        cpInY.srcStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
        cpInY.dstStride = 0;
        DataCopy(yCollUb, yNormGm_[col0_], cpInY);

        DataCopyParams cpInYSs;
        cpInYSs.blockCount = NUM_CORES;
        cpInYSs.blockLen = (mPad * sizeof(float)) / 32;
        cpInYSs.srcStride = ((WS_Y_SS_STRIDE - mPad) * sizeof(float)) / 32;
        cpInYSs.dstStride = 0;
        DataCopy(wUb, wsYSsGm_, cpInYSs);

        if (coreIdx_ < M_) {
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyExtParams pBase{1, static_cast<uint32_t>(HC_MIX * sizeof(float)), 0, 0, 0};
            DataCopyPad(hcBaseUb, hcBaseGm_, pBase, pad);
            DataCopyExtParams pScale{1, static_cast<uint32_t>(3 * sizeof(float)), 0, 0, 0};
            DataCopyPad(hcScaleUb, hcScaleGm_, pScale, pad);
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (coreIdx_ < M_) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (coreIdx_ < M_) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        Cast(gammaUb, gammaBf16Ub, RoundMode::CAST_NONE, DC);
        Duplicate(onesUb, 1.0f, 32);

        Add(wUb[0], wUb[0], wUb[32 * mPad], 8 * mPad);
        PipeBarrier<PIPE_V>();
        Add(wUb[0], wUb[0], wUb[16 * mPad], 16 * mPad);
        PipeBarrier<PIPE_V>();
        Add(wUb[0], wUb[0], wUb[8 * mPad], 8 * mPad);
        PipeBarrier<PIPE_V>();
        Add(wUb[0], wUb[0], wUb[4 * mPad], 4 * mPad);
        PipeBarrier<PIPE_V>();
        Add(wUb[0], wUb[0], wUb[2 * mPad], 2 * mPad);
        PipeBarrier<PIPE_V>();
        Add(wUb[0], wUb[0], wUb[1 * mPad], 1 * mPad);
        PipeBarrier<PIPE_V>();

        Muls(wUb[0], wUb[0], 1.0f / static_cast<float>(D), mPad);
        PipeBarrier<PIPE_V>();
        Adds(wUb[0], wUb[0], normEps_, mPad);
        PipeBarrier<PIPE_V>();
        Sqrt(wUb[0], wUb[0], mPad);
        PipeBarrier<PIPE_V>();
        if (mPad <= 32) {
            Div(yRsqrt, onesUb, wUb[0], mPad);
        } else {
            Div(yRsqrt, onesUb, wUb[0], 32);
            Div(yRsqrt[32], onesUb, wUb[32], mPad - 32);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (int32_t m0 = 0; m0 < M_; m0 += TILE_M) {
            int32_t tileLen = M_ - m0;
            if (tileLen > TILE_M) tileLen = TILE_M;
            for (int32_t t = 0; t < tileLen; ++t) {
                int32_t m = m0 + t;
                float r = yRsqrt.GetValue(m);
                Cast(yF32, yCollUb[m * DC], RoundMode::CAST_NONE, DC);
                PipeBarrier<PIPE_V>();
                Muls(yF32, yF32, r, DC);
                PipeBarrier<PIPE_V>();
                Mul(yF32, yF32, gammaUb, DC);
                PipeBarrier<PIPE_V>();
                Cast(yOutBf16[t * DC], yF32, RoundMode::CAST_RINT, DC);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyParams cpOutY;
            cpOutY.blockCount = static_cast<uint16_t>(tileLen);
            cpOutY.blockLen = (DC * sizeof(bfloat16_t)) / 32;
            cpOutY.srcStride = 0;
            cpOutY.dstStride = ((D - DC) * sizeof(bfloat16_t)) / 32;
            DataCopy(yNormGm_[m0 * D + col0_], yOutBf16, cpOutY);
            if (m0 + TILE_M < M_) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        if (coreIdx_ >= M_) {
            return;
        }
        // Wait for prior PIPE_V reads of wUb before reusing wUb for wsPartialGm_ loads.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        float sc0 = hcScaleUb.GetValue(0);
        float sc1 = hcScaleUb.GetValue(1);
        float sc2 = hcScaleUb.GetValue(2);

        for (int32_t m = coreIdx_; m < M_; m += NUM_CORES) {
            DataCopy(wUb, wsPartialGm_[m * NUM_CORES * WS_STRIDE], NUM_CORES * WS_STRIDE);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Add(wUb[0], wUb[0], wUb[32 * WS_STRIDE], 8 * WS_STRIDE);
            PipeBarrier<PIPE_V>();
            Add(wUb[0], wUb[0], wUb[16 * WS_STRIDE], 16 * WS_STRIDE);
            PipeBarrier<PIPE_V>();
            Add(wUb[0], wUb[0], wUb[8 * WS_STRIDE], 8 * WS_STRIDE);
            PipeBarrier<PIPE_V>();
            Add(wUb[0], wUb[0], wUb[4 * WS_STRIDE], 4 * WS_STRIDE);
            PipeBarrier<PIPE_V>();
            Add(wUb[0], wUb[0], wUb[2 * WS_STRIDE], 2 * WS_STRIDE);
            PipeBarrier<PIPE_V>();
            Add(wUb[0], wUb[0], wUb[1 * WS_STRIDE], 1 * WS_STRIDE);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float resSs = wUb.GetValue(HC_MIX);
            sTmp.SetValue(0, resSs * (1.0f / static_cast<float>(H * D)) + normEps_);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Sqrt(sTmp, sTmp, 8);
            PipeBarrier<PIPE_V>();
            Div(sTmp, onesUb, sTmp, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float resRsqrt = sTmp.GetValue(0);

            for (int32_t j = 0; j < H; ++j) {
                sTmp.SetValue(j, wUb.GetValue(j) * resRsqrt * sc0 + hcBaseUb.GetValue(j));
                sTmp.SetValue(4 + j, wUb.GetValue(4 + j) * resRsqrt * sc1 + hcBaseUb.GetValue(4 + j));
            }
            for (int32_t j = 0; j < 16; ++j) {
                sTmp.SetValue(8 + j, wUb.GetValue(8 + j) * resRsqrt * sc2 + hcBaseUb.GetValue(8 + j));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            DoSigmoidVec(sOut, sTmp, onesUb, 8);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (int32_t r = 0; r < H; ++r) {
                float mx = sTmp.GetValue(8 + r * H);
                for (int32_t cc = 1; cc < H; ++cc) {
                    float v = sTmp.GetValue(8 + r * H + cc);
                    if (v > mx) mx = v;
                }
                for (int32_t cc = 0; cc < H; ++cc) {
                    sTmp.SetValue(8 + r * H + cc, sTmp.GetValue(8 + r * H + cc) - mx);
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Exp(sTmp[8], sTmp[8], 16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            float z[16];
            for (int32_t j = 0; j < 16; ++j) z[j] = sTmp.GetValue(8 + j);
            for (int32_t r = 0; r < H; ++r) {
                float inv = 1.0f / (z[r * 4] + z[r * 4 + 1] + z[r * 4 + 2] + z[r * 4 + 3]);
                for (int32_t cc = 0; cc < H; ++cc) z[r * 4 + cc] = z[r * 4 + cc] * inv + hcEps_;
            }
            for (int32_t cc = 0; cc < H; ++cc) {
                float inv = 1.0f / (z[cc] + z[4 + cc] + z[8 + cc] + z[12 + cc] + hcEps_);
                for (int32_t r = 0; r < H; ++r) z[r * 4 + cc] *= inv;
            }
            for (int32_t it = 0; it < sinkhornIters_ - 1; ++it) {
                for (int32_t r = 0; r < H; ++r) {
                    float inv = 1.0f / (z[r * 4] + z[r * 4 + 1] + z[r * 4 + 2] + z[r * 4 + 3] + hcEps_);
                    for (int32_t cc = 0; cc < H; ++cc) z[r * 4 + cc] *= inv;
                }
                for (int32_t cc = 0; cc < H; ++cc) {
                    float inv = 1.0f / (z[cc] + z[4 + cc] + z[8 + cc] + z[12 + cc] + hcEps_);
                    for (int32_t r = 0; r < H; ++r) z[r * 4 + cc] *= inv;
                }
            }
            for (int32_t j = 0; j < H; ++j) {
                sOut.SetValue(j, sOut.GetValue(j) + hcEps_);
                sOut.SetValue(8 + j, sOut.GetValue(4 + j) * 2.0f);
            }
            for (int32_t j = 0; j < 16; ++j) sOut.SetValue(16 + j, z[j]);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

            DataCopyExtParams p4{1, static_cast<uint32_t>(H * sizeof(float)), 0, 0, 0};
            DataCopyPad(newPreGm_[m * H], sOut[0], p4);
            DataCopyPad(newPostGm_[m * H], sOut[8], p4);
            DataCopyParams p16{1, static_cast<uint16_t>((16 * sizeof(float)) / 32), 0, 0};
            DataCopy(newCombGm_[m * 16], sOut[16], p16);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

private:
    TPipe* pipe_;
    int32_t coreIdx_, M_, col0_, sinkhornIters_;
    float normEps_, hcEps_;
    GlobalTensor<bfloat16_t> gammaGm_, yNormGm_;
    GlobalTensor<float> hcScaleGm_, hcBaseGm_, wsPartialGm_, wsYSsGm_, newPostGm_, newCombGm_, newPreGm_;
    TBuf<QuePosition::VECCALC> wBuf_, yCollBuf_, gammaBuf_, gammaBf16Buf_, yF32Buf_;
    TBuf<QuePosition::VECCALC> yRsqrtBuf_, hcBaseBuf_, hcScaleBuf_, onesBuf_, sTmpBuf_, sOutBuf_, yOutBf16Buf_;
};
} // namespace

extern "C" __global__ __aicore__ void mega_mhc_a2_p1_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR pre_mix, GM_ADDR post_mix, GM_ADDR comb_mix,
    GM_ADDR hc_fn_packed, GM_ADDR ws_partial, GM_ADDR ws_y_ss,
    GM_ADDR new_residual, GM_ADDR y_norm,
    int32_t M, int32_t do_hc_post)
{
    TPipe pipe;
    MegaMhcA2P1Kernel op;
    op.Init(x, residual, pre_mix, post_mix, comb_mix, hc_fn_packed,
            ws_partial, ws_y_ss, new_residual, y_norm, M, do_hc_post, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void mega_mhc_a2_p2_kernel(
    GM_ADDR hc_scale, GM_ADDR hc_base, GM_ADDR gamma,
    GM_ADDR ws_partial, GM_ADDR ws_y_ss,
    GM_ADDR y_norm, GM_ADDR new_post, GM_ADDR new_comb, GM_ADDR new_pre,
    int32_t M, float norm_eps, float hc_eps, int32_t sinkhorn_iters)
{
    TPipe pipe;
    MegaMhcA2P2Kernel op;
    op.Init(hc_scale, hc_base, gamma, ws_partial, ws_y_ss,
            y_norm, new_post, new_comb, new_pre, M, norm_eps, hc_eps, sinkhorn_iters, &pipe);
    op.Process();
}
#endif

namespace vllm_ascend {
extern void mega_mhc_a2_impl(
    void* stream, void* x, void* residual, void* pre_mix, void* post_mix, void* comb_mix,
    void* hc_fn_packed, void* hc_scale, void* hc_base, void* gamma,
    void* ws_partial, void* ws_y_ss,
    void* new_residual, void* y_norm, void* new_post, void* new_comb, void* new_pre,
    int32_t M, float norm_eps, float hc_eps, int32_t sinkhorn_iters, int32_t do_hc_post)
{
#if defined(ASCEND_PLATFORM_310P)
    (void)stream;
    (void)x;
    (void)residual;
    (void)pre_mix;
    (void)post_mix;
    (void)comb_mix;
    (void)hc_fn_packed;
    (void)hc_scale;
    (void)hc_base;
    (void)gamma;
    (void)ws_partial;
    (void)ws_y_ss;
    (void)new_residual;
    (void)y_norm;
    (void)new_post;
    (void)new_comb;
    (void)new_pre;
    (void)M;
    (void)norm_eps;
    (void)hc_eps;
    (void)sinkhorn_iters;
    (void)do_hc_post;
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    mega_mhc_a2_p1_kernel<<<NUM_CORES, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(residual),
        reinterpret_cast<GM_ADDR>(pre_mix), reinterpret_cast<GM_ADDR>(post_mix),
        reinterpret_cast<GM_ADDR>(comb_mix), reinterpret_cast<GM_ADDR>(hc_fn_packed),
        reinterpret_cast<GM_ADDR>(ws_partial), reinterpret_cast<GM_ADDR>(ws_y_ss),
        reinterpret_cast<GM_ADDR>(new_residual), reinterpret_cast<GM_ADDR>(y_norm),
        M, do_hc_post);
    mega_mhc_a2_p2_kernel<<<NUM_CORES, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(hc_scale), reinterpret_cast<GM_ADDR>(hc_base),
        reinterpret_cast<GM_ADDR>(gamma), reinterpret_cast<GM_ADDR>(ws_partial),
        reinterpret_cast<GM_ADDR>(ws_y_ss), reinterpret_cast<GM_ADDR>(y_norm),
        reinterpret_cast<GM_ADDR>(new_post), reinterpret_cast<GM_ADDR>(new_comb),
        reinterpret_cast<GM_ADDR>(new_pre), M, norm_eps, hc_eps, sinkhorn_iters);
#endif
}
} // namespace vllm_ascend
