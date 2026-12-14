"""Cache-pressure serving benchmark for StateTier vs Baseline on Qwen4-35B-A3B.

Tests realistic multi-tenant working sets that exceed Baseline FP32 align cache capacity
(~1726 blocks on 2x 910B4-1 64GiB) while fitting comfortably in StateTier's 4:1 compressed
elastic pool, plus a hot+cold Zipf workload exercising GreedyDual-Size value-aware eviction.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_statetier as bs


async def run_zipf_mix(
    base_url: str,
    model: str,
    num_hot: int = 80,
    hot_rounds: int = 4,
    num_cold: int = 240,
    ctx_len: int = 3456,
    suffix_len: int = 128,
    gen_tokens: int = 32,
    max_conc: int = 48,
) -> dict[str, Any]:
    """Hot+cold interleaved workload stressing both compression and GreedyDual-Size eviction."""
    hot_ctxs = [bs.make_token_ids(310000 + i, ctx_len) for i in range(num_hot)]
    cold_ctxs = [bs.make_token_ids(410000 + i, ctx_len) for i in range(num_cold)]

    # Interleave: round 0 (hot), cold batch 0, round 1 (hot), cold batch 1,
    # round 2 (hot), cold batch 2, round 3 (hot).
    # Each cold batch injects 80 one-shot contexts; under naive LRU cold scans pollute the cache,
    # while StateTier's 4:1 compression + GreedyDual-Size keeps hot reused contexts resident!
    jobs: list[list[int]] = []
    cold_per_gap = num_cold // max(hot_rounds - 1, 1)
    cold_idx = 0
    for r in range(hot_rounds):
        for i in range(num_hot):
            suf = bs.make_token_ids(320000 + i * 100 + r, suffix_len)
            jobs.append(hot_ctxs[i] + suf)
        if r < hot_rounds - 1:
            for _ in range(cold_per_gap):
                if cold_idx < num_cold:
                    suf = bs.make_token_ids(420000 + cold_idx, suffix_len)
                    jobs.append(cold_ctxs[cold_idx] + suf)
                    cold_idx += 1

    sem = asyncio.Semaphore(max_conc)
    results: list[bs.ReqResult] = []
    m_before = bs.fetch_metrics(base_url)

    conn = aiohttp.TCPConnector(limit=max_conc + 16)
    t_start = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn) as sess:

        async def run_one(prompt: list[int]) -> None:
            async with sem:
                res = await bs.send_completion(sess, base_url, model, prompt, max_tokens=gen_tokens)
                results.append(res)

        await asyncio.gather(*(asyncio.create_task(run_one(p)) for p in jobs))

    wall_s = time.perf_counter() - t_start
    m_after = bs.fetch_metrics(base_url)
    return bs.summarize(
        f"zipf_hot{num_hot}x{hot_rounds}_cold{num_cold}_c{ctx_len}",
        results,
        wall_s,
        bs.metrics_delta(m_before, m_after),
    )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8035")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reset-between", action="store_true")
    args = ap.parse_args()

    def maybe_reset(label: str) -> None:
        if not args.reset_between:
            return
        import urllib.request

        req = urllib.request.Request(args.url.rstrip("/") + "/reset_prefix_cache", method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"[reset_prefix_cache before {label}] HTTP {resp.status}", flush=True)

    out: dict[str, Any] = {}

    # 1. Agent Rollouts under Cache Pressure (280 ctxs x 2304 len x 3 rounds)
    # Baseline: 280 * 6 = 1680 + ~288 active > 1726 -> LRU thrashing!
    # StateTier: 280 * 2.75 = 770 + ~240 active = 1010 << 1726 -> zero evictions!
    maybe_reset("agent_p2304")
    r1 = await bs.run_agent_rollouts(args.url, args.model, 280, 3, 2304, 128, 32, 48)
    print("AGENT_P2304:", json.dumps(r1), flush=True)
    out["agent_p2304"] = r1

    # 2. Agent Rollouts under Cache Pressure (240 ctxs x 3456 len x 3 rounds)
    # Baseline: 240 * 7 = 1680 + ~288 active > 1726 -> LRU thrashing!
    # StateTier: 240 * 3.75 = 900 + ~240 active = 1140 << 1726 -> zero evictions!
    maybe_reset("agent_p3456")
    r2 = await bs.run_agent_rollouts(args.url, args.model, 240, 3, 3456, 128, 32, 48)
    print("AGENT_P3456:", json.dumps(r2), flush=True)
    out["agent_p3456"] = r2

    # 3. Multi-Turn Multi-Tenant (70 groups x 4 convs = 280 sessions, sys=2304, delta=1152, 3 turns)
    maybe_reset("mt_p280")
    r3 = await bs.run_multiturn(args.url, args.model, 70, 4, 2304, 1152, 3, 32, 48)
    print("MT_P280:", json.dumps(r3), flush=True)
    out["mt_p280"] = r3

    # 4. Hot+Cold Zipf Mix (80 hot x 4 + 240 cold 1-shot @ 3456 tok)
    maybe_reset("zipf_mix")
    r4 = await run_zipf_mix(args.url, args.model, 80, 4, 240, 3456, 128, 32, 48)
    print("ZIPF_MIX:", json.dumps(r4), flush=True)
    out["zipf_mix"] = r4

    maybe_reset("post_check")

    with open(args.out, "w") as f:
        json.dump({"tag": args.tag, "results": out}, f, indent=2)
    print(f"Saved pressure results to {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
