"""End-to-end (整网) serving & accuracy benchmark for StateTier vs Baseline on Qwen4-35B-A3B.

Mirrors the evaluation protocol of StateTier (arXiv:2612.07603, Section 5):
  1. Accuracy / Restore Fidelity (zero-shot exactness + restore-heavy |ΔNLL|, token agreement, math).
  2. Online Multi-Turn Shared-Prefix Conversations (throughput, TTFT, TPOT, cache hit rate, preemptions).
  3. Offline Shared-Context Agent Rollouts (burst throughput, TTFT, cache hit rate).
  4. Zero-Reuse High-Concurrency Decode (verify zero regression / concurrency improvement).

Uses exact token-length prompts via /v1/completions (with prompt_token_ids or exact tokenized strings)
so prefix boundaries and shared prefixes are 100% deterministic and identical across Baseline & StateTier.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp


def fetch_metrics(base_url: str) -> dict[str, float]:
    """Scrape vLLM Prometheus /metrics for prefix cache hit rate and preemptions."""
    url = base_url.rstrip("/") + "/metrics"
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            key, val = parts
            base_key = key.split("{", 1)[0]
            try:
                v = float(val)
            except ValueError:
                continue
            out[base_key] = out.get(base_key, 0.0) + v
    except Exception:
        pass
    return out


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    hits = after.get("vllm:prefix_cache_hits_total", 0.0) - before.get("vllm:prefix_cache_hits_total", 0.0)
    queries = after.get("vllm:prefix_cache_queries_total", 0.0) - before.get("vllm:prefix_cache_queries_total", 0.0)
    preempts = after.get("vllm:num_preemptions_total", 0.0) - before.get("vllm:num_preemptions_total", 0.0)
    return {
        "prefix_cache_hits_tokens": hits,
        "prefix_cache_queries_tokens": queries,
        "prefix_cache_hit_rate": (hits / queries) if queries > 0 else 0.0,
        "num_preemptions": preempts,
    }


def make_token_ids(seed: int, length: int, vocab_lo: int = 1000, vocab_hi: int = 30000) -> list[int]:
    """Generate deterministic token IDs in safe normal-text token range (no special/EOS tokens)."""
    rng = random.Random(seed)
    return [rng.randint(vocab_lo, vocab_hi) for _ in range(length)]


@dataclass
class ReqResult:
    ok: bool
    ttft_s: float
    e2e_s: float
    prompt_tokens: int
    output_tokens: int
    tpot_s: float
    error: str = ""
    text: str = ""
    token_ids: list[int] | None = None
    logprobs: list[float] | None = None


async def send_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: Any,
    max_tokens: int,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    return_logprobs: bool = False,
) -> ReqResult:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if return_logprobs:
        payload["logprobs"] = 1
        payload["stream"] = False
        payload.pop("stream_options", None)

    url = base_url.rstrip("/") + "/v1/completions"
    t0 = time.perf_counter()
    ttft = 0.0
    text_parts: list[str] = []
    prompt_toks = len(prompt) if isinstance(prompt, list) else 0
    out_toks = 0

    try:
        if not payload["stream"]:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=600)) as resp:
                data = await resp.json()
                t1 = time.perf_counter()
                if resp.status != 200:
                    return ReqResult(False, 0, t1 - t0, prompt_toks, 0, 0, error=str(data))
                ch = data["choices"][0]
                usage = data.get("usage", {})
                prompt_toks = usage.get("prompt_tokens", prompt_toks)
                out_toks = usage.get("completion_tokens", 0)
                lp = ch.get("logprobs") or {}
                t_lps = [x for x in (lp.get("token_logprobs") or []) if x is not None]
                return ReqResult(
                    True,
                    t1 - t0,
                    t1 - t0,
                    prompt_toks,
                    out_toks,
                    (t1 - t0) / max(out_toks, 1),
                    text=ch.get("text", ""),
                    logprobs=t_lps,
                )

        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=600)) as resp:
            if resp.status != 200:
                err = await resp.text()
                return ReqResult(False, 0, time.perf_counter() - t0, prompt_toks, 0, 0, error=err[:300])
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("text", "")
                    if delta:
                        if ttft == 0.0:
                            ttft = time.perf_counter() - t0
                        text_parts.append(delta)
                usage = ev.get("usage")
                if usage:
                    prompt_toks = usage.get("prompt_tokens", prompt_toks)
                    out_toks = usage.get("completion_tokens", out_toks)
        t1 = time.perf_counter()
        if ttft == 0.0:
            ttft = t1 - t0
        if out_toks == 0:
            out_toks = max(1, len(text_parts))
        tpot = (t1 - t0 - ttft) / max(out_toks - 1, 1)
        return ReqResult(True, ttft, t1 - t0, prompt_toks, out_toks, tpot, text="".join(text_parts))
    except Exception as e:
        return ReqResult(False, 0, time.perf_counter() - t0, prompt_toks, 0, 0, error=repr(e))


def summarize(name: str, results: list[ReqResult], wall_s: float, mdelta: dict[str, float]) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    fail = [r for r in results if not r.ok]
    ttfts = sorted(r.ttft_s * 1000.0 for r in ok)
    tpots = sorted(r.tpot_s * 1000.0 for r in ok)
    e2es = sorted(r.e2e_s for r in ok)
    tot_in = sum(r.prompt_tokens for r in ok)
    tot_out = sum(r.output_tokens for r in ok)

    def pct(arr: list[float], p: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, int(math.floor(p * (len(arr) - 1))))
        return arr[idx]

    summary = {
        "workload": name,
        "requests_ok": len(ok),
        "requests_fail": len(fail),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_output_tokens": tot_out,
        "output_tok_per_s": round(tot_out / max(wall_s, 1e-6), 2),
        "total_tok_per_s": round((tot_in + tot_out) / max(wall_s, 1e-6), 2),
        "ttft_p50_ms": round(pct(ttfts, 0.50), 1),
        "ttft_p95_ms": round(pct(ttfts, 0.95), 1),
        "ttft_mean_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "tpot_p50_ms": round(pct(tpots, 0.50), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
        "e2e_p50_s": round(pct(e2es, 0.50), 3),
        "prefix_cache_hit_rate": round(mdelta["prefix_cache_hit_rate"] * 100.0, 2),
        "prefix_cache_hits_tokens": int(mdelta["prefix_cache_hits_tokens"]),
        "prefix_cache_queries_tokens": int(mdelta["prefix_cache_queries_tokens"]),
        "num_preemptions": int(mdelta["num_preemptions"]),
    }
    if fail:
        summary["sample_error"] = fail[0].error[:200]
    return summary


async def run_warmup(base_url: str, model: str) -> None:
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn) as sess:
        r = await send_completion(sess, base_url, model, make_token_ids(999999, 1024), max_tokens=32)
        print(f"[warmup] ok={r.ok} wall={r.e2e_s:.2f}s ttft={r.ttft_s * 1000:.0f}ms err={r.error}", flush=True)


async def run_multiturn(
    base_url: str,
    model: str,
    num_groups: int,
    convs_per_group: int,
    sys_len: int,
    turn_delta: int,
    turns: int,
    gen_tokens: int,
    max_conc: int,
) -> dict[str, Any]:
    """Online multi-turn shared-prefix conversations (Paper Section 5.1 / Fig. 5)."""
    # Pre-generate deterministic system prompts + per-conversation turn token deltas
    sys_prompts = [make_token_ids(10000 + g, sys_len) for g in range(num_groups)]
    sem = asyncio.Semaphore(max_conc)
    results: list[ReqResult] = []
    m_before = fetch_metrics(base_url)

    conn = aiohttp.TCPConnector(limit=max_conc + 16)
    t_start = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn) as sess:

        async def run_conv(g: int, c: int) -> None:
            # Stagger start slightly across groups/convs like online arrivals
            await asyncio.sleep(0.05 * ((g * convs_per_group + c) % 16))
            history = list(sys_prompts[g])
            for t in range(turns):
                user_delta = make_token_ids(20000 + g * 1000 + c * 20 + t, turn_delta)
                history.extend(user_delta)
                async with sem:
                    r = await send_completion(sess, base_url, model, list(history), max_tokens=gen_tokens)
                results.append(r)
                # Append deterministic assistant-turn tokens so turn t+1 shares exact prefix of turn t!
                # Note: using deterministic token IDs for turn growth keeps prompt lengths identical across runs
                # while still testing full multi-turn prefix reuse (including prompt + prior turns).
                asst_delta = make_token_ids(50000 + g * 1000 + c * 20 + t, gen_tokens)
                history.extend(asst_delta)

        tasks = [asyncio.create_task(run_conv(g, c)) for g in range(num_groups) for c in range(convs_per_group)]
        await asyncio.gather(*tasks)

    wall_s = time.perf_counter() - t_start
    m_after = fetch_metrics(base_url)
    return summarize(
        f"multiturn_g{num_groups}xc{convs_per_group}_s{sys_len}_t{turns}",
        results,
        wall_s,
        metrics_delta(m_before, m_after),
    )


async def run_agent_rollouts(
    base_url: str,
    model: str,
    num_contexts: int,
    continuations: int,
    ctx_len: int,
    suffix_len: int,
    gen_tokens: int,
    max_conc: int,
) -> dict[str, Any]:
    """Offline shared-context agent rollouts (Paper Section 5.1 / Table 2)."""
    contexts = [make_token_ids(70000 + i, ctx_len) for i in range(num_contexts)]
    # Interleave requests across contexts in rounds (round 0 populates all contexts,
    # rounds 1..continuations-1 reuse all contexts!) — stresses resting checkpoint capacity!
    jobs: list[list[int]] = []
    for k in range(continuations):
        for i in range(num_contexts):
            suffix = make_token_ids(80000 + i * 100 + k, suffix_len)
            jobs.append(contexts[i] + suffix)

    sem = asyncio.Semaphore(max_conc)
    results: list[ReqResult] = []
    m_before = fetch_metrics(base_url)

    conn = aiohttp.TCPConnector(limit=max_conc + 16)
    t_start = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn) as sess:

        async def run_one(prompt: list[int]) -> None:
            async with sem:
                r = await send_completion(sess, base_url, model, prompt, max_tokens=gen_tokens)
                results.append(r)

        await asyncio.gather(*(asyncio.create_task(run_one(p)) for p in jobs))

    wall_s = time.perf_counter() - t_start
    m_after = fetch_metrics(base_url)
    return summarize(
        f"agent_n{num_contexts}xk{continuations}_c{ctx_len}",
        results,
        wall_s,
        metrics_delta(m_before, m_after),
    )


async def run_noreuse_decode(
    base_url: str,
    model: str,
    num_reqs: int,
    prompt_len: int,
    gen_tokens: int,
    max_conc: int,
) -> dict[str, Any]:
    """Zero-reuse high-concurrency decode workload (Paper Section 5.1 math no-reuse)."""
    jobs = [make_token_ids(90000 + i, prompt_len) for i in range(num_reqs)]
    sem = asyncio.Semaphore(max_conc)
    results: list[ReqResult] = []
    m_before = fetch_metrics(base_url)

    conn = aiohttp.TCPConnector(limit=max_conc + 16)
    t_start = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn) as sess:

        async def run_one(prompt: list[int]) -> None:
            async with sem:
                r = await send_completion(sess, base_url, model, prompt, max_tokens=gen_tokens)
                results.append(r)

        await asyncio.gather(*(asyncio.create_task(run_one(p)) for p in jobs))

    wall_s = time.perf_counter() - t_start
    m_after = fetch_metrics(base_url)
    return summarize(
        f"noreuse_n{num_reqs}_p{prompt_len}_g{gen_tokens}",
        results,
        wall_s,
        metrics_delta(m_before, m_after),
    )


async def run_accuracy(
    base_url: str,
    model: str,
    out_file: str,
    prefix_blocks: int = 4,
) -> dict[str, Any]:
    """Capture deterministic zero-shot AND restore-heavy greedy completions + logprobs."""
    # 1. Zero-shot math/reasoning prompts (no shared prefix)
    zs_prompts = [
        "Solve step by step and give the final integer answer. What is 17 * 23 + 89?\nAnswer:",
        (
            "Solve step by step: A train travels at 72 km/h for 2.5 hours, "
            "then 90 km/h for 1.5 hours. What is the total distance in km?\nAnswer:"
        ),
        "Solve step by step: Find the sum of all integers from 1 to 100.\nAnswer:",
        "Solve step by step: If 3x + 7 = 28, what is x^2 + 2x?\nAnswer:",
        "Solve step by step: A rectangle has perimeter 46 and length 15. What is its area?\nAnswer:",
        "Solve step by step: What is the greatest common divisor of 252 and 198?\nAnswer:",
        "Solve step by step: How many prime numbers are strictly between 20 and 50?\nAnswer:",
        "Solve step by step: If 2^n = 512, what is n^3?\nAnswer:",
    ]

    # 2. Restore-heavy: shared long few-shot/context prefix (~prefix_blocks * 1152 tokens) + 12 queries
    # First send a prime request to populate the prefix cache, then 12 queries that resume from it!
    shared_chunk = (
        "You are a precise mathematical and logical reasoning assistant. "
        "Below are reference problem-solving principles and worked examples. "
        "Always check intermediate arithmetic carefully before stating the final result.\n"
    ) * 180  # ~5000 tokens -> spans 4+ blocks of 1152 tokens

    rh_queries = [
        "Question: What is 37 * 43? Show brief work and final answer.\nAnswer:",
        "Question: What is 15^2 - 12^2? Show brief work and final answer.\nAnswer:",
        "Question: A shop gives a 20% discount on a $150 jacket. What is the sale price?\nAnswer:",
        "Question: Solve 5x - 13 = 32 for x.\nAnswer:",
        "Question: What is the least common multiple of 18 and 24?\nAnswer:",
        "Question: A triangle has angles 47 degrees and 68 degrees. What is the third angle?\nAnswer:",
        "Question: What is 1000 divided by 8 plus 75?\nAnswer:",
        "Question: If a sequence starts 3, 7, 11, 15, ..., what is the 20th term?\nAnswer:",
        "Question: What is the volume of a cube with side length 6?\nAnswer:",
        "Question: Convert 0.375 to a reduced fraction.\nAnswer:",
        "Question: What is 2^10 - 3^5?\nAnswer:",
        "Question: If 4 workers finish a job in 15 days, how many days take 6 workers at the same rate?\nAnswer:",
    ]

    conn = aiohttp.TCPConnector(limit=8)
    zs_out = []
    rh_out = []
    async with aiohttp.ClientSession(connector=conn) as sess:
        for p in zs_prompts:
            r = await send_completion(
                sess, base_url, model, p, max_tokens=128, temperature=0.0, ignore_eos=False, return_logprobs=True
            )
            zs_out.append({"prompt": p, "text": r.text, "logprobs": r.logprobs, "ok": r.ok, "err": r.error})
        # Prime the shared prefix
        await send_completion(
            sess,
            base_url,
            model,
            shared_chunk + "Question: What is 1+1?\nAnswer:",
            max_tokens=16,
            temperature=0.0,
            ignore_eos=False,
        )
        m_after_prime = fetch_metrics(base_url)
        for q in rh_queries:
            r = await send_completion(
                sess,
                base_url,
                model,
                shared_chunk + q,
                max_tokens=96,
                temperature=0.0,
                ignore_eos=False,
                return_logprobs=True,
            )
            rh_out.append({"query": q, "text": r.text, "logprobs": r.logprobs, "ok": r.ok, "err": r.error})
    m_after = fetch_metrics(base_url)
    rh_delta = metrics_delta(m_after_prime, m_after)
    record = {
        "zero_shot": zs_out,
        "restore_heavy": rh_out,
        "restore_heavy_cache_metrics": rh_delta,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return {
        "zs_ok": sum(1 for x in zs_out if x["ok"]),
        "rh_ok": sum(1 for x in rh_out if x["ok"]),
        "rh_hit_rate_pct": round(rh_delta["prefix_cache_hit_rate"] * 100.0, 2),
        "saved": out_file,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8035")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--mode", choices=["warmup", "multiturn", "agent", "noreuse", "accuracy", "suite"], default="suite")
    p.add_argument("--tag", default="baseline")
    p.add_argument("--out", default="results.json")
    # Tunable sizes
    p.add_argument("--mt-groups", type=int, default=16)
    p.add_argument("--mt-convs", type=int, default=4)
    p.add_argument("--mt-sys", type=int, default=4608)
    p.add_argument("--mt-delta", type=int, default=1152)
    p.add_argument("--mt-turns", type=int, default=4)
    p.add_argument("--mt-gen", type=int, default=128)
    p.add_argument("--mt-conc", type=int, default=32)
    p.add_argument("--ag-ctxs", type=int, default=36)
    p.add_argument("--ag-conts", type=int, default=4)
    p.add_argument("--ag-len", type=int, default=5760)
    p.add_argument("--ag-suf", type=int, default=128)
    p.add_argument("--ag-gen", type=int, default=128)
    p.add_argument("--ag-conc", type=int, default=32)
    p.add_argument("--nr-reqs", type=int, default=64)
    p.add_argument("--nr-plen", type=int, default=1024)
    p.add_argument("--nr-gen", type=int, default=128)
    p.add_argument("--nr-conc", type=int, default=64)
    args = p.parse_args()

    async def _run():
        out: dict[str, Any] = {"tag": args.tag, "results": {}}
        if args.mode in ("warmup", "suite"):
            await run_warmup(args.url, args.model)
        if args.mode in ("accuracy", "suite"):
            acc_path = str(Path(args.out).resolve().parent / f"acc_{args.tag}.json")
            acc = await run_accuracy(args.url, args.model, acc_path)
            out["results"]["accuracy"] = acc
            print("ACCURACY:", json.dumps(acc), flush=True)
        if args.mode in ("multiturn", "suite"):
            mt = await run_multiturn(
                args.url,
                args.model,
                args.mt_groups,
                args.mt_convs,
                args.mt_sys,
                args.mt_delta,
                args.mt_turns,
                args.mt_gen,
                args.mt_conc,
            )
            out["results"]["multiturn"] = mt
            print("MULTITURN:", json.dumps(mt), flush=True)
        if args.mode in ("agent", "suite"):
            ag = await run_agent_rollouts(
                args.url,
                args.model,
                args.ag_ctxs,
                args.ag_conts,
                args.ag_len,
                args.ag_suf,
                args.ag_gen,
                args.ag_conc,
            )
            out["results"]["agent"] = ag
            print("AGENT:", json.dumps(ag), flush=True)
        if args.mode in ("noreuse", "suite"):
            nr = await run_noreuse_decode(
                args.url,
                args.model,
                args.nr_reqs,
                args.nr_plen,
                args.nr_gen,
                args.nr_conc,
            )
            out["results"]["noreuse"] = nr
            print("NOREUSE:", json.dumps(nr), flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {args.out}", flush=True)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
