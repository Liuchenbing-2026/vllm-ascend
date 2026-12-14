#!/usr/bin/env python3
"""Compare Baseline vs StateTier benchmark JSON files produced by
`tools/statetier/bench_statetier.py` or `tools/statetier/run_pressure.py`.

Usage:
    python3 tools/statetier/compare_results.py results_baseline.json results_statetier.json
"""

from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <baseline.json> <statetier.json>", file=sys.stderr)
        sys.exit(2)

    with open(sys.argv[1], encoding="utf-8") as f:
        base = json.load(f).get("results", {})
    with open(sys.argv[2], encoding="utf-8") as f:
        st = json.load(f).get("results", {})

    header = (
        f"{'Workload':<28} | {'Out tok/s (B->ST)':>22} | {'Tot tok/s (B->ST)':>22} | "
        f"{'TTFT p50 ms (B->ST)':>22} | {'TTFT p95 ms (B->ST)':>22} | "
        f"{'E2E p50 s (B->ST)':>20} | {'Hit% (B->ST)':>15}"
    )
    print(header)
    print("-" * len(header))

    for key, b in base.items():
        if key not in st or not isinstance(b, dict) or "output_tok_per_s" not in b:
            continue
        s = st[key]
        name = b.get("workload", key)
        out_x = s["output_tok_per_s"] / max(b["output_tok_per_s"], 1e-9)
        tot_x = s["total_tok_per_s"] / max(b["total_tok_per_s"], 1e-9)
        p50_x = b["ttft_p50_ms"] / max(s["ttft_p50_ms"], 1e-9)
        p95_x = b["ttft_p95_ms"] / max(s["ttft_p95_ms"], 1e-9)
        e2e_x = b["e2e_p50_s"] / max(s["e2e_p50_s"], 1e-9)
        print(
            f"{name:<28} | "
            f"{b['output_tok_per_s']:6.1f}->{s['output_tok_per_s']:6.1f} ({out_x:4.2f}x) | "
            f"{b['total_tok_per_s']:7.0f}->{s['total_tok_per_s']:7.0f} ({tot_x:4.2f}x) | "
            f"{b['ttft_p50_ms']:7.1f}->{s['ttft_p50_ms']:7.1f} ({p50_x:4.2f}x) | "
            f"{b['ttft_p95_ms']:7.1f}->{s['ttft_p95_ms']:7.1f} ({p95_x:4.2f}x) | "
            f"{b['e2e_p50_s']:6.2f}->{s['e2e_p50_s']:6.2f} ({e2e_x:4.2f}x) | "
            f"{b['prefix_cache_hit_rate']:5.1f}%->{s['prefix_cache_hit_rate']:5.1f}%"
        )


if __name__ == "__main__":
    main()
