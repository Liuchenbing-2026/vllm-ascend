"""Mixed prefill/decode workload for one OpenAI-compatible server (stdlib only).

Requests of different prompt lengths arrive in a stagger so that later
prefills share steps with the speculative decoding of earlier requests.

    python3 ab_client.py PORT ROUNDS CONCURRENCY STAGGER_SECONDS OUTPUT_JSON
"""

import hashlib
import json
import random
import sys
import threading
import time
import urllib.request

WORDS = (
    "river mountain forest engine photon lattice kernel memory network signal vector matrix tensor "
    "circuit photon glacier orbit planet comet nebula alloy polymer enzyme neuron cortex melody rhythm "
    "canvas pigment novel chapter verse dialect grammar theorem axiom integral derivative vector basis"
).split()


def prompt(seed: int, words: int) -> str:
    rng = random.Random(seed)
    passage = " ".join(rng.choice(WORDS) for _ in range(words))
    capitalized = passage[0].upper() + passage[1:]
    return f"{capitalized}.\n\nIn one sentence, what kind of words does the text above list?\nAnswer:"


def request(port: int, text: str, max_tokens: int, delay: float, results: list, index: int) -> None:
    if delay:
        time.sleep(delay)
    body = json.dumps(
        {
            "model": "qwen4-35b",
            "prompt": text,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }
    ).encode()
    start = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as response:
        payload = json.load(response)
    elapsed = time.perf_counter() - start
    choice = payload["choices"][0]
    results[index] = {
        "text": choice["text"],
        "tokens": payload["usage"]["completion_tokens"],
        "seconds": elapsed,
    }


def run_round(port: int, concurrency: int, stagger: float, seed: int) -> tuple[float, list[dict]]:
    # Prompt lengths vary so that prefills finish at different steps.
    lengths = [400, 2600, 900, 1800, 3200, 600, 2200, 1400]
    results: list[dict | None] = [None] * concurrency
    threads = []
    start = time.perf_counter()
    for index in range(concurrency):
        words = lengths[index % len(lengths)]
        max_tokens = 64 + 32 * (index % 3)
        thread = threading.Thread(
            target=request, args=(port, prompt(seed * 1000 + index, words), max_tokens, index * stagger, results, index)
        )
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - start
    assert all(result is not None for result in results)
    return wall, [result for result in results if result is not None]


def main() -> None:
    port, rounds, concurrency = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    stagger, output = float(sys.argv[4]), sys.argv[5]
    summary = {"rounds": []}
    for round_index in range(rounds + 1):
        wall, results = run_round(port, concurrency, stagger, seed=7)
        tokens = sum(result["tokens"] for result in results)
        latencies = sorted(result["seconds"] for result in results)
        digest = hashlib.sha256("\n".join(result["text"] for result in results).encode()).hexdigest()
        summary["rounds"].append(
            {
                "warmup": round_index == 0,
                "wall_s": round(wall, 3),
                "output_tokens": tokens,
                "output_tok_per_s": round(tokens / wall, 2),
                "latency_p50_s": round(latencies[len(latencies) // 2], 3),
                "latency_max_s": round(latencies[-1], 3),
                "outputs_sha256": digest,
                "texts": [result["text"] for result in results],
            }
        )
        print(
            f"round {round_index}{' (warmup)' if round_index == 0 else ''}: {tokens} tokens in {wall:.2f}s "
            f"= {tokens / wall:.1f} tok/s, p50 {latencies[len(latencies) // 2]:.2f}s, outputs {digest[:12]}",
            flush=True,
        )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False)


if __name__ == "__main__":
    main()
