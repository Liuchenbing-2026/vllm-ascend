"""Arithmetic word problems with known answers, run concurrently (stdlib only).

Concurrency makes prefills share steps with speculative decoding, so the
servers process mixed batches. Accuracy compares two servers; batched execution
is not deterministic, so the texts themselves are not compared.

    python3 ab_math.py PORT OUTPUT_JSON [PROBLEMS] [CONCURRENCY]
"""

import json
import random
import re
import sys
import threading
import time
import urllib.request

NAMES = ["Tom", "Ana", "Liu", "Maya", "Omar", "Ivy", "Chen", "Ravi", "Nora", "Kai"]
THINGS = ["apples", "books", "coins", "cards", "marbles", "shells", "stamps", "eggs"]


def problem(seed: int) -> tuple[str, int]:
    rng = random.Random(seed)
    name, thing = rng.choice(NAMES), rng.choice(THINGS)
    a, b, c = rng.randint(3, 40), rng.randint(2, 20), rng.randint(2, 15)
    kind = seed % 4
    if kind == 0:
        return f"{name} has {a} {thing} and buys {b} more. How many {thing} does {name} have now?", a + b
    if kind == 1:
        return f"{name} has {a} {thing} and gives away {b}. How many {thing} does {name} have left?", a - b
    if kind == 2:
        return f"{name} has {b} boxes with {c} {thing} in each box. How many {thing} does {name} have in total?", b * c
    total = a * c
    return f"{name} has {total} {thing} shared equally into {a} bags. How many {thing} are in each bag?", c


def ask(port: int, text: str, delay: float, results: list, index: int) -> None:
    time.sleep(delay)
    body = json.dumps(
        {
            "model": "qwen4-35b",
            "messages": [
                {
                    "role": "user",
                    "content": f"{text} Give only the final numeric answer.",
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as response:
        payload = json.load(response)
    results[index] = payload["choices"][0]["message"]["content"]


def main() -> None:
    port, output = int(sys.argv[1]), sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    concurrency = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    results: list[str | None] = [None] * count
    threads, correct, start = [], 0, time.perf_counter()
    for index in range(count):
        text, _ = problem(index)
        thread = threading.Thread(target=ask, args=(port, text, index * 0.05, results, index))
        thread.start()
        threads.append(thread)
        while sum(thread.is_alive() for thread in threads) >= concurrency:
            time.sleep(0.05)
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - start
    wrong = []
    for index in range(count):
        _, expected = problem(index)
        answer = results[index] or ""
        # The chat reply holds one answer; take its last number.
        numbers = re.findall(r"-?\d+", answer.replace(",", ""))
        got = float(numbers[-1]) if numbers else None
        if got == float(expected):
            correct += 1
        else:
            wrong.append({"index": index, "expected": expected, "got": got, "tail": answer[-160:]})
    print(f"port {port}: {correct}/{count} correct in {wall:.1f}s ({correct / count:.1%})")
    for item in wrong[:5]:
        print(f"  wrong: expected {item['expected']} got {item['got']}: ...{item['tail'][-110:]!r}")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump({"correct": correct, "count": count, "wall_s": wall, "wrong": wrong}, handle, ensure_ascii=False)


if __name__ == "__main__":
    main()
