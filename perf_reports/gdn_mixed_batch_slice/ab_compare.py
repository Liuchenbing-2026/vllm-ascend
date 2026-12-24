"""Compare two runs of ab_client.py: output agreement and throughput.

    python3 ab_compare.py BASE_JSON MODIFIED_JSON
"""

import json
import sys


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as handle:
        base = json.load(handle)["rounds"]
    with open(sys.argv[2], encoding="utf-8") as handle:
        modified = json.load(handle)["rounds"]
    for index, (left, right) in enumerate(zip(base, modified, strict=True)):
        tag = "warmup" if left["warmup"] else f"round {index}"
        same = sum(a == b for a, b in zip(left["texts"], right["texts"], strict=True))
        total = len(left["texts"])
        print(
            f"{tag}: identical outputs {same}/{total}; "
            f"output tok/s {left['output_tok_per_s']} -> {right['output_tok_per_s']}; "
            f"p50 latency {left['latency_p50_s']}s -> {right['latency_p50_s']}s; "
            f"wall {left['wall_s']}s -> {right['wall_s']}s"
        )
        for request, (a, b) in enumerate(zip(left["texts"], right["texts"], strict=True)):
            if a != b:
                print(f"  request {request} differs:\n    base: {a[:160]!r}\n    mod:  {b[:160]!r}")
    for name, rounds in (("base", base), ("modified", modified)):
        digests = [
            f"{'warmup' if round_['warmup'] else 'measured'}:{round_['outputs_sha256'][:12]}" for round_ in rounds
        ]
        print(f"{name} output digests by round: {digests}")


if __name__ == "__main__":
    main()
