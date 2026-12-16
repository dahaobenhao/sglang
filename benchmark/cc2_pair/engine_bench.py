"""Single-request streaming CP8 A/B including scheduling, prefill and decode."""

import json
import os
import statistics
import sys
import time
from pathlib import Path

from full_model import arguments, input_ids

LENGTHS = (4096, 8192, 16384, 32768)
OUTPUT = 32
WARMUP, TRIALS = 2, 9


def generate(engine, ids):
    params = {"max_new_tokens": OUTPUT, "temperature": 0, "ignore_eos": True}
    start = time.perf_counter_ns()
    chunks = []
    for response in engine.generate(input_ids=ids, sampling_params=params, stream=True):
        stamp = time.perf_counter_ns()
        if response["output_ids"]:
            chunks.append((stamp, list(response["output_ids"])))
    if not chunks or len(chunks[0][1]) != 1:
        raise RuntimeError("Expected a single token in the first nonempty stream event")
    meta = response["meta_info"]
    if meta["prompt_tokens"] != len(ids) or meta.get("cached_tokens", 0):
        raise RuntimeError("Incorrect prompt length or unexpected prefix hit")
    # SGLang can return cumulative or incremental token lists.
    tokens = chunks[-1][1]
    if len(tokens) != OUTPUT:
        tokens = [t for _, chunk in chunks for t in chunk]
    if len(tokens) != OUTPUT or meta["completion_tokens"] != OUTPUT:
        raise RuntimeError("Incomplete decode stream")
    return tokens, (chunks[0][0] - start) * 1e-6, (chunks[-1][0] - start) * 1e-6


def run(path):
    from sglang.srt.entrypoints.engine import Engine

    engine = Engine(server_args=arguments())
    try:
        with open(path, "x") as log:
            for n in LENGTHS:
                ids = input_ids(0, n)
                trials = [generate(engine, ids) for _ in range(WARMUP + TRIALS)][
                    WARMUP:
                ]
                outputs, ttft, e2e = zip(*trials)
                if any(t != outputs[0] for t in outputs):
                    raise RuntimeError(f"Non-repeatable output at {n}")
                record = dict(
                    input_tokens=n,
                    output_ids=outputs[0],
                    pair=os.environ["SGLANG_DSV41_PAIR_CP"],
                    ttft_ms=ttft,
                    e2e_ms=e2e,
                    median_ttft_ms=statistics.median(ttft),
                    median_e2e_ms=statistics.median(e2e),
                    input_tokens_s=n * TRIALS * 1000 / sum(ttft),
                    decode_tokens_s=(OUTPUT - 1)
                    * TRIALS
                    * 1000
                    / (sum(e2e) - sum(ttft)),
                )
                print(json.dumps(record), file=log, flush=True)
                print("ENGINE_RESULT", record, flush=True)
    finally:
        engine.shutdown()


def compare(a, b):
    tables = [
        {
            x["input_tokens"]: x
            for x in map(json.loads, Path(f).read_text().splitlines())
        }
        for f in (a, b)
    ]
    results = []
    for n in LENGTHS:
        base, opt = (t[n] for t in tables)
        if (
            (base["pair"], opt["pair"]) != ("0", "1")
            or len(base["output_ids"]) != OUTPUT
            or base["output_ids"] != opt["output_ids"]
        ):
            raise RuntimeError(f"Invalid comparison at length {n}")
        result = {"input_tokens": n, "output_tokens": OUTPUT}
        for metric in (
            "median_ttft_ms",
            "median_e2e_ms",
            "input_tokens_s",
            "decode_tokens_s",
        ):
            result[f"base_{metric}"] = base[metric]
            result[f"pair_{metric}"] = opt[metric]
            result[f"{metric}_change_pct"] = 100 * (opt[metric] / base[metric] - 1)
        results.append(result)
    for result in results:
        print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        run(sys.argv[1])
