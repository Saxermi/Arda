"""Compare Arda's CPU Llama GGUF paths and a local llama.cpp reference."""

import argparse
import ast
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import numpy as np


def run(binary, args, root):
    result = subprocess.run([str(binary), *map(str, args)], cwd=root, text=True,
                            capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.splitlines()


def source(model, prompt, context, mode, batch, window, cache, forced):
    return f"""
import llm
import tensor as t
let start = monotonic()
let m = llm.open({json.dumps(str(model))},{{"weights":"{mode}","context":{context},
                 "batch_tokens":{batch},"io_bytes":{window},"cache_bytes":{cache}}})
print(monotonic()-start)
start = monotonic()
let ids = llm.encode(m,{json.dumps(prompt, ensure_ascii=False)})
let encode_seconds = monotonic()-start
print(ids)
print(encode_seconds)
let given = {forced}
let next = 0
for i in range(len(given)):
    start = monotonic()
    let logits = nil
    if i == 0:
        logits = llm.prefill(m,ids)
    else:
        logits = llm.step(m,given[i-1])
    let elapsed = monotonic()-start
    start = monotonic()
    next = llm.sample(logits)
    print(next,elapsed,monotonic()-start)
    t.save("arda-"+str(i)+".atn",logits)
print(llm.stats(m))
llm.close(m)
"""


def timings(items, n, encode_seconds):
    first, *steps = [float(row.split()[1]) for row in items]
    ttft = encode_seconds + first + float(items[0].split()[2])
    return (f"prefill_ms={first*1000:.3f} prefill_t/s={n/first:.2f} "
            f"tokenize_ms={encode_seconds*1000:.3f} ttft_ms={ttft*1000:.3f} ") + (
        f"decode_t/s={1/statistics.median(steps):.2f}" if steps else "decode_t/s=n/a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-model", type=Path,
                        help="optional second GGUF, such as a Float32 dequantized copy")
    parser.add_argument("--arda", default=Path("./arda"), type=Path)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--context", default=64, type=int)
    parser.add_argument("--steps", default=4, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--window", default=262144, type=int)
    parser.add_argument("--cache", default=65536, type=int)
    parser.add_argument("--modes", nargs="+", choices=("resident", "mapped", "stream"),
                        default=("resident", "mapped", "stream"))
    parser.add_argument("--logit-atol", default=None, type=float,
                        help="optional maximum allowed difference from llama.cpp")
    args = parser.parse_args()
    model, arda, reference = args.model.resolve(), args.arda.resolve(), args.reference.resolve()
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        reference_model = args.reference_model.resolve() if args.reference_model else model
        token_line, reference_encode, *llama = run(
            reference, [reference_model, args.context, args.steps, args.prompt], root)
        rss = int(llama.pop())
        tokens = list(map(int, token_line.split()))
        forced = [int(row.split()[0]) for row in llama]
        target = [np.fromfile(root/f"reference-{i}.bin", dtype="<f4").astype("float64")
                  for i in range(len(llama))]
        print(f"token_ids={tokens} reference_ids={forced}")
        print(f"llama.cpp {timings(llama, len(tokens), float(reference_encode))} peak_RSS_KiB={rss}")
        baseline = None
        for mode in args.modes:
            program = root/"evaluate.arda"
            program.write_text(source(model, args.prompt, args.context, mode, args.batch,
                                      args.window, args.cache, forced), encoding="utf-8")
            opened, ids, encode, *lines = run(arda, [program], root)
            stat = lines.pop()
            if ast.literal_eval(ids) != tokens:
                raise ValueError(f"tokenizer difference: {ids} vs {tokens}")
            output = [np.fromfile(root/f"arda-{i}.atn", dtype="<f8", offset=128)
                      for i in range(len(llama))]
            if baseline is not None:
                np.testing.assert_array_equal(output, baseline)
            else:
                baseline = output
            delta = np.asarray(output)-np.asarray(target)
            absmax = np.max(np.abs(delta))
            if args.logit_atol is not None and absmax > args.logit_atol:
                raise ValueError(f"logit difference {absmax} exceeds {args.logit_atol}")
            argmax = [int(row.split()[0]) for row in lines]
            print(f"{mode:8s} {timings(lines, len(tokens), float(encode))} open_ms={1000*float(opened):.3f} "
                  f"argmax_matches={sum(a == b for a,b in zip(argmax, forced))}/{len(forced)} "
                  f"logit_max_abs={absmax:.6g} logit_rmse={np.sqrt(np.mean(delta**2)):.6g}")
            counters = dict(re.findall(r'"([a-z_]+)": ([0-9.e+-]+)', stat))
            print("  "+" ".join(f"{key}={counters[key]}" for key in
                  ("kv_bytes", "scratch_bytes", "resident_weight_bytes", "mapped_bytes",
                   "window_bytes", "cache_bytes", "pread_bytes", "cache_hits",
                   "prefetch_hint_bytes", "read_seconds", "process_peak_rss_kib")
                  if key in counters))


if __name__ == "__main__":
    main()
