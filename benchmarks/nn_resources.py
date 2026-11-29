"""Compare full and tiled Conv2D and AdamW checkpoint publication on a CPU."""

import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONVOLUTION_SHAPE = (2, 29, 35, 8)
CHANNELS = 12
WEIGHTS = 131071


def conv_source(tiled, runs, rows, backward):
    op = f"nn.conv2d_tiled(x,w,nil,1,1,{rows})" if tiled else "nn.conv2d(x,w,nil,1,1)"
    loss = "nn.backward(t.sum(y),[x,w])" if backward else ""
    assign = "let x = ad.variable(image)\n    let w = ad.variable(kernel)" if backward else (
        "let x = image\n    let w = kernel")
    save_grads = (
        't.save("dx.atn",dx)\nt.save("dw.atn",dw)' if backward else "")
    gather = "dx = ad.grad(x)\n    dw = ad.grad(w)" if backward else ""
    return f"""
import nn
import ad
import tensor as t
import compute as c
let image = t.zeros({list(CONVOLUTION_SHAPE)},"float64")+0.37
let kernel = t.zeros([3,3,8,{CHANNELS}],"float64")+0.2
let actual = nil
let dx = nil
let dw = nil
for i in range({runs+1}):
    collect()
    {assign}
    let start = monotonic()
    let y = {op}
    {loss}
    let seconds = monotonic()-start
    actual = ad.value(y)
    {gather}
    if i >= 1:
        print(seconds)
print(c.memory_stats()["peak_budgeted_bytes"])
t.save("actual.atn",actual)
{save_grads}
"""


def optimizer_source(stream, runs, tile):
    step = (
        f'nn.adamw_stream("updated",p,g,old["state"],nil,{tile})' if stream else
        'let result = nn.adamw(p,g,old["state"])\n'
        '    nn.save("updated",result["parameters"],result["state"])'
    )
    return f"""
import nn
import tensor as t
import compute as c
let old = nn.map_state("seed")
let p = old["parameters"]
let g = [t.mmap("gradient.atn")]
for i in range({runs+1}):
    collect()
    let start = monotonic()
    {step}
    let seconds = monotonic()-start
    if i >= 1:
        print(seconds)
print(c.memory_stats()["peak_budgeted_bytes"])
"""


def run(binary, directory, source):
    script = directory/"bench.arda"
    script.write_text(source, encoding="utf-8")
    result = subprocess.run([binary, script], cwd=directory, capture_output=True, text=True,
                            timeout=120, check=True)
    values = result.stdout.splitlines()
    if values:
        ms = 1000*statistics.median(map(float, values[:-1]))
        return ms, int(values[-1])
    return None


def read_arrays(directory, backward):
    names = ("actual.atn", "dx.atn", "dw.atn") if backward else ("actual.atn",)
    return [np.fromfile(directory/name, dtype="<f8", offset=128) for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arda", type=Path, default=ROOT/"arda")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--tile-rows", type=int, default=32)
    parser.add_argument("--optimizer-tile", type=int, default=4096)
    args = parser.parse_args()
    if min(args.runs, args.tile_rows, args.optimizer_tile) < 1:
        parser.error("sizes and repeat counts must be positive")
    binary = args.arda.resolve()
    with tempfile.TemporaryDirectory() as workspace:
        directory = Path(workspace)
        for backward in (False, True):
            baseline = run(binary, directory, conv_source(False, args.runs, args.tile_rows, backward))
            expected = read_arrays(directory, backward)
            tiled = run(binary, directory, conv_source(True, args.runs, args.tile_rows, backward))
            actual = read_arrays(directory, backward)
            for actual_array, expected_array in zip(actual, expected):
                np.testing.assert_allclose(actual_array, expected_array, atol=3e-11, rtol=3e-13)
            delta = max(np.max(np.abs(x-y)) for x, y in zip(actual, expected))
            mode = "forward+backward" if backward else "forward"
            print(f"Conv2D {mode:16s} full={baseline[0]:.3f} ms tiled={tiled[0]:.3f} ms  "
                  f"tensor_peak={baseline[1]}/{tiled[1]} B  max_diff={delta:.3g}")

        run(binary, directory, f"""
import nn
import tensor as t
let p = [t.zeros([{WEIGHTS}],"float64")+1]
let g = [t.zeros([{WEIGHTS}],"float64")+0.02]
t.save("gradient.atn",g[0])
let state = nn.adamw(p,g,nil)
nn.save("seed",state["parameters"],state["state"])
""")
        baseline = run(binary, directory, optimizer_source(False, args.runs, args.optimizer_tile))
        expected = (directory/"updated").read_bytes()
        streamed = run(binary, directory, optimizer_source(True, args.runs, args.optimizer_tile))
        if (directory/"updated").read_bytes() != expected:
            raise ValueError("streamed optimizer checkpoint differs from resident update")
        print(f"AdamW + checkpoint   resident={baseline[0]:.3f} ms streamed={streamed[0]:.3f} ms  "
              f"tensor_peak={baseline[1]}/{streamed[1]} B  file={len(expected)} B  byte_equal=yes")


if __name__ == "__main__":
    main()
