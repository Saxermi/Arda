"""Single-process Float64 expression timings and peak RSS on Linux."""

import argparse
from pathlib import Path
import resource
from statistics import median
import subprocess
import tempfile
from time import perf_counter


CASES = {
    "eager": ("nil", "point(a,b,c)", 20.0),
    "ace": ('cplan.plan("graph",l.add(l.input(c),l.mul(l.input(a),l.input(b))))',
            "cplan.execute(plan)", 20.0),
    "ir": ("i.compile(point,[a,b,c])", "i.execute(plan)", 20.0),
    "unoptimized": ('i.compile(reuse,[a,b,c],{"optimize":false})', "i.execute(plan)", 36.0),
    "reuse": ("i.compile(reuse,[a,b,c])", "i.execute(plan)", 36.0),
    "jit": ('i.compile(point,[a,b,c],{"engine":"jit"})', "i.execute(plan)", 20.0),
    "jit_reuse": ('i.compile(reuse,[a,b,c],{"engine":"jit"})', "i.execute(plan)", 36.0),
    "parallel_reuse": ('i.compile(reuse,[a,b,c],{"threads":2})', "i.execute(plan)", 36.0),
}


def arda(args):
    build_plan, run, expected = CASES[args.case]
    use_ir = run == "i.execute(plan)"
    module = "import ir as i" if use_ir else ""
    if args.case == "eager":
        info = 'print("direct","-")'
    else:
        explain = 'i.inspect(plan)["plan"]' if use_ir else "cplan.explain(plan)"
        info = f'let info = {explain}\nprint(info["kernel"],info["workspace_bytes"])'
    cold = 'print("- - -")'
    if args.case in ("jit", "jit_reuse", "parallel_reuse"):
        cold = """
let cold_start = monotonic()
let initial = i.run(plan)
print(monotonic()-cold_start,initial["threads"],initial["workspace_bytes"])
"""
        if args.case.startswith("jit"):
            cold += 'if initial["engine"] != "jit":\n    raise "JIT backend did not run"\n'
        else:
            cold += 'if initial["threads"] != 2:\n    raise "two native threads required"\n'
        cold += "initial = nil"
    source = f"""
import tensor as t
import compute as cplan
import lazy as l
{module}
def point(a,b,c):
    return c+a*b
def reuse(a,b,c):
    let unused = a-c
    let factor = 1.5*4.0
    return (a*b+a*b)+factor
let a = t.zeros([{args.elements}],"float64")+3.0
let b = t.zeros([{args.elements}],"float64")+5.0
let c = t.zeros([{args.elements}],"float64")+5.0
let plan = nil
for sample in range({args.samples}):
    plan = nil
    collect()
    let start = monotonic()
    plan = {build_plan}
    print(monotonic()-start)
{info}
{cold}
for sample in range({args.samples+2}):
    collect()
    let start = monotonic()
    let result = {run}
    let elapsed = monotonic()-start
    if t.sum(result) != {expected}*{args.elements}:
        raise "incorrect result"
    result = nil
    if sample >= 2:
        print(elapsed)
"""
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "benchmark.arda"
        script.write_text(source, encoding="utf-8")
        output = subprocess.check_output([args.arda, script], text=True)
    lines = output.splitlines()
    plan = list(map(float, lines[:args.samples]))
    kernel, workspace = lines[args.samples].split()
    cold_time, threads, actual_workspace = lines[args.samples + 1].split()
    first = float(cold_time) if cold_time != "-" else None
    if first is not None:
        workspace = actual_workspace
        kernel = "jit" if args.case.startswith("jit") else f"{kernel}/{threads}"
    samples = list(map(float, lines[args.samples + 2:]))
    return samples, median(plan) if args.case != "eager" else None, kernel, workspace, first


def numpy(args):
    import numpy as np

    a = np.full(args.elements, 3.0)
    b = np.full(args.elements, 5.0)
    c = np.full(args.elements, 5.0)
    samples = []
    for index in range(args.samples + 2):
        start = perf_counter()
        result = c+a*b
        elapsed = perf_counter()-start
        assert np.sum(result) == 20.0*args.elements
        del result
        if index >= 2:
            samples.append(elapsed)
    return samples, None, "ufunc", "-", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*CASES, "numpy"))
    parser.add_argument("--arda", default="./arda")
    parser.add_argument("--elements", default=1048576, type=int)
    parser.add_argument("--samples", default=15, type=int)
    args = parser.parse_args()
    if args.elements < 1 or args.samples < 1:
        parser.error("elements and samples must be positive")
    samples, plan, kernel, workspace, first = numpy(args) if args.case == "numpy" else arda(args)
    who = resource.RUSAGE_SELF if args.case == "numpy" else resource.RUSAGE_CHILDREN
    peak_kib = resource.getrusage(who).ru_maxrss
    compile_us = "-" if plan is None else f"{plan * 1e6:.2f}"
    cold = "-" if first is None else f"{first * 1e3:.3f}"
    print(f"{args.case:15} {median(samples) * 1e3:8.3f} ms  "
          f"{kernel:>8}  plan {compile_us:>7} us  first {cold:>7} ms  "
          f"workspace {workspace:>6} B  peak {peak_kib} KiB")


if __name__ == "__main__":
    main()
