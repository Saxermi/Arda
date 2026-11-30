"""Measure AMDE metadata overhead with verified, interleaved Linux process runs."""
import argparse
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
from time import perf_counter


def workloads(scale=1):
    calls = 500_000 * scale
    products = 8 * scale
    definitions = "\n".join(
        f"caro f{i}(x):\n    esta y = x*x\n    nan y+{i}"
        for i in range(2000)
    )
    return {
        "startup": ("pedo(1)\n", "1"),
        "compile_definitions": (definitions + "\npedo(f1999(3))\n", "2008"),
        "vm_calls": (f"""
caro f(x):
    nan x+1
esta i = 0
esta total = 0
# timing-start
tenna i < {calls}:
    total = total + f(i)
    i = i+1
# timing-stop
pedo(total)
""", str(calls * (calls + 1) // 2)),
        "dense_matmul": (f"""
tol numc as nc
esta a = nc.ones(256,256)
esta b = nc.ones(256,256)
esta c = nc.matmul(a,b)
# timing-start
an i in range({products}):
    c = nc.matmul(a,b)
# timing-stop
pedo(nc.at(c,[255,255]))
""", "256"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path,
                        default=Path(__file__).resolve().parents[1] / "arda")
    parser.add_argument("--baseline", type=Path,
                        help="Optional separately built Arda 0.15.3 executable")
    parser.add_argument("--time", default=shutil.which("time"), help="GNU time executable")
    parser.add_argument("--noise-control", action="store_true", help="duplicate disabled mode")
    parser.add_argument("--solver", action="store_true", help="include the current sparse solver API")
    parser.add_argument("--kernel-times", action="store_true",
                        help="also measure marked work with Arda's monotonic clock")
    parser.add_argument("--work-scale", type=int, default=1)
    parser.add_argument("--baseline-mathdoc", choices=("default", "none"), default="default")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--cpu", type=int, help="Optional Linux CPU affinity")
    args = parser.parse_args()
    if args.rounds < 3 or not 1 <= args.work_scale <= 10:
        parser.error("require at least three rounds and a work scale of 1..10")
    timer = args.time
    if not timer:
        parser.error("GNU time must be available on PATH (Ubuntu package: time)")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    modes = {
        "compact": [str(args.current.resolve()), "--mathdoc=compact"],
        "none": [str(args.current.resolve()), "--mathdoc=none"],
    }
    if args.noise_control:
        modes["none-repeat"] = modes["none"]
    if args.baseline:
        modes["baseline"] = [str(args.baseline.resolve())]
        if args.baseline_mathdoc == "none":
            modes["baseline"].append("--mathdoc=none")
    cases = workloads(args.work_scale)
    if args.solver:
        cases["sparse_cg"] = (f"""
import solver as s
import sparse as sp
import tensor as t
let n = 12000
let a = sp.tridiag(n,-1,4,-1)
let rhs = t.zeros([n],"float64")+1.0
let valid = true
# timing-start
for repeat in range({12 * args.work_scale}):
    let solved = s.solve("cg",a,rhs,{{"tol":1e-11}})
    valid = valid and solved["converged"] and s.verify(a,rhs,solved["solution"],{{"tol":1e-11}})["verified"]
# timing-stop
print(valid)
""", "nae")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", LC_ALL="C")
    rng = random.Random(42)
    print(platform.platform(), platform.machine(), "Python", platform.python_version())
    if hasattr(os, "sched_getaffinity"):
        print("CPU affinity:", sorted(os.sched_getaffinity(0)))
    for label, command in modes.items():
        version = subprocess.check_output([command[0], "--version"], text=True).strip()
        print(label, version, command[0])
    print("Wall time includes GNU time wrapper, startup, compilation and execution.")
    print("Peak RSS in KiB; one warmup per workload and mode; raw interleaved samples.")
    with tempfile.TemporaryDirectory(prefix="arda-amde-") as directory:
        root = Path(directory)
        rss_file = root / "rss.txt"
        for name, (source, expected) in cases.items():
            internal = args.kernel_times and "# timing-start" in source
            if internal:
                source = source.replace("# timing-start", "let benchmark_start = monotonic()")
                source = source.replace("# timing-stop", "let benchmark_seconds = monotonic()-benchmark_start")
                source += "\nprint(benchmark_seconds)\n"
            script = root / (name + ".arda")
            script.write_text(source, encoding="utf-8")
            samples = {label: [] for label in modes}

            def run(label):
                command = [timer, "-f", "%M", "-o", str(rss_file),
                           *modes[label], str(script)]
                start = perf_counter()
                result = subprocess.run(command, env=env, capture_output=True,
                                        text=True, check=True, timeout=120)
                elapsed = (perf_counter() - start) * 1000
                lines = result.stdout.splitlines()
                workload_ms = None
                if internal:
                    workload_ms = 1000 * float(lines.pop())
                    if not math.isfinite(workload_ms) or not 0 < workload_ms <= elapsed:
                        raise RuntimeError(f"invalid workload timing {workload_ms}")
                if "\n".join(lines) != expected:
                    raise RuntimeError((name, label, expected, result.stdout))
                return elapsed, int(rss_file.read_text().strip()), workload_ms

            for label in modes:
                run(label)
            for _ in range(args.rounds):
                order = list(modes)
                rng.shuffle(order)
                for label in order:
                    samples[label].append(run(label))
            print("\n" + name)
            medians = {}
            inner_medians = {}
            for label, values in samples.items():
                times, rss, inner = zip(*values)
                medians[label] = statistics.median(times)
                print(f"  {label:9s} ms median={medians[label]:.3f} "
                      f"range=[{min(times):.3f},{max(times):.3f}] "
                      f"RSS median={statistics.median(rss):.0f} "
                      f"range=[{min(rss)},{max(rss)}]")
                print("    raw (ms, KiB): " +
                      ", ".join(f"({t:.3f},{m})" for t, m, _ in values))
                if internal:
                    inner_medians[label] = statistics.median(inner)
                    print(f"    workload ms median={inner_medians[label]:.3f} "
                          f"range=[{min(inner):.3f},{max(inner):.3f}]")
            print(f"  compact vs none wall time: "
                  f"{100 * (medians['compact'] / medians['none'] - 1):+.2f}%")
            if internal:
                print(f"  compact vs none workload: "
                      f"{100 * (inner_medians['compact'] / inner_medians['none'] - 1):+.2f}%")
                if "none-repeat" in inner_medians:
                    print(f"  disabled A/A workload difference: "
                          f"{100 * (inner_medians['none-repeat'] / inner_medians['none'] - 1):+.2f}%")
            if "none-repeat" in medians:
                print(f"  disabled A/A difference: "
                      f"{100 * (medians['none-repeat'] / medians['none'] - 1):+.2f}%")
            if "baseline" in medians:
                compared = "none" if args.baseline_mathdoc == "none" else "compact"
                print(f"  {compared} vs baseline wall time: "
                      f"{100 * (medians[compared] / medians['baseline'] - 1):+.2f}%")
                if internal:
                    print(f"  {compared} vs baseline workload: "
                          f"{100 * (inner_medians[compared] / inner_medians['baseline'] - 1):+.2f}%")


if __name__ == "__main__":
    main()
