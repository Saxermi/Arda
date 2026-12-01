"""Alternate pinned portable runs of an eight-solve dense LSQR workload."""

import argparse
import os
from pathlib import Path
import random
import resource
from statistics import median
import subprocess
import tempfile
from time import perf_counter


def write_workload(path):
    rows, columns = 160, 64
    generator = random.Random(20026001)
    matrix = [[generator.randint(-9, 9) + (80 if i == j else 0)
               for j in range(columns)] for i in range(rows)]
    x = [(column % 13 - 6) / 8 for column in range(columns)]
    b = [sum(a * v for a, v in zip(row, x)) for row in matrix]
    path.write_text(f'''import numc as n
import solver as s
let a = n.array({matrix})
let b = n.array({b})
let x = n.array({x})
let good = true
for k in range(8):
    let q = s.solve("lsqr",a,b,{{"tol":1e-11}})
    good = good and q["converged"] and n.norm(q["solution"]-x)<1e-8
print(good)
''', encoding="utf-8")


def time_one(binary, source):
    start_cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    start = perf_counter()
    run = subprocess.run([binary, source], capture_output=True, check=True, text=True, timeout=10)
    wall = perf_counter() - start
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - start_cpu
    if run.stdout.strip() not in ("nae", "true"):
        raise AssertionError(run.stdout)
    return wall, cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    candidate, baseline = (path.resolve(strict=True) for path in (args.candidate, args.baseline))
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    samples = {binary: [] for binary in (baseline, candidate)}
    with tempfile.TemporaryDirectory(prefix="arda-cycle002-timing-") as folder:
        source = Path(folder) / "timing.arda"
        write_workload(source)
        for binary in (baseline, candidate):
            time_one(binary, source)
        for trial in range(12):
            order = (baseline, candidate) if trial % 2 == 0 else (candidate, baseline)
            for binary in order:
                samples[binary].append(time_one(binary, source))
    print("Pinned CPU", cpu)
    for label, binary in (("baseline", baseline), ("candidate", candidate)):
        values = samples[binary]
        print(label, "median milliseconds wall, user CPU:",
              tuple(1000 * median(column) for column in zip(*values)))
        print(label, "raw wall/user seconds:", values)


if __name__ == "__main__":
    main()
