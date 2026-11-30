"""Compare sustained single-thread Float64 GEMM with verified binary outputs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from cpu_baseline import THREAD_ENV, save_tensor


def numpy_worker(root, size, duration):
    import numpy as np

    a = np.memmap(root / "a.atn", dtype="<f8", mode="r", offset=128, shape=(size, size))
    b = np.memmap(root / "b.atn", dtype="<f8", mode="r", offset=128, shape=(size, size))
    result = a @ b
    count = 0
    start = perf_counter()
    while True:
        result = np.matmul(a, b)
        count += 1
        elapsed = perf_counter() - start
        if elapsed >= duration:
            break
    save_tensor(root / "numpy.atn", result)
    print(count, elapsed)


def arda_source(duration):
    return f"""
import tensor as t
let a = t.mmap("a.atn")
let b = t.mmap("b.atn")
let result = t.matmul(a,b)
let count = 0
let start = monotonic()
let elapsed = 0.0
while elapsed < {duration!r}:
    result = t.matmul(a,b)
    count = count+1
    elapsed = monotonic()-start
t.save("arda.atn",result)
print(count,elapsed)
"""


def rapl_sample():
    counters = {}
    for path in Path("/sys/class/powercap").glob("*-rapl:*"):
        try:
            name = (path / "name").read_text().strip()
            if name.startswith("package-"):
                value = int((path / "energy_uj").read_text())
                limit = int((path / "max_energy_range_uj").read_text())
                if 0 <= value < limit:
                    counters[path.name] = value, limit
        except (OSError, ValueError):
            continue
    return counters


def energy_delta(before, after):
    if not before or before.keys() != after.keys():
        return None
    if any(limit != after[key][1] for key, (_, limit) in before.items()):
        return None
    return sum((after[key][0] - value) % limit
               for key, (value, limit) in before.items()) / 1e6


def measure(command, cwd, timer, duration, env):
    stats = cwd / "time.txt"
    before = rapl_sample()
    started = perf_counter()
    result = subprocess.run([timer, "-f", "%M %I %O", "-o", stats, *command],
                            cwd=cwd, env=env, capture_output=True, text=True, check=True,
                            timeout=duration + 120)
    process_seconds = perf_counter() - started
    joules = energy_delta(before, rapl_sample())
    count, elapsed = result.stdout.split()
    count, elapsed = int(count), float(elapsed)
    if count < 1 or not math.isfinite(elapsed) or elapsed < duration or elapsed > process_seconds:
        raise ValueError(f"invalid benchmark progress: {result.stdout}")
    rss, inputs, outputs = map(int, stats.read_text().split())
    return {"products": count, "workload_seconds": elapsed, "process_seconds": process_seconds,
            "peak_rss_kib": rss, "fs_inputs": inputs, "fs_outputs": outputs,
            "rapl_package_joules_process": joules}


def optional_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arda", type=Path, default=Path("arda"))
    parser.add_argument("--time", default=shutil.which("time"))
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--seed", type=int, default=28102)
    args = parser.parse_args()
    if not args.time or not 16 <= args.size <= 2048 or not 0.25 <= args.seconds <= 60:
        parser.error("require GNU time, a size of 16..2048 and a duration of 0.25..60 seconds")
    if args.cpu not in os.sched_getaffinity(0) or args.seed < 0:
        parser.error("require an available CPU and nonnegative seed")
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update(THREAD_ENV)
    env = {**os.environ, "LC_ALL": "C"}
    import numpy as np

    binary = args.arda.resolve(strict=True)
    timer = Path(args.time).resolve(strict=True)
    rng = np.random.default_rng(args.seed)
    a, b = (rng.integers(-16, 17, size=(args.size, args.size)).astype(np.float64) / 16
            for _ in range(2))
    expected = a @ b
    with tempfile.TemporaryDirectory(prefix="arda-performance-") as directory:
        root = Path(directory)
        save_tensor(root / "a.atn", a)
        save_tensor(root / "b.atn", b)
        program = root / "matrix.arda"
        program.write_text(arda_source(args.seconds), encoding="utf-8")
        commands = {
            "arda": [binary, program],
            "numpy": [sys.executable, Path(__file__).resolve(), "--numpy-worker",
                      root, str(args.size), str(args.seconds)],
        }
        runs = {}
        for name, command in commands.items():
            report = measure(command, root, timer, args.seconds, env)
            path = root / (name + ".atn")
            if path.stat().st_size != 128 + 8 * args.size**2:
                raise ValueError(f"unexpected {name} result file size")
            actual = np.fromfile(path, dtype="<f8", offset=128).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected)
            report["gflops"] = 2 * args.size**3 * report["products"] / report["workload_seconds"] / 1e9
            runs[name] = report

    with binary.open("rb") as image:
        digest = hashlib.file_digest(image, "sha256").hexdigest()
    print(json.dumps({
        "schema": 1, "platform": platform.platform(), "cpu_affinity": args.cpu,
        "cpu_quota": optional_text("/sys/fs/cgroup/cpu.max"),
        "memory_limit": optional_text("/sys/fs/cgroup/memory.max"),
        "arda_version": subprocess.check_output([binary, "--version"], text=True).strip(),
        "arda_sha256": digest,
        "arda_build_flags": optional_text(binary.with_name("flags.txt")),
        "numpy_version": np.__version__, "numpy_configuration": np.__config__.CONFIG,
        "threads": THREAD_ENV, "shape": [args.size, args.size], "seed": args.seed,
        "requested_seconds_per_engine": args.seconds, "measurements": runs,
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--numpy-worker":
        numpy_worker(Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    else:
        main()
