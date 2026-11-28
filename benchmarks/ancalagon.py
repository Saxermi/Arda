"""Local Ancalagon device and distributed PCG comparisons."""

import argparse
import os
from pathlib import Path
import resource
import shlex
import statistics
import subprocess
import tempfile


def hybrid(backend, count, runs):
    offload = 0 if backend == "cpu" else count // 2
    return f"""
import device as d
import tensor as t
let n = {count}
let a = t.zeros([n],"float64")+2.0
let b = t.zeros([n],"float64")+3.0
let offload = {offload}
for i in range({runs + 2}):
    collect()
    let start = monotonic()
    let report = d.hybrid_axpy(a,b,0.5,"{backend}",offload,16384)
    let seconds = monotonic()-start
    if t.sum(report["value"]) != 4*n:
        raise "hybrid result mismatch"
    if i >= 2:
        print(seconds,report["upload_bytes"],report["download_bytes"],
              report["device_workspace_bytes"],report["wait_seconds"])
"""


def poisson(width, block, runs):
    return f"""
import mpi
import dist as d
import tensor as t
let world = mpi.init()
let rank = mpi.rank(world)
let n = {width * width}
let rows = d.partition(world,n)
let a = d.poisson(world,{width},{width})
let exact = []
for j in range(rows["start"],rows["stop"]):
    push(exact,(17*j%97-48)/32.0)
let x = d.vector(world,n,t.array(exact,"float64"))
let b = d.spmv(world,a,x)
for i in range({runs + 1}):
    collect()
    mpi.barrier(world)
    let start = monotonic()
    let solved = d.pcg(world,a,b,{{"rtol":0.00000000001,"block":{block}}})
    let seconds = mpi.allreduce(world,monotonic()-start,"max")
    if not solved["converged"]:
        raise "distributed PCG did not converge"
    if rank == 0 and i >= 1:
        print(seconds,solved["iterations"],solved["relative_residual"])
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("hybrid", "poisson"))
    parser.add_argument("--arda", type=Path, default=Path("./arda"))
    parser.add_argument("--backend", choices=("cpu", "opencl_cpu", "opencl"), default="cpu")
    parser.add_argument("--elements", type=int, default=131073)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--mpiexec", default=os.environ.get("MPIEXEC", "mpirun"))
    parser.add_argument("--mpi-flags", default=os.environ.get("MPIEXEC_FLAGS", ""))
    args = parser.parse_args()
    if min(args.elements, args.ranks, args.grid, args.runs) < 1 or not 0 <= args.block <= 64:
        parser.error("sizes and repeat counts must be positive and block must be 0..64")
    prefix = []
    if args.mode == "hybrid":
        source = hybrid(args.backend, args.elements, args.runs)
    else:
        source = poisson(args.grid, args.block, args.runs)
        prefix = shlex.split(args.mpiexec) + shlex.split(args.mpi_flags) + ["-n", str(args.ranks)]
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "measure.arda"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run([*prefix, args.arda.resolve(), script], cwd=directory,
                                capture_output=True, text=True, timeout=150)
        if result.returncode:
            raise RuntimeError(result.stderr)
    rows = [list(map(float, line.split())) for line in result.stdout.splitlines()]
    if len(rows) != args.runs:
        raise ValueError(f"unexpected number of samples: {result.stdout}")
    medians = list(map(statistics.median, zip(*rows)))
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if args.mode == "hybrid":
        print(f"{args.backend} {args.elements} elements  {medians[0]*1000:.3f} ms  "
              f"{medians[1]+medians[2]:.0f} transfer B  {medians[3]:.0f} device B  "
              f"{medians[4]*1000:.3f} ms host wait  {rss} KiB max child RSS")
    else:
        print(f"{args.ranks} ranks block={args.block}  {medians[0]*1000:.3f} ms  "
              f"{medians[1]:.0f} iterations  {max(row[2] for row in rows):.3g} max relative residual  "
              f"{rss} KiB max child RSS")


if __name__ == "__main__":
    main()
