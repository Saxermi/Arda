"""Paired, matched-accuracy Krylov timings against the production revision."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


TOLERANCE = 1e-10
SOLVES = 12
MPI_SOLVES = 8
CSR_SIZE = 4096


def tensor_file(path, value):
    dims = value.shape + (0,) * (8 - value.ndim)
    header = struct.pack("<8sBBB5x2Q8Q32x", b"ARDATEN1", 8, value.ndim, 1, 128,
                         value.size * 8, *dims)
    path.write_bytes(header + np.asarray(value, dtype="<f8").tobytes())


def tridiagonal_product(x):
    y = 4 * x
    y[:-1] -= x[1:]
    y[1:] -= x[:-1]
    return y


def timed_program(matrix, method):
    return f"""import solver as s
import tensor as t
import sparse as sp
import compute as c
let matrix = {matrix}
let rhs = t.mmap("b.atn")
let options = {{"tol":{TOLERANCE}}}
let result = s.solve("{method}",matrix,rhs,options)
let start = monotonic()
for i in range({SOLVES}):
    result = s.solve("{method}",matrix,rhs,options)
let elapsed = monotonic()-start
print(elapsed,result["converged"],result["iterations"],result["workspace_bytes"],
      c.memory_stats()["peak_budgeted_bytes"])
t.save("x.atn",result["solution"])
"""


def timed_mpi_program():
    return f"""import dist as d
import mpi as m
import tensor as t
import compute as c
let world = m.init()
let rank = m.rank(world)
let layout = d.partition(world,{CSR_SIZE})
let offsets = [0]
let columns = []
let values = []
for row in range(layout["start"],layout["stop"]):
    if row > 0:
        push(columns,row-1)
        push(values,-1)
    push(columns,row)
    push(values,4)
    if row+1 < {CSR_SIZE}:
        push(columns,row+1)
        push(values,-1)
    push(offsets,len(columns))
let matrix = d.csr(world,{CSR_SIZE},{CSR_SIZE},offsets,columns,values)
let rhs = d.vector(world,{CSR_SIZE},t.array(t.tolist(t.mmap(f"b{{rank}}.atn")),"float64"))
let options = {{"rtol":{TOLERANCE},"block":0}}
let result = d.pcg(world,matrix,rhs,options)
m.barrier(world)
let start = monotonic()
for i in range({MPI_SOLVES}):
    result = d.pcg(world,matrix,rhs,options)
let elapsed = monotonic()-start
print(rank,elapsed,result["converged"],result["iterations"],
      c.memory_stats()["peak_budgeted_bytes"])
t.save(f"x{{rank}}.atn",d.local(result["x"]))
"""


def read_solution(path):
    return np.fromfile(path, offset=128, dtype="<f8")


def measure(binary, directory, cpus, rhs, exact, product, mpi):
    affinity = ",".join(str(cpu) for cpu in cpus)
    command = ["taskset", "-c", affinity]
    if mpi:
        command += ["mpirun", "--oversubscribe", "--bind-to", "none", "-n", "2"]
        command += ["sh", "-c",
                    'cpu=$1; [ "$OMPI_COMM_WORLD_LOCAL_RANK" = 0 ] || cpu=$2; '
                    'shift 2; exec taskset -c "$cpu" "$@"',
                    "rank-affinity", str(cpus[0]), str(cpus[1])]
    completed = subprocess.run(command + [str(binary), "bench.arda"], cwd=directory,
                               text=True, capture_output=True, timeout=20)
    if completed.returncode:
        raise RuntimeError(f"{binary} failed: {completed.stderr}")
    if mpi:
        rows = sorted(line.split() for line in completed.stdout.splitlines())
        assert [row[0] for row in rows] == ["0", "1"]
        assert all(row[2] == "nae" and row[3] == rows[0][3] for row in rows)
        elapsed = max(float(row[1]) for row in rows)
        iterations = int(rows[0][3])
        workspace = (4 * (CSR_SIZE // 2) + 2) * 8
        peak = max(int(row[4]) for row in rows)
        solution = np.concatenate([read_solution(directory / f"x{rank}.atn") for rank in range(2)])
    else:
        seconds, flag, count, workspace, peak = completed.stdout.split()
        assert flag == "nae"
        solution = read_solution(directory / "x.atn")
        elapsed, iterations, workspace, peak = float(seconds), int(count), int(workspace), int(peak)
    residual = float(np.linalg.norm(rhs - product(solution)) / np.linalg.norm(rhs))
    error = float(np.max(np.abs(solution - exact)))
    if residual > 1.001 * TOLERANCE or error > 1e-8:
        raise RuntimeError(f"{binary} failed reference checks: residual {residual}, error {error}")
    return {"ms": 1000 * elapsed, "iterations": iterations, "workspace_bytes": workspace,
            "peak_budgeted_bytes": peak, "relative_residual": residual, "max_solution_error": error}


def comparison(builds, directory, cpus, rhs, exact, product, pairs, mpi=False):
    samples = {name: [] for name in builds}
    for index in range(pairs):
        order = tuple(builds) if index % 2 == 0 else tuple(reversed(builds))
        for name in order:
            samples[name].append(measure(builds[name], directory, cpus, rhs, exact, product, mpi))
    medians = {name: statistics.median(row["ms"] for row in rows) for name, rows in samples.items()}
    return {"solves_per_sample": MPI_SOLVES if mpi else SOLVES, "median_ms": medians,
            "ratio": medians["candidate"] / medians["baseline"], "samples": samples}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--mpi", nargs=2, type=Path, metavar=("BASELINE_MPI", "CANDIDATE_MPI"))
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    builds = {name: getattr(args, name).resolve(strict=True) for name in ("baseline", "candidate")}
    seed = 61359
    rng = np.random.default_rng(seed)
    triangle = np.triu(rng.integers(-2, 3, (160, 160)).astype(float) / 64, k=1)
    dense = triangle + triangle.T
    dense += np.diag(2 + np.abs(dense).sum(axis=1))
    dense_exact = ((np.arange(160) * 13 % 17) - 8) / 8.0
    sparse_exact = ((np.arange(CSR_SIZE) * 13 % 17) - 8) / 8.0
    dense_rhs, sparse_rhs = dense @ dense_exact, tridiagonal_product(sparse_exact)
    dense_product = dense.__matmul__
    cpus = [args.cpu]
    results = {}
    with TemporaryDirectory(prefix="arda-cycle003-krylov-") as scratch:
        directory = Path(scratch)
        tensor_file(directory / "a.atn", dense)
        tensor_file(directory / "b.atn", dense_rhs)
        packed = 't.to_numc(t.mmap("a.atn"))'
        for case, matrix, method in (("dense_cg", packed, "cg"), ("dense_gmres", packed, "gmres"),
                                     ("typed_cg", 't.mmap("a.atn")', "cg")):
            (directory / "bench.arda").write_text(timed_program(matrix, method))
            results[case] = comparison(
                builds, directory, cpus, dense_rhs, dense_exact, dense_product, args.pairs)
        tensor_file(directory / "b.atn", sparse_rhs)
        (directory / "bench.arda").write_text(timed_program(f"sp.tridiag({CSR_SIZE},-1,4,-1)", "cg"))
        results["csr_cg"] = comparison(
            builds, directory, cpus, sparse_rhs, sparse_exact, tridiagonal_product, args.pairs)
        if args.mpi:
            mpi_builds = dict(zip(builds, (path.resolve(strict=True) for path in args.mpi)))
            for rank, shard in enumerate(np.split(sparse_rhs, 2)):
                tensor_file(directory / f"b{rank}.atn", shard)
            (directory / "bench.arda").write_text(timed_mpi_program())
            cpus = sorted(os.sched_getaffinity(0))[:2]
            results["mpi_cg"] = comparison(
                mpi_builds, directory, cpus, sparse_rhs, sparse_exact, tridiagonal_product,
                args.pairs, mpi=True)
    print(json.dumps({"cpu": args.cpu, "mpi_cpu_affinity": cpus if args.mpi else None,
                      "seed": seed, "dense_shape": list(dense.shape), "csr_size": CSR_SIZE,
                      "tolerance": TOLERANCE, "pairs": args.pairs, "results": results}, indent=2))


if __name__ == "__main__":
    main()
