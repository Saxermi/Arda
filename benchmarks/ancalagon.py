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


def cluster(width, height, runs):
    return f"""
import mpi
import dist as d
import tensor as t
let world = mpi.init()
let rank = mpi.rank(world)
let n = {width * height}
let rows = d.partition(world,n)
let a = d.poisson(world,{width},{height})
let x = d.vector(world,n,t.zeros([rows["local_rows"]],"float64")+1)
let topology = d.getTopology(world)
let profile = d.profile(world)
if rank == 0:
    let ring = 0.0
    if profile["source"] == "measured":
        ring = profile["payload_seconds"]
    print("layout",topology["nodes"],topology["ranks_on_node"],ring)
for i in range({runs + 2}):
    collect()
    mpi.barrier(world)
    let run = d.run_spmv(world,a,x)
    if d.sum(world,run["x"]) != {2 * (width + height)}:
        raise "Poisson stencil validation failed"
    if rank == 0 and i >= 2:
        let traffic = run["communication"]
        print("spmv",run["seconds"],run["halo_wait_seconds"],traffic["global_send_bytes"],
              traffic["nnz_balance"],run["node_workspace_bytes"])
mpi.barrier(world)
let start = monotonic()
let local_bytes = d.checkpoint(world,"state",x)
let write_time = mpi.allreduce(world,monotonic()-start,"max")
let file_bytes = mpi.allreduce(world,local_bytes,"sum")
mpi.barrier(world)
start = monotonic()
let restored = d.restart(world,"state")
let read_time = mpi.allreduce(world,monotonic()-start,"max")
if d.sum(world,restored) != n:
    raise "checkpoint restart validation failed"
if rank == 0:
    print("io",file_bytes,write_time,read_time)
"""


def report_cluster(output, args, width, height, rss):
    groups = {"layout": [], "spmv": [], "io": []}
    for line in output.splitlines():
        key, *row = line.split()
        groups[key].append(list(map(float, row)))
    if not (len(groups["layout"]) == len(groups["io"]) == 1
            and len(groups["spmv"]) == args.runs):
        raise ValueError(f"unexpected cluster samples: {output}")
    nodes, node_ranks, ring = groups["layout"][0]
    if nodes < args.min_nodes:
        raise SystemExit(f"Observed {nodes:.0f} MPI shared-memory group(s). "
                         f"This run requires {args.min_nodes}.")
    seconds, wait, payload, balance, node_workspace = map(statistics.median, zip(*groups["spmv"]))
    disk, write_time, read_time = groups["io"][0]
    payload_mib = width * height * 8 / (1024 * 1024)
    ring_us = f"{ring*1e6:.3f}" if args.ranks > 1 else "n/a"
    print(f"{args.scaling} grid={width}x{height} ranks={args.ranks} nodes={nodes:.0f} "
          f"leader_node_ranks={node_ranks:.0f} spmv_ms={seconds*1e3:.5f} "
          f"wait_ms={wait*1e3:.5f} global_halo_B={payload:.0f} nnz_balance={balance:.6f} "
          f"leader_node_work_B={node_workspace:.0f} ring_4KiB_us={ring_us} "
          f"shards_B={disk:.0f} checkpoint_ms={write_time*1e3:.3f} restart_ms={read_time*1e3:.3f} "
          f"write_MiB_s={payload_mib/write_time:.3f} read_MiB_s={payload_mib/read_time:.3f} "
          f"local_child_RSS_KiB={rss}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("hybrid", "poisson", "cluster"))
    parser.add_argument("--arda", type=Path, default=Path("./arda"))
    parser.add_argument("--backend", choices=("cpu", "opencl_cpu", "opencl"), default="cpu")
    parser.add_argument("--elements", type=int, default=131073)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--scaling", choices=("strong", "weak"), default="strong")
    parser.add_argument("--min-nodes", type=int, default=1,
                        help="minimum observed MPI shared-memory groups for a cluster run")
    parser.add_argument("--work-dir", type=Path, help="shared parent for scripts and checkpoints")
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--mpiexec", default=os.environ.get("MPIEXEC", "mpirun"))
    parser.add_argument("--mpi-flags", default=os.environ.get("MPIEXEC_FLAGS", ""))
    args = parser.parse_args()
    if min(args.elements, args.ranks, args.grid, args.runs) < 1 or not 0 <= args.block <= 64:
        parser.error("sizes and repeat counts must be positive and block must be 0..64")
    if not 1 <= args.min_nodes <= args.ranks:
        parser.error("minimum nodes must be between 1 and the rank count")
    prefix = []
    width, height = args.grid, args.grid
    if args.mode == "hybrid":
        source = hybrid(args.backend, args.elements, args.runs)
    else:
        prefix = shlex.split(args.mpiexec) + shlex.split(args.mpi_flags) + ["-n", str(args.ranks)]
        if args.mode == "cluster":
            if args.scaling == "weak":
                height *= args.ranks
            source = cluster(width, height, args.runs)
        else:
            source = poisson(args.grid, args.block, args.runs)
    work_dir = args.work_dir.resolve() if args.work_dir else None
    with tempfile.TemporaryDirectory(dir=work_dir) as directory:
        script = Path(directory).resolve() / "measure.arda"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run([*prefix, args.arda.resolve(), script], cwd=directory,
                                capture_output=True, text=True, timeout=150)
        if result.returncode:
            raise RuntimeError(result.stderr)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if args.mode == "cluster":
        report_cluster(result.stdout, args, width, height, rss)
        return
    rows = [list(map(float, line.split())) for line in result.stdout.splitlines()]
    if len(rows) != args.runs:
        raise ValueError(f"unexpected number of samples: {result.stdout}")
    medians = list(map(statistics.median, zip(*rows)))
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
