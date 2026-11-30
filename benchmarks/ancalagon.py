"""Local Ancalagon device and distributed PCG comparisons."""

import argparse
import json
import math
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


PCG_RTOL = 1e-11


def cluster(width, height, runs, minimum_nodes=1, block=32, verify_pcg=False):
    return f"""
import mpi
import dist as d
import tensor as t
import compute as c
let world = mpi.init()
let rank = mpi.rank(world)
let topology = d.getTopology(world)
if topology["nodes"] < {minimum_nodes}:
    raise {{"code":"validation_nodes","message":"observed "+str(topology["nodes"])+" MPI shared-memory group(s); required {minimum_nodes}"}}
let n = {width * height}
let rows = d.partition(world,n)
let a = d.poisson(world,{width},{height})
let x = d.vector(world,n,t.zeros([rows["local_rows"]],"float64")+1)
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
if {"true" if verify_pcg else "false"}:
    def exact_value(index):
        return (17*index%97-48)/32.0
    let manufactured = []
    let stencil_rhs = []
    for j in range(rows["start"], rows["stop"]):
        let value = exact_value(j)
        push(manufactured,value)
        let term = 4*value
        if j%{width} != 0:
            term = term-exact_value(j-1)
        if j%{width} != {width - 1}:
            term = term-exact_value(j+1)
        if j >= {width}:
            term = term-exact_value(j-{width})
        if j+{width} < n:
            term = term-exact_value(j+{width})
        push(stencil_rhs,term)
    let exact = d.vector(world,n,t.array(manufactured,"float64"))
    let rhs = d.vector(world,n,t.array(stencil_rhs,"float64"))
    let discrepancy = d.vector(world,n,d.local(d.spmv(world,a,exact))-d.local(rhs))
    if d.norm(world,discrepancy) != 0.0:
        raise "distributed stencil differs from independently generated right-hand side"
    let rhs_norm = d.norm(world,rhs)
    let exact_norm = d.norm(world,exact)
    for i in range({runs + 1}):
        collect()
        mpi.barrier(world)
        let start = monotonic()
        let solved = d.pcg(world,a,rhs,{{"rtol":{PCG_RTOL},"block":{block}}})
        let seconds = mpi.allreduce(world,monotonic()-start,"max")
        let applied = d.spmv(world,a,solved["x"])
        let delta = d.vector(world,n,d.local(applied)-d.local(rhs))
        let difference = d.vector(world,n,d.local(solved["x"])-d.local(exact))
        let residual = d.norm(world,delta)/rhs_norm
        let relative_error = d.norm(world,difference)/exact_norm
        if not solved["converged"] or not (residual <= {PCG_RTOL * 1.001} and relative_error <= 1e-7):
            raise "distributed PCG independent residual or solution check failed"
        if rank == 0 and i >= 1:
            print("pcg",seconds,solved["iterations"],residual,relative_error)
let planned = d.plan_spmv(world,a)
let workspace = mpi.allreduce(world,planned["rank_workspace_bytes"],"max")
let peak = c.memory_stats()["peak_budgeted_bytes"]
let low = mpi.allreduce(world,peak,"min")
let high = mpi.allreduce(world,peak,"max")
if rank == 0:
    print("memory",workspace,low,high)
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


def report_cluster(output, args, width, height, rss, rank_rss=None):
    groups = {"layout": [], "spmv": [], "pcg": [], "memory": [], "io": []}
    for line in output.splitlines():
        key, *row = line.split()
        groups[key].append(list(map(float, row)))
    expected = {"layout": (1, 3), "spmv": (args.runs, 5), "pcg": (args.runs if args.verify_pcg else 0, 4),
                "memory": (1, 3), "io": (1, 3)}
    for label, (count, width_expected) in expected.items():
        if len(groups[label]) != count or any(
                len(row) != width_expected or not all(math.isfinite(value) for value in row)
                for row in groups[label]):
            raise ValueError(f"unexpected {label} cluster samples: {output}")
    nodes, node_ranks, ring = groups["layout"][0]
    if nodes < args.min_nodes:
        raise SystemExit(f"Observed {nodes:.0f} MPI shared-memory group(s). "
                         f"This run requires {args.min_nodes}.")
    seconds, wait, payload, balance, node_workspace = map(statistics.median, zip(*groups["spmv"]))
    disk, write_time, read_time = groups["io"][0]
    workspace, low, high = groups["memory"][0]
    solver = {}
    if args.verify_pcg:
        pcg_times, iterations, residuals, errors = zip(*groups["pcg"])
        solver = {
            "pcg_rtol": PCG_RTOL, "pcg_block": args.block,
            "pcg_median_seconds": statistics.median(pcg_times),
            "pcg_iterations": list(map(int, iterations)),
            "pcg_max_relative_residual": max(residuals),
            "pcg_max_relative_solution_error": max(errors),
        }
    if args.json:
        print(json.dumps({
            "schema": 1, "scaling": args.scaling, "width": width, "height": height,
            "ranks": args.ranks, "shared_memory_groups": int(nodes),
            "classification": "single-host" if nodes == 1 else "multiple-mpi-shared-memory-groups",
            **solver, "spmv_median_seconds": seconds,
            "spmv_max_rank_workspace_bytes": int(workspace), "leader_node_workspace_bytes": int(node_workspace),
            "rank_peak_budgeted_tensor_bytes_min": int(low), "rank_peak_budgeted_tensor_bytes_max": int(high),
            "spmv_max_wait_median_seconds": wait, "planned_global_halo_bytes": int(payload),
            "nnz_balance": balance, "checkpoint_bytes": int(disk), "checkpoint_seconds": write_time,
            "restart_seconds": read_time, "local_child_max_rss_kib": rss,
            "rank_peak_rss_bytes": rank_rss, "samples": groups,
        }, allow_nan=False))
        return
    payload_mib = width * height * 8 / (1024 * 1024)
    ring_us = f"{ring*1e6:.3f}" if args.ranks > 1 else "n/a"
    print(f"{args.scaling} grid={width}x{height} ranks={args.ranks} nodes={nodes:.0f} "
          f"leader_node_ranks={node_ranks:.0f} spmv_ms={seconds*1e3:.5f} "
          f"wait_ms={wait*1e3:.5f} global_halo_B={payload:.0f} nnz_balance={balance:.6f} "
          f"leader_node_work_B={node_workspace:.0f} ring_4KiB_us={ring_us} "
          f"shards_B={disk:.0f} checkpoint_ms={write_time*1e3:.3f} restart_ms={read_time*1e3:.3f} "
          f"write_MiB_s={payload_mib/write_time:.3f} read_MiB_s={payload_mib/read_time:.3f} "
          f"local_child_RSS_KiB={rss}")
    if args.verify_pcg:
        print(f"pcg_ms={solver['pcg_median_seconds']*1e3:.4f} "
              f"iterations={statistics.median(iterations):g} "
              f"max_recomputed_residual={solver['pcg_max_relative_residual']:.3g} "
              f"max_solution_error={solver['pcg_max_relative_solution_error']:.3g} "
              f"max_rank_workspace_B={workspace:.0f} rank_peak_tensor_B={low:.0f}..{high:.0f}")
    if rank_rss:
        print(f"rank_peak_rss_B={rank_rss}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("hybrid", "poisson", "cluster"))
    parser.add_argument("--arda", type=Path, default=Path("./arda"))
    parser.add_argument("--backend", choices=("cpu", "opencl_cpu", "opencl"), default="cpu")
    parser.add_argument("--elements", type=int, default=131073)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="machine-readable cluster measurements")
    parser.add_argument("--verify-pcg", action="store_true",
                        help="time PCG and verify its result against a manufactured solution")
    parser.add_argument("--rank-profiles", action="store_true",
                        help="profile all ranks on a shared working directory")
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
    if (args.json or args.rank_profiles or args.verify_pcg) and args.mode != "cluster":
        parser.error("--json, --rank-profiles and --verify-pcg require cluster mode")
    if args.mode == "cluster" and args.grid < 2:
        parser.error("cluster grid width must be at least two")
    prefix = []
    width, height = args.grid, args.grid
    if args.mode == "hybrid":
        source = hybrid(args.backend, args.elements, args.runs)
    else:
        prefix = shlex.split(args.mpiexec) + shlex.split(args.mpi_flags) + ["-n", str(args.ranks)]
        if args.mode == "cluster":
            if args.scaling == "weak":
                height *= args.ranks
            source = cluster(width, height, args.runs, args.min_nodes, args.block, args.verify_pcg)
        else:
            source = poisson(args.grid, args.block, args.runs)
    work_dir = args.work_dir.resolve() if args.work_dir else None
    with tempfile.TemporaryDirectory(dir=work_dir) as directory:
        script = Path(directory).resolve() / "measure.arda"
        script.write_text(source, encoding="utf-8")
        command = [args.arda.resolve(), script]
        if args.rank_profiles:
            launcher = ('set -eu; rank_dir=$(mktemp -d "$3/rank.XXXXXX"); '
                        'exec "$1" profile --output "$rank_dir/profile.json" "$2"')
            command = ["sh", "-c", launcher, "rank-profile", *command, directory]
        result = subprocess.run([*prefix, *command], cwd=directory,
                                capture_output=True, text=True, timeout=150)
        if result.returncode:
            raise SystemExit(result.stderr.strip() or f"measurement exited {result.returncode}")
        rank_rss = None
        if args.rank_profiles:
            reports = [json.loads(path.read_text(encoding="utf-8"))
                       for path in script.parent.glob("rank.*/profile.json")]
            if (len(reports) != args.ranks
                    or any(report["mpi"]["ranks"] != args.ranks for report in reports)
                    or sorted(report["mpi"]["rank"] for report in reports) != list(range(args.ranks))):
                raise ValueError("rank profiling requires one report for each rank")
            rank_rss = [report["peak_rss_bytes"]
                        for report in sorted(reports, key=lambda row: row["mpi"]["rank"])]
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if args.mode == "cluster":
        report_cluster(result.stdout, args, width, height, rss, rank_rss)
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
