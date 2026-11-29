"""Checkpoint and ACE-HPC tests using the same local MPI launcher as the core suite."""

import json
from pathlib import Path
import tempfile
import unittest

import mpi_local


HEADER = """
import mpi as m
import dist as d
import tensor as t
let w = m.init()
let r = m.rank(w)
let p = d.partition(w,3)
let x = d.tensor(w,[3,2,2],t.zeros([p["local_rows"],2,2],"float64")+(r+1))
"""


class CheckpointTests(unittest.TestCase):
    run_world = mpi_local.MpiTests.run_world

    def test_restart_across_processes_and_rank_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = json.dumps(str(Path(directory) / "state"))
            self.assertEqual(self.run_world(HEADER + f"""
print(r,d.checkpoint(w,{path},x))
"""), ["0 176", "1 176", "2 176", "3 144"])
            self.assertEqual(self.run_world(HEADER + f"""
let restored = d.restart(w,{path},176)
print(r,d.getPartition(restored)["global_shape"],d.sum(w,restored))
"""), [f"{rank} [3, 2, 2] 24" for rank in range(4)])
            self.assertEqual(self.run_world(HEADER + f"""
try:
    d.restart(w,{path})
catch err:
    print(r,err["code"])
""", ranks=2), ["0 checkpoint_format", "1 checkpoint_format"])

    def test_collective_errors_keep_previous_generation_and_release_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = json.dumps(str(root / "state"))
            blocked = root / "blocked"
            blocked.mkdir()
            bad = json.dumps(str(blocked))
            self.assertEqual(self.run_world(HEADER + f"""
let initial = d.checkpoint(w,{state},x)
let old = d.local(x)
let other = d.tensor(w,[3,2,2],old+20)
let limit = initial
if r == 0:
    limit = initial-1
try:
    d.checkpoint(w,{state},other,limit)
catch err:
    print(r,err["code"])
try:
    d.checkpoint(w,{bad},other)
catch err:
    print(r,err["code"])
try:
    if r == 0:
        d.restart(w,{state}+".other")
    else:
        d.restart(w,{state})
catch err:
    print(r,err["code"])
print(r,d.sum(w,d.restart(w,{state})))
"""), sorted(f"{rank} {value}" for rank in range(4)
             for value in ("disk_budget", "io", "mpi_mismatch", "24")))
            self.assertEqual(len(list(root.glob("state.shards.*"))), 1)
            self.assertEqual(list(root.glob("blocked.shards.*")), [])
            shard = next(root.glob("state.shards.*/rank-1.bin"))
            data = bytearray(shard.read_bytes())
            data[-33] ^= 1
            shard.write_bytes(data)
            self.assertEqual(self.run_world(HEADER + f"""
import compute as c
let before = c.memory_stats()["tensor_heap_bytes"]
try:
    d.restart(w,{state})
catch err:
    print(r,err["code"],c.memory_stats()["tensor_heap_bytes"] == before)
"""), [f"{rank} checkpoint_format nae" for rank in range(4)])

    def test_zero_trailing_axis_and_rank_local_restart_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = json.dumps(str(Path(directory) / "empty"))
            self.assertEqual(self.run_world(HEADER + f"""
import compute as c
let empty = d.tensor(w,[3,0,2],t.zeros([p["local_rows"],0,2],"float64"))
let bytes = d.checkpoint(w,{path},empty)
let restored = d.restart(w,{path})
print(r,bytes,d.info(restored)["global_shape"],d.sum(w,restored))
d.checkpoint(w,{path},x)
if r == 1:
    c.memory_budget(c.memory_stats()["tensor_heap_bytes"])
try:
    d.restart(w,{path})
catch err:
    print(r,err["code"])
c.memory_budget(nil)
print(r,d.sum(w,d.restart(w,{path})))
"""), sorted(f"{rank} {value}" for rank in range(4)
             for value in ("144 [3, 0, 2] 0", "memory_budget", "24")))


class AceHpcTests(unittest.TestCase):
    run_world = mpi_local.MpiTests.run_world

    def test_planning_local_distributed_and_timing_labels(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        let w = m.init()
        let r = m.rank(w)
        let topology = d.getTopology(w)
        print(r,topology["source"],topology["ranks"],topology["threads_per_rank"])
        let x = d.vector(w,2,t.array([r+1],"float64"))
        let diag = d.csr(w,2,2,[0,1],[r],[2])
        let local = d.run_spmv(w,diag,x)
        print(r,local["source"],local["path"],local["halo_wait_seconds"],t.tolist(d.local(local["x"])))
        let swapped = d.csr(w,2,2,[0,1],[1-r],[2])
        let plan = d.plan_spmv(w,swapped,{"rank_bytes":24,"node_bytes":48})
        print(r,plan["source"],plan["path"],plan["fits"],plan["rank_workspace_bytes"])
        let traffic = d.getCommunication(w,swapped)
        print(r,traffic["source"],traffic["send_bytes"],traffic["global_send_bytes"],traffic["send_peers"])
        let run = d.run_spmv(w,swapped,x,{"rank_bytes":24,"node_bytes":48})
        print(r,run["path"],run["seconds"] >= run["halo_wait_seconds"],t.tolist(d.local(run["x"])))
        let network = d.profile(w,12)
        print(r,network["source"],network["payload_bytes"],network["empty_seconds"] >= 0)
        print(r,d.getScaling(8,4,2)["speedup"],d.getEfficiency(8,4,2,"weak")["efficiency"])
        """, ranks=2), sorted([
            "0 measured local 0 [2]", "1 measured local 0 [4]",
            "0 distributed nae [4]", "1 distributed nae [2]",
            *[f"{r} {value}" for r in range(2) for value in
              ("observed 2 1", "estimated distributed nae 24", "planned_payload 8 16 1",
               "measured 4096 nae", "2 2")],
        ]))

    def test_budget_admission_and_collective_identity(self):
        self.assertEqual(self.run_world("""
        import compute as c
        import mpi as m
        import dist as d
        import tensor as t
        let w = m.init()
        let r = m.rank(w)
        let a = d.poisson(w,2,1)
        let x = d.vector(w,2,t.array([1],"float64"))
        let plan = d.plan_spmv(w,a,{"node_bytes":23})
        print(r,plan["fits"])
        try:
            d.run_spmv(w,a,x,{"rank_bytes":23})
        catch err:
            print(r,err["code"])
        try:
            if r == 0:
                d.getTopology(w)
            else:
                d.profile(w)
        catch err:
            print(r,err["code"])
        if r == 1:
            c.memory_budget(c.memory_stats()["tensor_heap_bytes"])
        let limited = d.plan_spmv(w,a)
        print(r,limited["fits"])
        """, ranks=2), sorted(f"{r} {value}" for r in range(2)
                             for value in ("law", "memory_budget", "mpi_mismatch", "law")))
