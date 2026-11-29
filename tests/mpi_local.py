"""Multi-process functional acceptance for Arda's optional MPI build."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import textwrap
import unittest

from test_arda import BIN


class MpiTests(unittest.TestCase):
    def run_world(self, source, *, ranks=4, fail=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranks.arda"
            path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
            program = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
            flags = shlex.split(os.environ.get("MPIEXEC_FLAGS", ""))
            # MPI launchers can interleave writes from different ranks.
            capture = Path(directory) / "capture.sh"
            capture.write_text('#!/bin/sh\nexec "$@" >"rank-output-$$.txt"\n', encoding="utf-8")
            capture.chmod(0o700)
            proc = subprocess.run([*program, *flags, "-n", str(ranks), capture,
                                   BIN, "--gc-stress", path], cwd=directory,
                                  text=True, capture_output=True, timeout=25)
            stdout = [line for result in Path(directory).glob("rank-output-*.txt")
                      for line in result.read_text(encoding="utf-8").splitlines()]
        if fail:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(fail, proc.stderr)
        else:
            self.assertEqual(proc.returncode, 0, proc.stderr)
        return sorted(stdout)

    def test_profile_reports_each_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "profile.arda"
            source.write_text("import mpi as m\nlet world = m.init()\nm.barrier(world)\n",
                              encoding="utf-8")
            program = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
            flags = shlex.split(os.environ.get("MPIEXEC_FLAGS", ""))
            result = subprocess.run([*program, *flags, "-n", "2", "sh", "-c",
                                     'exec "$@" > "profile-$$.json"', "arda-profile",
                                     BIN, "profile", "--json", source],
                                    cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            ranks = [json.loads(path.read_bytes())["mpi"] for path in root.glob("profile-*.json")]
            self.assertEqual(sorted(profile["rank"] for profile in ranks), [0, 1])
            for profile in ranks:
                self.assertEqual(profile["ranks"], 2)
                self.assertEqual(profile["api_calls"], 2)
                self.assertGreater(profile["api_seconds"], 0)
                self.assertGreaterEqual(profile["finalize_seconds"], 0)

    def test_allreduce_broadcast_scatter_and_gather(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        let w = m.init()
        let r = m.rank(w)
        let x = t.array([r,1],"float64")
        let value = t.tolist(m.allreduce(w,x,"sum"))
        let source = nil
        if r == 2:
            source = t.array([0,1,10,11,20,21,30,31],"float64")
        let piece = m.scatter(w,source,2,2)
        let packed = m.gather(w,piece,3)
        let scalar = m.broadcast(w,r+0.25,1)
        let extreme = m.reduce(w,r,"max",0)
        m.barrier(w)
        print(r,m.size(w),m.allreduce(w,r+1,"sum"),value,scalar,extreme,t.tolist(piece))
        if r == 3:
            print("gather",t.tolist(packed))
        """), [
            "0 4 10 [6, 4] 1.25 3 [0, 1]", "1 4 10 [6, 4] 1.25 mun [10, 11]",
            "2 4 10 [6, 4] 1.25 mun [20, 21]", "3 4 10 [6, 4] 1.25 mun [30, 31]",
            "gather [0, 1, 10, 11, 20, 21, 30, 31]",
        ])

    def test_ir_completion_before_explicit_mpi_barrier(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        import ir
        def kernel(a,b):
            return a*b+a
        let world = m.init()
        let rank = m.rank(world)
        let x = t.zeros([32771],"float64")+(rank+1)
        let y = t.zeros([32771],"float64")+2.0
        let plan = ir.compile(kernel,[x,y],{"threads":2,"workspace_bytes":0})
        let result = ir.run(plan)
        m.barrier(world)
        print(rank,m.allreduce(world,t.sum(result["value"]),"sum"))
        """, ranks=2), ["0 294939", "1 294939"])

    def test_nonblocking_ring_copies_sends_and_retains_buffers(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        let w = m.init()
        let r = m.rank(w)
        let input = t.array([r,r+0.5,-r],"float64")
        let rx = m.irecv(w,3,(r+3)%4,12)
        let tx = m.isend(w,input,(r+1)%4,12)
        t.put(input,[0],1000)
        input = nil
        collect()
        collect()
        m.wait(tx)
        let y = m.wait(rx)
        collect()
        print(r,t.tolist(y),m.wait(rx) == y)
        """), ["0 [3, 3.5, -3] nae", "1 [0, 0.5, 0] nae",
               "2 [1, 1.5, -1] nae", "3 [2, 2.5, -2] nae"])

    def test_blocking_message_and_exact_counts(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        let w = m.init()
        let r = m.rank(w)
        if r == 0:
            m.send(w,t.array([4,-5],"float64"),1,8)
            m.send(w,t.array([1],"float64"),1,9)
        else:
            print(t.tolist(m.recv(w,2,0,8)))
            try:
                m.recv(w,2,0,9)
            catch e:
                print(e["code"])
        m.barrier(w)
        """, ranks=2), ["[4, -5]", "mpi_count"])

    def test_split_close_and_exclusion(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        let w = m.init()
        let r = m.rank(w)
        let group = m.split(w,r%2,-r)
        print(r,m.rank(group),m.size(group),m.allreduce(group,r,"sum"))
        m.close(group)
        try:
            m.rank(group)
        catch e:
            if r == 0:
                print(e["code"])
        let color = nil
        if r == 0:
            color = 0
        let solo = m.split(w,color,r)
        if r == 0:
            print("solo",m.size(solo))
            m.close(solo)
        """), ["0 1 2 2", "1 1 2 4", "2 0 2 2", "3 0 2 4", "mpi_state", "solo 1"])

    def test_collective_disagreement_and_rank_local_budget(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        import compute as c
        let w = m.init()
        let r = m.rank(w)
        try:
            if r == 0:
                m.barrier(w)
            else:
                m.allreduce(w,1,"sum")
        catch e:
            print(r,e["code"])
        try:
            if r == 0:
                m.close(w)
            else:
                m.barrier(w)
        catch e:
            print(r,e["code"])
        let x = t.array([1,2],"float64")
        if r == 0:
            c.memory_budget(c.memory_stats()["tensor_heap_bytes"])
        try:
            m.allreduce(w,x,"sum")
        catch e:
            print(r,e["code"])
        m.barrier(w)
        """), sorted(f"{rank} {error}" for rank in range(4)
                      for error in ("mpi_mismatch", "mpi_state", "memory_budget")))

    def test_int64_overflow_agrees_on_every_rank(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        let w = m.init()
        let r = m.rank(w)
        let x = -9223372036854775808
        if r == 1:
            x = 9223372036854775807
        let stable = m.allreduce(w,x,"sum")
        try:
            m.reduce(w,9223372036854775807,"sum",1)
        catch e:
            print(r,stable,e["code"])
        try:
            m.allreduce(w,-9223372036854775808,"sum")
        catch e:
            print(r,e["code"])
        """, ranks=2), ["0 -1 overflow", "0 overflow", "1 -1 overflow", "1 overflow"])

    def test_pending_requests_are_reported_at_shutdown(self):
        self.run_world("""
        import mpi as m
        let w = m.init()
        let req = m.irecv(w,1,m.rank(w),15)
        req = nil
        collect()
        """, ranks=2, fail="wait is required for every pending request")

    def test_close_requires_wait_and_zero_length_messages_work(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        let w = m.init()
        let g = m.split(w,0,m.rank(w))
        let r = m.rank(g)
        let rx = m.irecv(g,0,r,18)
        try:
            m.close(g)
        catch e:
            print(r,e["code"])
        let sx = m.isend(g,t.zeros([0],"float64"),r,18)
        m.wait(sx)
        print(r,t.shape(m.wait(rx)))
        m.close(g)
        """, ranks=2), ["0 [0]", "0 mpi_state", "1 [0]", "1 mpi_state"])

    def test_wrong_async_count_releases_private_receive_buffer(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        import compute as c
        let w = m.init()
        let r = m.rank(w)
        if r == 0:
            m.send(w,t.array([1],"float64"),1,51)
        else:
            let before = c.memory_stats()["tensor_heap_bytes"]
            let request = m.irecv(w,2,0,51)
            for i in range(2):
                try:
                    m.wait(request)
                catch e:
                    print(e["code"],c.memory_stats()["tensor_heap_bytes"] == before)
        m.barrier(w)
        """, ranks=2), ["mpi_count nae", "mpi_count nae"])
