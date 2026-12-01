"""Local multi-rank checks for collective agreement, halo exchange and distributed PCG."""

from pathlib import Path
import unittest

import mpi_local

try:
    import numpy as np
    from scipy.sparse import diags, kronsum
    from scipy.sparse.linalg import spsolve
except ImportError:
    np = None


class AncalagonMPITests(unittest.TestCase):
    run_world = mpi_local.MpiTests.run_world

    def test_request_poll_duplicate_and_ordered_groups(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let local = m.duplicate(comm)
        let receive = nil
        if rank == 0:
            receive = m.irecv(local,2,1,19)
            print("pending",m.test(receive)["complete"])
        m.barrier(local)
        if rank == 1:
            let request = m.isend(local,t.array([6,7],"float64"),0,19)
            m.wait(request)
            print("sent",m.test(request)["complete"])
        else:
            let x = m.wait(receive)
            print("got",t.tolist(x),m.test(receive)["complete"])
        m.close(local)
        let reversed = m.group(comm,[1,0])
        print("rank",rank,m.rank(reversed))
        m.close(reversed)
        try:
            if rank == 0:
                m.group(comm,[0,1])
            else:
                m.group(comm,[1,0])
        catch err:
            print(rank,err["code"])
        """, ranks=2), sorted(["pending law", "sent nae", "got [6, 7] nae",
                               "rank 0 1", "rank 1 0", "0 mpi_mismatch", "1 mpi_mismatch"]))

    def test_shards_rectangular_csr_zero_rows_and_64_bit_partitions(self):
        actual = self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let p = d.partition(comm,17179869187)
        print("part",rank,p["start"],p["local_rows"])
        let layout = d.partition(comm,3)
        let x = d.vector(comm,3,t.zeros([layout["local_rows"]],"float64")+(rank+1))
        let a = d.csr(comm,4,3,[0,1],[(rank+1)%3],[rank+2])
        print("row",rank,t.tolist(d.local(d.spmv(comm,a,x))))
        let tile = d.dense(comm,3,2,t.zeros([layout["local_rows"],2],"float64")+2)
        print("sum",rank,d.sum(comm,tile),d.norm(comm,x) > 3.74 and d.norm(comm,x) < 3.75)
        let volume = d.tensor(comm,[3,2,2],t.zeros([layout["local_rows"],2,2],"float64")+1)
        print("tensor",rank,d.info(volume)["global_shape"],d.sum(comm,volume))
        """)
        self.assertEqual(actual, sorted([
            "part 0 0 4294967297", "part 1 4294967297 4294967297",
            "part 2 8589934594 4294967297", "part 3 12884901891 4294967296",
            "row 0 [4]", "row 1 [9]", "row 2 [4]", "row 3 [10]",
            "sum 0 12 nae", "sum 1 12 nae", "sum 2 12 nae", "sum 3 12 nae",
            *[f"tensor {rank} [3, 2, 2] 12" for rank in range(4)],
        ]))

    def test_packed_csr_ingress_copies_and_validates_collectively(self):
        actual = self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let p = d.partition(comm,3)
        let x = d.vector(comm,3,t.zeros([p["local_rows"]],"float64") + rank + 1)
        let ptr = [0,1]
        let column = [(rank+1)%3]
        let values = [rank+2]
        if rank == 3:
            ptr = [0]
            column = []
            values = []
        let list_matrix = d.csr(comm,3,3,ptr,column,values)
        let offsets = t.array(ptr,"int64")
        let indices = t.array(column,"int64")
        let coefficients = t.array(values,"float64")
        let a = d.csr(comm,3,3,offsets,indices,coefficients)
        if rank < 3:
            t.put(coefficients,[0],99)
        let mixed_offsets = offsets
        let mixed_indices = indices
        let mixed_values = t.array(values,"float64")
        if rank == 0:
            mixed_offsets = ptr
            mixed_indices = column
            mixed_values = values
        let mixed = d.csr(comm,3,3,mixed_offsets,mixed_indices,mixed_values)
        print(rank,t.tolist(d.local(d.spmv(comm,a,x))),
              t.tolist(d.local(d.spmv(comm,list_matrix,x))),
              t.tolist(d.local(d.spmv(comm,mixed,x))))
        if rank == 1:
            indices = t.array([3],"int64")
        try:
            d.csr(comm,3,3,offsets,indices,coefficients)
        catch e:
            print(rank,e["code"])
        let bad = t.array(column,"int64")
        if rank == 1:
            bad = t.array(column,"int32")
        try:
            d.csr(comm,3,3,offsets,bad,coefficients)
        catch e:
            print(rank,e["code"])
        """)
        self.assertEqual(actual, sorted(
            [f"{rank} {value} {value} {value}" for rank, value in enumerate(
                ("[4]", "[9]", "[4]", "[]"))] +
            [f"{rank} mpi_argument" for rank in range(4) for _ in range(2)]
        ))

    def test_asymmetric_csr_halo_with_empty_ranks_and_mixed_ingress(self):
        script = """
        import mpi as m
        import dist as d
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let ptr = [0]
        let cols = []
        let values = []
        let local = []
        let result = []
        if rank == 0:
            ptr = [0,2]
            cols = [0,1]
            values = [2,-1]
            local = [3]
            result = [8]
        if rank == 1:
            ptr = [0,1]
            cols = [1]
            values = [4]
            local = [-2]
            result = [-8]
        let x = d.vector(comm,2,t.array(local,"float64"))
        let b = d.vector(comm,2,t.array(result,"float64"))
        for mode in [0,1,2]:
            let a = mun
            if mode == 0 or (mode == 2 and rank == 1):
                a = d.csr(comm,2,2,ptr,cols,values)
            else:
                a = d.csr(comm,2,2,t.array(ptr,"int64"),t.array(cols,"int64"),t.array(values,"float64"))
            print(mode,rank,t.tolist(d.local(d.spmv(comm,a,x))),
                  t.tolist(d.local(d.run_spmv(comm,a,x)["x"])),
                  d.verify(comm,a,b,x)["verified"])
        """
        for ranks in (2, 4):
            with self.subTest(ranks=ranks):
                self.assertEqual(self.run_world(script, ranks=ranks), sorted(
                    f"{mode} {rank} {value} {value} nae"
                    for mode in range(3)
                    for rank, value in enumerate(("[8]", "[-8]", "[]", "[]")[:ranks])
                ))

    def test_distributed_verification_encloses_cancellation(self):
        fixture = (Path(__file__).resolve().parents[1] /
                   "docs/reviews/evidence/reproductions/coherence-cycle002-distributed.arda")
        lines = self.run_world(fixture.read_text(encoding="utf-8"), ranks=2)
        self.assertIn("nonzero published", lines)
        self.assertIn("zero published", lines)
        self.assertIn("cancellation absolute_l2 1 0.5 law", lines)
        self.assertIn("cancellation export verification", lines)

    def test_collective_verification_recomputes_and_exports_its_criterion(self):
        actual = self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        import mathdoc as md
        let comm = m.init()
        let rank = m.rank(comm)
        let values = [2,-1]
        if rank == 1:
            values = [-1,2]
        let a = d.csr(comm,2,2,[0,2],[0,1],values)
        let x = d.vector(comm,2,t.array([1],"float64"))
        let zero = d.vector(comm,2,t.array([0],"float64"))
        let r = d.verify(comm,a,x,x)
        let wrong = d.verify(comm,a,x,zero,{"atol":0.25})
        print(rank,r["criterion"],r["units"],r["residual"],r["ranks"],r["verified"])
        print(rank,wrong["criterion"],abs(wrong["residual"]-sqrt(2))<1e-14,wrong["verified"])
        def problem(y):
            return y
        if rank == 0:
            md.export(problem,"relative.json","json",{"verification":r,"require_verified":true})
        try:
            d.verify(comm,a,zero,zero)
        catch err:
            print(rank,err["code"])
        let r = d.verify(comm,a,zero,zero,{"atol":0})
        print(rank,r["criterion"],r["units"],r["residual"],r["verified"])
        if rank == 0:
            md.export(problem,"absolute.json","json",{"verification":r,"require_verified":true})
        try:
            d.verify(comm,a,x,x,{"rtol":rank*0.001})
        catch err:
            print(rank,err["code"])
        """, ranks=2)
        self.assertEqual(actual, sorted(
            f"{rank} {line}" for rank in range(2) for line in [
                "relative_l2 1 0 2 nae", "absolute_l2 nae law", "verification",
                "absolute_l2 rhs 0 nae", "mpi_mismatch",
            ]
        ))

    def test_collective_mismatch_and_late_halo_budget_cleanup(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        import compute as c
        let comm = m.init()
        let rank = m.rank(comm)
        if rank == 0:
            c.memory_budget(96)
        try:
            d.poisson(comm,2,1)
        catch err:
            print(rank,err["code"],c.memory_stats()["tensor_heap_bytes"])
        c.memory_budget(nil)
        let a = d.poisson(comm,2,1)
        let b = d.poisson(comm,2,1)
        let x = d.vector(comm,2,t.array([1],"float64"))
        try:
            if rank == 0:
                d.spmv(comm,a,x)
            else:
                d.spmv(comm,b,x)
        catch err:
            print(rank,err["code"])
        try:
            if rank == 0:
                m.barrier(comm)
            else:
                d.norm(comm,x)
        catch err:
            print(rank,err["code"])
        try:
            d.pcg(comm,a,x,{"maxiter":rank+3})
        catch err:
            print(rank,err["code"])
        print(rank,d.sum(comm,d.spmv(comm,a,x)))
        """, ranks=2), sorted([f"{rank} {value}" for rank in (0, 1)
                                for value in ("memory_budget 0", "mpi_mismatch",
                                              "mpi_mismatch", "mpi_mismatch", "6")]))

    def test_pcg_convergence_requires_a_bounded_distributed_residual(self):
        actual = self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let row = [4,-1]
        if rank == 1:
            row = [-1,4]
        let a = d.csr(comm,2,2,[0,2],[0,1],row)
        let b = d.vector(comm,2,t.array([1],"float64"))
        let exact = d.vector(comm,2,t.array([3],"float64"))
        let zero = d.vector(comm,2,t.array([0],"float64"))
        for epsilon in [1e-18,1e-12]:
            let r = d.pcg(comm,a,b,{"rtol":epsilon,"block":0,"maxiter":4})
            let q = d.verify(comm,a,b,r["x"],{"rtol":epsilon})
            print(rank,r["converged"],q["verified"],r["relative_residual"]==q["residual"])
        let r = d.pcg(comm,a,exact,{"rtol":1e-18,"block":0,"maxiter":1})
        let z = d.pcg(comm,a,zero,{"rtol":1e-18,"block":0})
        let early = d.pcg(comm,a,b,{"rtol":1e-18,"atol":2,"block":0})
        print(rank,r["converged"],r["residual_norm"],z["converged"],z["iterations"],
              early["converged"],early["iterations"])
        """, ranks=2)
        self.assertEqual(actual, sorted(
            f"{rank} {line}" for rank in range(2) for line in (
                "law law nae", "nae nae nae", "nae 0 nae 0 nae 0")))

    def test_pcg_breakdown_zero_rhs_and_empty_ranks(self):
        self.assertEqual(self.run_world("""
        import mpi as m
        import dist as d
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let p = d.partition(comm,2)
        let a = d.poisson(comm,2,1)
        let zero = d.vector(comm,2,t.zeros([p["local_rows"]],"float64"))
        let solved = d.pcg(comm,a,zero)
        print(rank,solved["reason"],solved["iterations"],solved["residual_norm"])
        let edge = d.csr(comm,4,4,[0,1],[rank],[-1])
        let x = d.vector(comm,4,t.array([1],"float64"))
        let pcg = d.pcg(comm,edge,x)
        let cg = d.pcg(comm,edge,x,{"block":0})
        print(rank,pcg["reason"],cg["reason"],cg["residual_norm"])
        """), sorted([f"{rank} {value}" for rank in range(4)
                        for value in ("converged 0 0", "preconditioner_not_spd nonpositive_curvature 2")]))

    @unittest.skipIf(np is None, "NumPy and SciPy required")
    def test_poisson_spmv_and_pcg_against_scipy(self):
        nx, ny = 11, 9
        first = diags([-np.ones(nx-1), 2*np.ones(nx), -np.ones(nx-1)], [-1,0,1])
        second = diags([-np.ones(ny-1), 2*np.ones(ny), -np.ones(ny-1)], [-1,0,1])
        matrix = kronsum(first, second, format="csr")
        exact = ((np.arange(nx*ny)*17 % 97) - 48)/32.0
        rhs = matrix @ exact
        reference = spsolve(matrix, rhs)
        for ranks in (1, 2, 4):
            with self.subTest(ranks=ranks):
                actual = self.run_world("""
                import mpi as m
                import dist as d
                import tensor as t
                let w = m.init()
                let p = d.partition(w,99)
                let a = d.poisson(w,11,9)
                let local_x = []
                for i in range(p["start"],p["stop"]):
                    push(local_x,((17*i)%97-48)/32.0)
                let x = d.vector(w,99,t.array(local_x,"float64"))
                let b = d.spmv(w,a,x)
                let solved = d.pcg(w,a,b,{"rtol":0.00000000001,"block":8})
                print(p["start"],solved["converged"],solved["relative_residual"],
                      t.tolist(d.local(b)),t.tolist(d.local(solved["x"])))
                """, ranks=ranks)
                actual_rhs, solution = np.empty_like(rhs), np.empty_like(reference)
                for line in actual:
                    start, flag, achieved, payload = line.split(maxsplit=3)
                    left, right = payload.split("] [")
                    start = int(start)
                    local_rhs = np.fromstring(left[1:], sep=",")
                    local_x = np.fromstring(right[:-1], sep=",")
                    actual_rhs[start:start+len(local_rhs)] = local_rhs
                    solution[start:start+len(local_x)] = local_x
                    self.assertEqual(flag, "nae")
                    self.assertLessEqual(float(achieved), 1e-11)
                np.testing.assert_array_equal(actual_rhs, rhs)
                np.testing.assert_allclose(solution, reference, atol=5e-11, rtol=0)
                self.assertLessEqual(np.linalg.norm(rhs-matrix@solution)/np.linalg.norm(rhs), 1.001e-11)
