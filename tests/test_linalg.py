"""Reusable dense factor ownership, compatibility, and API contracts."""
import unittest

import test_arda


class LinalgTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_pivoted_lu_reuse_and_copy_isolation(self):
        self.run_code("""
        tol numc as nc
        tol linalg as la
        esta a = nc.array([[0,2],[1,3]])
        esta f = la.lu(a)
        nc.put(a,[0,1],100)
        a = mun
        collect()
        esta parts = la.parts(f)
        pedo(type(f),parts[0],nc.tolist(parts[1]),nc.tolist(parts[2]))
        nc.put(parts[2],[0,0],0)
        parts[0][0] = 0
        collect()
        esta rhs = nc.permute(nc.array([[4,7],[2,5]]),[1,0])
        pedo(nc.tolist(la.solve(f,rhs)))
        pedo(nc.tolist(la.solve(f,nc.array([4,7]))))
        pedo(nc.tolist(nc.solve(nc.array([[0,2],[1,3]]),nc.array([4,7]))))
        """, "factor [1, 0] [[1, 0], [0, 1]] [[1, 3], [0, 2]]\n[[1, 2], [2, 1]]\n[1, 2]\n[1, 2]",
                      stress=True)

    def test_cholesky_and_qr_parts(self):
        self.run_code("""
        tol numc as nc
        tol linalg as la
        esta f = la.cholesky(nc.array([[4,2],[2,5]]))
        esta l = la.parts(f)[0]
        pedo(nc.tolist(l),nc.tolist(la.solve(f,nc.array([6,7]))))
        esta tall = nc.array([[1,0],[0,2],[0,0]])
        esta qrf = la.qr(tall)
        esta parts = la.parts(qrf)
        pedo(nc.shape(parts[0]),nc.shape(parts[1]),nc.tolist(la.solve(qrf,nc.array([3,8,7]))))
        esta wide = la.parts(la.qr(nc.array([[0,1,3],[2,1,-1]])))
        pedo(nc.norm(nc.matmul(wide[0],wide[1])-nc.array([[0,1,3],[2,1,-1]]))<1e-13)
        """, "[[2, 0], [1, 2]] [1, 1]\n[3, 2] [2, 2] [3, 4]\nnae", stress=True)

    def test_empty_factors_and_right_hand_sides(self):
        self.run_code("""
        tol numc as nc
        tol linalg as la
        esta f = la.lu(nc.zeros(0,0))
        pedo(nc.shape(la.solve(f,nc.zeros(0))))
        pedo(nc.shape(nc.solve(nc.zeros(0,0),nc.zeros(0))))
        pedo(nc.shape(la.solve(la.cholesky(nc.ones(1,1)),nc.zeros(1,0))))
        esta q = la.qr(nc.zeros(3,0))
        pedo(nc.shape(la.parts(q)[0]),nc.shape(la.solve(q,nc.ones(3,2))))
        """, "[0]\n[0]\n[1, 0]\n[3, 0] [0, 2]", stress=True)

    def test_factor_errors(self):
        for expr, error in [
            ("la.lu(nc.ones(2,3))", "square"),
            ("la.lu(nc.array([[1,2],[2,4]]))", "singular matrix"),
            ("nc.solve(nc.array([[1,2],[2,4]]),nc.ones(2))", "singular matrix"),
            ("la.cholesky(nc.array([[4,1],[2,5]]))", "symmetric"),
            ("la.cholesky(nc.array([[1,2],[2,1]]))", "positive definite"),
            ("la.qr(nc.ones(2))", "expects a matrix"),
            ("la.qr(nc.array([[1e308*1e308]]))", "finite inputs"),
            ("la.solve(la.lu(nc.ones(1,1)),nc.ones(2))", "matching"),
            ("la.solve(la.lu(nc.ones(1,1)),nc.array([1e308*1e308]))", "finite inputs"),
            ("la.solve(la.qr(nc.ones(2,3)),nc.ones(2))", "as many rows"),
            ("la.solve(la.qr(nc.array([[1,2],[2,4],[3,6]])),nc.ones(3))", "full column rank"),
        ]:
            with self.subTest(expression=expr):
                self.run_code("tol numc as nc\ntol linalg as la\n" + expr, error=error, stress=True)

    def test_failed_factorization_releases_private_buffers_immediately(self):
        for stress in (False, True):
            self.run_code("""
            import numc as n
            import linalg as la
            import compute as c
            let singular = n.array([[1,2],[2,4]])
            let huge = n.array([[1e308,-1e308],[1e308,1e308]])
            let good = n.array([[2,0],[0,4]])
            let b = n.array([2,4])
            let live = c.memory_stats()["tensor_heap_bytes"]
            c.memory_budget(live+32)
            try:
                la.lu(singular)
            catch error:
                print(error["message"], c.memory_stats()["tensor_heap_bytes"]==live)
            try:
                la.lu(huge)
            catch error:
                print(error["message"], c.memory_stats()["tensor_heap_bytes"]==live)
            try:
                la.inv(good)
            catch error:
                print(error["code"], c.memory_stats()["tensor_heap_bytes"]==live)
            try:
                n.solve(singular,b)
            catch error:
                print(error["message"], c.memory_stats()["tensor_heap_bytes"]==live)
            print(n.shape(n.ones(2,2)),n.at(singular,[1,1])==4)
            """, "singular matrix nae\nnonfinite LU factorization nae\nmemory_budget nae\n"
                 "singular matrix nae\n[2, 2] nae", stress=stress)

    def test_matrix_utilities(self):
        self.run_code("""
        tol numc as nc
        tol linalg as la
        esta a = nc.array([[0,2],[1,3]])
        pedo(la.det(a),la.trace(a),nc.tolist(la.diag(a)))
        pedo(nc.tolist(la.inv(a)),nc.tolist(a))
        pedo(la.det(nc.array([[1,2],[2,4]])))
        esta rect = nc.permute(nc.array([[1,2,3],[4,5,6]]),[1,0])
        pedo(la.trace(rect),nc.tolist(la.diag(rect)))
        esta extreme = nc.array([[1e250,0,0,0],[0,1e250,0,0],[0,0,1e-250,0],[0,0,0,1e-250]])
        pedo(abs(la.det(extreme)-1)<1e-14)
        pedo(la.det(nc.zeros(0,0)),la.trace(nc.zeros(0,3)),nc.tolist(la.diag(nc.zeros(0,3))))
        pedo(nc.shape(la.inv(nc.zeros(0,0))))
        """, "-2 3 [0, 3]\n[[-1.5, 1], [0.5, 0]] [[0, 2], [1, 3]]\n0\n6 [1, 5]\nnae\n1 0 []\n[0, 0]",
                      stress=True)

    def test_structured_solve_examples(self):
        self.run_code("""
        tol numc as nc
        tol linalg as la
        esta lower = nc.array([-1,-1])
        esta diagonal = nc.array([4,4,4])
        esta upper = nc.array([-1,-1])
        pedo(nc.tolist(la.solve_tridiag(lower,diagonal,upper,nc.array([2,4,10]))))
        esta bands = nc.array([[1e308*1e308,1,1],[0,2,2],[1,1,1e308*1e308]])
        esta b = nc.permute(nc.array([[2,8,8],[1,2,1]]),[1,0])
        pedo(nc.tolist(la.solve_banded(1,1,bands,b)))
        pedo(nc.shape(la.solve_banded(0,0,nc.zeros(1,0),nc.zeros(0,2))))
        pedo(nc.shape(la.solve_tridiag(nc.zeros(0),nc.zeros(0),nc.zeros(0),nc.zeros(0))))
        """, "[1, 2, 3]\n[[1, 0], [2, 1], [3, 0]]\n[0, 2]\n[0]", stress=True)

    def test_matrix_utility_and_structured_errors(self):
        for expr, error in [
            ("la.det(nc.ones(2,3))", "square"),
            ("la.inv(nc.array([[1,2],[2,4]]))", "singular"),
            ("la.det(nc.array([[1e250,0],[0,1e250]]))", "determinant overflow"),
            ("la.trace(nc.ones(2))", "expect a matrix"),
            ("la.diag(nc.array([[1e308*1e308]]))", "finite diagonal"),
            ("la.solve_tridiag(nc.ones(2),nc.ones(2),nc.ones(1),nc.ones(2))", "lengths"),
            ("la.solve_tridiag(nc.ones(1),nc.ones(2),nc.ones(1),nc.ones(2))", "diagonal dominance"),
            ("la.solve_tridiag(nc.ones(1),nc.array([0,2]),nc.ones(1),nc.ones(2))", "diagonal dominance"),
            ("la.solve_tridiag(nc.zeros(0),nc.ones(1),nc.zeros(0),nc.ones(2))", "matching"),
            ("la.solve_banded(1.0,1,nc.ones(3,2),nc.ones(2))", "bandwidth"),
            ("la.solve_banded(1,1,nc.ones(2,4),nc.ones(4))", "lower + upper + 1"),
            ("la.solve_banded(0,0,nc.zeros(1,2),nc.ones(2))", "singular banded matrix"),
            ("la.solve_banded(0,0,nc.ones(1,3),nc.ones(2))", "matching"),
            ("la.solve_banded(0,0,nc.array([[1e308*1e308]]),nc.ones(1))", "finite coefficients"),
        ]:
            with self.subTest(expression=expr):
                self.run_code("tol numc as nc\ntol linalg as la\n" + expr, error=error, stress=True)

    def test_svd_availability_and_errors(self):
        imports = "tol numc as nc\ntol linalg as la\n"
        if self.run_code("tol calc\npedo(calc.backend())").strip() != "lapack":
            for operation in ("svd", "pinv", "rank", "cond", "eigh", "eig"):
                with self.subTest(operation=operation):
                    self.run_code(imports + f"la.{operation}(nc.ones(1,1))",
                                  error="rebuild with LAPACK=1", stress=True)
            return

        for expr, error in [
            ("la.svd(nc.ones(2))", "requires a matrix"),
            ("la.svd(nc.array([[1e308*1e308]]))", "requires finite inputs"),
            ("la.rank(nc.ones(1,1),-1)", "rcond must be finite and nonnegative"),
            ("la.pinv(nc.ones(1,1),1e308*1e308)", "rcond must be finite and nonnegative"),
            ("la.pinv(nc.array([[1e-310]]))", "nonfinite factorization or solution"),
            ("la.cond(nc.zeros(0,3))", "requires a nonempty matrix"),
            ("la.cond(nc.ones(1,1),1)", "invalid linalg.cond arity"),
            ("la.eigh(nc.array([[1,2],[3,4]]))", "requires symmetric matrix"),
            ("la.eig(nc.ones(2,3))", "nonempty square matrix"),
            ("la.eig(nc.zeros(0,0))", "nonempty square matrix"),
            ("la.eig(nc.array([[1e308*1e308]]))", "expected finite array"),
        ]:
            with self.subTest(expression=expr):
                self.run_code(imports + expr, error=error, stress=True)

        self.run_code(imports + """
esta a = nc.array([[4,0],[0,1]])
pedo(la.rank(a), la.rank(a,0.25), nc.tolist(la.pinv(a,0.25)))
esta singular = nc.array([[4,0],[0,0]])
pedo(la.rank(singular,0), la.cond(singular), la.cond(nc.zeros(2,2)))
pedo(la.rank(nc.array([[1e-310]])))
esta parts = la.svd(nc.zeros(3,0))
pedo(nc.shape(parts[0]), nc.shape(parts[1]), nc.shape(parts[2]))
pedo(la.rank(nc.zeros(0,3)), nc.shape(la.pinv(nc.zeros(0,3))))
esta eigen = la.eig(nc.array([[5]]))
pedo(nc.tolist(eigen[0]), nc.tolist(eigen[1]), nc.tolist(eigen[2]), nc.tolist(eigen[3]))
""", "2 1 [[0.25, 0], [0, 0]]\n1 inf inf\n1\n[3, 0] [0] [0, 0]\n0 [3, 0]\n[5] [0] [[1]] [[0]]", stress=True)
