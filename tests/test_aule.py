"""Aulë solver contracts, stop reasons, workspace, and error recovery."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import test_arda

IMPORTS = """
import solver as s
import numc as n
import linop as l
import sparse as sp
import tensor as t
import compute as c
"""


class SolverTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_krylov_convergence_requires_a_bounded_primal_residual(self):
        self.run_code(IMPORTS + """
def formats(coefficient):
    let matrix = n.array([[coefficient]])
    return [matrix,t.array([coefficient],"float64",[1,1]),
            sp.to_csr(sp.from_dense(matrix)),l.diagonal(n.array([coefficient]))]
let rhs = n.array([1])
let zero = n.array([0])
let exact_ops = formats(2)
let inexact_ops = formats(3)
for i in range(4):
    for method in ["cg","minres","gmres","bicgstab","lsqr","lsmr"]:
        let strict = s.solve(method,inexact_ops[i],rhs,{"tol":1e-18,"maxiter":5,"trace":2})
        let check = s.verify(inexact_ops[i],rhs,strict["solution"],{"tol":1e-18})
        if strict["converged"] or check["verified"] or strict["residual"] != check["residual"]:
            raise "unattainable tolerance disagrees with bounded verification"
        let achievable = s.solve(method,inexact_ops[i],rhs,{"tol":1e-12,"maxiter":1})
        let exact = s.solve(method,exact_ops[i],rhs,{"tol":1e-18,"maxiter":1})
        let initial = s.solve(method,inexact_ops[i],zero,{"tol":1e-18})
        if not achievable["converged"] or not exact["converged"] or exact["residual"] != 0:
            raise "achievable or exact control failed"
        if not initial["converged"] or initial["iterations"] != 0 or initial["residual"] != 0:
            raise "zero right hand side must pass at iteration zero"
let sparse = sp.tridiag(16,0,3,0)
let padded = sp.todense(sparse)
let typed = t.array(n.tolist(n.reshape(padded,[256])),"float64",[16,16])
let reversed = t.view(typed,[16,16],[-16,-1],255)
let wider_rhs = n.ones(16)
for op in [padded,reversed,sparse]:
    let r = s.solve("cg",op,wider_rhs,{"tol":1e-18,"maxiter":3})
    let q = s.verify(op,wider_rhs,r["solution"],{"tol":1e-18})
    if r["converged"] or q["verified"] or r["residual"]!=q["residual"]:
        raise "larger input bypassed cancellation verification"
print("bounded")
""", "bounded", stress=True)

    def test_mixed_refinement_convergence_uses_the_same_bounded_primal_residual(self):
        self.run_code(IMPORTS + """
let a = n.array([[1.0000000000000002]])
let b = n.array([1])
let report = s.refine(a,b,{"tol":1e-35})
let check = s.verify(a,b,report["solution"],{"tol":1e-35})
print(report["converged"],check["verified"],report["residual"]==check["residual"])
print(report["residual"]==4.930380657631324e-32)
let exact = s.refine(n.array([[2]]),b,{"tol":1e-35})
print(exact["converged"],exact["residual"])
""", "law law nae\nnae\nnae 0", stress=True)

    def test_matrix_free_and_csr_under_the_same_contract(self):
        self.run_code(IMPORTS + """
let a = l.poisson([3])
let b = sp.tridiag(3,-1,2,-1)
let rhs = n.array([0,0,4])
let current = s.solve("cg",a,rhs)
let csr = s.solve("cg",b,rhs)
print(l.info(a)["dtype"],l.info(a)["rows"],l.info(a)["workspace_bytes"])
print(n.tolist(l.apply(a,n.array([1,2,3]))),n.tolist(l.apply_transpose(a,n.array([1,2,3]))))
print(current["reason"]==csr["reason"],current["iterations"]==csr["iterations"])
print(abs(n.at(current["solution"],[2])-3) < 1e-12,s.verify(b,rhs,csr["solution"])["verified"])
""", "float64 3 0\n[0, 0, 4] [0, 0, 4]\nnae nae\nnae nae", stress=True)

    def test_typed_negative_strides_and_structured_operators(self):
        self.run_code(IMPORTS + """
let data = t.array([4,-1,-1,4],"float64",[2,2])
let backwards = t.view(data,[2,2],[-2,-1],3)
let rhs = t.view(t.array([3,6],"float64"),[2],[-1],1)
let report = s.solve("cg",backwards,rhs)
print(report["converged"],s.verify(backwards,rhs,report["solution"])["verified"])
let factor = n.array([[1,0],[0,2]])
let kron = l.kron(factor,factor)
let r = s.solve("cg",kron,n.ones(4),{"assume":{"positive_definite":true}})
print(r["converged"],l.info(kron)["workspace_bytes"])
let low = l.lowrank(factor,n.array([[1,0],[0,1]]))
let r = s.solve("gmres",low,n.array([2,4]))
print(r["converged"],s.verify(low,n.array([2,4]),r["solution"])["verified"])
try:
    s.solve("cg",kron,n.ones(4))
catch err:
    print(err["code"])
""", "nae nae\nnae 32\nnae nae\ndomain", stress=True)

    def test_operator_and_sparse_products_read_float64_views_without_packing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "typed-products.arda"
            script.write_text(IMPORTS + """
import ad
import pde
let a = n.array([[2,3],[5,7]])
let csr = sp.to_csr(sp.from_dense(a))
let typed = t.array([2,3,5,7],"float64",[2,2])
let src = t.array([2,22,1,11],"float64",[2,2])
t.save("rhs.atn",src)
let mapped = t.mmap("rhs.atn")
let rhs = t.view(mapped,[2,2],[-2,-1],3)
let x = t.view(mapped,[2],[-2],2)
let positive = t.view(src,[2],[2],0)
let broadcast = t.view(src,[2],[0],2)
for op in [a,typed,csr]:
    print(n.tolist(l.apply(op,rhs)),n.tolist(l.apply_transpose(op,rhs)))
print(t.tolist(sp.matvec(csr,x)),n.tolist(l.apply(csr,positive)),n.tolist(l.apply(csr,broadcast)))
let eye = n.array([[1,0],[0,1]])
let diag = n.array([2,3])
for op in [l.diagonal(diag),l.banded(0,0,n.array([[2,7]])),l.toeplitz(diag,diag),l.lowrank(a,eye),l.kron(n.array([[1]]),a),l.poisson([2]),pde.grid([2],1)]:
    let legacy = n.array([1,2])
    let a = l.apply(op,x)
    let b = l.apply(op,legacy)
    let u = l.apply_transpose(op,x)
    let v = l.apply_transpose(op,legacy)
    print(n.at(a,[0])==n.at(b,[0]) and n.at(a,[1])==n.at(b,[1]),
          n.at(u,[0])==n.at(v,[0]) and n.at(u,[1])==n.at(v,[1]))
print(n.tolist(l.apply(t.zeros([2,0],"float64"),t.zeros([0],"float64"))))
print(n.shape(l.apply(a,t.zeros([2,0],"float64"))))
for f in [l.apply,sp.matvec]:
    try:
        f(csr,t.array([1,2],"int64"))
    catch e:
        print(e["code"])
let active = ad.variable(t.array([1,2],"float64"))
let y = sp.matvec(csr,active)
try:
    l.apply(csr,active)
catch e:
    print(e["code"],t.tolist(ad.vjp(y,active,t.array([1,1],"float64"))))
collect()
let live = c.memory_stats()["tensor_heap_bytes"]
c.memory_budget(live+16)
let direct = l.apply(csr,x)
print(n.tolist(direct))
let retained = c.memory_stats()["tensor_heap_bytes"]
c.memory_budget(retained+16)
let sparse_result = sp.matvec(csr,x)
print(t.tolist(sparse_result))
let retained = c.memory_stats()["tensor_heap_bytes"]
try:
    l.apply_transpose(csr,x)
catch e:
    print(e["code"],c.memory_stats()["tensor_heap_bytes"]==retained)
""", encoding="utf-8")
            result = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                *["[[88, 8], [209, 19]] [[132, 12], [187, 17]]"] * 3,
                "[8, 19] [7, 17] [5, 12]", *["nae nae"] * 7, "[0, 0]", "[2, 0]",
                "dtype", "dtype", "ad_capability [7, 10]", "[8, 19]", "[8, 19]",
                "memory_budget nae",
            ])

    def test_tolerance_failure_and_trace_limits(self):
        self.run_code(IMPORTS + """
let indefinite = n.array([[1,2],[2,1]])
let b = n.array([1,-1])
let bad = s.solve("cg",indefinite,b)
let good = s.solve("minres",indefinite,b,{"trace":5})
print(bad["reason"],bad["breakdown"],good["converged"],len(good["trace"]))
let a = sp.tridiag(5,-1,2,-1)
let limited = s.solve("gmres",a,n.array([0,1,0,0,0]),{"restart":1,"maxiter":2,"trace":1})
print(limited["reason"],limited["converged"],limited["iterations"],limited["trace_truncated"])
let zero = s.solve("cg",a,n.zeros(5))
print(zero["reason"],zero["residual"],zero["iterations"])
""", "nonpositive_curvature nae nae 1\nmax_iterations law 2 nae\nconverged 0 0", stress=True)

    def test_budget_and_unwind_leave_existing_tensors_usable(self):
        self.run_code(IMPORTS + """
let a = n.array([[2,1],[0,2]])
let rhs = n.ones(2)
let live = c.memory_stats()["tensor_heap_bytes"]
let good = s.solve("gmres",a,rhs)
let work = good["workspace_bytes"]
good = mun
collect()
c.memory_budget(live+work+16)
try:
    s.solve("gmres",a,rhs,{"workspace_bytes":work-1})
catch err:
    print(err["code"])
try:
    s.solve("cg",a,rhs)
catch err:
    print(err["code"],c.memory_stats()["tensor_heap_bytes"]==live)
let again = s.solve("gmres",a,rhs,{"workspace_bytes":work})
print(again["converged"],s.verify(a,rhs,again["solution"])["verified"])
""", "memory_budget\ndomain nae\nnae nae", stress=True)

    def test_preconditioning_and_coo_failure_releases_payloads(self):
        self.run_code(IMPORTS + """
let a = sp.tridiag(5,-1,4,-1)
let b = n.array([1,2,4,5,3])
for preconditioner in ["jacobi","block_jacobi","ic0"]:
    let r = s.solve("cg",a,b,{"preconditioner":preconditioner})
    print(r["converged"],r["preconditioner"],s.verify(a,b,r["solution"])["verified"])
let non = sp.coo(2,2,[0,0,1,1],[0,1,0,1],[3,1,-1,2])
for method in ["gmres","bicgstab"]:
    let r = s.solve(method,non,n.array([3,1]),{"preconditioner":"ilu0"})
    print(r["converged"],r["iterations"])
try:
    s.solve("cg",a,b,{"preconditioner":"ilu0"})
catch err:
    print(err["code"])
let missing = sp.coo(2,2,[0,1],[1,0],[1,1])
let live = c.memory_stats()["tensor_heap_bytes"]
let rhs = n.ones(2)
try:
    s.solve("gmres",missing,rhs,{"preconditioner":"ilu0"})
catch err:
    print(err["code"],c.memory_stats()["tensor_heap_bytes"]==live+16)
""", "nae jacobi nae\nnae block_jacobi nae\nnae ic0 nae\nnae 1\nnae 1\ndomain\nsolver_breakdown nae",
                      stress=True)

    def test_least_squares_start_is_normalized_before_narrowing(self):
        self.run_code(IMPORTS + """
let passed = true
for magnitude in [1e-200,1,1e200]:
    let square = n.array([[magnitude]])
    let rectangular = n.array([[magnitude,0],[0,magnitude],[magnitude,magnitude]])
    for method in ["lsqr","lsmr"]:
        for matrix in [square,t.array([magnitude],"float64",[1,1]),sp.to_csr(sp.from_dense(square))]:
            let result = s.solve(method,matrix,n.array([magnitude]),{"tol":1e-10})
            passed = passed and result["converged"] and result["iterations"]==1 and result["solution"][0]==1
            passed = passed and result["residual"]==0 and result["normal_residual"]==0
        let typed = t.array([magnitude,0,0,magnitude,magnitude,magnitude],"float64",[3,2])
        for matrix in [rectangular,typed,sp.to_csr(sp.from_dense(rectangular))]:
            let result = s.solve(method,matrix,n.array([magnitude,-magnitude,0]),{"tol":1e-10})
            passed = passed and result["converged"] and result["iterations"]>0
            passed = passed and abs(result["solution"][0]-1)<1e-12 and abs(result["solution"][1]+1)<1e-12
            passed = passed and result["residual"]<1e-10 and result["normal_residual"]<1e-10
print(passed)
""", "nae", stress=True)

    def test_explicit_transpose_preserves_small_terms(self):
        self.run_code(IMPORTS + """
let a = n.array([[1],[1],[1]])
let typed = t.array([1,1,1], "float64", [3,1])
let csr = sp.to_csr(sp.from_dense(a))
let large = 9007199254740992.0
for rhs in [[large,1,-large],[large,-large,1],[1,large,-large],[-large,1,large],[-large,large,1],[1,-large,large]]:
    for op in [a,typed,csr]:
        print(l.apply_transpose(op,n.array(rhs))[0] == 1)
""", "nae\n" * 17 + "nae", stress=True)

    def test_inconsistent_least_squares_uses_normal_residual(self):
        self.run_code(IMPORTS + """
let a = n.array([[1,0],[1,1],[1,2]])
let b = n.array([1,4,3])
for method in ["lsqr","lsmr"]:
    let r = s.solve(method,a,b)
    let x = r["solution"]
    print(r["reason"],r["residual"]>0.3,r["normal_residual"]<1e-10,
          abs(n.at(x,[0])-5.0/3.0)<1e-12,abs(n.at(x,[1])-1)<1e-12)
""", "least_squares nae nae nae nae\nleast_squares nae nae nae nae", stress=True)

    def test_multigrid_bounds_and_weighted_rectangular_grid(self):
        self.run_code(IMPORTS + """
let op = l.poisson([3,4,5],[2,3,1])
let b = n.ones(60)
let good = s.multigrid(op,b,{"trace":2})
print(good["converged"],s.verify(op,b,good["solution"])["verified"],good["trace_truncated"])
let short = s.multigrid(op,b,{"maxiter":1})
print(short["reason"],short["iterations"])
try:
    s.multigrid(op,b,{"workspace_bytes":1})
catch err:
    print(err["code"])
""", "nae nae nae\nmax_iterations 1\nmemory_budget", stress=True)

    def test_mixed_refinement_and_float64_fallback(self):
        self.run_code(IMPORTS + """
let a = n.array([[4,1],[1,3]])
let b = n.array([6,7])
let r = s.refine(a,b,{"tol":1e-14})
print(r["converged"],r["fallback"],r["factor_dtype"],s.verify(a,b,r["solution"])["verified"])
let difficult = n.array([[1,1],[1,1+1e-8]])
let rhs = n.array([3,3+2e-8])
let precise = s.refine(difficult,rhs,{"tol":1e-14})
print(precise["converged"],precise["fallback"],precise["fallback_reason"],precise["factor_dtype"])
let singular = s.refine(n.array([[1,1],[1,1]]),n.array([1,2]))
print(singular["converged"],singular["breakdown"],singular["fallback_reason"])
""", "nae law float32 nae\nnae nae float32_factorization float64\nlaw nae float64_singular",
                      stress=True)

    def test_lanczos_exact_and_invariant_subspace(self):
        self.run_code(IMPORTS + """
let a = l.diagonal(n.array([1,6,2]))
let report = s.lanczos(a,n.array([1,1,1]),2,{"basis":3})
print(report["converged"],abs(n.at(report["values"],[0])-6)<1e-12,
      abs(n.at(report["values"],[1])-2)<1e-12)
let partial = s.lanczos(a,n.array([0,1,0]),2,{"basis":3})
print(partial["converged"],partial["reason"],n.tolist(partial["values"]))
""", "nae nae nae\nlaw invariant_subspace [6]", stress=True)

    def test_verification_real_complex_and_svd(self):
        self.run_code(IMPORTS + """
import complex as z
let diagonal = n.array([[2,0],[0,4]])
let b = n.array([2,8])
let check = s.verify(diagonal,b,n.array([1,2]),{"condition":true})
print(check["verified"],check["condition_inf"],check["backward_error_inf"])
let rot = n.array([[0,-1],[1,0]])
let e = s.verify_eigen(rot,z.new(0,1),{"real":n.array([1,0]),"imag":n.array([0,-1])})
print(e["verified"],e["residual"])
let u = n.array([0,1])
print(s.verify_svd(diagonal,4,u,u)["verified"],s.verify_svd(diagonal,3,u,u)["verified"])
print(s.requirements("minres")["symmetric"],s.requirements("lsqr")["apply_transpose"])
""", "nae 2 0\nnae 0\nnae law\nnae nae", stress=True)

    def test_eigen_verification_across_operator_and_vector_scales(self):
        self.run_code(IMPORTS + """
import complex as z
import pde
let valid = true
for a in [1e-200,1e200]:
    let dense = n.array([[a]])
    let vector = n.array([a])
    let typed = t.array([a],"float64",[1,1])
    let csr = sp.to_csr(sp.from_dense(dense))
    let operators = [dense,typed,csr,l.diagonal(vector),l.banded(0,0,dense),l.toeplitz(vector,vector),l.lowrank(dense,n.array([[1]])),l.kron(dense,n.array([[1]])),l.poisson([1],[a/2])]
    for magnitude in [1e-200,1,1e200]:
        let x = n.array([magnitude])
        for op in operators:
            let wrong = s.verify_eigen(op,2*a,x)
            let right = s.verify_eigen(op,a,x)
            valid = valid and !wrong["verified"] and abs(wrong["residual"]-1.0/3.0)<1e-14
            valid = valid and right["verified"] and abs(right["vector_norm"]/magnitude-1)<1e-14
        let rot = n.array([[0,-a],[a,0]])
        let complex_vector = {"real":n.array([magnitude,0]),"imag":n.array([0,-magnitude])}
        let wrong = s.verify_eigen(rot,z.new(0,2*a),complex_vector)
        let right = s.verify_eigen(rot,z.new(0,a),complex_vector)
        valid = valid and !wrong["verified"] and abs(wrong["residual"]-1.0/3.0)<1e-14
        valid = valid and right["verified"] and abs(right["vector_norm"]/magnitude-1.4142135623730951)<1e-14
let cartesian = pde.grid([1],1)
let checked = s.verify_eigen(cartesian,4,n.array([1e-300]))
valid = valid and !checked["verified"] and abs(checked["residual"]-1.0/3.0)<1e-14
let huge = n.array([[1e308,1e308],[1e308,1e308]])
let wrong = s.verify_eigen(huge,1e308,n.array([1e308,1e308]))
print(valid,!wrong["verified"] and abs(wrong["residual"]-1.0/3.0)<1e-14)
""", "nae nae", stress=True)

    def test_underflow_is_inconclusive_for_a_zero_eigenvalue(self):
        self.run_code(IMPORTS + """
let factor = n.array([[1e-300]])
let x = n.array([1])
for op in [l.lowrank(factor,factor),l.kron(factor,factor)]:
    print(s.verify_eigen(op,0,x)["verified"])
print(s.verify_eigen(l.diagonal(n.array([0])),0,x)["verified"])
""", "law\nlaw\nnae", stress=True)

    def test_bad_scaled_eigenpair_preserves_prior_verified_export(self):
        reproduction = (Path(__file__).resolve().parents[1] /
                        "docs/reviews/evidence/reproductions/qa_eigen_scale.arda")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "incorrect-eigenpair.json"
            report = root / "valid.arda"
            report.write_text(IMPORTS + """
import mathdoc as m
def eigenproblem(x):
    return 1e-200*x

let verification = s.verify_eigen(n.array([[1e-200]]),1e-200,n.array([1e-200]))
verification["tolerance"] = 1e-10
m.export(eigenproblem,"incorrect-eigenpair.json","json",
         {"verification":verification,"require_verified":true})
""", encoding="utf-8")
            for script in (report, reproduction):
                run = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                     capture_output=True, text=True, timeout=10)
                self.assertEqual(run.returncode, 0, run.stderr)
                if script == report:
                    valid = path.read_bytes()
                    self.assertIn(b'"verification_checked":true', valid)
                else:
                    self.assertEqual(run.stdout.splitlines()[1::2], ["verification"] * 3)
                    self.assertEqual(path.read_bytes(), valid)

    def test_opt_in_spectral_verification_preserves_legacy_nullspace_measurements(self):
        self.run_code(IMPORTS + """
let a = n.array([[1,3],[3,9]])
let x = n.array([-0.9486832980505138,0.31622776601683794])
let typed = t.array([1,3,3,9],"float64",[2,2])
for op in [a,typed,sp.to_csr(sp.from_dense(a))]:
    let legacy = s.verify_eigen(op,0,x)
    let eig = s.verify_eigen(op,0,x,{"normwise":true})
    let svd = s.verify_svd(op,0,x,x,{"normwise":true})
    print(legacy["verified"],eig["residual"]==1,eig["verified"],svd["verified"])
    print(eig["normwise_residual"]>1e-17 and eig["normwise_residual"]<2e-17,
          svd["normwise_residual"]<1e-16,eig["operator_scale"],eig["operator_scale_kind"])
let tiny = n.array([[1e-200]])
let wrong = s.verify_eigen(tiny,2e-200,n.array([1e-200]),{"normwise":true})
print(wrong["verified"],abs(wrong["normwise_residual"]-1.0/3.0)<1e-14)
let wrong = s.verify_svd(tiny,2e-200,n.array([1]),n.array([1]),{"normwise":true})
print(wrong["verified"],abs(wrong["normwise_residual"]-1.0/3.0)<1e-14)
let zero = l.diagonal(n.array([0]))
print(s.verify_eigen(zero,0,n.array([1]),{"normwise":true})["normwise_residual"])
try:
    s.verify_eigen(l.kron(a,a),0,n.ones(4),{"normwise":true})
catch err:
    print(err["code"])
""", ("law nae nae nae\nnae nae 10 frobenius\n" * 3 +
      "law nae\nlaw nae\n0\nunavailable").strip(), stress=True)

    def test_svd_receipts_refuse_underflowed_singular_vector_products(self):
        self.run_code(IMPORTS + """
let a = n.array([[5e-324,0],[0,0]])
let x = n.array([0.4,0.916515138991168])
let right = n.array([0,1])
for op in [a,t.array([5e-324,0,0,0],"float64",[2,2]),sp.to_csr(sp.from_dense(a))]:
    let legacy = s.verify_svd(op,0,x,x)
    let scaled = s.verify_svd(op,0,x,x,{"normwise":true})
    let exact = s.verify_svd(op,0,right,right)
    print(legacy["verification"]["verified"],legacy["residual"]==1,
          scaled["verification"]["verified"],abs(scaled["normwise_residual"]-0.4)<1e-14,
          exact["verification"]["verified"])
let factor = n.array([[1e-300]])
let hidden = l.lowrank(factor,factor)
let result = s.verify_svd(hidden,0,n.ones(1),n.ones(1))
print(result["verification"]["verified"],result["verification"]["residual"])
""", "law nae law nae nae\n" * 3 + "law mun", stress=True)

    def test_native_verification_receipt_and_zero_rhs_explicit_tolerance(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "verify.arda"
            script.write_text(IMPORTS + """
import mathdoc as m
def problem(x):
    return x
let a = n.array([[2]])
let x = n.array([3])
let b = n.array([6])
let receipt = s.verify(a,b,x)["verification"]
m.export(problem,"verified.json","json",{"verification":receipt,"require_verified":true})
m.export(problem,"verified.html","html",{"verification":receipt,"require_verified":true})
try:
    receipt["tolerance"] = 123
catch e:
    print(e["code"])
let zero = n.array([0])
print(s.verify(a,zero,zero)["verification"])
let absolute = s.verify(a,zero,zero,{"atol":0})["verification"]
print(absolute["criterion"],absolute["units"],absolute["verified"])
let failed = s.verify(a,zero,x,{"atol":0})["verification"]
for r in [failed,{"kind":"arda.verification","residual":0,"tolerance":1,"verified":true}]:
    try:
        m.export(problem,"verified.json","json",{"verification":r,"require_verified":true})
    catch e:
        print(e["code"])
""", encoding="utf-8")
            result = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                "readonly", "mun", "absolute_l2 rhs nae", "verification", "verification",
            ])
            observed = json.loads((root / "verified.json").read_bytes())["observed"]
            self.assertIn("<h2>Verification provenance</h2>\n<pre>native_receipt</pre>",
                          (root / "verified.html").read_text())
            self.assertEqual(observed["verification_source"], "native_receipt")
            self.assertEqual(observed["verification"], {
                "kind": "arda.verification", "schema": 1, "criterion": "relative_l2",
                "units": "1", "residual": 0, "residual_upper_bound": 0, "tolerance": 1e-08,
                "source": "recomputed_residual", "backend": "portable", "precision": "float64",
                "ranks": 1, "verified": True,
            })

    def test_arnoldi_complex_pair_or_explicit_backend_error(self):
        self.run_code(IMPORTS + """
let a = n.array([[0,-2,1],[2,0,0],[0,0,1]])
let supported = false
try:
    let r = s.arnoldi(a,n.ones(3),2,{"basis":3,"tol":1e-12})
    let im = r["values_imag"]
    supported = r["converged"] and abs(abs(n.at(im,[0]))-2)<1e-12 and abs(n.at(im,[0])+n.at(im,[1]))<1e-12
catch err:
    supported = err["code"]=="backend"
print(supported)
""", "nae", stress=True)

    def test_retired_solver_exports_are_absent(self):
        imports = "tol high\ntol sparse as sp\n"
        for name in ("high.cg", "high.poisson", "high.laplace", "high.lstsq",
                     "sp.cg", "sp.pcg", "sp.verify", "sp.workspace"):
            with self.subTest(name=name):
                self.run_code(imports + f"pedo({name})", error="no attribute", stress=True)

    def test_gmres_restarts_after_a_productive_near_invariant_cycle(self):
        self.run_code(IMPORTS + """
let a = n.array([[1,0],[0,2]])
let b = n.array([1,1e-17])
let good = s.solve("gmres",a,b,{"tol":1e-20,"restart":2})
let cap = s.solve("gmres",a,b,{"tol":1e-20,"restart":1,"maxiter":1})
print(good["reason"],good["iterations"],good["residual"],n.tolist(good["solution"]))
print(cap["reason"],cap["iterations"],cap["converged"])
let singular = s.solve("gmres",n.zeros(2,2),b)
print(singular["reason"],singular["converged"])
""", "converged 2 0 [1, 5e-18]\nmax_iterations 1 law\nnumerical_breakdown law",
                      stress=True)

    def test_scaled_residuals_and_condition_without_an_explicit_inverse(self):
        self.run_code(IMPORTS + """
let r = s.verify(l.diagonal(n.array([1,1])),n.array([1e308,0]),n.array([-1e308,0]))
print(r["verified"],r["residual"],r["absolute_residual"],r["backward_error_inf"])
let small = s.verify(n.array([[1e-310,0],[0,2e-310]]),n.array([1e-310,2e-310]),
                     n.ones(2),{"condition":true})
print(small["verified"],small["condition_inf"])
let diag = n.ones(257)
diag[0] = 1e-300
diag[256] = 1e-100
let cond = s.verify(l.diagonal(diag),diag,n.ones(257),{"condition":true})
print(cond["verified"],abs(cond["condition_inf"]/1e300-1)<1e-12)
diag[0] = 0
let singular = s.verify(l.diagonal(diag),diag,n.ones(257),{"condition":true})
print(singular["verified"],singular["condition_inf"])
""", "law 2 inf 1\nnae 2\nnae nae\nnae inf", stress=True)

    def test_dense_condition_keeps_a_representable_near_limit_result(self):
        self.run_code(IMPORTS + """
let tiny = 6e-309
let matrix = n.array([[1,0],[0,tiny]])
let rhs = n.array([1,tiny])
let report = s.verify(matrix,rhs,n.ones(2),{"condition":true})
print(report["verified"],abs(report["condition_inf"]*tiny-1)<1e-14)
""", "nae nae", stress=True)

    def test_cg_borrows_packed_rhs_and_accounts_for_a_signed_stride_copy(self):
        self.run_code(IMPORTS + """
import tensor as t
let a = l.diagonal(n.array([2,4,8]))
let flat = t.array([8,4,2],"float64")
let rev = t.view(flat,[3],[-1],2)
let packed = n.array([2,4,8])
let answer = s.solve("cg",a,packed,{"tol":1e-12,"workspace_bytes":72})
let strided = s.solve("cg",a,rev,{"tol":1e-12,"workspace_bytes":96})
print(answer["workspace_bytes"],strided["workspace_bytes"],
      n.norm(answer["solution"]-strided["solution"])==0,
      n.norm(answer["solution"]-1)<1e-12,n.tolist(packed))
try:
    s.solve("cg",a,rev,{"workspace_bytes":95})
catch e:
    print(e["code"])
""", "72 96 nae nae [2, 4, 8]\nmemory_budget", stress=True)

    def test_ilu_zero_nnz_reports_a_missing_pivot_without_null_copy(self):
        self.run_code(IMPORTS + """
let zero = sp.csr(2,2,[0,0,0],[],[])
try:
    s.solve("gmres",zero,n.ones(2),{"preconditioner":"ilu0"})
catch e:
    print(e["code"])
""", "solver_breakdown", stress=True)
