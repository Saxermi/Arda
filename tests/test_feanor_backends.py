"""Explicit compiler backends, cache lifetime, symbolic domains and parallel schedules."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

import test_arda


class FeanorBackendTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_jit_guards_cache_and_bytecode_fallback(self):
        self.run_code("""
        import ir
        import tensor as t
        def f(a,b):
            return a*b+a
        def same(a,b):
            return a*b+a
        let a = t.zeros([8193],"float64")+2.0
        let b = t.zeros([8193],"float64")+3.0
        let jit = {"engine":"jit","fallback":"bytecode"}
        let tiny = t.array([2.0],"float64")
        let small = ir.compile(f,[tiny,tiny],jit)
        print(t.tolist(ir.execute(small)),ir.cache()["compilations"])
        let p = ir.compile(f,[a,b],jit)
        let r = ir.run(p)
        let available = ir.cache()["available"]
        let expected = "ir"
        let first = 0
        if available:
            expected = "jit"
            first = 1
        print(t.sum(r["value"]),r["engine"] == expected)
        let q = ir.compile(same,[a,b],jit)
        let r2 = ir.run(q)
        let stats = ir.cache()
        print(t.sum(r2["value"]) == t.sum(r["value"]),stats["compilations"] == first,
              stats["hits"] == first,stats["charged_bytes"] <= stats["limit_bytes"])
        let checked = true
        if available:
            ir.cache(0)
            checked = ir.cache()["charged_bytes"] == 0 and ir.cache()["evictions"] == 1
            checked = checked and t.sum(ir.execute(p)) == 65544 and ir.run(p)["engine"] == "ir"
            ir.cache(100)
            ir.run(p)
            let misses = ir.cache()["misses"]
            ir.run(p)
            checked = checked and ir.cache()["misses"] == misses and ir.cache()["charged_bytes"] == 0
            ir.cache(1048576)
            checked = checked and ir.run(p)["engine"] == "jit" and ir.cache()["compilations"] == 2
        else:
            checked = t.sum(ir.execute(p)) == 65544
        print(checked)
        t.put(a,[0],5.0)
        try:
            ir.execute(p)
        catch e:
            print(e["code"])
        """, "[6] 0\n65544 nae\nnae nae nae nae\nnae\nmutation",
             stress=True)

    def test_trace_and_budgeted_parallel_schedule(self):
        self.run_code("""
        import ir
        import tensor as t
        import compute as c
        def f(a,b):
            return (a*b+a*b)+(1.5*4.0)
        let a = t.zeros([65539],"float64")+2.0
        let b = t.zeros([65539],"float64")+3.0
        let p = ir.compile(f,[a,b],{"threads":2,"workspace_bytes":262144})
        let r = ir.run(p)
        let traced = ir.run(p,2)
        print(r["mode"],r["engine"],r["threads"] >= 1 and r["threads"] <= 2,
              r["workspace_bytes"] <= 262144)
        print(traced["mode"],traced["engine"],traced["threads"],len(traced["trace"]["trace"]),
              traced["trace"]["trace"][1]["start"])
        let pt = ir.compile(f,[a,b],{"threads":2,"workspace_bytes":131072})
        let bounded = ir.run(pt)
        print(bounded["threads"],bounded["workspace_bytes"],
              t.sum(bounded["value"]) == 18*65539,t.sum(r["value"]) == t.sum(traced["value"]))
        print(c.memory_stats()["workspace_reserved_bytes"])
        """, "optimized ir nae nae\ntraced ir 1 2 8192\n1 131072 nae nae\n0", stress=True)

    def test_interruptible_pointwise_ir_preserves_results_and_reports_one_worker(self):
        self.run_code("""
        import ir
        import tensor as t
        def f(a,b):
            return (a*b+a*b)+6
        let a = t.zeros([65539],"float64")+2
        let b = t.zeros([65539],"float64")+3
        let plan = ir.compile(f,[a,b],{"threads":2,"workspace_bytes":262144})
        let result = ir.run(plan)
        print(ir.inspect(plan)["requested_threads"],result["threads"],
              t.sum(result["value"])==18*65539)
        """, "2 1 nae", flags=("--interruptible",))

    def test_symbolic_domains_rewrites_and_lifetime(self):
        self.run_code("""
        import sym as s
        def build():
            def f(x):
                let q = x/x
                return (q+0)*1
            return [s.simplify(f,{"assume":{"x":"positive"}}),
                    s.simplify(f,{"budget":0}),s.diff(f,"x")]
        let e = build()
        collect()
        collect()
        print(s.inspect(e[0])["tex"],s.inspect(e[0])["rewrites"],s.evaluate(e[0],[2]))
        print(s.inspect(e[1])["rewrites"],s.evaluate(e[1],[-2]),s.evaluate(e[2],[2]))
        for expr in e:
            try:
                s.evaluate(expr,[0])
            catch err:
                print(err["code"])
        def g(x):
            return sqrt(x)+sin(x)
        let derivative = s.diff(g,"x")
        print(s.inspect(derivative)["derivative_of"],
              abs(s.evaluate(derivative,[4])-(0.25+cos(4))) < 0.000000000000001)
        print(s.evaluate(s.simplify(g),[0]))
        try:
            s.evaluate(derivative,[0])
        catch err:
            print(err["code"])
        try:
            s.diff(g,"x",{"budget":0})
        catch err:
            print(err["code"])
        let sqrt = lambda x: x
        try:
            s.evaluate(derivative,[4])
        catch err:
            print(err["code"])
        """, "1 3 1\n0 1 0\nsym_domain\nsym_domain\nsym_domain\n"
             "x nae\n0\nsym_domain\nsym_budget\nsym_binding", stress=True)

    def test_aot_object_links_against_c_and_preserves_order(self):
        backend = self.run_code('import ir\nprint(ir.cache()["available"])').strip()
        if backend != "nae":
            self.skipTest("LLVM=1 required")
        compiler = shlex.split(os.environ.get("ARDA_AOT_TEST_CC", "cc"))
        if not compiler or not shutil.which(compiler[0]):
            self.skipTest("native C linker required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "export.arda").write_text("""
import tensor
import ir
def kernel(a,b,c):
    return c+a*b
let x = tensor.zeros([1],"float64")
let p = ir.compile(kernel,[x,x,x])
print(ir.aot(p,"kernel.o") > 0)
""", encoding="utf-8")
            (root / "consumer.c").write_text("""
#include <assert.h>
#include <math.h>
#include <stddef.h>

void arda_ir_kernel_v1(size_t n, const double *const *inputs, double *out);

int main(void) {
    double a[] = {1.0 + 0x1p-27, -0.0, 2.0};
    double b[] = {1.0 - 0x1p-27, 1.0, 3.0};
    double c[] = {-1.0, -0.0, 4.0};
    double out[] = {-99.0, -99.0, -99.0};
    const double *inputs[] = {a,b,c};
    arda_ir_kernel_v1(0, inputs, out);
    assert(out[0] == -99.0);
    arda_ir_kernel_v1(3, inputs, out);
    assert(out[0] == 0.0 && out[1] == 0.0 && signbit(out[1]) && out[2] == 10.0);
}
""", encoding="utf-8")
            command = [test_arda.BIN, "--gc-stress", "export.arda"]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                    check=True, timeout=20)
            self.assertEqual(result.stdout.strip(), "nae")
            subprocess.run([*compiler, "consumer.c", "kernel.o", "-o", "consumer"], cwd=root,
                           capture_output=True, check=True, timeout=20)
            subprocess.run([root / "consumer"], cwd=root, check=True, timeout=20)
            denied = subprocess.run([test_arda.BIN, "--no-file-io", "export.arda"], cwd=root,
                                    capture_output=True, text=True, timeout=20)
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn("file access is disabled", denied.stderr)
