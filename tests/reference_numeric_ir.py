"""Seeded NumPy references for optimized and baseline numerical IR schedules."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from reference_compute import np, save_tensor
import test_arda


@unittest.skipIf(np is None, "NumPy is required")
class NumericIrReferenceTests(unittest.TestCase):
    def test_strided_float64_expression_and_contraction(self):
        rng = np.random.default_rng(2401)
        a, b, c = rng.normal(size=(3, 31, 47))
        right = rng.normal(size=(17, 47))
        a[0, :3] = [1.0 + 2**-27, -0.0, 0.0]
        b[0, -3:] = [2.0, 1.0, 1.0 - 2**-27]
        c[0, :3] = [-1.0, -0.0, 0.0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in zip(("a", "b", "c", "rhs"), (a, b, c, right)):
                save_tensor(root / f"{name}.atn", data)
            script = root / "check.arda"
            script.write_text("""
import tensor as t
import ir as i
def left(a,b,c):
    return a*b+c
def right(a,b,c):
    return c+a*b
def reuse(a,b,c):
    let dead = -c
    let constant = 1.5*4.0
    return (a*b+a*b)+constant
def matrix(a,b):
    return t.matmul(a,b)
let a = t.mmap("a.atn")
let b = t.view(t.mmap("b.atn"),[31,47],[47,-1],46)
let c = t.mmap("c.atn")
for name in ["left","right","reuse"]:
    let functions = {"left":left,"right":right,"reuse":reuse}
    let p = i.compile(functions[name],[a,b,c],{"workspace_bytes":2048})
    let q = i.compile(functions[name],[a,b,c],{"optimize":false,"workspace_bytes":2048})
    t.save(name+".atn",i.execute(p))
    t.save(name+"_baseline.atn",i.execute(q))
let bt = t.view(t.mmap("rhs.atn"),[47,17],[1,-47],752)
for budget in [0,64,8192]:
    let p = i.compile(matrix,[b,bt],{"workspace_bytes":budget,"block":11})
    t.save("matrix"+str(budget)+".atn",i.execute(p))
""", encoding="utf-8")
            subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                           capture_output=True, text=True, timeout=15, check=True)

            def read(name, shape):
                return np.fromfile(root / f"{name}.atn", dtype="<f8", offset=128).reshape(shape)

            flipped = b[:, ::-1]
            for name, expected in (("left", a * flipped + c), ("right", c + a * flipped),
                                   ("reuse", (a * flipped + a * flipped) + 6.0)):
                for suffix in ("", "_baseline"):
                    np.testing.assert_array_equal(read(name + suffix, a.shape).view("u8"),
                                                  expected.view("u8"))

            expected = flipped @ right[::-1].T
            baseline = read("matrix0", expected.shape)
            for cap in (0, 64, 8192):
                actual = read(f"matrix{cap}", expected.shape)
                np.testing.assert_array_equal(actual.view("u8"), baseline.view("u8"))
                np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=2e-14)

    def test_backend_order_on_odd_packed_vectors(self):
        rng = np.random.default_rng(243)
        a, b, c = rng.uniform(-1, 1, size=(3, 65539))
        a[:4] = [1.0 + 2**-27, -0.0, 2.0, 0.0]
        b[:4] = [1.0 - 2**-27, 1.0, 3.0, 0.0]
        c[:4] = [-1.0, -0.0, 4.0, 0.0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in zip("abc", (a, b, c)):
                save_tensor(root / f"{name}.atn", data)
            script = root / "backends.arda"
            script.write_text("""
import ir
import tensor as t
def kernel(a,b,c):
    let u = c+a*b
    let v = a-b
    return (u*c+u*u)-v
def ordered(a,b,c):
    return c+a*b
let a = t.read_block("a.atn",0,65539)
let b = t.read_block("b.atn",0,65539)
let c = t.read_block("c.atn",0,65539)
let values = [a,b,c]
t.save("bytecode.atn",kernel(a,b,c))
let opts = {"workspace_bytes":524288}
let p = ir.compile(kernel,values,opts)
t.save("serial.atn",ir.execute(p))
let q = ir.compile(kernel,values,{"threads":2,"workspace_bytes":524288})
let output = ir.run(q)
t.save("parallel.atn",output["value"])
let j = ir.compile(kernel,values,{"engine":"jit","workspace_bytes":524288})
let native = ir.run(j)
t.save("jit.atn",native["value"])
let f = ir.compile(ordered,values,{"engine":"jit","workspace_bytes":0})
let edge = ir.run(f)
t.save("edge.atn",edge["value"])
print(ir.cache()["available"],native["engine"],edge["engine"],output["threads"])
""", encoding="utf-8")
            env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_THREAD_LIMIT="2")
            result = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root, env=env,
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            available, native, edge, threads = result.stdout.split()
            expected_engine = "jit" if available == "nae" else "ir"
            self.assertEqual((native, edge), (expected_engine, expected_engine))
            if os.environ.get("ARDA_TEST_PARALLEL") == "1":
                self.assertEqual(int(threads), 2)
            else:
                self.assertIn(int(threads), (1, 2))
            u = c + a * b
            expected = (u * c + u * u) - (a - b)
            for name in ("bytecode", "serial", "parallel", "jit"):
                actual = np.fromfile(root / f"{name}.atn", dtype="<f8", offset=128)
                np.testing.assert_array_equal(actual.view("u8"), expected.view("u8"))
            ordered = np.fromfile(root / "edge.atn", dtype="<f8", offset=128)
            np.testing.assert_array_equal(ordered.view("u8"), u.view("u8"))
