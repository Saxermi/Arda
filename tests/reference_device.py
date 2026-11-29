"""Independent NumPy references for device operations and uneven pipeline tiles."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from reference_compute import np, save_tensor
import test_arda


@unittest.skipIf(np is None, "NumPy required")
class DeviceReferenceTests(unittest.TestCase):
    def test_seeded_device_and_hybrid_reference(self):
        rng = np.random.default_rng(2502)
        left, right = rng.uniform(-1, 1, (2, 263))
        a, b = rng.uniform(-1, 1, (29, 17)), rng.uniform(-1, 1, (17, 23))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key, value in zip(("left", "right", "a", "b"), (left, right, a, b)):
                save_tensor(root / f"{key}.atn", value)
            script = root / "reference.arda"
            script.write_text("""
import device as d
import tensor as t
def run(backend,dtype):
    let x = t.cast(t.mmap("left.atn"),dtype)
    let y = t.cast(t.mmap("right.atn"),dtype)
    let u = d.alloc(backend,[263],dtype)
    let v = d.alloc(backend,[263],dtype)
    let out = d.alloc(backend,[263],dtype)
    d.upload(u,x)
    d.upload(v,y)
    d.enqueue("axpy",out,u,v,0.75)
    let z = d.wait(d.download(out))
    let prefix = backend+dtype
    t.save(prefix+"axpy.atn",z)
    let sum = d.alloc(backend,[1],dtype)
    d.enqueue("sum",sum,out)
    t.save(prefix+"sum.atn",d.wait(d.download(sum)))
    let ax = d.alloc(backend,[29,17],dtype)
    let bx = d.alloc(backend,[17,23],dtype)
    let c = d.alloc(backend,[29,23],dtype)
    d.upload(ax,t.cast(t.mmap("a.atn"),dtype))
    d.upload(bx,t.cast(t.mmap("b.atn"),dtype))
    d.enqueue("matmul",c,ax,bx)
    d.enqueue("matmul",c,ax,bx)
    t.save(prefix+"matrix.atn",d.wait(d.download(c)))
    let offload = 0
    if backend != "cpu":
        offload = 201
    let pipe = d.hybrid_axpy(x,y,0.75,backend,offload,61)
    t.save(prefix+"hybrid.atn",pipe["value"])
    print(backend,dtype)
for backend in ["cpu","opencl_cpu","opencl"]:
    if d.available(backend):
        run(backend,"float32")
        if d.info(backend)["float64"]:
            run(backend,"float64")
""", encoding="utf-8")
            proc = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                  capture_output=True, text=True, timeout=35)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            paths = [line.split() for line in proc.stdout.splitlines()]
            self.assertIn(["cpu", "float64"], paths)
            for backend, dtype in paths:
                with self.subTest(backend=backend, dtype=dtype):
                    f32 = dtype == "float32"
                    kind = np.float32 if f32 else np.float64
                    prefix = backend + dtype

                    def read(operation):
                        return np.fromfile(root / f"{prefix}{operation}.atn",
                                           dtype="<f4" if f32 else "<f8", offset=128)

                    expected = right.astype(kind) + left.astype(kind)*kind(.75)
                    np.testing.assert_array_equal(read("axpy"), expected)
                    np.testing.assert_array_equal(read("hybrid"), expected)
                    np.testing.assert_allclose(read("sum"), np.sum(expected, dtype=np.float64),
                                               atol=5e-6 if f32 else 3e-14, rtol=0)
                    np.testing.assert_allclose(read("matrix").reshape(29, 23),
                                               a.astype(kind) @ b.astype(kind),
                                               atol=2e-6 if f32 else 4e-15, rtol=0)
