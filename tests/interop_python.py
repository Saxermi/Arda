"""Python host and optional NumPy/SciPy interoperability tests."""
from concurrent.futures import ThreadPoolExecutor
import json
import locale
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest
import weakref

from arda import ArdaError, VM

try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy.sparse import csr_matrix, csr_array
except ImportError:
    csr_matrix = csr_array = None


class HostTests(unittest.TestCase):
    def test_numeric_locale_independence_in_parallel_vms(self):
        original = locale.setlocale(locale.LC_NUMERIC)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix = root / "matrix.mtx"
            matrix.write_text("%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 1.5\n")

            def evaluate(index):
                output = root / f"copy-{index}.mtx"
                with VM(file_io=True, gc_stress=True) as vm:
                    vm.eval(f"""
import sparse as sp
import text as t
let entries = len([1,5])
def combine(a,b):
    return a*10+b

let named = combine(a:1,b:5)
let literal = 1.25e+1
let converted = float("1.5")
let text = str(converted)
let min_int = -9223372036854775808
let neg_zero = -0.0
let hex_float = 0x1.8p1
let machine = t.format_float64(t.parse_float64("1.0000000000000002"))
sp.write_mm({json.dumps(str(output))},sp.read_mm({json.dumps(str(matrix))}))
""")
                    values = []
                    for name in ("entries", "named", "literal", "converted", "text", "min_int", "neg_zero",
                                 "hex_float", "machine"):
                        with vm.get(name) as value:
                            values.append(value.scalar())
                self.assertTrue(output.read_text().endswith("1 1 1.5\n"))
                self.assertIs(type(values[0]), int)
                self.assertIs(type(values[2]), float)
                self.assertEqual(math.copysign(1, values[6]), -1)
                return values

            try:
                for name in ("C", "de_DE.utf8"):
                    try:
                        selected = locale.setlocale(locale.LC_NUMERIC, name)
                    except locale.Error:
                        self.skipTest(f"{name} is unavailable")
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        snapshots = list(pool.map(evaluate, range(8)))
                    self.assertEqual(locale.setlocale(locale.LC_NUMERIC), selected)
                    self.assertEqual(snapshots, [[2, 15, 12.5, 1.5, "1.5", -(2**63), -0.0, 3.0, "1.0000000000000002"]] * 8)
            finally:
                locale.setlocale(locale.LC_NUMERIC, original)

    def test_float64_machine_text_against_python(self):
        rng = random.Random(20261130)
        patterns = [0, 1 << 63, 1, (1 << 52) - 1, 1 << 52, 0x7FEFFFFFFFFFFFFF]
        patterns += [(exponent << 52) | rng.getrandbits(52) | ((exponent % 2) << 63)
                     for exponent in range(2047)]
        with VM(gc_stress=True) as vm:
            vm.eval("import text as t\nlet encode=t.format_float64\nlet decode=t.parse_float64")
            with vm.get("encode") as encode, vm.get("decode") as decode:
                for bits in patterns:
                    raw = struct.pack(">Q", bits)
                    value = struct.unpack(">d", raw)[0]
                    with vm.call(encode, value) as encoded:
                        formatted = encoded.scalar()
                        self.assertEqual(struct.pack(">d", float(formatted)), raw, hex(bits))
                        with vm.call(decode, formatted) as decoded:
                            self.assertEqual(struct.pack(">d", decoded.scalar()), raw, hex(bits))
                    with vm.call(decode, repr(value)) as decoded:
                        self.assertIs(type(decoded.scalar()), float)
                        self.assertEqual(struct.pack(">d", decoded.scalar()), raw, hex(bits))

    def test_aborted_module_requires_a_new_vm_and_preserves_completed_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = str(root / "host.arda")
            (root / "complete.arda").write_text("""
let count = 0
def bump():
    count = count + 1
""")
            (root / "aborted.arda").write_text("""
import "complete.arda" as dependency
import numc as n
dependency.bump()
let work = n.ones(65536)
let result = 0
for i in range(1000):
    result = result + i
""")
            source = 'import "aborted.arda" as experiment\nlet result = experiment.result'
            for key, limit, code in (("instructions", 200, "instruction_limit"),
                                     ("managed_bytes", 200000, "memory_limit")):
                with self.subTest(limit=key), VM(file_io=True) as vm:
                    vm.eval('import "complete.arda" as done\nlet unrelated = 42', path)
                    vm.set_limits(**{key: limit})
                    with self.assertRaises(ArdaError) as stopped:
                        vm.eval(source, path)
                    self.assertEqual(stopped.exception.code, code)
                    vm.set_limits()
                    with self.assertRaisesRegex(ArdaError, "previously failed"):
                        vm.eval(source, path)
                    for name in ("experiment", "result"):
                        with self.assertRaises(ArdaError):
                            vm.get(name)
                    vm.eval("let preserved = unrelated + done.count", path)
                    with vm.get("preserved") as result:
                        self.assertEqual(result.scalar(), 43)
            with VM(file_io=True) as fresh:
                fresh.eval(source, path)
                with fresh.get("result") as result:
                    self.assertEqual(result.scalar(), 499500)

    def test_scalar_calls_isolation_and_recovery(self):
        with VM(gc_stress=True) as a, VM() as b:
            a.eval("def identity(x):\n    collect()\n    return x")
            for value in (None, True, False, (1 << 63) - 1, 1.5, "Palantír"):
                with a.call("identity", value) as out:
                    self.assertEqual(out.scalar(), value)
            with self.assertRaises(OverflowError):
                a.call("identity", 1 << 63)
            with b.scalar(12) as value:
                with self.assertRaisesRegex(ValueError, "another VM"):
                    a.call("identity", value)
            with self.assertRaises(ArdaError) as err:
                b.get("identity")
            self.assertEqual(err.exception.code, "not_found")
            with self.assertRaises(ArdaError) as err:
                a.eval('throw {"code":"custom","message":"detail"}')
            self.assertEqual((err.exception.code, str(err.exception), err.exception.line),
                             ("custom", "detail", 1))
            with a.call("identity", 42) as out:
                self.assertEqual(out.scalar(), 42)


@unittest.skipIf(np is None, "NumPy is required")
class TensorTests(unittest.TestCase):
    def test_readonly_borrow_and_pin_own_lifetime(self):
        with VM(gc_stress=True) as vm:
            array = np.arange(12.0).reshape(3, 4).copy()
            array.flags.writeable = False
            owner = weakref.ref(array)
            with vm.from_numpy(array, copy=False) as value:
                vm.set("x", value)
                exported = value.numpy(copy=False)
                self.assertTrue(np.shares_memory(array, exported))
                with self.assertRaisesRegex(ValueError, "external owner"):
                    vm.from_numpy(exported, copy=False)
                with vm.from_numpy(exported) as cloned:
                    self.assertFalse(np.shares_memory(exported, cloned.numpy()))
            with self.assertRaises(ArdaError) as err:
                vm.eval("import tensor as t\nt.put(x,[0,0],1)")
            self.assertEqual(err.exception.code, "readonly")
            vm.eval("x = nil")
            del array
            vm.collect()
            self.assertIsNotNone(owner())
            with self.assertRaises(ValueError):
                exported.flags.writeable = True
            np.testing.assert_array_equal(exported.ravel(), np.arange(12.0))
            with self.assertRaises(ArdaError) as err:
                vm.close()
            self.assertEqual(err.exception.code, "busy")
            del exported
            vm.collect()
            vm.collect()
            self.assertIsNone(owner())

    def test_strided_and_non_native_endian_copies(self):
        with VM(gc_stress=True) as vm:
            data = np.arange(12, dtype=np.int32).reshape(3, 4)
            data = data.astype(data.dtype.newbyteorder("S"))[:, ::-1]
            with self.assertRaises(ValueError):
                vm.from_numpy(data, copy=False)
            with vm.from_numpy(data) as value:
                copied = value.numpy(copy=True)
                self.assertTrue(copied.dtype.isnative and copied.flags.writeable)
                self.assertFalse(np.shares_memory(copied, data))
                np.testing.assert_array_equal(copied, data)
                vm.set("tensor", value)
            vm.eval("import tensor as t\nlet transpose = t.permute(tensor,[1,0])")
            with vm.get("transpose") as value:
                with self.assertRaises(ArdaError) as err:
                    value.numpy(copy=False)
                self.assertEqual(err.exception.code, "unavailable")
                np.testing.assert_array_equal(value.numpy(copy=True), data.T)
            with vm.from_numpy(np.empty((3, 0), dtype=np.complex64)) as value:
                self.assertEqual(value.numpy(copy=True).shape, (3, 0))


@unittest.skipIf(csr_matrix is None, "SciPy is required")
class SparseTests(unittest.TestCase):
    def test_csr_roundtrip_matvec_and_shared_readonly_values(self):
        reference = csr_array(([1.0, -3.0, 2.0], [1, 2, 0], [0, 2, 2, 3]), shape=(3, 3))
        x = np.array([3.0, 4.0, 6.0])
        with VM(gc_stress=True) as vm:
            with self.assertRaises(ValueError):
                vm.from_scipy(reference, copy=False)
            with vm.from_scipy(reference) as value, vm.from_numpy(x) as vx:
                first = value.scipy()
                other = value.scipy()
                independent = value.scipy(copy=True)
                self.assertIsInstance(first, csr_matrix)
                self.assertTrue(np.shares_memory(first.data, other.data))
                self.assertFalse(np.shares_memory(first.data, reference.data))
                self.assertFalse(np.shares_memory(first.data, independent.data))
                self.assertFalse(first.data.flags.writeable)
                vm.set("a", value)
                vm.set("x", vx)
                vm.eval("import sparse as s\nlet y = s.matvec(a,x)")
                with vm.get("y") as result:
                    np.testing.assert_array_equal(result.numpy(copy=True), reference @ x)
            del first, other

    def test_rejects_invalid_and_unsorted_csr(self):
        with VM() as vm:
            invalid = csr_matrix(([1.0, 2.0], [2, 0], [0, 2]), shape=(1, 3))
            with self.assertRaises(ArdaError):
                vm.from_scipy(invalid)
            invalid.indptr[-1] = 4
            with self.assertRaises(ValueError):
                vm.from_scipy(invalid)
            explicit_zero = csr_matrix(([0.0], [0], [0, 1]), shape=(1, 1))
            with self.assertRaises(ArdaError):
                vm.from_scipy(explicit_zero)
