"""Versioned metadata and structural MathML without numeric execution."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as xml

import test_arda


MML = "{http://www.w3.org/1998/Math/MathML}"


class InteropMetadataTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_mathml_contains_source_operations_and_unicode(self):
        output = self.run_code("""
        def f(α):
            let n = α+1
            return n/(α*2)
        print(f.getMathML())
        """, stress=True)
        root = xml.fromstring(output.strip())
        self.assertEqual(root.tag, f"{MML}math")
        frac = root.find(f".//{MML}mfrac")
        self.assertEqual([child.tag for child in frac], [f"{MML}mi", f"{MML}mrow"])
        self.assertEqual(frac[0].text, "n")
        self.assertEqual(frac.find(f".//{MML}mi").text, "n")
        self.assertIn("α", list(root.itertext()))
        self.assertIn("×", list(root.itertext()))

    def test_loop_metadata_checks_range_binding(self):
        output = self.run_code("""
        import mathdoc as m
        def total(n):
            let value = 0
            for i in range(n):
                value = value+i
            return value
        print(m.getMathML(total))
        let range = lambda n: []
        print(m.getMathML(total))
        """, stress=True).splitlines()
        root = xml.fromstring(output[0])
        self.assertEqual(len(root.findall(f".//{MML}mtr")), 4)
        self.assertIn("range", list(root.itertext()))
        self.assertEqual(output[1], "mun")

    def test_native_provenance_and_portable_mpi_module(self):
        self.run_code("""
        import mathdoc as m
        import mpi
        let a = m.getDescriptor(cos)
        print(a["schema_version"],a["source"],a["backend"],a["symbol"])
        print(a["provider_version"],a["kernel_internals"])
        print(type(m.getMathML(cos)),type(mpi.available()))
        if not mpi.available():
            try:
                mpi.init()
            catch e:
                a = e
            print(a["code"] == "backend")
        else:
            print(true)
        """, "1 registry libm cos\nmun mun\nstring bool\nnae", stress=True)

    def test_generated_mathml_preserves_native_structure(self):
        output = self.run_code("""
        import mathdoc as m
        import fem
        import pde
        print(m.getMathML(fem.integral))
        print(m.getMathML(pde.wave))
        """, stress=True).splitlines()
        integral, wave = map(xml.fromstring, output)
        self.assertEqual(integral.tag, MML + "math")
        self.assertIn("∫", list(integral.itertext()))
        self.assertIsNotNone(integral.find(f".//{MML}msub"))
        self.assertIsNotNone(wave.find(f".//{MML}msup"))
        self.assertIn("Δ", list(wave.itertext()))

    def test_export_is_static_atomic_and_versioned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "small.mml").write_text("original", encoding="utf-8")
            script = root / "metadata.arda"
            script.write_text("""
import mathdoc
def effect(x):
    write_text("forbidden","ran")
    return x
def wrapper(x):
    return effect(x)
let count = mathdoc.export(wrapper,"formula.mml","mathml")
print(count,wrapper.getDescriptor()["source"])
mathdoc.export(wrapper,"record.json","json")
try:
    mathdoc.export(wrapper,"small.mml","mathml",{"max_bytes":10})
catch e:
    print("budget")
""", encoding="utf-8")
            proc = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                  capture_output=True, text=True, check=True, timeout=10)
            lines = proc.stdout.splitlines()
            data = (root / "formula.mml").read_bytes()
            self.assertEqual(lines, [f"{len(data)} mathir", "budget"])
            self.assertIn("effect", list(xml.fromstring(data).itertext()))
            self.assertFalse((root / "forbidden").exists())
            self.assertEqual((root / "small.mml").read_text(encoding="utf-8"), "original")
            record = json.loads((root / "record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["version"], 1)
            self.assertEqual(record["static"]["descriptor"]["schema_version"], 1)

    def test_no_mathir_mode_and_unsupported_native(self):
        self.run_code("""
        import mathdoc
        def f(x):
            return x+1
        print(f.getMathML(),f.getDescriptor()["source"],len.getMathML())
        """, "mun unavailable mun", flags=("--mathdoc=none",), stress=True)
