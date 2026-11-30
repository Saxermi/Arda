"""Independent Mandos checks for static formulas, purity and bounded traces."""
from fractions import Fraction
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as ET

import test_arda


MATHML = "{http://www.w3.org/1998/Math/MathML}"
RATIO = """
def ratio(x):
    return (3*x-2)/(x+4)
"""


def expression_tree(node):
    return (node.tag.removeprefix(MATHML), node.text or "", tuple(map(expression_tree, node)))


def evaluate_fixture(node, x):
    """Evaluate the basic MathML subset used by the golden arithmetic case."""
    kind = node.tag.removeprefix(MATHML)
    if kind == "mi" and node.text == "x":
        return x
    if kind == "mn":
        return Fraction(node.text)
    if kind == "mfrac":
        left, right = node
        return evaluate_fixture(left, x) / evaluate_fixture(right, x)
    if kind == "mrow":
        left, operation, right = node[1:-1]
        a, b = evaluate_fixture(left, x), evaluate_fixture(right, x)
        return {"+": Fraction.__add__, "−": Fraction.__sub__, "×": Fraction.__mul__}[
            operation.text](a, b)
    raise ValueError(f"unexpected fixture element {node.tag}")


class MandosMathDocTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_tex_and_mathml_goldens_have_the_same_mathematical_meaning(self):
        lines = self.run_code(RATIO + """
print(ratio.getTex())
print(ratio.getMathML())
for x in [-3, -1, 0, 1, 4, 11]:
    print(ratio(x))
""", stress=True).splitlines()
        self.assertEqual(lines[0], r"\mathrm{ratio}\left(x\right)=\frac{3\cdot x-2}{x+4}")
        mathml = ET.fromstring(lines[1])
        self.assertEqual(mathml.tag, MATHML + "math")
        fraction = mathml.find(f".//{MATHML}mfrac")
        golden = ET.fromstring(
            '<mfrac><mrow><mo>(</mo><mrow><mo>(</mo><mn>3</mn><mo>×</mo>'
            '<mi>x</mi><mo>)</mo></mrow><mo>−</mo><mn>2</mn><mo>)</mo></mrow>'
            '<mrow><mo>(</mo><mi>x</mi><mo>+</mo><mn>4</mn><mo>)</mo></mrow></mfrac>')
        self.assertEqual(expression_tree(fraction), expression_tree(golden))
        values = [-3, -1, 0, 1, 4, 11]
        self.assertEqual(len(lines[2:]), len(values))
        for x, observed in zip(values, lines[2:]):
            expected = Fraction(3*x - 2, x + 4)
            self.assertEqual(evaluate_fixture(fraction, Fraction(x)), expected)
            self.assertAlmostEqual(float(observed), float(expected), places=13)

    def test_static_queries_preserve_random_state_and_dynamic_call_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / "sentinels.arda"
            program.write_text("""
import mathdoc as m
import random as r
let draws = r.generator(4828,19)
let baseline = r.generator(4828,19)
let invocations = 0
def effect(x):
    invocations = invocations+1
    write_text("executed.txt","ran")
    return x+r.uint32(draws)
let target = effect
def wrapper(x):
    return target(x)
let query = wrapper.getTex
let descriptor = wrapper.getDescriptor()
let trace = wrapper.getPlan()
let mathml = m.getMathML(wrapper)
target = lambda x: x+17
collect()
collect()
let formula = query(0)
print(invocations,r.uint32(draws)==r.uint32(baseline),
      descriptor["source"],descriptor["kernel_internals"]==nil,
      trace==nil,type(mathml),wrapper(2))
print(formula)
""", encoding="utf-8")
            run = subprocess.run([test_arda.BIN, "--gc-stress", program], cwd=root,
                                 capture_output=True, text=True, timeout=15, check=True)
            facts, formula = run.stdout.splitlines()
            self.assertEqual(facts, "0 nae mathir nae nae string 19")
            self.assertIn("Dynamic call targets unresolved", formula)
            self.assertIn("target", formula)
            self.assertFalse((root / "executed.txt").exists())

    def test_domain_hole_is_preserved_in_the_formula_and_runtime(self):
        lines = self.run_code("""
        def quotient(x):
            return x/x
        print(quotient.getTex())
        print(quotient(0),quotient(2))
        """, stress=True).splitlines()
        self.assertEqual(lines[0], r"\mathrm{quotient}\left(x\right)=\frac{x}{x}")
        undefined, valid = map(float, lines[1].split())
        self.assertTrue(math.isnan(undefined))
        self.assertEqual(valid, 1)

    def test_trace_abort_leaves_no_workspace_and_surviving_trace_is_bounded(self):
        self.run_code("""
        import compute as c
        import lazy as l
        import tensor as t
        let value = t.zeros([16],"float64")+2.0
        let x = l.input(value)
        let p = c.plan("graph",l.add(x,x),{"kernel":"tiled","block_elements":2})
        let report = c.report(c.run(p,2))
        print(t.sum(c.execute(p)),len(report["trace"]),report["trace_omitted"])
        t.put(value,[0],3.0)
        try:
            c.run(p,2)
        catch problem:
            print(problem["code"])
        collect()
        collect()
        print(c.memory_stats()["workspace_reserved_bytes"],
              len(report["trace"]),report["trace"][1]["start"])
        """, "64 2 6\nmutation\n0 2 2", stress=True)
