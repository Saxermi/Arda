from pathlib import Path
from fractions import Fraction
import sys

log = Path(sys.argv[1]).read_text().splitlines()
assert len(log) == 8, log
expected = sum(map(Fraction, (2**100, 2, -(2**100))))
assert expected == 2
assert log[:5] == [f"fixed [{expected}]", "peak 64", f"explicit [{expected}]",
                   "below memory_budget 0", f"at [{expected}]"], log
assert log[5] == "ordered [2] [2] [1, 2, -1]"
dense, direction, seed = [[3, -1], [2, 4]], [4, 5], [1, 2]
jv = [sum(a*b for a, b in zip(row, direction)) for row in dense]
vj = [sum(a*b for a, b in zip(col, seed)) for col in zip(*dense)]
inner1 = sum(a*b for a, b in zip(jv, seed))
inner2 = sum(a*b for a, b in zip(direction, vj))
assert log[6] == f"adjoint {jv} {vj} {inner1} {inner2}", log[6]
assert log[7] == "retained [2] [1, 2, -1]"
expected = [f"{i} {code} 0\n{i} retry [6]" for i, code in enumerate(
    ["runtime_error", "nonfinite", "nonfinite", "nonfinite", "runtime_error"])]
expected.append("[2] [2] [2] [1e+308] [[2]] [6]")
assert Path(sys.argv[2]).read_text().strip() == "\n".join(expected)
print("exact CSR VJP, signed stride, retained reverse, adjoint and 63/64-byte admission passed")
print("five ownership paths released before catch and preserved inputs and published output")
