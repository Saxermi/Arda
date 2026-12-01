from fractions import Fraction
from math import isclose
from pathlib import Path
import struct
import sys

mode = sys.argv[1]
lines = Path(sys.argv[2]).read_text().splitlines()
data = Path(sys.argv[3]).read_bytes()
assert data[:8] == b"ARDATEN1"
offset, size = struct.unpack_from("<QQ", data, 16)
xs = struct.unpack_from(f"<{size//8}d", data, offset)
assert len(lines) == len(xs) == 97
bad = []
for i, (line, x) in enumerate(zip(lines[:96], xs[:96])):
    k, fmt, method, solver, iterations, residual, verifier, checked = line.split()
    k = int(k)
    assert k == i // 24 and int(fmt) == i % 24 // 6
    coefficient = (3, 3, 2, 3)[k]
    rhs = (1, 1, 1, 0)[k]
    exact = abs(coefficient * Fraction.from_float(x) - rhs)
    want = (Fraction(1, 2**54), Fraction(1, 2**54), 0, 0)[k]
    assert exact == want, (line, x.hex(), exact)
    assert isclose(float(checked), float(exact), rel_tol=2e-14)
    assert verifier == ("law" if k == 0 else "nae")
    if mode == "candidate" or k >= 2:
        assert solver == verifier and isclose(float(residual), float(exact), rel_tol=2e-14), line
    elif k == 1:
        assert solver == verifier
    elif solver != verifier:
        bad.append((fmt, method))
    if k == 3:
        assert int(iterations) == 0
refine, solver, iterations, residual, verifier, checked = lines[-1].split()
x = xs[-1]
exact = abs((1 + Fraction(1, 2**52)) * Fraction.from_float(x) - 1)
assert exact == Fraction(1, 2**104)
assert verifier == "law" and isclose(float(checked), float(exact), rel_tol=2e-14)
if mode == "candidate":
    assert solver == "law" and isclose(float(residual), float(exact), rel_tol=2e-14)
else:
    assert solver == "nae" and float(residual) == 0 and len(bad) == 18, bad
print(f"{mode}: 24 strict, 72 control cases, exact refinement residual {exact}, false strict cases {len(bad)}")
