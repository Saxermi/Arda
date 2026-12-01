"""Independent Float64 and exact-rational checks of Arda's cycle 002 candidate."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
from math import hypot, isclose
from pathlib import Path
import struct
import subprocess
import tempfile


IMPORTS = """import numc as n
import tensor as t
import sparse as sp
import solver as s
import linop as l
import calc as c
import complex as z
import stats as st
import compute as co
"""


def run_program(binary, source):
    with tempfile.TemporaryDirectory(prefix="arda-cycle-002-numerical-") as folder:
        directory = Path(folder)
        program = directory / "case.arda"
        program.write_text(IMPORTS + source, encoding="utf-8")
        run = subprocess.run([binary, "--gc-stress", program], cwd=directory,
                             capture_output=True, text=True, timeout=30, check=False)
        if run.returncode:
            raise RuntimeError(f"Arda exit {run.returncode}\n{run.stderr}")
        data = (directory / "result.atn").read_bytes()
        if data[:8] != b"ARDATEN1" or len(data) < 128 or (len(data) - 128) % 8:
            raise ValueError("unexpected Float64 ATN record")
        return run.stdout.splitlines(), tuple(x for (x,) in struct.iter_unpack("<d", data[128:]))


def exact_residuals(coefficient, b, estimate):
    a = Fraction.from_float(float(coefficient))
    x = Fraction.from_float(estimate)
    rows = tuple(Fraction.from_float(float(value)) for value in b)
    residual = tuple(value - a * x for value in rows)
    primal_square = sum(value**2 for value in residual)
    rhs_square = sum(value**2 for value in rows)
    ratio = primal_square / rhs_square if rhs_square else primal_square
    with localcontext() as context:
        context.prec = 100
        primal = float((Decimal(ratio.numerator) / Decimal(ratio.denominator)).sqrt())
    stationarity = abs(a * sum(residual))
    normal_rhs = abs(a * sum(rows))
    normal = float(stationarity / normal_rhs if normal_rhs else stationarity)
    return primal, normal


def run_least(binary, title, b, coefficient, tolerance):
    rhs = repr(list(b))
    count = len(b)
    coefficient_text = repr(float(coefficient))
    source = f"""
let values = []
let coefficients = [{', '.join([coefficient_text] * count)}]
let dense = n.array([{', '.join('[' + coefficient_text + ']' for _ in b)}])
let typed = t.array(coefficients,"float64",[{count},1])
let csr = sp.to_csr(sp.from_dense(dense))
let b = n.array({rhs})
for op in [dense,typed,csr]:
    try:
        push(values,l.apply_transpose(op,b)[0])
    catch err:
        push(values,1e308*1e308)
    for method in ["lsqr","lsmr"]:
        try:
            let record = s.solve(method,op,b,{{"tol":{tolerance!r},"maxiter":10}})
            print(method,record["converged"],record["reason"],record["iterations"])
            push(values,record["solution"][0])
            push(values,record["residual"])
            push(values,record["normal_residual"])
        catch err:
            print(method,"error",err["code"])
            push(values,0.0)
            push(values,0.0)
            push(values,0.0)
t.save("result.atn",t.array(values,"float64"))
"""
    metadata, data = run_program(binary, source)
    if len(metadata) != 6 or len(data) != 21:
        raise AssertionError((metadata, data))
    exact_x = float(sum(Fraction.from_float(float(value)) for value in b) / len(b) /
                    Fraction.from_float(float(coefficient)))
    records = []
    for index, representation in enumerate(("NumC", "typed", "CSR")):
        start = 7 * index
        transpose = data[start]
        for m in range(2):
            method, truth, reason, *iteration = metadata[2 * index + m].split()
            x, reported_primal, reported_normal = data[start + 1 + 3 * m:start + 4 + 3 * m]
            actual_primal, actual_normal = exact_residuals(coefficient, b, x)
            converged = truth in ("nae", "true")
            record = dict(transpose=transpose, x=x, exact_x=exact_x, converged=converged,
                          reason=reason, actual_primal=actual_primal, actual_normal=actual_normal,
                          reported_primal=reported_primal, reported_normal=reported_normal)
            records.append(record)
            print(title, representation, method, truth, reason, *(iteration or ["-"]),
                  "transpose", transpose, "x", x, "exact", exact_x,
                  "primal", reported_primal, actual_primal,
                  "normal", reported_normal, actual_normal)
    return records


def check_permutations(binary):
    total = failures = bad_certificates = 0
    normal_difference = primal_difference = 0.0
    for exponent in (33, 53):
        for index, rhs in enumerate(permutations((2**exponent, 1, -(2**exponent))), start=1):
            for result in run_least(binary, f"2^{exponent}/order{index}", rhs, 1, 1e-10):
                total += 1
                primal_error = abs(result["reported_primal"] - result["actual_primal"])
                normal_error = abs(result["reported_normal"] - result["actual_normal"])
                primal_difference = max(primal_difference, primal_error)
                normal_difference = max(normal_difference, normal_error)
                certified = result["converged"]
                if certified and min(result["actual_primal"], result["actual_normal"]) > 1e-10:
                    bad_certificates += 1
                if not (certified and result["reason"] == "least_squares"
                        and result["transpose"] == 1 and abs(result["x"] - result["exact_x"]) <= 1e-12
                        and primal_error <= 5e-16 and normal_error <= 2e-19):
                    failures += 1
    print(f"Permutations: {total - failures}/{total} acceptance, {bad_certificates} false "
          f"certificates, maximum metric differences {primal_difference!r}, {normal_difference!r}")
    return failures == 0


def check_inconclusive(binary):
    values = (2.0**1000, 2.0**600, 1.0, -(2.0**600), -(2.0**1000))
    results = run_least(binary, "three-scale", values, 1, 1e-10)
    good = all(not r["converged"] and r["reason"] == "stagnation"
               and r["reported_normal"] == 0 and r["actual_normal"] == 1 for r in results)
    print("Three-scale cancellation refused:", good)
    return good


def check_scalar_range(binary):
    good = True
    for scale in (1e-200, 1.0, 1e200):
        results = run_least(binary, f"scalar-{scale}", [scale], scale, 1e-10)
        if scale <= 1 and not all(r["converged"] and r["x"] == 1 and r["actual_primal"] == 0
                                 and r["actual_normal"] == 0 for r in results):
            good = False
    return good


def check_statistics(binary):
    status, out = run_program(binary, """
let a = n.array([9007199254740992.0, 9007199254740994.0, 9007199254740994.0])
let arr = n.array([[9007199254740992.0,-999],[9007199254740994.0,-999],[9007199254740994.0,-999]])
let view = n.view(arr,1,0,1,1)
let wide = n.array([-1e200,1e200])
let narrow = n.array([-1e-200,1e-200])
let maximum = 1.7976931348623157e308
let tiny = 1e-300*5e-24
let online = st.online()
for value in n.tolist(a):
    st.update(online,value)
let summary = st.summary(online)
t.save("observations.atn",a)
let small_chunk = co.stream_stats("observations.atn",1)["variance"]
let large_chunk = co.stream_stats("observations.atn",3)["variance"]
let values = [n.std(wide),n.std(narrow),n.var(a),n.var(view),st.variance(a,1),summary[2],
              n.std(n.array([-maximum,maximum])),n.std(n.array([-tiny,tiny])),n.var(wide),
              small_chunk,large_chunk]
let positive_inf = 1e308*1e308
print(n.var(n.array([positive_inf]))!=n.var(n.array([positive_inf])))
try:
    st.variance(n.array([positive_inf]))
catch err:
    print("finite-rejected")
t.save("result.atn",t.array(values,"float64"))
""")
    expected = (1e200, 1e-200, 8/9, 8/9, 4/3, 8/9, float.fromhex("0x1.fffffffffffffp+1023"),
                float.fromhex("0x0.0000000000001p-1022"), float("inf"), 8/9, 8/9)
    print("Dispersion observed:", out, status)
    print("Dispersion references:", expected)
    return (len(out) == len(expected) and all(isclose(x, y, rel_tol=5e-15) for x, y in zip(out, expected))
            and len(status) == 2 and status[0] in ("nae", "true") and status[1] == "finite-rejected")


def check_spectral(binary):
    status, out = run_program(binary, """
let a = n.array([[1,3],[3,9]])
let x = n.array([-0.9486832980505138,0.31622776601683794])
let values = []
for op in [a,t.array([1,3,3,9],"float64",[2,2]),sp.to_csr(sp.from_dense(a))]:
    try:
        let historic = s.verify_eigen(op,0,x,{"tol":1e-10})
        let ev = s.verify_eigen(op,0,x,{"tol":1e-10,"normwise":true})
        let sv = s.verify_svd(op,0,x,x,{"tol":1e-10,"normwise":true})
        let wrong = s.verify_eigen(op,2,x*1e-200,{"tol":1e-10,"normwise":true})
        print(historic["verified"],ev["verified"],sv["verified"],wrong["verified"],ev["operator_scale_kind"])
        push(values,ev["residual"])
        push(values,ev["normwise_residual"])
        push(values,sv["normwise_residual"])
        push(values,wrong["normwise_residual"])
    catch err:
        print("error",err["code"])
        push(values,0.0)
let diagonal = l.diagonal(n.array([0,0]))
try:
    let zero = s.verify_eigen(diagonal,0,n.array([1,0]),{"normwise":true})
    print("zero",zero["verified"],zero["operator_scale_kind"])
    s.verify_eigen(l.kron(a,a),0,n.ones(4),{"normwise":true})
catch err:
    print(err["code"])
t.save("result.atn",t.array(values,"float64"))
""")
    x, y = map(Fraction.from_float, (-0.9486832980505138, 0.31622776601683794))
    q = x + 3*y
    residual = hypot(float(q), float(3*q)) / (10*hypot(float(x),float(y)))
    print("Spectral observed:", out, status)
    print("Spectral references: null-mode", residual, "wrong-mode", 2/12)
    truth = {"nae", "true"}
    falsehood = {"law", "false"}
    good_metrics = (len(out) == 12 and all(
        out[i] == 1 and isclose(out[i+1], residual, rel_tol=0.02) and out[i+2] < 1e-15
        and isclose(out[i+3], 2/12, rel_tol=1e-14) for i in range(0, 12, 4)))
    good_status = len(status) == 5 and status[4] == "unavailable"
    if good_status:
        for line in status[:3]:
            items = line.split()
            good_status &= (len(items) == 5 and items[0] in falsehood and items[1] in truth
                            and items[2] in truth and items[3] in falsehood and items[4] == "frobenius")
        good_status &= status[3].split()[0] == "zero" and status[3].split()[1] in truth
    return bool(good_metrics and good_status)


def check_ifft(binary):
    _, out = run_program(binary, """
let a = 1.7976931348623157e308
let tiny = 1e-300*5e-24
let high_dense = c.ifft(n.array([[a,a],[a,a]]))
let high_typed = t.ifft(t.array([z.new(a,a),z.new(a,a)],"complex128"))
let tiny_dense = c.ifft(n.array([[tiny,0],[tiny,0]]))
let tiny_typed = t.ifft(t.array([tiny,tiny],"float64"))
let mixed = c.ifft(n.array([[a,0],[2*tiny,0],[-a,0],[2*tiny,0]]))
let mixed_other = c.ifft(n.array([[a,0],[-a,0],[2*tiny,0],[2*tiny,0]]))
let mixed_typed = t.ifft(t.array([a,2*tiny,-a,2*tiny],"float64"))
let mixed_other_typed = t.ifft(t.array([a,-a,2*tiny,2*tiny],"float64"))
t.save("result.atn",t.array([high_dense[0][0],high_dense[0][1],high_dense[1][0],high_dense[1][1],
    z.real(t.at(high_typed,[0])),z.imag(t.at(high_typed,[0])),
    tiny_dense[0][0],z.real(t.at(tiny_typed,[0])),mixed[0][0],mixed_other[0][0],
    z.real(t.at(mixed_typed,[0])),z.real(t.at(mixed_other_typed,[0]))],"float64"))
""")
    a = float.fromhex("0x1.fffffffffffffp+1023")
    tiny = float.fromhex("0x0.0000000000001p-1022")
    expected = (a, a, 0, 0, a, a, tiny, tiny, tiny, tiny, tiny, tiny)
    print("IFFT observed:", out)
    print("IFFT exact references:", expected)
    return (all(x == y for i, (x,y) in enumerate(zip(out, expected)) if i not in (9,11)),
            out == expected)


def check_out_of_range_ifft(binary):
    status, out = run_program(binary, """
let a = 1.7976931348623157e308
let spectrum = n.array([[a,0],[a,-a],[0,-a],[-a,-a],[-a,0],[-a,a],[0,a],[a,a]])
let values = []
try:
    push(values,c.ifft(spectrum)[1][0])
    print("returned")
catch err:
    print(err["code"])
    push(values,0.0)
t.save("result.atn",t.array(values,"float64"))
""")
    print("Exact real bin scale relative to DBL_MAX: (1+sqrt(2))/2")
    print("Out-of-range result and status:", out, status)
    return out == (float("inf"),) and status == ["returned"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arda", type=Path)
    args = parser.parse_args()
    binary = args.arda.resolve(strict=True)
    for name, check in (
        ("NUM-0001 statistics", check_statistics), ("NUM-0002 permutations", check_permutations),
        ("NUM-0002 inconclusive case", check_inconclusive), ("NUM-0003 spectral", check_spectral),
        ("NUM-0004 IFFT controls and reordered cancellation", check_ifft),
        ("IFFT IEEE overflow at an unrepresentable exact bin", check_out_of_range_ifft),
        ("New scalar LSQR/LSMR underflow", check_scalar_range),
    ):
        print(name + ":", check(binary))


if __name__ == "__main__":
    main()
