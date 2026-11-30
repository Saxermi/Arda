"""Reproduce cycle 001 numerical evidence with full-precision Float64 outputs."""

import argparse
from fractions import Fraction
from math import exp, hypot, isclose, sqrt
from pathlib import Path
import struct
import subprocess
import tempfile


REPRODUCTIONS = Path(__file__).resolve().parents[1] / "reproductions"


def read_vector(path):
    data = path.read_bytes()
    if data[:8] != b"ARDATEN1" or len(data) <= 128 or (len(data) - 128) % 8:
        raise ValueError(f"unexpected Float64 ATN data in {path.name}")
    return tuple(value for (value,) in struct.iter_unpack("<d", data[128:]))


def run(executable, program, files):
    with tempfile.TemporaryDirectory(prefix="arda-review-numerical-") as folder:
        cwd = Path(folder)
        launch = subprocess.run(
            [executable, "--gc-stress", REPRODUCTIONS / f"numerical_{program}.arda"],
            cwd=cwd, capture_output=True, text=True, timeout=30, check=False,
        )
        if launch.returncode:
            raise RuntimeError(f"{program}: exit {launch.returncode}\n{launch.stderr}")
        return launch.stdout, [read_vector(cwd / f"{name}.atn") for name in files]


def assert_close_vector(observed, expected, tolerance):
    if len(observed) != len(expected):
        raise AssertionError((observed, expected))
    for actual, target in zip(observed, expected):
        if not isclose(actual, target, rel_tol=tolerance, abs_tol=0.0):
            raise AssertionError((observed, expected))


def statistics(executable):
    _, [values] = run(executable, "statistics", ["stats_result"])
    observations = [Fraction.from_float(value) for value in
                    [9007199254740992.0, 9007199254740994.0, 9007199254740994.0]]
    mean = sum(observations) / len(observations)
    variance = sum((value - mean)**2 for value in observations) / len(observations)
    print("Statistics in order (numc.std wide, stats.stddev wide, numc.std narrow,",
          "stats.stddev narrow, numc.var offset, stats.variance offset):", values)
    print("Population references (wide std, narrow std, offset variance):",
          1e200, 1e-200, variance)
    return (isclose(values[0], 1e200, rel_tol=1e-14)
            and isclose(values[2], 1e-200, rel_tol=1e-14)
            and isclose(values[4], float(variance), rel_tol=1e-14))


def least_squares(executable):
    stdout, [data] = run(executable, "least_squares", ["least_squares_result"])
    b = [Fraction(2**53), Fraction(1), Fraction(-2**53)]
    x_optimal = sum(b) / len(b)
    labels = ("NumC", "CSR", "typed Float64")
    print("Least-squares exact A^T b:", sum(b), "exact solution:", x_optimal,
          "spectral condition of A: 1")
    statuses = stdout.strip().splitlines()
    if len(statuses) != 6 or len(data) != 24:
        raise AssertionError((statuses, data))
    passed = True
    for index, name in enumerate(labels):
        start = 8 * index
        adjoint, permuted = data[start:start + 2]
        print(f"{name} A^T b and row-permuted A^T b: {adjoint!r}, {permuted!r}")
        for method in range(2):
            x, residual, normal = data[start + 2 + 3 * method:start + 5 + 3 * method]
            reference_normal = abs(sum(value - Fraction.from_float(x) for value in b)) / abs(sum(b))
            status = statuses[2 * index + method]
            print(f"  {status} x={x!r} data residual={residual!r} "
                  f"reported normal residual={normal!r} exact normal residual={float(reference_normal)!r}")
            if status.split()[1] in ("nae", "true") and reference_normal > Fraction("1e-10"):
                passed = False
        if adjoint != 1 or permuted != 1:
            passed = False
    return passed


def nullspace(executable):
    stdout, [values] = run(executable, "nullspace", ["nullspace_result"])
    x = Fraction.from_float(-0.9486832980505138)
    y = Fraction.from_float(0.31622776601683794)
    p = x + 3 * y
    # This symmetric rank-one matrix has spectral norm 10.
    scaled = hypot(float(p), float(3 * p)) / (10 * hypot(float(x), float(y)))
    print("Nullspace eigen/SVD verified:", stdout.strip(), "reported metrics:", values)
    print("Normwise backward residual against the operator scale:", scaled)


def inverse_fft(executable):
    _, [values] = run(executable, "ifft", ["ifft_result"])
    # IDFT([a,a]) equals [a,0] exactly, including at both exponent limits.
    expected = (2.0, 0.0, 1e308, 0.0, float.fromhex("0x0.0000000000001p-1022"),
                0.0, 1e308, 0.0)
    print("Inverse FFT ordinary, wide, subnormal and typed-wide pairs:", values)
    print("Exact inverse FFT output pairs:", expected)
    return values == expected


def workflows(executable):
    stdout, data = run(executable, "workflows", ["dense_solution", "sparse_solution",
                                                "ode_solution", "gradient", "hvp"])
    dense, sparse, ode, gradient, hvp = data
    if tuple(stdout.split()[:3]) not in (("PCG", "nae", "nae"), ("PCG", "true", "true")):
        raise AssertionError(stdout)
    solution = [2, 0.5, -1, 3]
    assert_close_vector(dense, solution, 1e-13)
    assert_close_vector(sparse, solution, 1e-12)
    times = [0.65, 0, 0.1, 0.5, 1.5, 3]
    exact_ode = [2 * exp(-0.7 * time) for time in times]
    assert_close_vector(ode, exact_ode, 3e-9)
    e = exp(1.75)
    assert_close_vector(gradient, [2 + (e + 3.5), -1 + 3 * (e + 3.5)], 1e-14)
    assert_close_vector(hvp, [24 - 5 * (e + 2), -12 - 15 * (e + 2)], 1e-14)
    print("Workflow dense LU max absolute solution error:",
          max(abs(a - b) for a, b in zip(dense, solution)))
    print("Workflow sparse CG max absolute solution error:",
          max(abs(a - b) for a, b in zip(sparse, solution)), stdout.strip())
    print("Workflow RK45 max relative sample error:",
          max(abs(a - b) / abs(b) for a, b in zip(ode, exact_ode)))
    print("Workflow reverse gradient and HVP match analytic values at 1e-14 relative")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arda", type=Path)
    parser.add_argument("--require-correct", action="store_true",
                        help="fail if confirmed numerical defects reproduce")
    args = parser.parse_args()
    executable = args.arda.resolve(strict=True)
    dispersion_correct = statistics(executable)
    least_squares_correct = least_squares(executable)
    nullspace(executable)
    ifft_correct = inverse_fft(executable)
    workflows(executable)
    print("Confirmed defect checks met:", {"dispersion": dispersion_correct,
                                          "least_squares": least_squares_correct,
                                          "inverse_fft": ifft_correct})
    if args.require_correct and not (dispersion_correct and least_squares_correct and ifft_correct):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
