"""Seeded local checks for Arda's source, sparse, file and shape handling."""
import argparse
import ast
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from test_arda import BIN
from test_tensor_storage import tensor_header


def invoke(binary, root, args, source, status=0):
    path = root / "case.arda"
    path.write_text(source, encoding="utf-8")
    run = subprocess.run([str(binary), *args, str(path)], cwd=root, capture_output=True,
                         text=True, timeout=15)
    if run.returncode != status or "Sanitizer" in run.stderr or "runtime error:" in run.stderr:
        raise AssertionError(f"exit {run.returncode}, expected {status}\n{run.stderr[:2000]}")
    return run.stdout


def lexer(binary, root, rng, index):
    value = str(rng.randrange(1, 10**9))
    if index % 4 == 0:
        invoke(binary, root, ["--tokens-json"], f'esta x = "{value}\n', status=1)
        return
    source = f'esta λ = {value} # {[rng.randint(0, 9) for _ in range(3)]}\n'
    if index % 2:
        source += 'esta printable = f"result: {λ + 1}"\n'
    tokens = json.loads(invoke(binary, root, ["--tokens-json"], source))
    observed = {(token["kind"], token["text"]) for token in tokens}
    if ("ID", "λ") not in observed:
        raise AssertionError("lexer lost the Unicode identifier")
    if ("NUM", value) not in observed:
        raise AssertionError("lexer lost the numeric token")


def parser(binary, root, rng, index):
    indent = " " * rng.randint(1, 8)
    a, b = (rng.randrange(-100, 100) for _ in range(2))
    depth = rng.randrange(1, 8)
    expression = "(" * depth + f"{a} + {b}" + ")" * depth
    accepted = index % 3 != 0
    if not accepted:
        expression = expression[:-1]
    sep = rng.choice(["\n", "\r\n"])
    source = sep.join(["def calculate(x):", f"{indent}return {expression} * x", ""])
    diagnostics = json.loads(invoke(binary, root, ["check", "--json"], source, int(not accepted)))
    if accepted and diagnostics:
        raise AssertionError("valid expression produced diagnostics")
    if not accepted and not (len(diagnostics) == 1 and diagnostics[0]["line"] == 2):
        raise AssertionError("missing diagnostic for an incomplete expression")


RUNTIME = ["--gc-stress", "--max-instructions=100000", "--max-vm-bytes=16777216"]


def sparse(binary, root, rng, index):
    rows, cols = rng.randint(1, 12), rng.randint(1, 12)
    entries = [(rng.randrange(rows), rng.randrange(cols), rng.randint(-4, 4))
               for _ in range(rng.randint(1, 40))]
    vector = [rng.randint(-8, 8) for _ in range(cols)]
    expected = [0] * rows
    for row, col, value in entries:
        expected[row] += value * vector[col]
    malformed = index % 3 == 0
    if malformed:
        _, col, value = entries[-1]
        entries[-1] = (rows, col, value)
    body = "".join(f"{row+1} {col+1} {value}\n" for row, col, value in entries)
    (root / "matrix.mtx").write_text(
        f"%%MatrixMarket matrix coordinate real general\n{rows} {cols} {len(entries)}\n{body}",
        encoding="utf-8")
    result = invoke(binary, root, RUNTIME, f"""
import sparse as s
import numc as n
try:
    let a = s.read_mm("matrix.mtx")
    print(n.tolist(s.matvec(a, n.array({vector}))))
catch problem:
    print(problem["message"])
""").strip()
    if malformed:
        if "Matrix Market" not in result or "out of range" not in result:
            raise AssertionError(f"invalid Matrix Market index gave {result!r}")
    elif ast.literal_eval(result) != expected:
        raise AssertionError("sparse matvec disagrees with the integer reference")


def files(binary, root, rng, index):
    values = [rng.randrange(-1000, 1000) for _ in range(rng.randint(1, 24))]
    blob = tensor_header([len(values)], dtype=4) + struct.pack(f"<{len(values)}q", *values)
    if index % 3 == 1:
        blob = blob[:-rng.randrange(1, len(blob))]
    elif index % 3 == 2:
        blob += b"\0" * rng.randint(1, 8)
    (root / "values.atn").write_bytes(blob)
    result = invoke(binary, root, RUNTIME, """
import tensor as t
try:
    print(t.tolist(t.mmap("values.atn")))
catch problem:
    print(problem["message"])
""").strip()
    if index % 3 == 0:
        if ast.literal_eval(result) != values:
            raise AssertionError("tensor payload changed during round-trip")
    elif not result.startswith("invalid tensor file"):
        raise AssertionError(f"invalid tensor file gave {result!r}")


def shapes(binary, root, rng, index):
    dims = [rng.randrange(3) for _ in range(rng.randint(1, 8))]
    if index % 4 == 0:
        dims = rng.choice([[-1, 2], [], [1] * 9])
        expected = "runtime_error"
    elif index % 4 == 1:
        dims = [rng.randint(90, 120), rng.randint(100, 120)]
        expected = "memory_budget"
    else:
        expected = [dims, math.prod(dims)]
    result = invoke(binary, root, RUNTIME, f"""
import tensor as t
import compute as c
c.memory_budget(65536)
try:
    let x = t.zeros({dims}, "float64")
    print([t.shape(x), len(t.tolist(t.reshape(x, [{math.prod(dims)}])))])
catch problem:
    print(problem["code"])
""").strip()
    actual = result if isinstance(expected, str) else ast.literal_eval(result)
    if actual != expected:
        raise AssertionError(f"unexpected tensor shape result: {actual!r}")


FAMILIES = (lexer, parser, sparse, files, shapes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=BIN)
    cli.add_argument("--seed", type=int, default=20261129)
    cli.add_argument("--cases", type=int, default=48, help="cases per input family")
    args = cli.parse_args()
    if not 1 <= args.cases <= 2000:
        cli.error("--cases must be 1..2000")
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="arda-fuzz-") as folder:
        root = Path(folder)
        for family in FAMILIES:
            for index in range(args.cases):
                rng = random.Random(f"{args.seed}:{family.__name__}:{index}")
                try:
                    family(binary, root, rng, index)
                except (AssertionError, ValueError, SyntaxError, subprocess.TimeoutExpired) as error:
                    cli.exit(1, f"{family.__name__}: seed {args.seed}, case {index}: {error}\n")
            print(f"{family.__name__}: {args.cases} cases passed")


if __name__ == "__main__":
    main()
