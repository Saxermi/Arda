"""Independently compare supported numeric language paths against Python oracles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import locale
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from arda import ArdaError, VM
from arda_front_tools import front, native_frontend


SOURCE = '''
caro score(a, b):
    nan a * 10 + b
esta integer = -9223372036854775808
let neighbor = 1.0000000000000002
let shape_size = len([1,5])
let mapped = {"p":1.25e1,"q":0x1.8p1}
let positional = score(1,5)
let named = score(b:5,a:1)
let reference = mapped["p"] + mapped["q"]
let signed_zero = -0.0
let word_negation = not 3 in [0,1,2]
let symbolic_negation = !3 in [0,1,2]
let parenthesized = (not 3) in [0,1,2]
let calls = 0
def touched():
    calls = calls + 1
    return true
if not 0 < 1 and touched():
    print("unexpected")
qui (1 < 2) == (3 < 4) or touched():
    pass
'''
CLI_SOURCE = SOURCE + 'print("control", calls, word_negation, symbolic_negation, parenthesized)\n'

CONDITIONS = ("0 < x < 1", "x == 0 in [0]", "x != 0 == true", "x in [1] < 2")


def snapshot(vm, names):
    values = []
    for name in names:
        with vm.get(name) as handle:
            value = handle.scalar()
            values.append((type(value).__name__, struct.pack(">d", value).hex()
                           if type(value) is float else value))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    binary = str(parser.parse_args().binary.resolve())
    assert native_frontend(binary), "expected actual in-process frontend"
    token_signatures = []
    loc_original = locale.setlocale(locale.LC_NUMERIC)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        matrix = root / "original.mtx"
        matrix.write_text("%%MatrixMarket matrix coordinate real general\n1 2 2\n1 1 1.25\n1 2 0.5\n")
        csv = root / "samples.csv"
        csv.write_text("-0.0,4.9406564584124654e-324\n1.25,1.0000000000000002\n")

        def check_vm(label):
            mm = root / f"matrix-{label}.mtx"
            output = root / f"samples-{label}.atn"
            report = root / f"report-{label}.json"
            with VM(file_io=True, gc_stress=True) as vm:
                vm.eval(SOURCE)
                vm.eval(f'''
import sparse as sp
import tensor as t
import mathdoc as m
def report_model(x):
    return x + 0.125
sp.write_mm("{mm}", sp.read_mm("{matrix}"))
t.import_delimited("{csv}", "{output}", [2,2])
m.export(report_model, "{report}", "json", {{"cost":{{"scale":1.25}}}})
''')
                scalars = snapshot(vm, ("integer", "neighbor", "shape_size", "positional", "named",
                                        "reference", "signed_zero", "word_negation", "symbolic_negation",
                                        "parenthesized", "calls"))
            assert mm.read_bytes() == matrix.read_bytes(), mm.read_bytes()
            assert struct.unpack("<4Q", output.read_bytes()[128:]) == (
                0x8000000000000000, 1, 0x3FF4000000000000, 0x3FF0000000000001)
            record = json.loads(report.read_text())
            assert record["cost_estimate"]["scale"] == 1.25
            return scalars, record

        value_oracle = [('int', -(1 << 63)), ('float', '3ff0000000000001'), ('int', 2),
                        ('int', 15), ('int', 15), ('float', '402f000000000000'),
                        ('float', '8000000000000000'), ('bool', True), ('bool', False),
                        ('bool', False), ('int', 0)]
        for locale_name in ("C", "de_DE.utf8", "fr_FR.utf8"):
            try:
                active = locale.setlocale(locale.LC_NUMERIC, locale_name)
                raw = CLI_SOURCE.encode()
                assert front(binary, raw, "audit.arda", operation="check") == []
                tokens = front(binary, raw, "audit.arda", operation="tokens")
                token_signatures.append(tokens)
                assert tokens == token_signatures[0]
                cli_env = dict(os.environ, LC_ALL=locale_name)
                cli_tokens = subprocess.run([binary, "--tokens-json", "--source-name=audit.arda", "-"],
                                            input=raw, capture_output=True, check=True, env=cli_env)
                assert json.loads(cli_tokens.stdout) == tokens
                run = subprocess.run([binary, "run", "-"], input=raw,
                                     capture_output=True, check=True, env=cli_env)
                assert run.stdout == b"control 0 nae law law\n", run
                for condition in CONDITIONS:
                    bad = f"let x=0.5\nprint({condition})\n".encode()
                    diagnostic = front(binary, bad, "chain.arda", operation="check")
                    assert diagnostic[0]["line"] == 2 and "comparison chains" in diagnostic[0]["message"]
                    cli = subprocess.run([binary, "check", "--json", "--source-name=chain.arda", "-"],
                                         input=bad, capture_output=True, check=False, env=cli_env)
                    assert cli.returncode == 1 and json.loads(cli.stdout) == diagnostic
                with ThreadPoolExecutor(max_workers=3) as pool:
                    workers = list(pool.map(check_vm, range(6)))
                assert all(values == value_oracle and item == workers[0][1] for values, item in workers)
                if locale_name == "C":
                    report_oracle = workers[0][1]
                assert workers[0][1] == report_oracle
                assert locale.setlocale(locale.LC_NUMERIC) == active
                print(f"{locale_name}: {len(tokens)} identical tokens, 4 rejected chains, 6 VMs, Matrix Market, CSV and MathDoc JSON")
                machine_text(locale_name)
                assert locale.setlocale(locale.LC_NUMERIC) == active
            finally:
                locale.setlocale(locale.LC_NUMERIC, loc_original)


def machine_text(locale_name):
    rng = random.Random(692_117)
    patterns = [0, 1, 2, (1 << 52) - 1, 1 << 52, (1 << 52) + 1,
                0x3FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x3FF0000000000001,
                0x7FEFFFFFFFFFFFFF]
    patterns.extend(bits | (1 << 63) for bits in patterns[:])
    patterns.extend((exponent << 52) | rng.getrandbits(52) | (rng.getrandbits(1) << 63)
                    for exponent in range(2047))
    special = ((math.inf, "inf"), (-math.inf, "-inf"), (math.nan, "nan"))
    errors = {"1,25": "domain", " 1": "domain", "0x1p0": "domain",
              "NaN": "domain", "1e500": "range", "-1e-500": "range", 1: "type"}
    with VM() as vm:
        vm.eval('''
import text as t
let format = t.format_float64
let parse = t.parse_float64
let display = str(1.0000000000000002)
let display_parse_type = type(num(str(float(3))))
''')
        assert snapshot(vm, ("display", "display_parse_type")) == [("str", "1"), ("str", "int")]
        with vm.get("format") as encode, vm.get("parse") as decode:
            for bits in patterns:
                raw = struct.pack(">Q", bits)
                value = struct.unpack(">d", raw)[0]
                with vm.call(encode, value) as handle:
                    encoded = handle.scalar()
                assert struct.pack(">d", float(encoded)) == raw
                assert "," not in encoded and ("." in encoded or "e" in encoded)
                for decimal in (encoded, repr(value)):
                    with vm.call(decode, decimal) as handle:
                        decoded = handle.scalar()
                    assert type(decoded) is float and struct.pack(">d", decoded) == raw
            for value, expected in special:
                with vm.call(encode, value) as handle:
                    assert handle.scalar() == expected
                with vm.call(decode, expected) as handle:
                    decoded = handle.scalar()
                assert math.isnan(decoded) if math.isnan(value) else decoded == value
            for parameter, code in errors.items():
                try:
                    with vm.call(decode, parameter):
                        raise AssertionError(parameter)
                except ArdaError as issue:
                    assert issue.code == code, (parameter, issue.code)
    print(f"{locale_name}: {len(patterns)} finite binary64 patterns, 3 special values, 7 diagnostics")


if __name__ == "__main__":
    main()
