#!/usr/bin/env python3
"""Create and check the Cycle 002 replay reference on separate installations."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from developer_workflows_002 import (REPLAY_COMPARE, REPLAY_EMIT, REPLAY_SETUP,
                                     WORKFLOW, command)


SOLUTION_TOLERANCE = 1e-13
RESIDUAL_TOLERANCE = 1e-12
LARGE = 1 << 100
CANCELLATION_ROW = (LARGE, 2, -LARGE, 0)
CANCELLATION_WITNESS = f"""def matrix():
    return [[{LARGE}.0,2,-{LARGE}.0,0]]
"""
CANCELLATION_SETUP = """import compute as c
import experiment as e
import numc as n
import solver as s
import "./cancellation.arda" as fixture
let files = {"witness":{"path":"cancellation.arda","max_bytes":4096}}
let a = n.array(fixture.matrix())
let b = n.array([0])
let options = {"atol":1e-10}
let good = s.verify(a,b,n.zeros(4),options)["verification"]
"""
APPROVED_INPUTS = ("heat_matrix.mtx", "workflow.arda", "cancellation.arda")
REFERENCE_ARTIFACTS = ("record.exp", "inputs.exp", "cancellation.exp")


def run_source(binary, directory, source, *, expected=0):
    script = directory / "runner.arda"
    script.write_text(source, encoding="utf-8")
    return command(binary, "--gc-stress", script, cwd=directory, expected=expected)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def solution_oracle(binary, directory):
    run_source(binary, directory, REPLAY_SETUP + """import tensor as t
t.save("solution.atn",t.array(checked[0],"float64"))
""")
    data = (directory / "solution.atn").read_bytes()
    magic, dtype, rank, endian, offset, length, count = struct.unpack_from("<8sBBB5x3Q", data)
    assert (magic, dtype, rank, endian, length, count) == (b"ARDATEN1", 8, 1, 1, 24, 3)
    assert len(data) == offset + length
    x = struct.unpack_from("<3d", data, offset)
    assert max(abs(a - b) for a, b in zip(x, (1, 2, 3))) <= SOLUTION_TOLERANCE
    a, b, c = map(Fraction.from_float, x)
    residual = (2 - (4 * a - b), 4 - (4 * b - a - c), 10 - (4 * c - b))
    relative = math.sqrt(float(sum(r * r for r in residual) / 120))
    assert relative <= RESIDUAL_TOLERANCE
    return {"solution": x, "independent_relative_residual": relative}


def produce(binary, bundle, matrix):
    bundle.mkdir()
    shutil.copyfile(matrix, bundle / "heat_matrix.mtx")
    (bundle / "workflow.arda").write_text(WORKFLOW, encoding="utf-8")
    (bundle / "cancellation.arda").write_text(CANCELLATION_WITNESS, encoding="utf-8")
    with TemporaryDirectory(prefix="arda-reference-") as tmp:
        directory = Path(tmp)
        for name in APPROVED_INPUTS:
            shutil.copyfile(bundle / name, directory / name)
        lines = run_source(binary, directory, REPLAY_EMIT).stdout.splitlines()
        assert lines == ["[1, 2, 3] 0", "arda.replay 1 relative_l2 1", sha256(binary)]
        run_source(binary, directory, CANCELLATION_SETUP + """
e.save("cancellation.exp",e.replay_record(c.manifest(files),good))
""")
        oracle = solution_oracle(binary, directory)
        for name in REFERENCE_ARTIFACTS:
            shutil.copyfile(directory / name, bundle / name)
    return {"executable_sha256": sha256(binary), "oracle": oracle,
            "files": {name: sha256(bundle / name) for name in APPROVED_INPUTS + REFERENCE_ARTIFACTS}}


def replay(binary, bundle):
    with TemporaryDirectory(prefix="arda-transferred-replay-") as tmp:
        directory = Path(tmp)
        for name in APPROVED_INPUTS + REFERENCE_ARTIFACTS:
            shutil.copyfile(bundle / name, directory / name)
        oracle = solution_oracle(binary, directory)
        comparison_source = REPLAY_COMPARE + """
print(inferred["same_observed_workers"],reference["executable_sha256"],
      inferred["record"]["executable_sha256"],inferred["record"]["runtime"]["provider_library"])
"""
        matched = run_source(binary, directory, comparison_source).stdout.splitlines()
        same_executable, same_build, same_config, same_criterion, verified = matched[1].split()
        workers, reference_sha, observed_sha, provider = matched[5].split()
        assert len(reference_sha) == 64 and observed_sha == sha256(binary)
        assert same_executable == ("nae" if reference_sha == observed_sha else "law")
        assert matched[0] == "2" and same_config == same_criterion == verified == "nae"
        assert matched[2:5] == ["law nae", "nae law", "law law"]

        cancelled = run_source(binary, directory, CANCELLATION_SETUP + """
let reference = e.load("cancellation.exp")
let bad = s.verify(a,b,n.ones(4),options)["verification"]
let rejected = e.check_replay(reference,files,bad)
print(bad["residual"],bad["verified"],rejected["same_criterion"],rejected["numerically_verified"])
print(e.check_replay(reference,files,good)["numerically_verified"])
""").stdout.splitlines()
        exact_cancellation_residual = abs(sum(CANCELLATION_ROW))
        assert cancelled == [f"{exact_cancellation_residual} law nae law", "nae"]

        with (directory / "heat_matrix.mtx").open("a", encoding="utf-8") as matrix:
            matrix.write("% A format-valid change to the approved file.\n")
        rejected = run_source(binary, directory, comparison_source, expected=1)
        assert "reproduction hash differs for 'data'" in rejected.stderr

    return {
        "oracle": oracle, "inputs_checked": 2, "reference_executable_sha256": reference_sha,
        "observed_executable_sha256": observed_sha, "same_executable": same_executable,
        "same_build_configuration": same_build, "same_run_configuration": same_config,
        "same_criterion": same_criterion, "same_observed_workers": workers,
        "provider_library": provider, "numerically_verified": verified,
        "exact_cancellation_residual": exact_cancellation_residual,
        "wrong_solution_rejected": True, "changed_tolerance_rejected": True,
        "changed_input_rejected": True, "cancellation_rejected": True,
        "valid_cancellation_control_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "replay"))
    parser.add_argument("binary", type=Path, help="Arda executable from the relocated prefix")
    parser.add_argument("bundle", type=Path, help="Directory of approved inputs and reference artifacts")
    parser.add_argument("--matrix", type=Path, help="Board Matrix Market input, required for record")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if args.phase == "record":
        if args.matrix is None:
            parser.error("--matrix is required for record")
        result = produce(binary, args.bundle, args.matrix)
    else:
        result = replay(binary, args.bundle)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
