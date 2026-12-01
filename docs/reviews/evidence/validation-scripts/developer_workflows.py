#!/usr/bin/env python3
"""Review-only checkout, distribution, and scientific interop checks for cycle 001."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
from scipy.io import mmread
from scipy.sparse.linalg import spsolve


def run(*command, cwd, data=None):
    process = subprocess.run(command, cwd=cwd, input=data,
                             capture_output=True, timeout=30, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"{command!r}: exit {process.returncode}, expected 0\n"
                           f"stdout={process.stdout!r}\nstderr={process.stderr!r}")
    return process.stdout.decode(), process.stderr.decode()


def lsp_report(binary, work):
    # A local module name that is also a standard module name. The two mean
    # functions return deliberately different values to reveal the binding.
    main = work / "main.arda"
    local = work / "tensor.arda"
    source = 'import tensor as t\nprint(t.mean(t.array([1, 3], "float64")))\n'
    main.write_text(source)
    local.write_text('def mean(x):\n    return 99\n')
    output, _ = run(binary, main, cwd=work)
    assert output.strip() == "2"
    uri = main.as_uri()
    location = {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 9}}

    def request(method, params, ident=None):
        content = {"jsonrpc": "2.0", "method": method, "params": params}
        if ident is not None:
            content["id"] = ident
        payload = json.dumps(content).encode()
        return f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload

    messages = b"".join([
        request("initialize", {"rootUri": work.as_uri()}, 1),
        request("initialized", {}),
        request("textDocument/didOpen", {"textDocument": {
            "uri": uri, "languageId": "arda", "version": 1, "text": source}}),
        request("textDocument/definition", location, 2),
        request("textDocument/hover", location, 3),
        request("shutdown", {}, 4),
        request("exit", {}),
    ])
    result, _ = run(binary, "lsp", cwd=work, data=messages)
    remaining = result.encode()
    replies = {}
    while remaining:
        header, remaining = remaining.split(b"\r\n\r\n", 1)
        count = int(header.split(b":", 1)[1].strip())
        packet = json.loads(remaining[:count])
        remaining = remaining[count:]
        if "id" in packet:
            replies[packet["id"]] = packet["result"]
    target = replies[2]
    hover = replies[3]
    print("LSP standard-name collision:", json.dumps({
        "runtime_mean": int(output.strip()),
        "definition_is_local": target is not None and target["uri"] == local.as_uri(),
        "hover_shows_local_constant_99": hover is not None and "=99" in hover["contents"]["value"],
    }, sort_keys=True))


def tutorial(repo, binary, work, reference_mpi):
    project = work / "tutorial"
    shutil.copytree(repo / "examples/imladris", project, ignore=shutil.ignore_patterns(".arda"))
    for args in [("lock",), ("test",), ("doc", "science.arda")]:
        run(binary, *args, cwd=project)
    output, _ = run(binary, "profile", "--output", "heat-profile.json", "science.arda", cwd=project)
    matrix = mmread(project / "heat_matrix.mtx").tocsr()
    rhs = np.array([2.0, 4.0, 10.0])
    oracle = spsolve(matrix, rhs)
    arda = json.loads(output[:output.index("]") + 1])
    residual = float(output[output.index("]") + 1:])
    np.testing.assert_allclose(arda, oracle, atol=1e-13, rtol=1e-13)
    assert residual <= 1e-12
    assert (project / "heat-report.html").is_file()
    assert (project / "heat-run.exp").is_file()
    plan = json.loads(run(binary, "explain", "heat-plan.json", cwd=project)[0])["plan"]
    profile = json.loads((project / "heat-profile.json").read_text())
    assert profile["arda_version"] == run(binary, "--version", cwd=work)[0].strip().split()[-1]
    archive = work / "one.tar"
    other = work / "two.tar"
    run(binary, "build", "-o", archive, cwd=project)
    run(binary, "build", "-o", other, cwd=project)
    contents = archive.read_bytes()
    assert contents == other.read_bytes()
    restored = work / "restored"
    restored.mkdir()
    with tarfile.open(archive) as source:
        assert "heat_matrix.mtx" not in source.getnames()
        source.extractall(restored, filter="data")
    shutil.copy2(project / "heat_matrix.mtx", restored)
    run(binary, "test", cwd=restored)
    assert run(binary, "run", "science.arda", cwd=restored)[0] == output
    print("Tutorial:", json.dumps({"solution": arda, "scipy_solution": oracle.tolist(),
          "relative_residual": residual, "output_bytes": plan["output_bytes"],
          "workspace_bytes": plan["workspace_bytes"], "bundle_sha256": hashlib.sha256(contents).hexdigest(),
          "restored": True}, sort_keys=True))

    # A project invocation from another working directory currently carries
    # no explicit choice of base for its scientific data-file paths.
    external = subprocess.run([binary, "run", project / "science.arda"], cwd=work,
                              capture_output=True, text=True, timeout=30, check=False)
    print("Project source from another working directory:", json.dumps({"status": external.returncode,
          "matrix_open_failed": "could not open Matrix Market input" in external.stderr}))

    for name in ("science.arda", "heat_matrix.mtx"):
        shutil.copy2(project / name, work / name)
    shutil.copy2(project / "heat-run.exp", work / "relocated-run.exp")
    verifier = work / "reproduce.arda"
    verifier.write_text('import experiment as e\nimport compute as c\n'
                        'let manifest = e.load("relocated-run.exp")\n'
                        'let files = {"matrix": {"path": "heat_matrix.mtx", "max_bytes": 4096},'
                        '"source": {"path": "science.arda", "max_bytes": 16384}}\n'
                        'let receipt = c.reproduce(manifest, files)\n'
                        'if not receipt["verified"]:\n    raise "input verification failed"\n'
                        'print(receipt["inputs_checked"])\n')
    receipt, _ = run(binary, verifier, cwd=work)
    assert receipt.strip() == "2"
    if reference_mpi:
        other_receipt, _ = run(reference_mpi, verifier, cwd=work)
        mpi_available = b"import mpi\nif mpi.available():\n    print(1)\nelse:\n    print(0)\n"
        baseline_feature, _ = run(binary, "--", "-", cwd=work, data=mpi_available)
        comparison_feature, _ = run(reference_mpi, "--", "-", cwd=work, data=mpi_available)
        assert baseline_feature.strip() == "0" and comparison_feature.strip() == "1"
        assert other_receipt == receipt
        print("Same-version builds:", json.dumps({
            "baseline_mpi": False, "comparison_mpi": True,
            "verified_inputs_baseline": 2, "verified_inputs_comparison": 2,
            "baseline_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "comparison_sha256": hashlib.sha256(reference_mpi.read_bytes()).hexdigest(),
        }, sort_keys=True))
    with (work / "heat_matrix.mtx").open("a") as matrix_file:
        matrix_file.write("% append a Matrix Market comment; mathematical input unchanged\n")
    mismatch = subprocess.run([binary, verifier], cwd=work, capture_output=True, text=True,
                              timeout=30, check=False)
    assert mismatch.returncode != 0 and "reproduction hash differs for 'matrix'" in mismatch.stderr
    print("Manifest: relocation verified two inputs and byte change rejected")
    return project


def interop(repo, binary, work):
    executable = work / "host"
    static_lib = binary.with_name("libarda.a")
    source = repo / "examples/earendil_embed.c"
    run("cc", "-I", repo / "include", source, static_lib, "-lm", "-pthread", "-o", executable, cwd=work)
    assert run(executable, cwd=work)[0].strip() == "42"
    sys.path.insert(0, str(repo / "python"))
    from arda import ArdaError, VM

    library = binary.with_name("libarda.so")
    matrix = mmread(repo / "examples/imladris/heat_matrix.mtx").tocsr()
    rhs = np.array([2.0, 4.0, 10.0])
    rhs.flags.writeable = False
    with VM(library, gc_stress=True) as vm:
        with vm.from_scipy(matrix) as value, vm.from_numpy(rhs, copy=False) as vector:
            view = vector.numpy(copy=False)
            assert np.shares_memory(view, rhs) and not view.flags.writeable
            del view
            vm.set("matrix", value)
            vm.set("rhs", vector)
            vm.eval('import solver\nlet result = solver.solve("cg", matrix, rhs, {"tol": 1e-12})\n'
                    'let solution = result["solution"]\n')
            with vm.get("solution") as solution:
                actual = solution.numpy(copy=True)
            np.testing.assert_allclose(actual, spsolve(matrix, rhs), atol=1e-13, rtol=1e-13)
            try:
                vm.eval('raise {"code": "review", "message": "expected failure"}')
            except ArdaError as error:
                assert error.code == "review"
            else:
                raise AssertionError("expected an error from the embedded VM")
            with vm.get("solution") as solution:
                np.testing.assert_array_equal(solution.numpy(copy=True), actual)
    print("Interop: public C static sample=42; Python/NumPy/SciPy CSR solve and GC-stress recovery passed")


def install_probe(binary, work, project):
    prefix = work / "prefix/bin"
    prefix.mkdir(parents=True)
    installed = prefix / "arda"
    run("install", "-m", "755", binary, installed, cwd=work)
    run(installed, "--version", cwd=work)
    run(installed, "check", project / "science.arda", cwd=work)
    result = subprocess.run([installed, "test"], cwd=project, capture_output=True, text=True,
                            timeout=30, check=False)
    print("Executable-only staged install:", json.dumps({"native_check": "passed",
          "project_test_status": result.returncode, "project_test_stderr": result.stderr.strip()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--build", type=Path, default=Path("build/blas0-lapack0-sanitize0"))
    parser.add_argument("--mpi-build", type=Path, help="optional same-revision MPI=1 build directory")
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repository.resolve()
    binary = (repo / args.build / "arda").resolve(strict=True)
    reference_mpi = (repo / args.mpi_build / "arda").resolve(strict=True) if args.mpi_build else None
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arda-dx-", dir=args.scratch.resolve()) as path:
        work = Path(path)
        project = tutorial(repo, binary, work, reference_mpi)
        interop(repo, binary, work)
        install_probe(binary, work, project)
        lsp = work / "lsp"
        lsp.mkdir()
        lsp_report(binary, lsp)


if __name__ == "__main__":
    main()
