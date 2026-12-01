#!/usr/bin/env python3
"""Check release installation, working directories, editor bindings and replay."""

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


def command(*args, cwd, stdin=None, env=None, expected=0):
    result = subprocess.run(args, input=stdin, env=env, capture_output=True, text=True,
                            cwd=cwd, timeout=30, check=False)
    if expected is not None and result.returncode != expected:
        raise RuntimeError(f"{args!r}: expected exit {expected}, got {result.returncode}\n"
                           f"{result.stdout}\n{result.stderr}")
    return result


def installed_release(repo, prefix, work):
    binary = prefix / "bin/arda"
    project = work / "tutorial"
    shutil.copytree(repo / "examples/imladris", project)
    version = command(binary, "--version", cwd=work).stdout.strip().split()[-1]
    command(binary, "check", project / "science.arda", cwd=work)
    assert command(binary, "run", project, cwd=work).stdout.strip() == "13.3333333333333"
    assert "1 passed, 0 failed" in command(binary, "test", cwd=project).stdout
    assert "balance(left, center, right)" in command(binary, "doc", project / "science.arda",
                                                     cwd=work).stdout
    command(binary, "fmt", project / "main.arda", cwd=work)
    command(binary, "fmt", "--check", project / "main.arda", cwd=work)
    source = repo / "examples/earendil_embed.c"
    include = prefix / "include"
    lib = prefix / "lib"
    for label, args in [("static", [lib / "libarda.a"]),
                        ("shared", [f"-L{lib}", "-larda", f"-Wl,-rpath,{lib}"])]:
        consumer = work / label
        command("cc", "-std=c11", f"-I{include}", source, *args, "-lm", "-pthread", "-o",
                consumer, cwd=work)
        assert command(consumer, cwd=work).stdout.strip() == "42"
    command(sys.executable, "-c", "from arda import VM\nwith VM() as vm:\n"
            "    vm.eval('def energy(x):\\n    return x*x')\n"
            "    with vm.call('energy', 7) as value:\n        assert value.scalar() == 49\n",
            cwd=work, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                           "ARDA_LIBRARY": str(lib / "libarda.so"),
                           "PYTHONPATH": str(prefix / "libexec/arda/python")})
    print(f"Complete prefix Arda {version}: installed CLI, scientific project, static/dynamic C and Python passed")

    runtime_bin = work / "executable-only/bin"
    runtime_bin.mkdir(parents=True)
    command("install", "-m", "755", binary, runtime_bin / "arda", cwd=work)
    command(runtime_bin / "arda", "check", project / "science.arda", cwd=work)
    missing = command(runtime_bin / "arda", "test", cwd=project, expected=None)
    print("README executable-only instruction: test exit", missing.returncode, missing.stderr.strip())
    return binary, project


def check_workdir(binary, project, work):
    archive = work / "tutorial.tar"
    command(binary, "build", project, "--output", archive, cwd=work)
    restored = work / "relocated project"
    restored.mkdir()
    with tarfile.open(archive) as bundle:
        bundle.extractall(restored, filter="data")
    source = restored / "science.arda"

    # Read data and write artifacts in a distinct directory while source and
    # locked packages still resolve within the restored project.
    dataset = work / "scientific data"
    dataset.mkdir()
    shutil.copy2(source, dataset)
    shutil.copy2(project / "heat_matrix.mtx", dataset)
    result = command(binary, "run", f"--workdir={dataset}", source, cwd=work)
    assert result.stdout.strip() == "[1, 2, 3] 0"
    assert (dataset / "heat-report.html").is_file()
    assert (dataset / "heat-plan.json").is_file()
    assert (dataset / "heat-run.exp").is_file()
    assert not (restored / "heat-report.html").exists()
    assert command(binary, "run", "--workdir", dataset, restored, cwd=work).stdout.strip() == "13.3333333333333"
    default = command(binary, source, cwd=work, expected=1)
    assert "could not open Matrix Market input" in default.stderr
    assert command(binary, source, cwd=dataset).stdout == result.stdout
    invalid = command(binary, "run", "--workdir", source, restored, cwd=work, expected=2)
    assert "working directory must be an existing directory" in invalid.stderr
    profiled = command(binary, "profile", "--json", source, cwd=dataset)
    assert json.loads(profiled.stdout)["exit_status"] == 0
    print("Explicit workdir: restored project and separate data resolve; result [1, 2, 3], residual 0; artifacts in chosen directory; default and invalid-path controls passed")


def messages(raw):
    while raw:
        header, raw = raw.split(b"\r\n\r\n", 1)
        length = int(header.split(b":", 1)[1])
        yield json.loads(raw[:length])
        raw = raw[length:]


def lsp_probe(binary, project, prefix):
    local = project / "tensor.arda"
    local.write_text("def mean(x):\n    return 99\n")
    (project / "ode.arda").write_text("def rk4(a,b,c,d,e):\n    return 99\n")
    package = project / "vendor/temperature/main.arda"
    source = (
        'import tensor as native\nimport "std:tensor" as explicit\n'
        'import "./tensor.arda" as local\nimport ode as embedded\n'
        'import "pkg:temperature" as package\n'
        'print(native.mean(native.array([1,3], "float64")))\n'
        'print(explicit.mean(explicit.array([1,3], "float64")))\n'
        'print(local.mean(0))\nlet method = embedded.rk4\nprint(package.celsius(283.15))\n'
    )
    main = project / "editor.arda"
    main.write_text(source)
    actual = command(binary, "run", main, cwd=project).stdout.splitlines()
    assert actual == ["2", "2", "99", "10"]

    def packet(method, params=None, ident=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if ident is not None:
            message["id"] = ident
        body = json.dumps(message)
        return f"Content-Length: {len(body)}\r\n\r\n{body}"

    def open_document(file, text):
        return packet("textDocument/didOpen", {"textDocument": {
            "uri": file.as_uri(), "text": text, "languageId": "arda", "version": 1}})

    def editor(method, line, text, identifier):
        col = source.splitlines()[line].index(text) + 1
        return packet(f"textDocument/{method}", {"textDocument": {"uri": main.as_uri()},
                      "position": {"line": line, "character": col}}, identifier)

    request = [packet("initialize", {"rootUri": project.as_uri()}, 1),
               open_document(main, source), editor("definition", 5, "mean", 2),
               editor("hover", 5, "mean", 3), editor("definition", 6, "mean", 4),
               editor("definition", 7, "mean", 5), editor("definition", 8, "rk4", 6),
               editor("definition", 9, "celsius", 7), editor("hover", 9, "celsius", 8),
               open_document(package, "def celsius(value):\n    return 77\n"),
               editor("definition", 9, "celsius", 9), editor("hover", 9, "celsius", 10),
               packet("shutdown", ident=11), packet("exit")]
    run = subprocess.run([binary, "lsp"], input="".join(request).encode(), capture_output=True,
                         cwd=project, timeout=30, check=True)
    replies = {value["id"]: value["result"] for value in messages(run.stdout) if "id" in value}
    assert all(replies[i] is None for i in (2, 3, 4))
    assert replies[5]["uri"] == local.as_uri()
    assert replies[6]["uri"] == (prefix / "libexec/arda/lib/ode.arda").as_uri()
    assert replies[7]["uri"] == package.as_uri() and "273.15" in replies[8]["contents"]["value"]
    assert command(binary, "run", main, cwd=project).stdout.splitlines() == actual
    wrong_hover = replies[10] is not None and "=77" in replies[10]["contents"]["value"]
    print("LSP: native collision suppressed, explicit local and installed embedded source located, disk-verified package found")
    print("LSP unsaved locked package: runtime celsius(283.15)=10; hover shows unsaved constant 77 =", wrong_hover)


WORKFLOW = '''import tensor as t
import solver as s
import sparse as sp
def solve(tolerance, wrong):
    let matrix = sp.read_mm("heat_matrix.mtx")
    let rhs = t.array([2,4,10],"float64")
    let x = s.solve("cg",matrix,rhs,{"tol":tolerance})["solution"]
    if wrong:
        x = t.array([1,2,4],"float64")
    return [t.tolist(x),s.verify(matrix,rhs,x,{"tol":tolerance})["verification"]]
'''

REPLAY_SETUP = '''import compute as c
import experiment as e
import "workflow.arda" as w
let files = {"data":{"path":"heat_matrix.mtx","max_bytes":4096},"workflow":{"path":"workflow.arda","max_bytes":4096}}
let settings = {"backend_options":{"algorithm":"cg","initial":"zero"}}
let checked = w.solve(1e-12,false)
'''

REPLAY_EMIT = REPLAY_SETUP + '''let manifest = c.manifest(files)
let record = e.replay_record(manifest,checked[1],settings)
print(checked[0],record["verification"]["residual"])
print(record["kind"],record["schema"],record["verification"]["criterion"],record["runtime"]["ranks"])
print(record["executable_sha256"])
e.save("record.exp",record)
e.save("inputs.exp",manifest)
'''

REPLAY_COMPARE = REPLAY_SETUP + '''let reference = e.load("record.exp")
let inferred = e.check_replay(reference,files,checked[1],settings)
print(c.reproduce(e.load("inputs.exp"),files)["inputs_checked"])
print(inferred["same_executable"],inferred["same_build_configuration"],inferred["same_run_configuration"],inferred["same_criterion"],inferred["numerically_verified"])
settings["backend_options"]["initial"] = "different declaration"
let declared = e.check_replay(reference,files,checked[1],settings)
print(declared["same_run_configuration"],declared["numerically_verified"])
for result in [w.solve(1e-12,true),w.solve(1e-10,false)]:
    let comparison = e.check_replay(reference,files,result[1],settings)
    print(comparison["same_criterion"],comparison["numerically_verified"])
'''


def scientific_replay(binary, comparison, project, work):
    original = work / "first run"
    original.mkdir()
    (original / "workflow.arda").write_text(WORKFLOW)
    emit = original / "emit.arda"
    emit.write_text(REPLAY_EMIT)
    shutil.copy2(project / "heat_matrix.mtx", original)
    result = command(binary, "--gc-stress", emit, cwd=original).stdout.splitlines()
    assert result[0:2] == ["[1, 2, 3] 0", "arda.replay 1 relative_l2 1"]
    observed_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert result[2] == observed_sha
    relocated = work / "relocated run"
    shutil.copytree(original, relocated)
    replay = relocated / "replay.arda"
    replay.write_text(REPLAY_COMPARE)
    same = command(binary, "--gc-stress", replay, cwd=relocated).stdout.splitlines()
    assert same == ["2", "nae nae nae nae nae", "law nae", "nae law", "law law"]
    changed_runtime = command(binary, "--interruptible", replay, cwd=relocated).stdout.splitlines()
    assert changed_runtime[1] == "nae nae law nae nae"
    if comparison:
        changed_build = command(comparison, replay, cwd=relocated).stdout.splitlines()
        assert changed_build[1] == "law law nae nae nae"
        print("Replay distinct-build control:", changed_build[1], "(executable/build/runtime/criterion/pass)")
    with (relocated / "heat_matrix.mtx").open("a") as matrix:
        matrix.write("% A format-valid comment changes input bytes.\n")
    rejected = command(binary, replay, cwd=relocated, expected=1)
    assert "reproduction hash differs for 'data'" in rejected.stderr
    print("Replay: legacy manifest verifies 2 inputs; moved run reproduces [1, 2, 3], residual 0;")
    print("  binary SHA-256 independently matches", observed_sha)
    print("  runtime setting, wrong solution, changed tolerance and changed input controls passed")


def cancellation_receipt(binary, work):
    # Extend the board's explicit linear cancellation witness through the
    # public replay API with a genuine zero residual as the reference.
    source = work / "cancellation-replay.arda"
    large = 1 << 100
    source.write_text(f'''import compute as c
import experiment as e
import numc as n
import solver as s
let paths = {{"source":{{"path":"{source.name}","max_bytes":4096}}}}
let a = n.array([[{large}.0,2,-{large}.0,0]])
let b = n.array([0])
let reference = s.verify(a,b,n.array([0,0,0,0]),{{"atol":1e-10}})["verification"]
e.save("cancellation-record.exp",e.replay_record(c.manifest(paths),reference))
let observed = s.verify(a,b,n.array([1,1,1,1]),{{"atol":1e-10}})["verification"]
let replay = e.check_replay(e.load("cancellation-record.exp"),paths,observed)
print(observed["residual"],replay["numerically_verified"])
''')
    oracle = abs(sum((large, 2, -large, 0)))
    result = command(binary, source, cwd=work).stdout.strip().split()
    print(f"Cancellation replay: exact residual {oracle}; reported residual {result[0]}; "
          f"numerically_verified={result[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--comparison-build", type=Path, help="same-version different binary and build features")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    comparison = args.comparison_build.resolve(strict=True) if args.comparison_build else None
    with tempfile.TemporaryDirectory(prefix="dx002-", dir=args.scratch.resolve()) as temp:
        work = Path(temp)
        repo = args.repository.resolve()
        prefix = args.prefix.resolve(strict=True)
        binary, project = installed_release(repo, prefix, work)
        check_workdir(binary, project, work)
        lsp_probe(binary, project, prefix)
        scientific_replay(binary, comparison, project, work)
        cancellation_receipt(binary, work)


if __name__ == "__main__":
    main()
