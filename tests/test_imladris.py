import fcntl
import hashlib
import io
import os
import json
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import sys

from test_arda import BIN


def message(method, params=None, identifier=None):
    value = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        value["params"] = params
    if identifier is not None:
        value["id"] = identifier
    data = json.dumps(value, ensure_ascii=False).encode()
    return f"Content-Length: {len(data)}\r\n\r\n".encode() + data


def messages(output):
    stream = io.BytesIO(output)
    while header := stream.readline():
        _, size = header.split(b":", 1)
        assert stream.readline() == b"\r\n"
        yield json.loads(stream.read(int(size)))


class ImladrisTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def file(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def arda(self, *args, text="", status=0, cwd=None):
        result = subprocess.run([BIN, *args], cwd=cwd or self.root, input=text.encode(),
                                capture_output=True, timeout=25)
        self.assertEqual(result.returncode, status,
                         result.stdout.decode(errors="replace") + result.stderr.decode(errors="replace"))
        return result

    def test_cli_static_checks_and_legacy_runtime(self):
        self.file("sample.arda", "def square(x):\n    return x*x\nprint(square(3))\n")
        self.assertEqual(self.arda("sample.arda").stdout, b"9\n")
        self.assertEqual(self.arda("run", "sample.arda", "--gc-stress").stdout, b"9\n")
        self.assertEqual(self.arda("check", "--json", "sample.arda").stdout, b"[]\n")
        self.assertIn(b"square(x)", self.arda("doc", "sample.arda").stdout)
        self.assertIn(b"profile: wall_seconds=", self.arda("profile", "sample.arda").stderr)
        self.assertIn(b"12\n", self.arda("repl", text="print(12)\n:quit\n").stdout)
        self.assertIn(b"1 passed", self.arda("test", "sample.arda").stdout)
        failure = self.arda("check", "--json", "--source-name=cell.arda", "-",
                            text="let café = +\n", status=1)
        diagnostic = json.loads(failure.stdout)[0]
        self.assertEqual((diagnostic["path"], diagnostic["line"], diagnostic["column"]),
                         ("cell.arda", 1, len("let café = ".encode()) + 1))
        self.assertIn(b"expected expression", failure.stdout)
        unclosed = self.arda("check", "--json", "-", text="let value = (\n", status=1)
        self.assertEqual(json.loads(unclosed.stdout)[0]["column"], 13)
        self.file("runtime.arda", 'raise {"code":"test","message":"runtime sentinel"}\n')
        self.arda("check", "runtime.arda")
        self.assertIn(b"runtime sentinel", self.arda("run", "runtime.arda", status=1).stderr)

    def test_profiler_and_bench_use_native_measurements(self):
        self.file("work.arda", "print(3*7)\n")
        report = json.loads(self.arda("profile", "--json", "work.arda").stdout)
        self.assertEqual(report["exit_status"], 0)
        for name in ("wall_seconds", "user_cpu_seconds", "system_cpu_seconds"):
            self.assertGreaterEqual(report[name], 0)
        self.assertGreater(report["gc"]["peak_managed_bytes"], 0)
        if sys.platform.startswith("linux"):
            self.assertGreater(report["peak_rss_bytes"], 0)
            self.assertGreaterEqual(report["io"]["wchar"], 3)
        self.assertIsNone(report["mpi"])
        run = self.arda("bench", "--warmup=1", "--runs=3", "--output=bench.json",
                        "--json", "work.arda")
        results = json.loads(run.stdout)
        self.assertEqual(json.loads((self.root / "bench.json").read_text()), results)
        self.assertEqual(len(results["samples"]), 3)
        stats = results["summary"]["wall_seconds"]
        self.assertLessEqual(stats["min"], stats["median"])
        self.assertLessEqual(stats["median"], stats["max"])

    def test_compute_graph_and_budget_explanation(self):
        self.file("plan.arda", """import compute as c
import lazy as l
import tensor as n
let x = l.input(n.array([1,2,3], "float64"))
let plan = c.plan("graph", l.sum(l.add(x,x)))
let report = c.export_plan(plan, "plan.json")
print(c.execute(plan))
c.memory_budget(c.memory_stats()["tensor_heap_bytes"])
c.execute(plan)
""")
        run = self.arda("explain", "--run", "--json", "plan.arda", status=1)
        report = json.loads(run.stdout)
        self.assertEqual(report["error_code"], "memory_budget")
        self.assertIn("workspace bytes", report["error_message"])
        self.assertIn("0 bytes available", report["error_message"])
        view = json.loads(self.arda("explain", "plan.json").stdout)
        self.assertTrue(view["plan"]["fits_current_budget"])
        self.assertEqual([step["operation"] for step in view["graph"]], ["input", "add", "sum"])
        self.assertEqual(view["graph"][1]["inputs"], [0, 0])
        dot = self.arda("explain", "--dot", "plan.json").stdout
        self.assertIn(b'n1 [label="add"];', dot)
        self.assertIn(b"n1 -> n2", dot)

    def test_reproduction_checks_hash_version_and_approved_paths(self):
        self.file("sentinel.arda", 'print("MUST NOT RUN")\n')
        self.file("other.arda", 'print(2)\n')
        self.file("verify.arda", """import compute as c
import experiment as e
let original = {"code": {"path": "sentinel.arda", "max_bytes": 256}}
let manifest = c.manifest(original)
e.save("manifest.exp", manifest)
print(c.reproduce(e.load("manifest.exp"), original)["inputs_checked"])
try:
    c.reproduce(manifest, {"code": {"path": "other.arda", "max_bytes": 256}})
catch problem:
    print(problem["code"])
try:
    c.reproduce(manifest, {"wrong": {"path": "sentinel.arda", "max_bytes": 256}})
catch problem:
    print(problem["code"])
try:
    c.reproduce(manifest, {"code": {"path": "sentinel.arda", "max_bytes": 1}})
catch problem:
    print(problem["code"])
manifest["arda_version"] = "0.0.0"
try:
    c.reproduce(manifest, original)
catch problem:
    print(problem["code"])
""")
        self.assertEqual(self.arda("run", "verify.arda", "--gc-stress").stdout,
                         b"1\ninput_mismatch\nmanifest_format\ndisk_budget\nversion_mismatch\n")

    def test_versioned_replay_rechecks_inputs_identity_and_numerical_criterion(self):
        self.file("value.txt", "2\n")
        self.file("relocated/value.txt", "2\n")
        self.file("other.txt", "3\n")
        setup = """import compute as c
import experiment as e
import solver as s
import tensor as t
import numc as n
let a = t.zeros([8,8],"float64")+2
let out = t.matmul(a,a)
let matrix = n.array([[2]])
let rhs = n.array([64])
let x = n.array([t.at(out,[0,0])])
let checked = s.verify(matrix,rhs,x,{"tol":1e-12})["verification"]
let backend = {"algorithm":"matmul","block":8}
let settings = {"execution":"eager_matmul","backend_options":backend}
"""
        self.file("record.arda", setup + """
let paths = {"data":{"path":"value.txt","max_bytes":16}}
let manifest = c.manifest(paths)
let record = e.replay_record(manifest,checked,settings)
manifest["inputs"]["data"]["sha256"] = "changed"
backend["algorithm"] = "changed"
e.save("run.exp",record)
print(record["kind"],record["schema"],record["runtime"]["precision"])
print(record["executable_sha256"])
print(record["verification"]["residual"],record["runtime"]["ranks"])
""")
        output = self.arda("run", "record.arda", "--gc-stress").stdout.decode().splitlines()
        self.assertEqual(output[0], "arda.replay 1 float64")
        digest = hashlib.sha256(BIN.read_bytes()).hexdigest()
        if sys.platform == "linux" and Path("/proc/self/exe").exists():
            self.assertEqual(output[1], digest)
        else:
            self.assertEqual(output[1], "mun")
        self.assertEqual(output[2], "0 1")
        self.file("check-replay.arda", setup + """
let paths = {"data":{"path":"relocated/value.txt","max_bytes":16}}
let baseline = e.load("run.exp")
let r = e.check_replay(baseline,paths,checked,settings)
print(r["inputs_checked"],r["same_build_configuration"],r["same_run_configuration"],
      r["same_criterion"],r["numerically_verified"],r["same_executable"])
print(r["same_observed_workers"] == nil,r["record"]["runtime"]["backend"]=="cblas")
backend["block"] = 4
let r = e.check_replay(baseline,paths,checked,settings)
print(r["same_run_configuration"],r["numerically_verified"])
let wrong = s.verify(matrix,rhs,n.array([0]),{"tol":1e-12})["verification"]
let changed_tol = s.verify(matrix,rhs,x,{"tol":1e-10})["verification"]
for receipt in [wrong,changed_tol]:
    let r = e.check_replay(baseline,paths,receipt,settings)
    print(r["same_criterion"],r["numerically_verified"])
paths["data"]["path"] = "other.txt"
try:
    e.check_replay(baseline,paths,checked,settings)
catch err:
    print(err["code"])
try:
    e.replay_record(baseline["input_manifest"],baseline["verification"],settings)
catch err:
    print(err["code"])
""")
        result = self.arda("run", "check-replay.arda", "--gc-stress").stdout.decode().splitlines()
        identity = "nae" if output[1] == digest else "mun"
        self.assertEqual(result[0], f"1 nae nae nae nae {identity}")
        self.assertIn(result[1], ("law law", "nae nae"))
        self.assertEqual(result[2:], ["law nae", "nae law", "law law", "input_mismatch",
                                      "verification"])

    def test_bound_linear_replay(self):
        self.file("data.txt", "fixture")
        setup = """import compute as c
import experiment as e
import solver as s
import numc as n
let files = {"data":{"path":"data.txt","max_bytes":16}}
let options = {"bind_problem":true,"tol":1e-10}
let a = n.array([[3,0]])
let b = n.array([3])
def check(matrix,rhs,x):
    return s.verify(matrix,rhs,n.array(x),options)["verification"]
"""
        self.file("record.arda", setup + """
let ref = e.replay_record(c.manifest(files),check(a,b,[1,0]))
e.save("ref.exp",ref)
print(ref["schema"])
""")
        self.assertEqual(self.arda("run", "record.arda", "--gc-stress").stdout, b"2\n")
        self.file("repeat.arda", setup + """
let ref = e.load("ref.exp")
let near = check(a,b,[1,1e-11])
print(near["result_f64"] != ref["verification"]["result_f64"])
for receipt in [near,check(a,b,[1,1]),check(n.array([[1,0]]),b,[3,0]),
                check(a,n.array([6]),[2,0]),s.verify(a,b,n.array([1,0]))["verification"]]:
    print(e.check_replay(ref,files,receipt)["numerically_verified"])
""")
        # A second configured executable can consume the first build's persisted record.
        reader = os.environ.get("ARDA_REPLAY_READER", BIN)
        run = subprocess.run([reader, "run", "repeat.arda", "--gc-stress"], cwd=self.root,
                             capture_output=True, check=True, timeout=25)
        self.assertEqual(run.stdout.splitlines(), [b"nae", b"nae"] + [b"law"] * 4)

    def test_bound_receipt_logical_inputs_and_budget(self):
        self.file("scope.arda", """import numc as n
import sparse as sp
import solver as s
import tensor as t
import linop as l
let a = n.array([[3,0]])
let b = n.array([3])
let x = n.array([1,0])
let opts = {"tol":1e-10,"bind_problem":true}
def receipt(matrix):
    return s.verify(matrix,b,x,opts)["verification"]
let typed = t.view(t.array([0,3],"float64"),[1,2],[2,-1],1)
let csr = sp.to_csr(sp.from_dense(a))
let coo = sp.coo(1,2,[0],[0],[3])
print(receipt(typed)["problem_sha256"]==receipt(a)["problem_sha256"])
print(receipt(csr)["problem_sha256"]==receipt(coo)["problem_sha256"])
print(receipt(csr)["problem_sha256"]!=receipt(a)["problem_sha256"])
try:
    s.verify(a,b,x,{"workspace_bytes":32,"bind_problem":true})
catch err:
    print(err["code"])
try:
    receipt(l.diagonal(n.array([3])))
catch err:
    print(err["code"])
""")
        self.assertEqual(self.arda("run", "scope.arda", "--gc-stress").stdout.splitlines(),
                         [b"nae", b"nae", b"nae", b"memory_budget", b"unavailable"])

    def test_cancellation_cannot_pass_native_verified_export_or_replay(self):
        self.file("witness.arda", """import compute as c
import experiment as e
import mathdoc as m
import numc as n
import solver as s
import tensor as t
import sparse as sp
def zero(x):
    return 0
let large = 1267650600228229401496703205376.0
let a = n.array([[large,2,-large,0]])
let typed = t.array([large,2,-large,0],"float64",[1,4])
let csr = sp.to_csr(sp.from_dense(a))
let reverse = t.view(typed,[1,4],[4,-1],3)
let zero_rhs = n.array([0])
let options = {"atol":1e-10}
let good = s.verify(a,zero_rhs,n.zeros(4),options)["verification"]
m.export(zero,"report.json","json",{"verification":good,"require_verified":true})
let inputs = {"witness":{"path":"witness.arda","max_bytes":8192}}
let reference = e.replay_record(c.manifest(inputs),good)
for op in [a,typed,csr,reverse]:
    let bad = s.verify(op,zero_rhs,n.ones(4),options)["verification"]
    let replay = e.check_replay(reference,inputs,bad)
    print(bad["residual"],bad["verified"],replay["same_criterion"],replay["numerically_verified"])
    try:
        m.export(zero,"report.json","json",{"verification":bad,"require_verified":true})
    catch problem:
        print(problem["code"])
print(e.check_replay(reference,inputs,good)["numerically_verified"])
""")
        output = self.arda("run", "witness.arda", "--gc-stress").stdout.decode().splitlines()
        self.assertEqual(output, ["2 law nae law", "verification"] * 4 + ["nae"])
        report = json.loads((self.root / "report.json").read_bytes())
        self.assertEqual(report["observed"]["verification"]["residual"], 0)

    def test_static_mathematical_documentation_and_dialect_modes(self):
        path = self.file("math.arda", """# units: x in m and result in m^2
caro area(x: Float64) -> Float64:
    nan x*x
esta result=nae
pedo(f"print let: {area(4)}", result)
""")
        records = json.loads(self.arda("doc", "--json", "math.arda").stdout)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["units"], "x in m and result in m^2")
        self.assertEqual(records[0]["cost"]["max_scalar_operations"], 1)
        self.assertIn("<math", records[0]["formula_mathml"])
        self.assertIn("area", records[0]["formula_tex"])
        self.assertEqual(records[0]["plan"]["loops"], 0)

        result = self.arda("run", "math.arda").stdout
        for dialect, expected in (("english", b"def area"), ("elvish", b"caro area")):
            self.arda("fmt", f"--dialect={dialect}", "math.arda")
            self.assertIn(expected, path.read_bytes())
            self.assertIn(b'f"print let: {area(4)}"', path.read_bytes())
            self.arda("fmt", "--check", f"--dialect={dialect}", "math.arda")
            self.assertEqual(self.arda("run", "math.arda").stdout, result)

        self.file("static.arda", 'raise {"code":"sentinel","message":"must not run"}\n')
        self.assertEqual(json.loads(self.arda("doc", "--json", "static.arda").stdout), [])
        self.file("bad.arda", "import café\n")
        result = self.arda("check", "bad.arda", status=1)
        self.assertIn(b"bare module names must use ASCII", result.stderr)

    def test_verified_reports_require_residual_and_do_not_replace_on_failure(self):
        self.file("report.arda", """import mathdoc as d
def square(x):
    return x*x
let residual = {"residual": 0.001, "tolerance": 0.002}
let options = {"verification": residual, "require_verified": true,
               "cost": d.getCost(square), "plan": d.getPlan(square)}
d.export(square, "result.json", "json", options)
residual["residual"] = 0.003
try:
    d.export(square, "result.json", "json", options)
catch problem:
    print(problem["code"])
""")
        self.assertEqual(self.arda("run", "report.arda", "--gc-stress").stdout, b"verification\n")
        report = json.loads((self.root / "result.json").read_text())
        self.assertTrue(report["observed"]["verification_checked"])
        self.assertEqual(report["observed"]["verification"]["residual"], 0.001)
        self.assertEqual(report["cost_estimate"]["max_scalar_operations"], 1)
        self.assertEqual(report["execution_plan"]["kind"], "static_function")

    def test_slurm_template_is_printed_without_running_a_launcher(self):
        source = self.file("input; other.arda", 'print(42)\n')
        result = self.arda("slurm", "--nodes=2", "--tasks=4", str(source)).stdout
        self.assertIn(b"#SBATCH --nodes=2", result)
        self.assertIn(b"#SBATCH --ntasks=4", result)
        self.assertIn(b"SLURM_PROCID", result)
        subprocess.run(["sh", "-n"], input=result, check=True)
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), [source.name])

    def test_standalone_run_without_python(self):
        source = self.file("standalone.arda", "print(42)\n")
        result = subprocess.run([BIN, "run", source], cwd=self.root,
                                env={**os.environ, "PATH": ""}, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, b"42\n")

    def test_native_frontend_uses_no_subprocess(self):
        root = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(root), *sys.path]):
            from arda_front_tools import front, native_frontend, source_doc
        if not native_frontend(BIN):
            self.skipTest("shared frontend loadable by this interpreter required")
        with patch("arda_front_tools.subprocess.run", side_effect=AssertionError("child launched")):
            self.assertEqual(front(BIN, b"print(42)", "a.arda", operation="check"), [])
            tokens = front(BIN, "let λ = 42".encode(), "a.arda", operation="tokens")
            self.assertEqual(tokens[1], {"kind": "ID", "text": "λ", "line": 1,
                                         "column": 5, "start": 4, "end": 6})
            [record] = source_doc(BIN, b"def square(x):\n    return x*x\n", "a.arda")
            self.assertEqual(record["name"], "square")
            self.assertIn("<math", record["formula_mathml"])

    def test_formatter_preserves_dialect_and_interpolated_literals(self):
        path = self.file("format.arda", 'caro twice(x):\r\n  # keep comment\r\n  nan x+x\r\n'
                         'esta λ=3\r\npedo(f"{twice(λ)} # literal {1+2}")')
        before = self.arda("format.arda").stdout
        original = path.read_bytes()
        self.arda("fmt", "--check", "format.arda", status=1)
        self.assertEqual(path.read_bytes(), original)
        self.arda("fmt", "format.arda")
        self.assertIn(b"    nan x + x\r\n", path.read_bytes())
        self.assertIn(b'{twice(', path.read_bytes())
        self.assertIn(b"# literal {1+2}", path.read_bytes())
        self.arda("fmt", "--check", "format.arda")
        self.assertEqual(self.arda("format.arda").stdout, before)
        broken = self.file("bad.arda", "let b = (\n")
        self.arda("fmt", "bad.arda", status=1)
        self.assertEqual(broken.read_text(), "let b = (\n")

    def project(self):
        self.file("arda.toml", '[project]\nentry="main.arda"\n[dependencies.scale]\n'
                  'version="1.2.0"\npath="vendor/scale"\n')
        self.file("main.arda", 'import "pkg:scale" as s\nprint(s.apply(3))\n')
        self.file("vendor/scale/arda.toml", '[package]\nname="scale"\nversion="1.2.0"\n'
                  '[dependencies.base]\nversion="0.1.0"\npath="../base"\n')
        self.file("vendor/scale/main.arda", 'import "pkg:base" as b\n'
                  'def apply(x):\n    return b.double(x)+1\n')
        self.file("vendor/base/arda.toml", '[package]\nname="base"\nversion="0.1.0"\n')
        return self.file("vendor/base/main.arda", "def double(x):\n    return 2*x\n")

    def test_locked_package_hover_uses_verified_source_bytes(self):
        self.project()
        self.arda("lock")
        main = self.root / "main.arda"
        package = self.root / "vendor/scale/main.arda"
        uri = package.as_uri()
        changed = "def apply(x):\n    return 77\n"

        def inspect(extra=b""):
            packets = (message("initialize", {"rootUri": self.root.as_uri()}, 1) + extra +
                       message("textDocument/definition", {
                           "textDocument": {"uri": main.as_uri()},
                           "position": {"line": 1, "character": 9}}, 2) +
                       message("textDocument/hover", {"textDocument": {"uri": main.as_uri()},
                                                      "position": {"line": 1, "character": 9}}, 3) +
                       message("shutdown", identifier=4) + message("exit"))
            replies = self.arda("lsp", text=packets.decode()).stdout
            return {item["id"]: item["result"] for item in messages(replies) if "id" in item}

        original = inspect()
        self.assertEqual(original[2]["uri"], uri)
        self.assertIsNotNone(original[3])
        draft = inspect(message("textDocument/didOpen", {"textDocument": {
            "uri": uri, "text": changed, "languageId": "arda", "version": 1}}))
        self.assertIsNone(draft[2])
        self.assertIsNone(draft[3])
        self.assertEqual(self.arda("run").stdout, b"7\n")

        package.write_text(changed, encoding="utf-8")
        drift = inspect()
        self.assertIsNone(drift[2])
        self.assertIsNone(drift[3])
        self.arda("run", status=1)
        self.arda("lock")
        approved = inspect()
        self.assertEqual(approved[2]["uri"], uri)
        self.assertIn("77", approved[3]["contents"]["value"])
        self.assertEqual(self.arda("run").stdout, b"77\n")

    def test_project_lock_reproducibility_and_portable_bundle(self):
        package = self.project()
        self.assertIn(b"missing arda.lock", self.arda("run", ".", status=1).stderr)
        self.assertIn(b"supplied by the project resolver",
                      self.arda("run", ".", "--package-root=vendor", status=2).stderr)
        self.arda("lock")
        before = (self.root / "arda.lock").read_bytes()
        self.assertEqual(sorted(json.loads(before)["packages"]), ["base", "scale"])
        self.arda("lock")
        self.assertEqual((self.root / "arda.lock").read_bytes(), before)
        self.assertEqual(self.arda("run").stdout, b"7\n")
        self.arda("build", "--output", "one.tar")
        self.arda("build", "--output", "two.tar")
        self.assertEqual((self.root / "one.tar").read_bytes(), (self.root / "two.tar").read_bytes())
        extraction = self.root / "extracted"
        with tarfile.open(self.root / "one.tar") as files:
            files.extractall(extraction, filter="data")
        self.assertEqual(self.arda("run", cwd=extraction).stdout, b"7\n")
        package.write_text('print("unverified source ran")\ndef double(x):\n    return 3*x\n')
        result = self.arda("run", status=1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"differs from the local package sources", result.stderr)
        self.arda("lock")
        self.assertEqual(self.arda("run").stdout, b"unverified source ran\n10\n")

    def test_explicit_project_workdir_with_a_relocated_bundle(self):
        self.file("project/arda.toml", '[project]\nentry="main.arda"\n')
        self.file("project/main.arda", 'import "helper.arda" as h\n'
                  'import sparse as sp\nprint(h.offset + sp.get(sp.read_mm("input.mtx"),0,0))\n')
        self.file("project/helper.arda", "let offset=2\n")
        fixture = self.file("project/input.mtx",
                            "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 1.5\n")
        project = self.root / "project"
        expected = self.arda("run", cwd=project).stdout
        self.assertEqual(expected, b"3.5\n")
        self.arda("build", str(project), "--output", "bundle.tar")
        relocated = self.root / "relocated"
        with tarfile.open(self.root / "bundle.tar") as archive:
            archive.extractall(relocated, filter="data")
        self.assertFalse((relocated / "input.mtx").exists())
        (relocated / "input.mtx").write_bytes(fixture.read_bytes())
        self.assertEqual(self.arda(str(relocated / "main.arda"), status=1).stdout, b"")
        self.assertEqual(self.arda("run", str(relocated), "--workdir", str(relocated)).stdout,
                         expected)
        self.assertEqual(self.arda("run", str(relocated / "main.arda"),
                                   f"--workdir={relocated}").stdout, expected)
        self.assertIn(b"working directory must be an existing directory",
                      self.arda("run", str(relocated), "--workdir", "absent", status=2).stderr)

    def test_package_cache_reuses_repairs_and_cleans(self):
        self.project()
        self.arda("lock")
        self.assertEqual(self.arda("run").stdout, b"7\n")
        cache = self.root / ".arda/cache/packages-v1"
        snapshots = [path for path in cache.iterdir() if len(path.name) == 64]
        self.assertEqual(len(snapshots), 1)
        source = snapshots[0] / "base/main.arda"
        self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o444)
        before = source.stat()
        self.assertEqual(self.arda("run").stdout, b"7\n")
        self.assertEqual((source.stat().st_ino, source.stat().st_mtime_ns),
                         (before.st_ino, before.st_mtime_ns))
        source.chmod(0o644)
        source.write_text('print("bad cached source")\ndef double(x):\n    return 100*x\n')
        self.assertEqual(self.arda("run").stdout, b"7\n")
        self.assertEqual(source.read_text(), "def double(x):\n    return 2*x\n")
        tools = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(tools), *sys.path]):
            from arda_project import Project
        with Project(self.root).snapshot() as active, (cache / ".lock").open("rb+") as lock:
            self.assertEqual(active, snapshots[0])
            with self.assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.arda("cache", "clean")
        self.assertEqual([path.name for path in cache.iterdir()], [".lock"])
        self.assertEqual(self.arda("run").stdout, b"7\n")

    def test_lock_rejects_an_exact_version_mismatch_and_a_cycle(self):
        self.project()
        manifest = self.root / "vendor/base/arda.toml"
        approved = manifest.read_text()
        manifest.write_text(approved.replace("0.1.0", "0.2.0"))
        self.assertIn(b"name or version differs", self.arda("lock", status=1).stderr)
        manifest.write_text(approved + '[dependencies.scale]\nversion="1.2.0"\npath="../scale"\n')
        self.assertIn(b"dependency cycle", self.arda("lock", status=1).stderr)
        self.assertFalse((self.root / "arda.lock").exists())

    def test_debugger_inspects_function_parameters_and_locals(self):
        self.file("debug.arda", "def f(x):\n    let y = x+1\n    return y\nprint(f(3))\n")
        result = self.arda("debug", "--break", "3", "debug.arda", "--gc-stress",
                           text="print x\nprint y\nstack\ncontinue\n")
        self.assertEqual(result.stdout, b"4\n")
        for expected in (b"debug.arda:3 in f", b"x = 3", b"y = 4", b"at <main>"):
            self.assertIn(expected, result.stderr)

    def test_debug_symbols_follow_scope_and_slot_reuse(self):
        self.file("scopes.arda", "def f(x):\n    let value = x\n    if x > 0:\n"
                  "        let value = x+4\n        def capture():\n            return value\n"
                  "        let scratch = capture()\n        print(scratch)\n"
                  "    let reused = value+1\n    print(reused)\nf(3)\n")
        result = self.arda("debug", "--break=8", "--break=10", "scopes.arda", "--gc-stress",
                           text="print value\nprint scratch\ncontinue\n"
                                "print value\nprint scratch\nprint reused\ncontinue\n")
        self.assertEqual(result.stdout, b"7\n4\n")
        for expected in (b"value = 7", b"scratch = 7", b"value = 3",
                         b"unknown binding 'scratch'", b"reused = 4"):
            self.assertIn(expected, result.stderr)

    def test_lsp_standard_imports_win_over_local_collisions(self):
        local = self.file("tensor.arda", "def sum(x):\n    return 99\n")
        self.file("compute.arda", "def map_file(x):\n    return 99\n")
        source = ('import tensor as built\nimport "std:tensor" as explicit\n'
                  'import "./tensor.arda" as local\nimport compute as embedded\n'
                  'print(built.sum(built.array([1,2],"float64")))\n'
                  'print(explicit.sum(explicit.array([1,2],"float64")))\n'
                  'print(local.sum(0))\n'
                  'let f = embedded.map_file\n')
        path = self.file("editor.arda", source)
        self.assertEqual(self.arda(str(path)).stdout, b"3\n3\n99\n")
        document = {"uri": path.as_uri()}
        wire = [message("initialize", {"rootUri": self.root.as_uri()}, 1),
                message("textDocument/didOpen",
                        {"textDocument": {**document, "text": source, "version": 1}})]
        for identifier, line, character in ((2, 4, 12), (3, 5, 16), (4, 6, 13), (5, 7, 20)):
            wire.append(message("textDocument/definition",
                                {"textDocument": document,
                                 "position": {"line": line, "character": character}}, identifier))
        wire.append(message("textDocument/hover",
                            {"textDocument": document, "position": {"line": 4, "character": 12}}, 6))
        wire.extend((message("shutdown", identifier=7), message("exit")))
        result = self.arda("lsp", text=b"".join(wire).decode())
        replies = {item["id"]: item["result"] for item in messages(result.stdout) if "id" in item}
        self.assertIsNone(replies[2])
        self.assertIsNone(replies[3])
        self.assertEqual(replies[4]["uri"], local.as_uri())
        self.assertTrue(replies[5]["uri"].endswith("/lib/compute.arda"))
        self.assertIsNone(replies[6])

    def test_lsp_diagnostics_completion_highlighting_and_definitions(self):
        module = self.file("units.arda", 'def scale(x):\n    return 3*x\n'
                           'raise {"code":"test","message":"LSP executed code"}\n')
        path = self.root / "editor.arda"
        uri = path.as_uri()
        text = 'import "units.arda" as u\nlet α=2 # keep\n'
        text += 'def value(x):\n  let β=x*α\n  return u.scale(β)\n'
        document = {"textDocument": {"uri": uri}}
        open_params = {"textDocument": {"uri": uri, "text": text, "version": 1}}
        at = lambda row, col: {**document, "position": {"line": row, "character": col}}
        broken = "let 𝛼 = +\n"
        protocol = b"".join([
            message("initialize", {"rootUri": self.root.as_uri()}, 1),
            message("textDocument/didOpen", open_params),
            message("textDocument/completion", at(4, 12), 2),
            message("textDocument/definition", at(3, 8), 3),
            message("textDocument/definition", at(4, 12), 4),
            message("textDocument/semanticTokens/full", document, 5),
            message("textDocument/formatting", document, 6),
            message("textDocument/hover", at(4, 12), 8),
            message("textDocument/didChange", {"textDocument": {"uri": uri, "version": 2},
                                               "contentChanges": [{"text": broken}]}),
            message("shutdown", identifier=7),
            message("exit"),
        ])
        result = subprocess.run([BIN, "lsp"], cwd=self.root, input=protocol, capture_output=True,
                                timeout=25, check=True)
        replies = list(messages(result.stdout))
        calls = {item["id"]: item["result"] for item in replies if "id" in item}
        self.assertIn("x", [item["label"] for item in calls[2]])
        self.assertEqual(calls[3]["range"]["start"], {"line": 2, "character": 10})
        self.assertEqual(calls[4]["uri"], module.as_uri())
        self.assertEqual(calls[4]["range"]["start"], {"line": 0, "character": 4})
        self.assertTrue(calls[5]["data"])
        self.assertIn("    let β = x * α", calls[6][0]["newText"])
        hover = calls[8]["contents"]["value"]
        self.assertIn("scale(x)", hover)
        self.assertIn("$$", hover)
        self.assertIn("**Assumptions**", hover)
        notes = [item["params"]["diagnostics"] for item in replies if "method" in item]
        self.assertEqual(notes[0], [])
        self.assertEqual(notes[1][0]["range"]["start"], {"line": 0, "character": 9})
