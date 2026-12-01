from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "benchmarks"))
from beyond_ram_release import write_fixture

parser = ArgumentParser(description="Check streaming and fused reduction under a process limit")
parser.add_argument("--arda", type=Path, required=True)
parser.add_argument("--directory", type=Path, default=Path.cwd())
args = parser.parse_args()
binary = args.arda.resolve(strict=True)
source = """import compute as c
import tensor as t
import lazy as l
c.memory_budget(4194304)
let s = c.stream_stats("fixture.atn",65536)
print(s["count"],s["mean"],s["variance"])
let x = l.file("fixture.atn")
let g = l.sum(l.mul(l.sin(x),l.exp(l.neg(x))))
let p = c.plan("graph",g,{"block_elements":65536})
let r = c.report(c.run(p,2))
let ms = c.memory_stats()
print(r["value"],r["workspace_peak_bytes"],ms["peak_budgeted_bytes"],r["blocks"],len(r["trace"]))
"""
limit = 128 * 1024**2
with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
    work = Path(tmp).resolve()
    path = work / "fixture.atn"
    count = write_fixture(path, 384)
    script = work / "file.arda"
    script.write_text(source)
    with path.open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    p = subprocess.Popen(["prlimit", f"--as={limit}:{limit}", "--", binary, script],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work, text=True)
    out, err = p.communicate(timeout=90)
    assert p.returncode == 0, err
    lines = out.splitlines()
    assert tuple(map(float, lines[0].split())) == (float(count), 2.5, 1.25), lines
    value, workspace, peak, blocks, trace = map(float, lines[1].split())
    ref = math.fsum(math.sin(x)*math.exp(-x) for x in [1,2,3,4]) * (count // 4)
    relative = abs(value-ref)/abs(ref)
    assert relative <= 2e-11 and blocks == count//65536 and trace == 2 and peak <= 4194304
    res = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps(dict(relative_error=relative, work_bytes=workspace,
                          peak_budgeted_bytes=peak, blocks=blocks, trace=trace,
                          child_peak_rss_kib=res.ru_maxrss, child_block_inputs=res.ru_inblock)))
