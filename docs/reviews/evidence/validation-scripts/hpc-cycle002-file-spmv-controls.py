"""Test three-region CSR locality, exact workspace, and rollback on a late row."""
import argparse
from pathlib import Path
import re
import runpy
import struct
import subprocess
import tempfile


fixtures = runpy.run_path(str(Path(__file__).with_name("hpc-file-spmv.py")))
write_tensor = fixtures["write_tensor"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()

    block = 4096
    regions = (0, block * 17, block * 63)
    rows = 3 * block
    columns = [region + i for i in range(block) for region in regions]
    weights = [(-1) ** i * (i % 5 + 1) for i in range(rows)]
    x = [i % 29 - 14 for i in range(block * 64)]
    expected = tuple(float(weight * x[column]) for weight, column in zip(weights, columns))
    with tempfile.TemporaryDirectory(prefix="arda-hpc-csr-002-") as directory:
        root = Path(directory)
        write_tensor(root / "ptr.atn", list(range(rows + 1)), 4, "q")
        write_tensor(root / "cols.atn", columns, 4, "q")
        write_tensor(root / "weights.atn", weights, 8, "d")
        write_tensor(root / "x.atn", x, 8, "d")
        write_tensor(root / "late.atn", columns[:-1] + [len(x)], 4, "q")
        (root / "test.arda").write_text("""
import compute as c
c.memory_budget(98303)
try:
    c.file_spmv("ptr.atn","cols.atn","weights.atn","x.atn","out.atn",4096)
    print("unexpected tiny budget success")
catch e:
    print("budget",e["code"],c.memory_stats()["workspace_reserved_bytes"])
c.memory_budget(98304)
c.file_spmv("ptr.atn","cols.atn","weights.atn","x.atn","out.atn",4096)
let stats = c.memory_stats()
print("success",stats["peak_budgeted_bytes"],stats["workspace_reserved_bytes"])
try:
    c.file_spmv("ptr.atn","late.atn","weights.atn","x.atn","out.atn",4096)
    print("unexpected invalid row success")
catch e:
    print("late",e["code"],c.memory_stats()["workspace_reserved_bytes"])
""", encoding="utf-8")
        trace = root / "trace.txt"
        command = [
            "strace", "-qq", "-yy", "-e", "trace=pread64,write", "-o", trace,
            "prlimit", "--as=134217728:134217728", "--", binary, "--gc-stress", "test.arda"
        ]
        process = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True,
                                 timeout=30)
        assert process.stdout.splitlines() == [
            "budget memory_budget 0", "success 98304 0", "late domain 0"
        ], process.stdout
        assert struct.unpack(f"<{rows}d", (root / "out.atn").read_bytes()[128:]) == expected
        assert len(list(root.glob("out.atn*"))) == 1
        lines = trace.read_text(encoding="utf-8").splitlines()
        reads = [
            int(match.group(1)) for line in lines if "/x.atn>" in line
            and (match := re.search(r"\)\s+= (\d+)$", line))
        ]
        full = reads[2:2 + rows]
        assert reads[:2] == [128, 128] and len(full) == rows and all(n == 32768 for n in full)
        print(process.stdout.strip())
        print(f"three-region success vector reads={len(full)} logical bytes={sum(full)}")
        print(f"all {rows} outputs exact, prior file preserved, no staging file")


if __name__ == "__main__":
    main()
