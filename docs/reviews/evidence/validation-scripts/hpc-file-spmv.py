"""Compare warm CSR file I/O for identical rows under two permutations."""
import argparse
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import tempfile
from time import perf_counter


BLOCK = 4096
ROWS = 8192
VECTOR_LENGTH = BLOCK * 64
SOURCE = '''
import compute as c
c.memory_budget(196608)
c.file_spmv("ptr.atn","cols.atn","weights.atn","x.atn","out.atn",4096)
let m = c.memory_stats()
print(m["peak_budgeted_bytes"],m["workspace_reserved_bytes"])
'''


def write_tensor(path, data, dtype, encoding):
    header = bytearray(128)
    header[:8] = b"ARDATEN1"
    header[8:11] = bytes((dtype, 1, 1))
    struct.pack_into("<QQQ", header, 16, 128, len(data) * 8, len(data))
    path.write_bytes(header + struct.pack(f"<{len(data)}{encoding}", *data))


def run(command, root, expected):
    start = perf_counter()
    process = subprocess.run(
        command, cwd=root, capture_output=True, text=True, check=True, timeout=30
    )
    elapsed = perf_counter() - start
    actual = struct.unpack(f"<{ROWS}d", (root / "out.atn").read_bytes()[128:])
    if actual != expected or process.stdout.strip() != "98304 0":
        raise AssertionError("Float64 output or reported workspace differs")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    command = ["prlimit", "--as=134217728:134217728", "--", binary, "case.arda"]
    grouped = list(range(BLOCK)) + list(range(VECTOR_LENGTH - BLOCK, VECTOR_LENGTH))
    alternating = [item for pair in zip(grouped[:BLOCK], grouped[BLOCK:]) for item in pair]
    vector = [1.0 + (i % 23) for i in range(VECTOR_LENGTH)]
    with tempfile.TemporaryDirectory(prefix="arda-review-spmv-") as tmp:
        cases = []
        for label, columns in (("grouped", grouped), ("alternating", alternating)):
            root = Path(tmp) / label
            root.mkdir()
            (root / "case.arda").write_text(SOURCE)
            write_tensor(root / "ptr.atn", list(range(ROWS + 1)), 4, "q")
            write_tensor(root / "cols.atn", columns, 4, "q")
            write_tensor(root / "weights.atn", [2.0] * ROWS, 8, "d")
            write_tensor(root / "x.atn", vector, 8, "d")
            cases.append((label, root, tuple(2.0 * vector[i] for i in columns), []))
        for index in range(6):
            order = cases if index % 2 == 0 else reversed(cases)
            for _, root, expected, samples in order:
                elapsed = run(command, root, expected)
                if index:
                    samples.append(elapsed)
        print(f"rows={ROWS} vector_length={VECTOR_LENGTH} block={BLOCK}")
        for label, root, expected, samples in cases:
            trace = root / "calls.txt"
            run(["strace", "-qq", "-yy", "-e", "trace=pread64,write",
                 "-o", trace, *command], root, expected)
            lines = trace.read_text().splitlines()
            vector_reads = [
                int(match.group(1)) for line in lines if "/x.atn>" in line
                and (match := re.search(r"\)\s+= (\d+)$", line))
            ]
            wrote = sum("write(" in line and "/out.atn.tmp." in line for line in lines)
            print(
                f"{label}: median_wall_s={median(samples):.6f}, "
                f"range=[{min(samples):.6f},{max(samples):.6f}], "
                f"vector_payload_reads={len(vector_reads) - 1}, "
                f"vector_payload_bytes={sum(vector_reads) - 128}, "
                f"positioned_reads={sum(line.startswith('pread64(') for line in lines)}, "
                f"output_writes_including_header={wrote}, accuracy=exact"
            )


if __name__ == "__main__":
    main()
