"""Check SIGINT inside a bounded serial pointwise IR graph."""
import argparse
from pathlib import Path
import signal
import subprocess
import tempfile
from time import monotonic, sleep


PROGRAM = """
import tensor as t
import ir
def f(a,b):
    return ((a+b)*(a-b))/(b+1.0) + ((a+3.0)*(b-5.0)) + (a/b)*(a+b)
let a = t.zeros([4194317],"float64")+2.0
let b = t.zeros([4194317],"float64")+3.0
let p = ir.compile(f,[a,b],{"threads":2,"workspace_bytes":262144})
write_text("ready","1")
let result = ir.run(p)
write_text("published","1")
print(result["thread_policy"],t.sum(result["value"]))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="arda-hpc-ir-interrupt-") as directory:
        root = Path(directory)
        (root / "case.arda").write_text(PROGRAM, encoding="utf-8")
        command = [args.binary.resolve(), "--interruptible", "case.arda"]
        for attempt in range(3):
            (root / "ready").unlink(missing_ok=True)
            (root / "published").unlink(missing_ok=True)
            with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as child:
                try:
                    deadline = monotonic() + 5
                    while not (root / "ready").exists() and child.poll() is None:
                        if monotonic() > deadline:
                            raise RuntimeError("IR did not reach ready marker")
                        sleep(0.001)
                    sleep(0.003 + attempt * 0.002)
                    if child.poll() is None:
                        child.send_signal(signal.SIGINT)
                    out, error = child.communicate(timeout=5)
                finally:
                    if child.poll() is None:
                        child.kill()
            if child.returncode and "lazy execution did not complete" in error:
                assert not out and not (root / "published").exists()
                print(f"attempt={attempt + 1} rc={child.returncode} no_output_published=true")
                print(error.strip())
                return
        raise AssertionError((child.returncode, out, error))


if __name__ == "__main__":
    main()
