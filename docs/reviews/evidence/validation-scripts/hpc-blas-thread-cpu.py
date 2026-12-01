"""Record live Linux CPU ticks per task during a packed CBLAS workload."""
import argparse
import os
from pathlib import Path
import subprocess
from time import sleep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("script", type=Path)
    args = parser.parse_args()
    for threads in (1, 2):
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS="1")
        with subprocess.Popen([args.binary.resolve(), args.script.resolve()], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
            peak = {}
            tasks = Path(f"/proc/{child.pid}/task")
            while child.poll() is None:
                try:
                    for task in tasks.iterdir():
                        try:
                            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
                            ticks = int(fields[11]) + int(fields[12])
                            peak[task.name] = max(peak.get(task.name, 0), ticks)
                        except (FileNotFoundError, ProcessLookupError):
                            continue
                except (FileNotFoundError, ProcessLookupError):
                    break
                sleep(0.005)
            output, error = child.communicate()
            if child.returncode:
                raise SystemExit(error)
            print(f"OPENBLAS_NUM_THREADS={threads} stdout={output.strip()!r} "
                  f"main_cpu_ticks={peak.get(str(child.pid), 0)} "
                  f"other_task_cpu_ticks={sorted(n for pid, n in peak.items() if pid != str(child.pid))}")


if __name__ == "__main__":
    main()
