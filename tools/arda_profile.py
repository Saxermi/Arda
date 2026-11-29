"""Process measurements, repeatable CLI benchmarks, and plan inspection."""
import json
import os
from pathlib import Path
import platform
import shlex
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from arda_project import atomically, read


def measure(binary, source, packages, flags, *, quiet=False, timeout=None):
    with tempfile.TemporaryFile() as result:
        command = [binary, f"--profile-fd={result.fileno()}", *flags]
        if packages:
            command.append(f"--package-root={packages}")
        descriptors = {result.fileno()}
        # PMI-1 launchers can supply an inherited control pipe instead of a socket URI.
        launcher_fd = os.environ.get("PMI_FD", "")
        if launcher_fd.isascii() and launcher_fd.isdecimal() and len(launcher_fd) <= 10:
            fd = int(launcher_fd)
            if 3 <= fd <= 2**31 - 1:
                try:
                    os.fstat(fd)
                except OSError:
                    pass
                else:
                    descriptors.add(fd)
        start = perf_counter()
        proc = subprocess.run([*command, "--", str(source)], pass_fds=tuple(descriptors),
                              stdout=subprocess.DEVNULL if quiet else None, timeout=timeout)
        launch_wall = perf_counter() - start
        result.seek(0)
        data = result.read(65537)
    if not data:
        raise ValueError(f"runtime produced no profile (exit status {proc.returncode})")
    report = json.loads(data)
    report["process_wall_seconds"] = launch_wall
    return report, proc.returncode


def publish(report, output, *, stdout=False, protected=()):
    if output:
        path = Path(output).resolve()
        if path in protected:
            raise ValueError("report output would replace a source or project control file")
        data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        atomically(path, lambda file: file.write(data))
    if stdout:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))


def benchmark(binary, source, packages, flags, runs, warmups, timeout):
    samples = []
    for index in range(warmups + runs):
        sample, status = measure(binary, source, packages, flags, quiet=True, timeout=timeout)
        if status:
            raise ValueError(f"benchmark trial {index + 1} failed ({sample['error_code'] or status})")
        if index >= warmups:
            samples.append(sample)
    summary = {}
    for field in ("wall_seconds", "process_wall_seconds", "user_cpu_seconds",
                  "system_cpu_seconds", "peak_rss_bytes", "peak_tensor_budgeted_bytes"):
        values = [sample[field] for sample in samples]
        if all(value is not None for value in values):
            summary[field] = {"min": min(values), "median": median(values), "max": max(values)}
    flags_path = Path(binary).with_name("flags.txt")
    try:
        build = read(flags_path, 16384).decode("utf-8").splitlines()
    except (OSError, ValueError):
        build = None
    return {"schema": 1, "kind": "arda_benchmark", "arda_version": samples[0]["arda_version"],
            "platform": {"os": platform.system(), "release": platform.release(),
                         "machine": platform.machine()},
            "build": build, "source": str(source), "runs": runs, "warmups": warmups,
            "runtime_flags": flags, "summary": summary, "samples": samples}


def explain_plan(path, dot):
    report = json.loads(read(path, 1024 * 1024))
    if not isinstance(report, dict) or report.get("kind") != "arda_compute_plan" or report.get("schema") != 1:
        raise ValueError("expected an Arda compute plan exported by compute.export_plan")
    if not dot:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return
    nodes = report.get("graph")
    if not isinstance(nodes, list) or not 0 < len(nodes) <= 128:
        raise ValueError("the plan has no supported operation graph")
    lines = ["digraph arda {"]
    for index, node in enumerate(nodes):
        if (not isinstance(node, dict) or node.get("id") != index or
                not isinstance(node.get("operation"), str) or not isinstance(node.get("inputs"), list)):
            raise ValueError("invalid graph node")
        lines.append(f'  n{index} [label={json.dumps(node["operation"], ensure_ascii=False)}];')
        for operand in node["inputs"]:
            if type(operand) is not int or not 0 <= operand < index:
                raise ValueError("invalid graph edge")
            lines.append(f"  n{operand} -> n{index};")
    print("\n".join([*lines, "}"]))


def slurm_script(binary, source, tasks, nodes, cpus, minutes):
    executable = shlex.join([binary, "profile"])
    program = shlex.quote(str(source))
    return (f"#!/bin/sh\n#SBATCH --nodes={nodes}\n#SBATCH --ntasks={tasks}\n"
            f"#SBATCH --cpus-per-task={cpus}\n#SBATCH --time={minutes}\n"
            'set -eu\nmkdir -p "arda-profiles-${SLURM_JOB_ID:?}"\n'
            "srun sh -c " + shlex.quote(
                f'{executable} --output "arda-profiles-${{SLURM_JOB_ID}}/rank-${{SLURM_PROCID}}.json" '
                f"{program}") + "\n")


def diagnostics(report):
    print(f"profile: wall_seconds={report['wall_seconds']:.9f}", file=sys.stderr)
    for key in ("user_cpu_seconds", "system_cpu_seconds", "peak_rss_bytes",
                "peak_tensor_budgeted_bytes", "io", "gc", "mpi", "numa_resident_mapping_pages"):
        print(f"  {key}={json.dumps(report[key], ensure_ascii=False)}", file=sys.stderr)
