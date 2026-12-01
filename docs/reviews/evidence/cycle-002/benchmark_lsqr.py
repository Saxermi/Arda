"""Compare two exact-revision portable builds with one manufactured LSQR problem."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


PROGRAM = '''import solver as s
import numc as n
import tensor as t
let a = t.to_numc(t.mmap("a.atn"))
let b = t.to_numc(t.mmap("b.atn"))
let opts = {"tol":1e-11,"maxiter":160}
let result = s.solve("lsqr",a,b,opts)
let elapsed = monotonic()
for i in range(8):
    result = s.solve("lsqr",a,b,opts)
elapsed = monotonic()-elapsed
print(elapsed,result["converged"],result["iterations"],result["reason"],result["workspace_bytes"])
t.save("x.atn",result["solution"])
'''


def fixture_file(path, value):
    # ARDATEN1 Float64 header, dimensions at offset 32 and payload at offset 128.
    dimensions = tuple(value.shape) + (0,) * (8 - value.ndim)
    header = struct.pack('<8sBBB5x2Q8Q32x', b'ARDATEN1', 8, value.ndim, 1,
                         128, value.size * 8, *dimensions)
    path.write_bytes(header + np.asarray(value, dtype='<f8').tobytes())


def run(binary, root, cpu, matrix, rhs, exact):
    result = subprocess.run(['taskset', '-c', str(cpu), binary, 'bench.arda'], cwd=root,
                            text=True, check=True, capture_output=True, timeout=15)
    seconds, flag, iterations, reason, workspace = result.stdout.strip().split()
    x = np.fromfile(root / 'x.atn', offset=128, dtype='<f8')
    delta = rhs - matrix @ x
    error = float(np.max(np.abs(x - exact)))
    residual = float(np.linalg.norm(delta) / np.linalg.norm(rhs))
    normal = float(np.linalg.norm(matrix.T @ delta) / np.linalg.norm(matrix.T @ rhs))
    if flag not in {'nae', 'true'} or error >= 1e-8 or min(residual, normal) > 1e-11:
        raise ValueError(f'failed equal-accuracy control for {binary}: {result.stdout} {error}')
    return dict(ms=1000 * float(seconds), iterations=int(iterations), reason=reason,
                workspace_bytes=int(workspace), max_solution_error=error,
                primal_residual=residual, normal_residual=normal)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--pairs', type=int, default=12)
    args = parser.parse_args()
    builds = {k: getattr(args, k).resolve(strict=True) for k in ('baseline', 'candidate')}
    rng = np.random.default_rng(61359)
    matrix = rng.integers(-4, 5, (160, 64)).astype(float) / 8
    matrix[:64] += np.eye(64) * 2
    exact = rng.integers(-64, 65, 64).astype(float) / 16
    rhs = matrix @ exact
    samples = {label: [] for label in builds}
    with TemporaryDirectory(prefix='arda-cycle002-lsqr-') as directory:
        root = Path(directory)
        fixture_file(root / 'a.atn', matrix)
        fixture_file(root / 'b.atn', rhs)
        (root / 'bench.arda').write_text(PROGRAM, encoding='utf-8')
        for i in range(args.pairs):
            order = tuple(builds) if i % 2 == 0 else tuple(reversed(builds))
            for label in order:
                samples[label].append(run(builds[label], root, args.cpu, matrix, rhs, exact))
    medians = {label: statistics.median(sample['ms'] for sample in runs)
               for label, runs in samples.items()}
    print(json.dumps(dict(cpu=args.cpu, shape=list(matrix.shape), seed=61359, solves_per_run=8,
                          condition=float(np.linalg.cond(matrix)), tolerance=1e-11,
                          median_ms=medians, ratio=medians['candidate']/medians['baseline'],
                          samples=samples), indent=2))


if __name__ == '__main__':
    main()
