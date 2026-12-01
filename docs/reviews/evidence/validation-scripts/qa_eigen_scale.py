"""Reproduce eigen residual scale dependence using rational arithmetic."""
from argparse import ArgumentParser
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


parser = ArgumentParser(description=__doc__)
parser.add_argument('binary', type=Path)
args = parser.parse_args()
binary = args.binary.resolve(strict=True)
program = Path(__file__).resolve().parents[1] / 'reproductions' / 'qa_eigen_scale.arda'

coefficient = Fraction.from_float(1e-200)
eigenvalue = Fraction.from_float(2e-200)
for value in (1.0, 1e-200):
    vector = Fraction.from_float(value)
    lhs = coefficient * vector
    rhs = eigenvalue * vector
    residual = abs(lhs - rhs) / (abs(lhs) + abs(rhs))
    print(f'Exact normalized residual for x={value:.17g}: {residual}', flush=True)

with TemporaryDirectory(prefix='arda-review-eigen-') as scratch:
    subprocess.run([binary, '--gc-stress', program], cwd=scratch, check=True, timeout=15)
    report = Path(scratch) / 'incorrect-eigenpair.json'
    if report.exists():
        observed = json.loads(report.read_text(encoding='utf-8'))['observed']
        print('Published observation:', json.dumps(observed, sort_keys=True))
