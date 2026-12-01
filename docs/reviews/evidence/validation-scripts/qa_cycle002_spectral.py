"""Compare corrected spectral verification and report export against exact controls."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
from math import isclose, isinf
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def run(binary, source, root):
    result = subprocess.run(
        [binary, '--gc-stress', source], cwd=root, capture_output=True, text=True,
        check=True, timeout=20,
    )
    return result.stdout.splitlines()


def valid_value(value, expected):
    return isclose(float(value), expected, rel_tol=0, abs_tol=1e-14)


def compare_verdict(residual, verdict, receipt, accepted, target):
    assert valid_value(residual, target) and valid_value(receipt, target)
    word = 'nae' if target == 0 else 'law'
    assert verdict == accepted == word


parser = ArgumentParser(description=__doc__)
parser.add_argument('binary', type=Path)
args = parser.parse_args()
binary = args.binary.resolve(strict=True)
fixtures = Path(__file__).resolve().parents[1] / 'reproductions'

scale_oracle = Fraction(1, 3)
large = 2**100
exact_eigen_apply = sum([large, 1, -large, 2])
cancel_eigen_oracle = Fraction(abs(exact_eigen_apply - 2), abs(exact_eigen_apply) + 2)
exact_svd_apply = sum(Fraction(x, 2) for x in [large, 2, -large, 0])
cancel_svd_oracle = abs(exact_svd_apply) / abs(exact_svd_apply)
assert (scale_oracle, cancel_eigen_oracle, cancel_svd_oracle) == (Fraction(1, 3), Fraction(1, 5), 1)
print(f'Exact wrong-pair residuals: scale={scale_oracle}, cancellation eigen={cancel_eigen_oracle}, '
      f'cancellation SVD={cancel_svd_oracle}')

with TemporaryDirectory(prefix='arda-review-spectral-') as tmp:
    root = Path(tmp)
    controls = Counter()
    observations = {}
    for line in run(binary, fixtures / 'qa_cycle002_spectral.arda', root):
        label, *fields = line.split()
        if label == 'export':
            path, outcome = fields
            if path.startswith('cancel-'):
                observations[path.removesuffix('.json')]['export'] = outcome
            else:
                assert outcome == ('verification' if path == 'inconclusive.json' else 'published')
            continue
        residual, verdict, receipt, accepted = fields
        if label.startswith('cancel-'):
            observations[label] = {'residual': residual, 'verified': verdict,
                                   'receipt_residual': receipt, 'receipt_verified': accepted}
        elif label.endswith('-inconclusive'):
            assert isinf(float(residual)) and verdict == accepted == 'law' and receipt == 'mun'
            controls[label] += 1
        else:
            special = {'svd-subnormal-wrong': 1, 'svd-subnormal-normwise': 0.5}
            expected = special.get(label, float(scale_oracle) if label.endswith('-wrong') else 0)
            compare_verdict(residual, verdict, receipt, accepted, expected)
            controls[label] += 1
    print('Passing controlled cases:', ', '.join(f'{key}={value}' for key, value in controls.items()))
    assert not (root / 'inconclusive.json').exists()
    for case, observation in observations.items():
        result = root / f'{case}.json'
        assert result.exists() == (observation['export'] == 'published')
        if result.exists():
            report = json.loads(result.read_text(encoding='utf-8'))['observed']
            assert report['verification_checked'] and report['verification']['verified']
            assert report['verification_source'] == 'native_receipt'
        print(case, json.dumps(observation, sort_keys=True))
    saved = root / 'incorrect-eigenpair.json'
    original_report = saved.read_bytes()
    output = run(binary, fixtures / 'qa_eigen_scale.arda', root)
    assert len(output) == 6
    for i in range(0, len(output), 2):
        unit, unit_verdict, small, small_verdict = output[i].split()
        compare_verdict(unit, unit_verdict, small, small_verdict, float(scale_oracle))
        assert output[i+1] == 'verification'
    assert saved.read_bytes() == original_report
    print('Original three-format reproduction rejected all three wrong pairs and preserved the prior report byte-for-byte.')
