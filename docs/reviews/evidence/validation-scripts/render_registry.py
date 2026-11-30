"""Render the human-readable findings registry from its structured source."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re


root = Path(__file__).resolve().parents[2]
source = root / 'findings.json'
output = root / 'FINDINGS_REGISTRY.md'
parser = ArgumentParser(description=__doc__)
parser.add_argument('--check', action='store_true', help='Check the committed representation without writing')
options = parser.parse_args()
registry = json.loads(source.read_text(encoding='utf-8'))
if registry['schema_version'] != 1:
    raise SystemExit('Unsupported findings schema')

findings = registry['findings']
ids = {finding['id'] for finding in findings}
if len(ids) != len(findings) or any(not re.fullmatch(r'[A-Z]+-[0-9]{4}', value) for value in ids):
    raise SystemExit('Duplicate or invalid finding identifier')

lines = [
    '# Findings registry', '',
    'Generated from [findings.json](findings.json). Record changes in the structured source.', '',
    '| Finding | Severity | Release effect | Status |', '| --- | --- | --- | --- |',
]
for finding in findings:
    ident = finding['id']
    if ident in finding['dependencies'] or not set(finding['dependencies']).issubset(ids):
        raise SystemExit(f'Invalid dependency for {ident}')
    lines.append(f"| [{ident}](#{ident.lower()}) · {finding['title']} | {finding['severity']} | "
                 f"{finding['release_blocking']} | {finding['status']} |")

for finding in findings:
    ident = finding['id']
    references = []
    for filename in finding['evidence']:
        if not (root / filename).is_file():
            raise SystemExit(f'Missing evidence file for {ident}: {filename}')
        references.append(f'[{Path(filename).stem}]({filename})')
    lines.extend([
        '', f'## {ident}', '', f"### {finding['title']}", '',
        f"{finding['category']} · {finding['severity']} severity · {finding['confidence']} confidence · "
        f"{finding['implementation_complexity']} implementation complexity.", '',
        f"**Origin** {finding['origin']}. "
        + (f"Contributors include {', '.join(finding['contributors'])}." if finding['contributors'] else ''),
        f"**First recorded** {finding['date_first_identified']}, cycle {finding['first_cycle']}, `{finding['revision']}`.",
        f"**Components** {', '.join(finding['affected_components'])}.", '',
        f"**Expected** {finding['expected']}", '',
        f"**Observed** {finding['observed']}", '',
        f"**Impact** {finding['consequences']}", '',
        f"**Evidence** {finding['evidence_classification']} " + ' · '.join(references), '',
        f"**Source locations** {', '.join(finding['source_locations'])}.", '',
        f"**Recommended work** {finding['recommendation']}", '',
        '**Alternatives** ' + ' · '.join(finding['alternatives']) + '.', '',
        f"**Trade-offs** {finding['tradeoffs']}", '',
        f"**Architecture** {finding['architecture']} **Compatibility** {finding['compatibility']} "
        f"**Migration** {finding['migration']}", '',
        f"**Proposed validation** {finding['proposed_validation']}", '',
        f"**Acceptance** {finding['acceptance_criteria']}", '',
        f"**Release effect** {finding['release_blocking']}. **Owner approval** "
        f"{'Required' if finding['owner_approval_required'] else 'Routine corrective work within contract'}. "
        f"**Status** {finding['status']}.", '',
    ])
    if finding['dependencies']:
        lines.extend(['**Related findings** ' + ', '.join(finding['dependencies']) + '.', ''])
    lines.extend(f"- Cycle {item['cycle']}, {item['date']}, `{item['revision']}`. {item['event']}"
                 for item in finding['history'])
    for key, label in [('implementation_references', 'Implementation'),
                       ('independent_verification', 'Independent verification')]:
        if finding[key]:
            lines.append(f"- {label}. " + ' · '.join(finding[key]))

rendered = '\n'.join(line.rstrip() for line in lines) + '\n'
if options.check:
    if output.read_text(encoding='utf-8') != rendered:
        raise SystemExit('FINDINGS_REGISTRY.md differs from findings.json')
else:
    output.write_text(rendered, encoding='utf-8')
