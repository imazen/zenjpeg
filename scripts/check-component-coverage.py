#!/usr/bin/env python3
"""Require 100% LCOV line coverage of changed executable Rust production lines.

No exclusions for error paths, closing lines, or allocation propagation. This is
line coverage, not branch coverage. BASE must be the intended PR base commit.
"""
import argparse
from collections import Counter
from pathlib import Path

from coverage_source import changed_lines, check_source_paths, load_sources, log_excluded

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('base')
parser.add_argument('lcov', type=Path)
args = parser.parse_args()
root = Path.cwd().resolve()
src_root = root / 'zenjpeg' / 'src'
hits = {}
file = None
for line in args.lcov.read_text().splitlines():
    if line.startswith('SF:'):
        file = Path(line[3:]).resolve()
        hits.setdefault(file, {})
    elif line.startswith('DA:'):
        number, count, *_ = line[3:].split(',')
        number = int(number)
        hits[file][number] = hits[file].get(number, 0) + int(count)

instrumented = {path: [(line, None) for line in lines]
                for path, lines in hits.items() if lines and path.is_relative_to(src_root)}
if not instrumented:
    raise SystemExit('Coverage report contains no zenjpeg/src instrumentation; refusing a vacuous pass.')
check_source_paths(instrumented, src_root)

added = changed_lines(root, args.base)
sources = load_sources(added, instrumented)
excluded = Counter()
covered = total = 0
for file, numbers in sorted(added.items()):
    source = sources[file]
    measured = []
    for number in sorted(numbers & hits.get(file, {}).keys()):
        span = source.test_line(number)
        if span is None:
            measured.append(number)
        else:
            excluded[file, span] += 1
    if not measured:
        continue
    missing = [number for number in measured if hits[file][number] == 0]
    covered += len(measured) - len(missing)
    total += len(measured)
    print(f'{file.relative_to(root)}: {len(measured)-len(missing)}/{len(measured)}')
    if missing:
        print('  uncovered:', ', '.join(map(str, missing)))
log_excluded('lines', root, sources, excluded)
print(f'Changed executable lines: {covered}/{total}')
if total == 0:
    print('No changed executable lines in zenjpeg/src; changed-line gate passed.')
elif covered != total:
    raise SystemExit('100% changed-line coverage gate failed.')
