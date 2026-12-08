#!/usr/bin/env python3
"""Report LLVM true/false branch outcomes on added Rust production lines.

BASE is the common base of the 12-bit and component support stack. Only spans
proved test-only by Rust syntax are excluded. Use --require-complete to enforce
every measured outcome.
"""
import argparse
from collections import Counter, defaultdict
from functools import cache
import json
from pathlib import Path

from coverage_source import changed_lines, check_source_paths, load_sources, log_excluded

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('base')
p.add_argument('report', type=Path)
p.add_argument('--require-complete', action='store_true')
p.add_argument('--whole-library', action='store_true',
               help='Measure every compiled zenjpeg/src production branch, not only added lines')
a = p.parse_args()
root = Path.cwd().resolve()
src_root = root / 'zenjpeg' / 'src'
report = json.loads(a.report.read_text())['data']
resolve = cache(lambda name: Path(name).resolve())
instrumented = defaultdict(set)
for data in report:
    for file in data['files']:
        path = resolve(file['filename'])
        if path.is_relative_to(src_root) and file['segments']:
            instrumented[path].update((segment[0], segment[1]) for segment in file['segments']
                                      if segment[3] and segment[4] and not segment[5])
    # LLVM may omit a filename from the file summary while retaining its
    # function mappings. Keep those source regions and their branch records.
    for function in data['functions']:
        resolved_files = [resolve(name) for name in function['filenames']]
        for region in function['regions']:
            path = resolved_files[region[5]]
            if region[7] == 0 and path.is_relative_to(src_root):
                instrumented[path].add((region[0], region[1]))
check_source_paths(instrumented, src_root)
added = ({path: set() for path in instrumented} if a.whole_library
         else changed_lines(root, a.base))
sources = load_sources(added, instrumented)

has_src_branches = False
branches = {}
ownership = {}
for data in report:
    for function in data['functions']:
        resolved_files = [resolve(name) for name in function['filenames']]
        # Expansion mapping can associate lexical and generated coordinates.
        # Treat ambiguous expansion contexts as production-capable.
        expanded = any(region[7] == 1 for region in function['regions'])
        for branch in function['branches']:
            path = resolved_files[branch[6]]
            if not path.is_relative_to(src_root):
                continue
            has_src_branches = True
            if path not in instrumented:
                raise ValueError(f'Branch is missing source instrumentation for {path}')
            if not a.whole_library and branch[0] not in added.get(path, set()):
                continue
            location = tuple(branch[:4])
            source = sources[path]
            span = source.test_branch(*location)
            if expanded or branch[7] != 0:
                span = None
            key = (path, *location)
            hits = branches.setdefault(key, [0, 0])
            # Sum all instantiations by coordinate before classifying ownership.
            # A test closure can supply the only hit of a production outcome.
            hits[0] += branch[4]
            hits[1] += branch[5]
            if key not in ownership or span is None:
                ownership[key] = span

if not has_src_branches:
    raise SystemExit('Coverage report contains no zenjpeg/src branch instrumentation; refusing a vacuous pass.')
excluded = Counter()
covered = total = 0
for key, hits in sorted(branches.items()):
    path, line, column, _, _ = key
    span = ownership[key]
    if span is not None:
        excluded[path, span] += 2
        continue
    total += 2
    covered += sum(h > 0 for h in hits)
    if not all(hits):
        print(f'{path.relative_to(root)}:{line}:{column}: true={hits[0]} false={hits[1]}')
log_excluded('outcomes', root, sources, excluded)
scope = 'Whole-library compiled production' if a.whole_library else 'Changed'
print(f'{scope} branch outcomes: {covered}/{total}')
if total == 0:
    if a.whole_library:
        raise SystemExit('Complete branch coverage gate failed.')
    print('No changed compiled production branches in zenjpeg/src; branch gate passed.')
elif a.require_complete and covered != total:
    raise SystemExit('Complete branch coverage gate failed.')
