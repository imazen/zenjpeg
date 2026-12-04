#!/usr/bin/env python3
"""Report LLVM true/false branch outcomes on added Rust production lines.

BASE is the common base of the 12-bit and component support stack. No production error-path or module exclusions; cfg(test) assertions are excluded. Use --require-complete to enforce every measured outcome.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('base')
p.add_argument('report', type=Path)
p.add_argument('--require-complete', action='store_true')
p.add_argument('--whole-library', action='store_true',
               help='Measure every compiled zenjpeg/src production branch, not only added lines')
a = p.parse_args()
root = Path.cwd().resolve()
src_root = root / 'zenjpeg' / 'src'
diff = subprocess.check_output(['git', 'diff', '--no-ext-diff', '--unified=0',
                               '--ignore-all-space', a.base, '--', 'zenjpeg/src'], text=True)
added = {}
file = None
line_no = 0
for line in diff.splitlines():
    if line.startswith('+++ b/'):
        file = str((root / line[6:]).resolve())
    elif line.startswith('@@'):
        line_no = int(re.search(r'\+(\d+)', line)[1])
    elif line.startswith('+') and not line.startswith('+++'):
        added.setdefault(file, set()).add(line_no)
        line_no += 1
    elif line.startswith(' '):
        line_no += 1
if a.whole_library:
    added = {str(path.resolve()): set(range(1, len(path.read_text().splitlines()) + 1))
             for path in src_root.rglob('*.rs')}
# Unit-test assertions live in src/ too. They are not production branches;
# derive their module names from cfg(test), then demangle function identities.
# Production functions called by those tests remain fully included.
functions = [f for data in json.loads(a.report.read_text())['data'] for f in data['functions']]
names = subprocess.check_output(['rustfilt'], input='\n'.join(f['name'] for f in functions), text=True).splitlines()
test_modules = set()
for name in added:
    source = Path(name).read_text()
    test_modules.update(re.findall(r'#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+(\w+)', source))
has_src_branches = False
branches = {}
for function, identity in zip(functions, names, strict=True):
    resolved_files = [Path(p).resolve() for p in function['filenames']]
    for b in function['branches']:
        path = resolved_files[b[6]]
        if not has_src_branches and path.is_relative_to(src_root):
            has_src_branches = True
        name = str(path)
        if b[0] not in added.get(name, set()):
            continue
        if any('::' + module + '::' in identity for module in test_modules):
            continue
        key = (name, *b[:4])
        hits = branches.setdefault(key, [0, 0])
        hits[0] += b[4]
        hits[1] += b[5]
if not has_src_branches:
    raise SystemExit('Coverage report contains no zenjpeg/src branch instrumentation; refusing a vacuous pass.')
covered = total = 0
for key, hits in sorted(branches.items()):
    total += 2
    covered += sum(h > 0 for h in hits)
    if not all(hits):
        name, line, column, _, _ = key
        print(f'{Path(name).relative_to(root)}:{line}:{column}: true={hits[0]} false={hits[1]}')
scope = 'Whole-library compiled production' if a.whole_library else 'Changed'
print(f'{scope} branch outcomes: {covered}/{total}')
if total == 0:
    if a.whole_library:
        raise SystemExit('Complete branch coverage gate failed.')
    print('No changed compiled production branches in zenjpeg/src; branch gate passed.')
elif a.require_complete and covered != total:
    raise SystemExit('Complete branch coverage gate failed.')
