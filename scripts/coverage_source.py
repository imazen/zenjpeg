"""Rust source ownership for the LCOV and LLVM coverage gates.

A span is test-only when Rust syntax attaches a cfg that requires test.
Unrecognized syntax, production-capable cfgs and mixed spans remain measured.
"""
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
import platform
import re
import subprocess

from tree_sitter import Language, Parser
import tree_sitter_rust

RUST = Language(tree_sitter_rust.language())
TRIVIA = {"line_comment", "block_comment"}
SCOPES = {"source_file", "declaration_list", "block"}
STATEMENTS = {"expression_statement", "let_declaration", "macro_invocation"}
DECLARATIONS = {"use_declaration", "extern_crate_declaration"}
LINT_LEVELS = {b"allow", b"warn", b"deny", b"forbid", b"expect"}


def wiring(node):
    """True for items that hold no code: imports, and modules made only of them."""
    if node.type in DECLARATIONS:
        return True
    if node.type != "mod_item":
        return False
    body = node.child_by_field_name("body")
    return body is None or all(
        child.type in TRIVIA or child.type in ("attribute_item", "inner_attribute_item") or wiring(child)
        for child in body.named_children
    )
EITHER = {False, True}
HOST_ARCH = {
    "x86_64": b'"x86_64"',
    "amd64": b'"x86_64"',
    "aarch64": b'"aarch64"',
    "arm64": b'"aarch64"',
    "i686": b'"x86"',
    "i386": b'"x86"',
}.get(platform.machine().lower())


def lint_only(item):
    """True for an attribute that only sets lint levels, directly or through
    `cfg_attr`: it generates no code, so it has nothing to instrument."""
    attribute = next((node for node in item.named_children if node.type == "attribute"), None)
    if attribute is None or not attribute.named_children:
        return False
    name = attribute.named_children[0].text
    if name in LINT_LEVELS:
        return True
    tree = attribute.child_by_field_name("arguments")
    if name != b"cfg_attr" or tree is None:
        return False
    applied = arguments(tree)[1:]
    return bool(applied) and all(
        len(group) == 2 and group[0].text in LINT_LEVELS and group[1].type == "token_tree"
        for group in applied
    )


def arguments(tree):
    """Split the immediate arguments of a parsed parenthesized token tree."""
    if tree.children[0].type != "(" or tree.children[-1].type != ")":
        return []
    groups = [[]]
    for child in tree.children[1:-1]:
        if child.type in TRIVIA:
            continue
        if child.type == ",":
            groups.append([])
        else:
            groups[-1].append(child)
    if not groups[-1]:
        groups.pop()
    return groups


def cfg_values(tokens, test):
    """Conservatively evaluate a cfg with all other predicates unknown."""
    if len(tokens) == 1 and tokens[0].text == b"test":
        return {test}
    if len(tokens) != 2 or tokens[1].type != "token_tree":
        return EITHER

    operator = tokens[0].text
    if not tokens[1].text.startswith(b"("):
        return EITHER
    children = [cfg_values(group, test) for group in arguments(tokens[1])]
    if operator == b"all":
        possible = set()
        if all(True in child for child in children):
            possible.add(True)
        if any(False in child for child in children):
            possible.add(False)
        return possible
    if operator == b"any":
        possible = set()
        if all(False in child for child in children):
            possible.add(False)
        if any(True in child for child in children):
            possible.add(True)
        return possible
    if operator == b"not" and len(children) == 1:
        return {not value for value in children[0]}
    return EITHER


def requires_test(item):
    attribute = next((node for node in item.named_children if node.type == "attribute"), None)
    if attribute is None or attribute.named_children[0].text != b"cfg":
        return False
    tree = attribute.child_by_field_name("arguments")
    if tree is None:
        return False
    predicates = arguments(tree)
    if len(predicates) != 1 or not predicates[0]:
        return False
    return cfg_values(predicates[0], False) == {False} and True in cfg_values(predicates[0], True)


def cfg_host_arch_values(tokens):
    """Evaluate cfg predicates with host target_arch known and everything else unknown."""
    if (
        HOST_ARCH is not None
        and len(tokens) == 3
        and tokens[0].text == b"target_arch"
        and tokens[1].text == b"="
    ):
        return {tokens[2].text == HOST_ARCH}
    if len(tokens) != 2 or tokens[1].type != "token_tree":
        return EITHER
    operator = tokens[0].text
    if not tokens[1].text.startswith(b"("):
        return EITHER
    children = [cfg_host_arch_values(group) for group in arguments(tokens[1])]
    if operator == b"all":
        possible = set()
        if all(True in child for child in children):
            possible.add(True)
        if any(False in child for child in children):
            possible.add(False)
        return possible
    if operator == b"any":
        possible = set()
        if all(False in child for child in children):
            possible.add(False)
        if any(True in child for child in children):
            possible.add(True)
        return possible
    if operator == b"not" and len(children) == 1:
        return {not value for value in children[0]}
    return EITHER


def uncompiled_for_host_arch(item):
    attribute = next((node for node in item.named_children if node.type == "attribute"), None)
    if attribute is None or attribute.named_children[0].text != b"cfg":
        return False
    tree = attribute.child_by_field_name("arguments")
    if tree is None:
        return False
    predicates = arguments(tree)
    if len(predicates) != 1 or not predicates[0]:
        return False
    return cfg_host_arch_values(predicates[0]) == {False}


def excluded_spans(node, predicate):
    """Yield outermost proved spans. Macro token trees are opaque Rust syntax."""
    if node.type in {"macro_invocation", "macro_definition", "token_tree"}:
        return
    if node.is_error or node.is_missing or any(child.is_error or child.is_missing
                                               for child in node.children):
        return
    if node.type not in SCOPES:
        for child in node.named_children:
            yield from excluded_spans(child, predicate)
        return

    # Inner cfg on a crate or an inline module applies to the whole body.
    if node.type == "source_file" or (
        node.type == "declaration_list" and node.parent.type == "mod_item"
    ):
        if not node.has_error and any(child.type == "inner_attribute_item" and predicate(child)
                                      for child in node.named_children):
            yield node.start_byte, node.end_byte
            return

    attributes = []
    for child in node.named_children:
        if child.type in TRIVIA:
            continue
        if child.type == "attribute_item":
            attributes.append(child)
            continue
        owned = child.type.endswith("_item") or child.type in STATEMENTS
        if owned and not child.has_error and any(predicate(attr) for attr in attributes):
            yield attributes[0].start_byte, child.end_byte
        else:
            yield from excluded_spans(child, predicate)
        attributes.clear()


def test_spans(node):
    return excluded_spans(node, requires_test)


def declared_test_only(path, depth=0):
    """Whether an out-of-line module file is declared `#[cfg(test)] mod name;`.

    Only an attribute on a body-less declaration at the top level of the
    parent file counts; anything else (a `#[path]` module, a declaration
    inside an inline module, an unparsed parent) keeps the file production.
    """
    if depth > 16 or path.name in ("lib.rs", "main.rs"):
        return False
    if path.name == "mod.rs":
        name, directory = path.parent.name, path.parent.parent
    else:
        name, directory = path.stem, path.parent
    parent = next((candidate for candidate in
                   (directory / "mod.rs", directory.with_suffix(".rs"), directory / "lib.rs")
                   if candidate.is_file()), None)
    if parent is None:
        return False
    root = Parser(RUST).parse(parent.read_bytes()).root_node
    if root.has_error:
        return False
    declared = False
    for item in root.named_children:
        if (item.type != "mod_item" or item.child_by_field_name("body") is not None
                or item.child_by_field_name("name").text != name.encode()):
            continue
        declared = True
        attribute = item.prev_named_sibling
        while attribute is not None and attribute.type in TRIVIA | {"attribute_item"}:
            if attribute.type == "attribute_item" and requires_test(attribute):
                return True
            attribute = attribute.prev_named_sibling
    if not declared:
        return False
    # A test-only parent makes every module it declares test-only.
    return any(child.type == "inner_attribute_item" and requires_test(child)
               for child in root.named_children) or declared_test_only(parent, depth + 1)


def function_segments(syntax):
    """Partition nested Rust function bodies by the innermost owner."""
    boundaries = []
    pending = [syntax]
    while pending:
        node = pending.pop()
        if node.type == "function_item" and node.child_by_field_name("body") is not None:
            boundaries.append((node.start_byte, True, node))
            boundaries.append((node.end_byte, False, node))
        pending.extend(node.named_children)

    active = []
    previous = 0
    for offset, entering, node in sorted(boundaries,
                                         key=lambda b: (b[0], b[1], -b[2].start_byte)):
        if previous < offset and active:
            yield previous, offset, active[-1]
        if entering:
            active.append(node)
        else:
            owner = active.pop() if active else None
            if owner != node:
                raise ValueError("Rust function ownership ranges are not properly nested")
        previous = offset


class Source:
    def __init__(self, path):
        self.path = path
        self.lines = path.read_bytes().split(b"\n")
        self.offsets = list(accumulate((len(line) + 1 for line in self.lines), initial=0))
        self.syntax = Parser(RUST).parse(b"\n".join(self.lines)).root_node
        self.spans = ([(0, self.offsets[-1])] if declared_test_only(path)
                      else list(test_spans(self.syntax)))
        self.starts = [start for start, _ in self.spans]
        self.arch_spans = list(excluded_spans(self.syntax, uncompiled_for_host_arch))
        self.arch_starts = [start for start, _ in self.arch_spans]

    def offset(self, line, column):
        if not 1 <= line <= len(self.lines) or not 1 <= column <= len(self.lines[line - 1]) + 1:
            raise ValueError(f"{self.path}:{line}:{column} is outside the coverage source")
        return self.offsets[line - 1] + column - 1

    def span(self, start, end):
        index = bisect_right(self.starts, start) - 1
        if index >= 0 and start < self.spans[index][1] and end <= self.spans[index][1]:
            return self.spans[index]
        return None

    def line_extent(self, line):
        start = self.offset(line, 1)
        contents = self.lines[line - 1]
        leading = len(contents) - len(contents.lstrip())
        if leading == len(contents):
            return start, start + len(contents)
        return start + leading, start + len(contents.rstrip())

    def test_line(self, line):
        return self.span(*self.line_extent(line))

    def test_branch(self, line, column, end_line, end_column):
        start = self.offset(line, column)
        end = self.offset(end_line, end_column)
        if end <= start:
            raise ValueError(f"{self.path}:{line}:{column} has an invalid branch span")
        return self.span(start, end)

    def location(self, offset):
        index = bisect_right(self.offsets, offset) - 1
        return f"{index + 1}:{offset - self.offsets[index] + 1}"

    def uncompiled_arch_line(self, line):
        start, end = self.line_extent(line)
        index = bisect_right(self.arch_starts, start) - 1
        if index >= 0 and start < self.arch_spans[index][1] and end <= self.arch_spans[index][1]:
            return self.arch_spans[index]
        return None

    def production_lines(self, lines):
        for line in lines:
            if (
                not self.lines[line - 1].strip()
                or self.test_line(line)
                or self.uncompiled_arch_line(line)
            ):
                continue
            start, end = self.line_extent(line)
            # A trailing comment does not change what the line holds.
            tail = self.syntax.named_descendant_for_byte_range(end - 1, end)
            if tail is not None and tail.type in TRIVIA and start < tail.start_byte:
                base = self.offsets[line - 1]
                end = base + len(self.lines[line - 1][:tail.start_byte - base].rstrip())
            node = self.syntax.named_descendant_for_byte_range(start, end)
            # A source with only comments or import/module wiring may have no
            # coverage mapping at all. This does not remove any LLVM counters.
            while node is not None:
                declaration = wiring(node) or (
                    node.type == "attribute_item" and not node.has_error and lint_only(node)
                )
                if not declaration and node.type == "attribute_item":
                    sib = node.next_named_sibling
                    while sib is not None and sib.type in (TRIVIA | {"attribute_item"}):
                        sib = sib.next_named_sibling
                    if sib is not None and not sib.has_error:
                        declaration = wiring(sib)
                if not node.has_error and (declaration or node.type in TRIVIA):
                    break
                node = node.parent
            else:
                yield line

    def require_body_mappings(self, lines, entries):
        """Require each changed function to have evidence it uniquely owns."""
        segments = list(function_segments(self.syntax))
        segment_ends = [end for _, end, _ in segments]
        test_ends = [end for _, end in self.spans]

        def owners(start, end):
            i = bisect_right(segment_ends, start)
            found = set()
            while i < len(segments) and segments[i][0] < end:
                first, last, node = segments[i]
                if self.span(max(first, start), min(last, end)) is None:
                    found.add(node)
                i += 1
            return found

        needed = set()
        for line in lines:
            needed.update(owners(*self.line_extent(line)))
        seen = set()
        has_production_mapping = False
        for line, column in entries:
            if column is None:
                start, end = self.line_extent(line)
                # A DA counter cannot identify the responsible column of a
                # mixed test or multi-function line. Keep measuring the line,
                # but require another anchor to establish body instrumentation.
                i = bisect_right(test_ends, start)
                if i < len(self.spans) and self.spans[i][0] < end:
                    continue
            else:
                start = self.offset(line, column)
                end = start + 1
                if self.span(start, end) is not None:
                    continue
            has_production_mapping = True
            mapped_owners = owners(start, end)
            if len(mapped_owners) == 1:
                seen.update(mapped_owners)
        if lines and not has_production_mapping:
            raise ValueError(f"Coverage report has no instrumentation for changed source {self.path}")
        missing = needed - seen
        if missing:
            node = min(missing, key=lambda n: n.start_byte)
            name = node.child_by_field_name("name").text.decode()
            raise ValueError(f"Coverage report has no code mapping for changed body "
                             f"{self.path}:{node.start_point.row + 1} ({name})")


def changed_lines(root, base):
    diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--unified=0", "--ignore-all-space",
         base, "--", "zenjpeg/src"], text=True,
    )
    return parse_changed_lines(root, diff)


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_changed_lines(root, diff):
    added = {}
    path = None
    old_left = new_left = number = 0
    have_hunk = False
    for line in diff.split("\n"):
        if line == r"\ No newline at end of file":
            continue
        if old_left or new_left:
            tag = line[:1]
            if tag not in (" ", "-", "+"):
                raise ValueError("Git diff hunk ended before its declared line counts")
            if tag != "+":
                old_left -= 1
            if tag != "-":
                new_left -= 1
                if tag == "+":
                    if path is None:
                        raise ValueError("Cannot attribute added Rust lines to a Git path")
                    if path.suffix == ".rs":
                        added.setdefault(path, set()).add(number)
                number += 1
            if old_left < 0 or new_left < 0:
                raise ValueError("Git diff hunk exceeds its declared line counts")
            continue
        if line.startswith("diff --git "):
            path = None
            have_hunk = False
        elif not have_hunk and line.startswith("+++ b/"):
            path = (root / line[6:].rstrip("\t")).resolve()
        elif not have_hunk and line.startswith('+++ "'):
            raise ValueError(f"Cannot attribute quoted Git path: {line}")
        elif line.startswith("@@"):
            hunk = HUNK.match(line)
            if hunk is None:
                raise ValueError(f"Malformed Git diff hunk header: {line}")
            old_left = int(hunk[2] or 1)
            number = int(hunk[3])
            new_left = int(hunk[4] or 1)
            have_hunk = True
        elif have_hunk and line.startswith(("+", "-", " ")):
            raise ValueError("Git diff hunk exceeds its declared line counts")
    if old_left or new_left:
        raise ValueError("Git diff hunk ended before its declared line counts")
    return added


def load_sources(added, instrumented):
    sources = {}
    for path, lines in sorted(added.items()):
        source = Source(path)
        if source.syntax.has_error:
            print(f"Keeping coverage for unparsed Rust regions in {path}")
        for line in lines:
            source.offset(line, 1)
        entries = instrumented.get(path, ())
        production = tuple(source.production_lines(lines))
        source.require_body_mappings(production, entries)
        sources[path] = source
    return sources


def check_source_paths(paths, src_root):
    # Even a valid imported report must have local source identities for every
    # zenjpeg source file it claims to instrument.
    for path in paths:
        if path.is_relative_to(src_root) and not path.is_file():
            raise ValueError(f"Coverage source is missing: {path}")


def log_excluded(label, root, sources, excluded):
    for (path, span), count in sorted(excluded.items()):
        source = sources[path]
        start, end = map(source.location, span)
        print(f"Excluded test-only {label} {path.relative_to(root)}:{start}-{end} ({count})")
