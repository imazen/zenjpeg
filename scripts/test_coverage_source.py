"""Adversarial source-ownership and end-to-end gate controls."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from coverage_source import Source, parse_changed_lines

SCRIPTS = Path(__file__).resolve().parent


class CoverageSourceTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.path = self.root / "zenjpeg/src/codec.rs"
        self.path.parent.mkdir(parents=True)

    def put_source(self, source):
        self.path.write_text(source)
        return Source(self.path)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def base(self):
        self.git("init", "-q")
        self.git("-c", "user.name=Lilith River", "-c", "user.email=lilith@imazen.io",
                 "commit", "--allow-empty", "-qm", "Fixture base")
        # git diff reads tracked sources, including an intent-to-add file.
        self.git("add", "-N", ".")

    def gate(self, script, report, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / script), "HEAD", str(report), *args],
            cwd=self.root, capture_output=True, text=True,
        )

    def write_lcov(self, counters):
        report = self.root / "coverage.info"
        report.write_text("".join(
            f"SF:{path}\n" + "".join(f"DA:{line},{count}\n" for line, count in lines.items())
            + "end_of_record\n" for path, lines in counters.items()
        ))
        return report

    def write_branches(self, functions, lines):
        report = self.root / "branches.json"
        points = [(line, 1) if isinstance(line, int) else line for line in lines]
        files = [{"filename": str(self.path),
                  "segments": [[line, column, 0, True, True, False] for line, column in points]}]
        report.write_text(json.dumps({"data": [{"files": files, "functions": functions}]}))
        return report

    def instantiation(self, name, branches, regions=()):
        return {"name": name, "filenames": [str(self.path)], "branches": branches,
                "regions": regions}

    def test_cfg_ancestry_and_rust_syntax(self):
        source = self.put_source('''\
#[cfg(all(feature = "parallel", any(test, not(not(test)))))]
mod same_name {
    mod nested {
        fn genuinely_test_only() {}
    }
}
#[cfg(any(test, feature = "parallel"))]
fn still_production() {}
#[cfg_attr(test, allow(dead_code))]
fn also_production() {}
#[cfg(all(test, not(test)))]
fn impossible_cfg_does_not_prove_ownership() {}
mod guarded {
    #![cfg(test)]
    fn inner_guard() {}
}
fn mixed() {
    let raw = r#"
#[cfg(test)] fn inside_a_string() {}
"#;
    macro_rules! opaque {
        (#[cfg(test)] fn fake() {}) => { panic!() };
    }
    /* #[cfg(test)] */ fn inside_a_comment() {}
    #[cfg(test)]
    assert!(raw.is_empty());
    #[cfg(test)] assert!(true); panic!();
    let production = Vec::<u8>::new().try_reserve_exact(42);
}
''')
        self.assertFalse(source.syntax.has_error)
        for line in (1, 4, 6, 14, 15, 25, 26):
            self.assertIsNotNone(source.test_line(line), line)
        for line in (7, 8, 10, 12, 13, 19, 22, 24, 27, 28, 29):
            self.assertIsNone(source.test_line(line), line)
        same_line = source.lines[26]
        start = same_line.index(b"true") + 1
        end = start + len(b"true")
        self.assertIsNotNone(source.test_branch(27, start, 27, end))
        self.assertIsNone(source.test_branch(27, start, 27, len(same_line) + 1))

    def test_line_gate_retains_production_allocations_closing_lines_and_same_name(self):
        self.put_source('''\
#[cfg(test)]
mod same_name {
    fn test_assert() { panic!(); }
}
fn reserve() {
    let _ = Vec::<u8>::new().try_reserve_exact(5).map_err(|_| panic!());
}
''')
        other = self.path.with_name("other.rs")
        other.write_text("mod same_name { fn produced() { panic!(); } }\n")
        self.base()
        report = self.write_lcov({self.path: {3: 0, 6: 0, 7: 0}, other: {1: 0}})
        result = self.gate("check-component-coverage.py", report)
        self.assertEqual(result.returncode, 1)
        self.assertIn("uncovered: 6, 7", result.stdout)
        self.assertIn("other.rs: 0/1", result.stdout)
        self.assertIn("Changed executable lines: 0/3", result.stdout)
        self.assertIn("Excluded test-only lines zenjpeg/src/codec.rs:1:1-4:2 (1)", result.stdout)

    def test_branch_gate_pools_generic_instances_and_keeps_mixed_expansion(self):
        self.put_source('''\
fn generic() { if one() { } }
fn other() { if two() { } }
#[cfg(all(feature = "parallel", test))]
mod same_name {
    fn witness() { if three() { } }
    fn mixed() { if four() { } }
}
''')
        other = self.path.with_name("other.rs")
        other.write_text("mod same_name { fn other() { if two() { } } }\n")
        self.base()
        functions = [
            self.instantiation("codec::generic", [[1, 19, 1, 24, 0, 6, 0, 0, 4]]),
            self.instantiation("codec::generic::<same_name::closure>", [[1, 19, 1, 24, 3, 0, 0, 0, 4]]),
            {"name": "other::same_name::other", "filenames": [str(other)],
             "branches": [[1, 33, 1, 38, 3, 0, 0, 0, 4]],
             "regions": [[1, 17, 1, 44, 3, 0, 0, 0]]},
            self.instantiation("codec::same_name::witness", [[5, 23, 5, 30, 5, 0, 0, 0, 4]]),
            self.instantiation("codec::same_name::mixed", [[6, 21, 6, 27, 4, 0, 0, 0, 4]]),
            self.instantiation("codec::expansion", [[6, 21, 6, 27, 0, 2, 0, 0, 4]],
                               regions=[[6, 21, 6, 27, 2, 0, 0, 1]]),
        ]
        report = self.write_branches(functions, [1, 2, 5, 6])
        result = self.gate("check-native-branches.py", report, "--require-complete")
        self.assertEqual(result.returncode, 1)
        self.assertIn("other.rs:1:33: true=3 false=0", result.stdout)
        self.assertIn("Excluded test-only outcomes zenjpeg/src/codec.rs:3:1-7:2 (2)", result.stdout)
        self.assertIn("Changed branch outcomes: 5/6", result.stdout)

    def test_missing_or_mismatched_production_source_is_a_failure(self):
        self.put_source("fn production() {}\n#[cfg(test)]\nfn test_only() {}\n")
        unrelated = self.path.with_name("other.rs")
        unrelated.write_text("fn other() {}\n")
        self.base()
        lcov = self.write_lcov({self.path: {3: 1}, unrelated: {1: 1}})
        result = self.gate("check-component-coverage.py", lcov)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no instrumentation for changed source", result.stderr)
        lcov = self.write_lcov({self.path: {999: 1}, unrelated: {1: 1}})
        result = self.gate("check-component-coverage.py", lcov)
        self.assertEqual(result.returncode, 1)
        self.assertIn("outside the coverage source", result.stderr)
        branches = self.write_branches([
            self.instantiation("test_only", [[3, 1, 3, 2, 1, 0, 0, 0, 4]])
        ], [3])
        result = self.gate("check-native-branches.py", branches, "--require-complete")
        self.assertEqual(result.returncode, 1)
        self.assertIn("no instrumentation for changed source", result.stderr)

    def test_proven_test_only_delta_may_have_no_production_obligations(self):
        self.put_source("#[cfg(test)]\nmod tests { fn probe() { if x() { } } }\n")
        self.path.with_name("reexports.rs").write_text("pub use x::{\n    A, B,\n};\n")
        self.base()
        lcov = self.write_lcov({self.path: {2: 0}})
        result = self.gate("check-component-coverage.py", lcov)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Changed executable lines: 0/0", result.stdout)
        branches = self.write_branches([
            self.instantiation("tests::probe", [[2, 29, 2, 32, 1, 0, 0, 0, 4]])
        ], [2])
        result = self.gate("check-native-branches.py", branches, "--require-complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Changed branch outcomes: 0/0", result.stdout)

    def test_out_of_line_module_inherits_its_declaration_cfg(self):
        strip = self.root / "zenjpeg/src/strip"
        (strip / "padding_tests").mkdir(parents=True)
        (strip / "inventory").mkdir()
        (strip / "mod.rs").write_text(
            "mod convert;\n#[cfg(test)]\n// Witnesses.\nmod padding_tests;\n"
            "#[cfg(not(test))]\nmod release;\nmod inventory;\n")
        (strip / "inventory.rs").write_text("#[cfg(test)]\nmod tests;\n")
        (strip / "padding_tests.rs").write_text("mod deep;\n")
        body = "fn helper() {\n    let x = 1;\n}\n"
        expected = {
            "padding_tests.rs": True,
            "padding_tests/deep.rs": True,
            "inventory/tests.rs": True,
            "convert.rs": False,
            "release.rs": False,
            "stray.rs": False,
        }
        for name, test_only in expected.items():
            path = strip / name
            if name != "padding_tests.rs":
                path.write_text(body)
            self.assertEqual(Source(path).test_line(1) is not None, test_only, name)

    def test_wiring_lines_with_trailing_comments_have_no_obligations(self):
        # A re-export's attributes may carry a trailing comment; the line is
        # still wiring, and a file of nothing else has no instrumentation.
        self.put_source(
            "#[cfg(feature = \"x\")]\n"
            "#[allow(unused_imports)] // re-export\n"
            "pub use y::{A, B}; // also wiring\n"
            "mod z; /* declared */\n")
        source = Source(self.path)
        self.assertEqual(list(source.production_lines([1, 2, 3, 4])), [])
        source.require_body_mappings([], ())
        # A trailing comment does not hide an executable line.
        source = self.put_source("fn f() {\n    g(); // call\n}\n")
        self.assertEqual(list(source.production_lines([2])), [2])

    def test_lint_attributes_have_no_obligations(self):
        # Lint levels, also under cfg_attr, generate no code: a file of
        # declarations whose only change is one has no instrumentation.
        source = self.put_source(
            "#[cfg_attr(not(feature = \"x\"), allow(dead_code))]\n"
            "#[allow(dead_code)] // kept\n"
            "#[cfg_attr(test, expect(unused), warn(missing_docs))]\n"
            "#[derive(Debug)]\n"
            "#[cfg_attr(feature = \"x\", derive(Clone))]\n"
            "#[cfg_attr(feature = \"x\", allow(dead_code), inline)]\n"
            "pub struct S {\n"
            "    pub a: u8,\n"
            "}\n")
        self.assertEqual(list(source.production_lines(range(1, 7))), [4, 5, 6])
        source.require_body_mappings([], ())

    def test_unmapped_function_fails_even_with_other_coverage_in_the_same_file(self):
        original = "fn existing() {\n    if a() {}\n}\n"
        self.put_source(original)
        self.base()
        self.git("add", ".")
        self.git("-c", "user.name=Lilith River", "-c", "user.email=lilith@imazen.io",
                 "commit", "-qm", "Mapped baseline function")
        existing = self.instantiation("existing", [[2, 8, 2, 11, 1, 1, 0, 0, 4]])
        for mapped_change in (False, True):
            with self.subTest(mapped_change=mapped_change):
                source = original + "pub fn missing() { if b() {} }\n"
                if mapped_change:
                    source += "pub fn mapped() { if c() {} }\n"
                self.put_source(source)
                counts = {2: 1, 5: 1} if mapped_change else {2: 1}
                functions = [existing]
                if mapped_change:
                    functions.append(self.instantiation(
                        "mapped", [[5, 22, 5, 25, 1, 1, 0, 0, 4]]
                    ))
                reports = (
                    ("check-component-coverage.py", self.write_lcov({self.path: counts}), ()),
                    ("check-native-branches.py", self.write_branches(functions, counts),
                     ("--require-complete",)),
                )
                for script, report, flags in reports:
                    result = self.gate(script, report, *flags)
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn("no code mapping for changed body", result.stderr)
                    self.assertIn("codec.rs:4 (missing)", result.stderr)

        self.put_source(original + "pub fn branch_free() { consume_value(); }\n")
        lines = self.gate("check-component-coverage.py", self.write_lcov({self.path: {2: 1, 4: 1}}))
        self.assertEqual(lines.returncode, 0, lines.stderr)
        branches = self.gate("check-native-branches.py", self.write_branches([existing], [2, 4]),
                             "--require-complete")
        self.assertEqual(branches.returncode, 0, branches.stderr)
        self.assertIn("Changed branch outcomes: 0/0", branches.stdout)

    def test_plus_prefixed_raw_string_payload_preserves_following_coordinates(self):
        self.put_source('const LABEL: &str = r#"first\n++payload\n"#;\n'
                        'pub fn uncovered() { if t() {} }\n')
        self.base()
        lines = self.gate("check-component-coverage.py", self.write_lcov({self.path: {4: 0}}))
        self.assertEqual(lines.returncode, 1)
        self.assertIn("uncovered: 4", lines.stdout)
        branch = self.instantiation("uncovered", [[4, 25, 4, 28, 0, 0, 0, 0, 4]])
        branches = self.gate("check-native-branches.py", self.write_branches([branch], [4]),
                             "--require-complete")
        self.assertEqual(branches.returncode, 1)
        self.assertIn("codec.rs:4:25: true=0 false=0", branches.stdout)

    def test_nested_anchors_prove_only_their_own_body(self):
        self.put_source("fn existing() {\n    if a() {}\n}\n")
        self.base()
        existing = self.instantiation("existing", [[2, 8, 2, 11, 1, 1, 0, 0, 4]])
        prefix = "fn existing() {\n    if a() {}\n}\nfn outer() {\n"
        for attribute in ("", "    #[cfg(test)]\n"):
            with self.subTest(attribute=attribute):
                self.put_source(prefix + attribute + "    fn nested() { use_value(); }\n"
                                "    if other_value() {}\n}\n")
                helper = 5 + bool(attribute)
                for include_outer in (False, True):
                    da = {2: 1, helper: 1}
                    anchors = [(2, 5), (helper, 5)]
                    if include_outer:
                        da[helper + 1] = 1
                        anchors.append((helper + 1, 5))
                    reports = (
                        ("check-component-coverage.py", self.write_lcov({self.path: da}), ()),
                        ("check-native-branches.py", self.write_branches([existing], anchors),
                         ("--require-complete",)),
                    )
                    for script, report, flags in reports:
                        result = self.gate(script, report, *flags)
                        if include_outer:
                            self.assertEqual(result.returncode, 0, result.stderr)
                        else:
                            self.assertEqual(result.returncode, 1, result.stdout)
                            self.assertIn("codec.rs:4 (outer)", result.stderr)

        with self.subTest("outer-only edit after a test helper"):
            original = (prefix + "    #[cfg(test)]\n    fn nested() {\n"
                        "        use_value();\n    }\n    use_value();\n}\n")
            self.put_source(original)
            self.git("add", ".")
            self.git("-c", "user.name=Lilith River", "-c", "user.email=lilith@imazen.io",
                     "commit", "-qm", "Nested ownership baseline")
            self.put_source(original.replace("    use_value();\n}", "    if other_value() {}\n}"))
            lcov = self.gate("check-component-coverage.py",
                             self.write_lcov({self.path: {2: 1, 7: 1}}))
            branches = self.gate("check-native-branches.py",
                                 self.write_branches([existing], [(2, 5), (7, 9)]),
                                 "--require-complete")
            for result in (lcov, branches):
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("codec.rs:4 (outer)", result.stderr)

    def test_lcov_shared_line_cannot_prove_two_functions(self):
        text = "fn first() { if a() {} } fn second() { use_value(); }\n"
        self.put_source(text)
        self.base()
        lcov = self.gate("check-component-coverage.py", self.write_lcov({self.path: {1: 1}}))
        self.assertEqual(lcov.returncode, 1, lcov.stdout)
        self.assertIn("no code mapping for changed body", lcov.stderr)
        first = self.instantiation("first", [[1, 17, 1, 20, 1, 1, 0, 0, 4]])
        branch = self.gate("check-native-branches.py", self.write_branches([first], [(1, 1)]),
                           "--require-complete")
        self.assertEqual(branch.returncode, 1, branch.stdout)
        self.assertIn("(second)", branch.stderr)
        anchors = [(1, 1), (1, text.index("fn second") + 1)]
        branch = self.gate("check-native-branches.py", self.write_branches([first], anchors),
                           "--require-complete")
        self.assertEqual(branch.returncode, 0, branch.stderr)
        self.assertIn("Changed branch outcomes: 2/2", branch.stdout)

    def test_diff_hunks_validate_both_sides(self):
        prefix = "diff --git a/zenjpeg/src/codec.rs b/zenjpeg/src/codec.rs\n+++ b/zenjpeg/src/codec.rs\n"
        self.assertEqual(parse_changed_lines(
            self.root, prefix + "@@ -1 +1,2 @@\n-old\n+++payload\n+new\n"
        ), {self.path: {1, 2}})
        for malformed in (
            "@@ -1 +1,2 @@\n-old\n+new\n",
            "@@ -1,2 +1 @@\n-old\n+new\n",
            "@@ -1 +1 @@\n-old\n+new\n+extra\n",
            "@@ -0,0 +1,1 @@\n-old\n+new\n",
        ):
            with self.subTest(hunk=malformed), self.assertRaisesRegex(ValueError, "line counts"):
                parse_changed_lines(self.root, prefix + malformed)


if __name__ == "__main__":
    unittest.main()
