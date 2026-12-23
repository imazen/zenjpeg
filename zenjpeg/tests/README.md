# Running integration tests

Most test files are modules in a suite. To run a file, pass its directory
name to `--test` and its file stem followed by `::` as the filter. For
example, run `decode_suite/deblock_paths.rs` or one exact test with

```sh
cargo test -p zenjpeg --test decode_suite deblock_paths::
cargo test -p zenjpeg --test decode_suite native_hardening::native_fixture_raster_hashes -- --exact
```

Keep the feature flags the test requires. For example, use
`cargo test -p zenjpeg --features zencodec --test zencodec_suite row_planning::`.

To find a former standalone target, run `git ls-files 'zenjpeg/tests/*/NAME.rs'`
from the repository root with its name in place of `NAME`.

Add related tests to an existing module or register a new module in
`decode_suite.rs`, `encode_suite.rs`, `lossless_suite.rs`, `metadata_suite.rs`
or `zencodec_suite.rs`. Each top-level Rust test file adds another executable
to link and store per build configuration. Keep a separate target when a
test needs process isolation, a custom allocator, distinct build settings
or a dedicated runner.
