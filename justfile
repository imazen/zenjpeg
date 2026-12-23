# zenjpeg development commands

# Run all 13 fuzz targets for 60 seconds each (needs nightly + cargo-fuzz).
# Keep this list in sync with zenjpeg/fuzz/Cargo.toml's [[bin]] entries —
# `cargo fuzz run` on a name with no [[bin]] fails, and the five container /
# push-decode targets were missing here until 2026-08-29.
fuzz SECONDS="60":
    cd zenjpeg && cargo +nightly fuzz run fuzz_decode -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_read_info -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_truncation -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_decode_limits -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_decode_paths -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_push_decode -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_roundtrip -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_encode -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_differential -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_container_marker -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_container_mpf -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_container_xmp -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict
    cd zenjpeg && cargo +nightly fuzz run fuzz_container_probe -- -max_total_time={{SECONDS}} -dict=fuzz/jpeg.dict

# Compile every fuzz target on stable — the same gate .github/workflows/fuzz.yml
# runs. `zenjpeg/fuzz` is its own workspace, so nothing at the repo root ever
# compiles it; this is what stops the targets bit-rotting between hand-run
# fuzzing sessions.
fuzz-check:
    cd zenjpeg/fuzz && cargo check --all-targets

# Replay the committed crash seeds in zenjpeg/fuzz/regression/ on stable.
# Neither nightly nor cargo-fuzz required.
fuzz-regression:
    cargo test -p zenjpeg --test fuzz_regression -- --nocapture

# Colour-model oracles: libjpeg-turbo (Pillow), IJG djpeg and jpegli djpegli
# decode the colour-model fixtures; each must match its documented rule and
# zenjpeg's pixels (tests/colorspace_oracles.rs), including on the fused and
# threaded paths (`parallel`). Every tool is required.
colorspace-oracles DJPEGLI="internal/jpegli-cpp/build/tools/djpegli":
    ZENJPEG_DJPEGLI="$(realpath {{DJPEGLI}})" cargo test --release -p zenjpeg --features __oracle-tests,parallel --test colorspace_oracles -- --nocapture

# Path reach for tests/colorspace_paths.rs (scripts/colorspace_mutation_reach.py):
# copies the working copy's tracked files to $MUTANT_ROOT/<UTC stamp>/tree (kept,
# so every log's line numbers stay checkable), corrupts one conversion site at a
# time and writes logs, per-site diffs and results to .../out.
# `just colorspace-mutation-reach list` lists the sites; `START END` runs a range.
colorspace-mutation-reach *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    root="${MUTANT_ROOT:-$HOME/tmp/zenjpeg-mutation}/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$root/tree/internal" "$root/out"
    if [ -d .jj ]; then jj file list; else git ls-files; fi \
        | grep -vx 'internal/jpegli-cpp' | rsync -a --files-from=- ./ "$root/tree/"
    ln -s "$(realpath internal/jpegli-cpp)" "$root/tree/internal/jpegli-cpp"
    if [ -d .jj ]; then jj log -r @ --no-graph -T 'commit_id ++ "\n"'; else git rev-parse HEAD; fi > "$root/out/SOURCE"
    echo "tree: $root/tree  results: $root/out"
    python3 scripts/colorspace_mutation_reach.py "$root/tree" "$root/out" {{ARGS}}

# Run all lib tests
test:
    cargo test -p zenjpeg --lib

# Pre-commit: fmt + clippy + test + the two fuzz gates CI runs
ci:
    cargo fmt -p zenjpeg -- --check && cargo clippy -p zenjpeg -- -D warnings && just test && just fuzz-check && just fuzz-regression

# Default test image for profiling
TEST_IMAGE := env_var_or_default("TEST_IMAGE", "~/work/codec-eval/codec-corpus/CID22/CID22-512/validation/1025469.png")

# Profile with cjpegli-compatible CLI (progressive, d1.0, 444, 50 iterations)
profile IMAGE=TEST_IMAGE:
    cargo run --release -p zenjpeg --example cjpegli_rs_profile -- {{IMAGE}} --num_reps 50

# Profile with flamegraph (progressive, d1.0, 444, 50 iterations)
flamegraph IMAGE=TEST_IMAGE:
    cargo flamegraph --release -p zenjpeg --example cjpegli_rs_profile -- {{IMAGE}} --num_reps 50
    perf report --stdio --no-children -g none --percent-limit 0.5 2>/dev/null

# Profile 4K synthetic (sequential, q90, 4:2:0, 10 iterations) - old style
profile-4k:
    cargo flamegraph --release -p zenjpeg --example flamegraph_profile -- 4k
    perf report --stdio --no-children -g none --percent-limit 0.5 2>/dev/null

# Profile 8K synthetic (sequential, q90, 4:2:0, 3 iterations) - old style
profile-8k:
    cargo flamegraph --release -p zenjpeg --example flamegraph_profile -- 8k
    perf report --stdio --no-children -g none --percent-limit 0.5 2>/dev/null

# Profile with just perf report (no flamegraph regeneration)
profile-report:
    perf report --stdio --no-children -g none --percent-limit 0.5 2>/dev/null

# Run aq_simd benchmark (wide vs archmage comparison)
bench-aq:
    cargo bench -p zenjpeg --bench aq_simd --features "archmage-simd,test-utils"

# Run C++ comparison benchmark
bench-cpp:
    cargo bench -p zenjpeg --bench cpp_comparison

# Quick parity check (10 images x 50 quality levels)
parity:
    cargo test --release -p zenjpeg --test comprehensive_cpp_comparison -- --nocapture --ignored

# Default image for visual comparisons
COMPARE_IMAGE := env_var_or_default("COMPARE_IMAGE", "~/work/codec-eval/codec-corpus/kodak/1.png")

# XYB per-channel debug (compare Rust vs C++ per-row RGB differences)
xyb-debug IMAGE=COMPARE_IMAGE:
    cargo run --release --example xyb_debug -- {{IMAGE}}

# XYB visual diff (C++ | Rust | R diff | G diff | B diff)
xyb-diff IMAGE=COMPARE_IMAGE:
    cargo run --release --example xyb_debug -- {{IMAGE}}
    @# Extract per-channel differences (amplified 10x, shown as grayscale)
    convert /tmp/xyb_debug_cpp_decoded.png /tmp/xyb_debug_rust_decoded.png \
        -compose difference -composite -channel R -separate -evaluate multiply 10 /tmp/xyb_diff_r.png
    convert /tmp/xyb_debug_cpp_decoded.png /tmp/xyb_debug_rust_decoded.png \
        -compose difference -composite -channel G -separate -evaluate multiply 10 /tmp/xyb_diff_g.png
    convert /tmp/xyb_debug_cpp_decoded.png /tmp/xyb_debug_rust_decoded.png \
        -compose difference -composite -channel B -separate -evaluate multiply 10 /tmp/xyb_diff_b.png
    montage /tmp/xyb_debug_cpp_decoded.png /tmp/xyb_debug_rust_decoded.png \
        /tmp/xyb_diff_r.png /tmp/xyb_diff_g.png /tmp/xyb_diff_b.png \
        -geometry +2+2 -tile 5x1 -font Helvetica -pointsize 12 \
        -label "C++" -label "Rust" -label "ΔR ×10" -label "ΔG ×10" -label "ΔB ×10" \
        /tmp/xyb_compare.png
    display /tmp/xyb_compare.png &

# YCbCr visual diff (C++ | Rust | R diff | G diff | B diff)
ycbcr-diff IMAGE=COMPARE_IMAGE:
    cargo run --release --example ycbcr_debug -- {{IMAGE}}
    @# Extract per-channel differences (amplified 10x, shown as grayscale)
    convert /tmp/ycbcr_debug_cpp_decoded.png /tmp/ycbcr_debug_rust_decoded.png \
        -compose difference -composite -channel R -separate -evaluate multiply 10 /tmp/ycbcr_diff_r.png
    convert /tmp/ycbcr_debug_cpp_decoded.png /tmp/ycbcr_debug_rust_decoded.png \
        -compose difference -composite -channel G -separate -evaluate multiply 10 /tmp/ycbcr_diff_g.png
    convert /tmp/ycbcr_debug_cpp_decoded.png /tmp/ycbcr_debug_rust_decoded.png \
        -compose difference -composite -channel B -separate -evaluate multiply 10 /tmp/ycbcr_diff_b.png
    montage /tmp/ycbcr_debug_cpp_decoded.png /tmp/ycbcr_debug_rust_decoded.png \
        /tmp/ycbcr_diff_r.png /tmp/ycbcr_diff_g.png /tmp/ycbcr_diff_b.png \
        -geometry +2+2 -tile 5x1 -font Helvetica -pointsize 12 \
        -label "C++" -label "Rust" -label "ΔR ×10" -label "ΔG ×10" -label "ΔB ×10" \
        /tmp/ycbcr_compare.png
    display /tmp/ycbcr_compare.png &

# XYB parity test (size and DSSIM comparison across quality levels)
xyb-parity:
    cargo run --release --example xyb_parity_test

# WASM SIMD128 benchmark
wasm-bench-simd:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --wasm simd" \
    RUSTFLAGS="-C target-feature=+simd128" \
    cargo run --release -p zenjpeg --example wasm_bench \
        --target wasm32-wasip1

# WASM scalar (no SIMD) benchmark
wasm-bench-scalar:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime" \
    cargo run --release -p zenjpeg --example wasm_bench \
        --target wasm32-wasip1

# Run both WASM benchmarks for comparison
wasm-bench:
    @echo "=== WASM SIMD128 ===" && just wasm-bench-simd
    @echo ""
    @echo "=== WASM Scalar ===" && just wasm-bench-scalar

# WASM transpose benchmark (SIMD intrinsics vs wide crate)
wasm-transpose:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --wasm simd" \
    RUSTFLAGS="-C target-feature=+simd128" \
    cargo run --release -p zenjpeg --example wasm_simd_transpose \
        --target wasm32-wasip1

# WASM DCT benchmark
wasm-dct:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --wasm simd" \
    RUSTFLAGS="-C target-feature=+simd128" \
    cargo run --release -p zenjpeg --example wasm_dct_bench \
        --target wasm32-wasip1

# SSIM2 Pareto sweep: find zenjpeg configs that beat C++ jpegli 444 per RDKnee angular bucket
ssim2-pareto *ARGS:
    cargo run --release -p zenjpeg --example ssim2_pareto_sweep -- {{ARGS}}

# Gather Huffman frequencies from codec-corpus (all modes × all qualities)
gather-huffman-freq:
    cargo run --release -p zenjpeg --example gather_corpus_frequencies

# WASM magetypes vs wide benchmark
wasm-magetypes:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --wasm simd" \
    RUSTFLAGS="-C target-feature=+simd128" \
    cargo run --release -p zenjpeg --example wasm_magetypes_bench \
        --target wasm32-wasip1

# Check all locally-resolvable feature permutations
feature-check:
    cargo test -p zenjpeg --release
    cargo test -p zenjpeg --release --features parallel
    cargo check -p zenjpeg --no-default-features --features "zencodec"
    cargo check -p zenjpeg --no-default-features --features "ultrahdr"
    cargo check -p zenjpeg --no-default-features --features "layout"
    cargo check -p zenjpeg --no-default-features --features "__boundary-rd"
    cargo check -p zenjpeg --no-default-features --features "recompress"

# Cross-compile and test via QEMU user-mode emulation.
# Strips jpegli-internals-sys (C++ FFI) from the workspace since it can't cross-compile,
# then restores Cargo.toml after the test. Uses cargo directly with qemu runners from
# ~/.cargo/config.toml (no Docker container, so sibling path deps resolve normally).

# Helper: strip C++ FFI members/deps that can't cross-compile
_strip-cpp-ffi:
    #!/usr/bin/env bash
    # From workspace Cargo.toml: remove jpegli-internals-sys and zjpeg members
    python3 -c "
    import re
    t = open('Cargo.toml').read()
    t = re.sub(r'\s*\"internal/jpegli-internals-sys\",?', '', t)
    t = re.sub(r'\s*\"zjpeg\",?', '', t)
    open('Cargo.toml', 'w').write(t)
    "
    # From zenjpeg/Cargo.toml: remove jpegli-internals-sys dep and cjpegli-ffi feature ref
    python3 -c "
    import re
    t = open('zenjpeg/Cargo.toml').read()
    t = re.sub(r'jpegli-internals-sys[^\n]*\n', '', t)
    t = re.sub(r', features = \[\"cjpegli-ffi\"\]', '', t)
    open('zenjpeg/Cargo.toml', 'w').write(t)
    "

# Test on i686 (32-bit x86) — catches pointer-width bugs, WASM-relevant
test-i686:
    #!/usr/bin/env bash
    set -euo pipefail
    cp Cargo.toml Cargo.toml.bak
    cp zenjpeg/Cargo.toml zenjpeg/Cargo.toml.bak
    trap 'mv Cargo.toml.bak Cargo.toml; mv zenjpeg/Cargo.toml.bak zenjpeg/Cargo.toml' EXIT
    just _strip-cpp-ffi
    cargo test -p zenjpeg --target i686-unknown-linux-gnu --lib --tests

# Test on aarch64 (ARM64) — catches NEON codegen, locked value divergence
test-aarch64:
    #!/usr/bin/env bash
    set -euo pipefail
    cp Cargo.toml Cargo.toml.bak
    cp zenjpeg/Cargo.toml zenjpeg/Cargo.toml.bak
    trap 'mv Cargo.toml.bak Cargo.toml; mv zenjpeg/Cargo.toml.bak zenjpeg/Cargo.toml' EXIT
    just _strip-cpp-ffi
    cargo test -p zenjpeg --target aarch64-unknown-linux-gnu --lib --tests

# Run all cross-compilation targets
test-cross:
    just test-i686
    just test-aarch64

# Reader construction must fit 1 MiB threads at the opt-level consumers'
# debug and test builds use (tests/stack_demand.rs).
stack-demand-check:
    cargo test -p zenjpeg --profile unoptimized --features zencodec,controlled-decode --test stack_demand

# Pinned rustdoc-JSON nightly for the API snapshots (keep in sync with the
# public-api job in .github/workflows/ci.yml). An unpinned tracking nightly
# churns cross-crate path rendering (e.g. the 2026-07 core::io re-homing
# turned `std::io::Write` into `core::io::write::Write`), breaking the CI
# gate with zero repo changes. Bump deliberately, regenerating in the same
# commit.
apidoc_toolchain := "nightly-2026-07-13"

# Format + regenerate the public-API surface snapshots (docs/public-api/).
# The snapshot runner lives in the workspace-excluded apidoc/ package, so it
# is never built or run by plain `cargo test` or any CI job.
fmt:
    cargo fmt --all
    ZEN_API_DOC_TOOLCHAIN={{apidoc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml

# Regenerate the public-API surface snapshots only
api-doc:
    ZEN_API_DOC_TOOLCHAIN={{apidoc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml

# Verify the committed snapshots are current
api-doc-check:
    ZEN_API_DOC=check ZEN_API_DOC_TOOLCHAIN={{apidoc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml

# Native ARM runtime-dispatch comparison; preserve full benchmark output.
arm-tiers-macos group="":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "$HOME/tmp"
    group_args=()
    if [[ -n '{{group}}' ]]; then group_args+=("--group={{group}}"); fi
    # macOS cannot enforce a P-core process boundary; this is exploratory.
    # Local path patches can require a lock refresh before this bench builds.
    CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 TMPDIR="$HOME/tmp" nice -n 19 cargo bench -p zenjpeg --features __dev --bench tier_isolation -- "${group_args[@]}" --cpu-policy=unrestricted --format=llm > "$HOME/tmp/zenjpeg-arm-tiers.log" 2>&1

# JPEG framing and validated reassembly; existing fixtures and decoder paths.
metadata-check:
    cargo test -p zenjpeg --features extended-metadata --lib container::
    cargo test -p zenjpeg --features extended-metadata --test extended_metadata --test fuzz_regression
    cargo clippy -p zenjpeg --features extended-metadata --lib --test extended_metadata --test fuzz_regression -- -D warnings

metadata-oracle:
    cargo test -p zenjpeg --features __oracle-exiftool --test extended_metadata_exiftool -- --nocapture

metadata-inventory-unit:
    cargo test -p zenjpeg --features inventory --lib codec::inventory

metadata-inventory-check:
    cargo test -p zenjpeg --features zencodec --test inventory_feature
    cargo test -p zenjpeg --features inventory --test inventory_feature
    cargo test -p zenjpeg --features inventory --test bundled inventory_
    cargo clippy -p zenjpeg --features inventory,extended-metadata --lib --test inventory_feature --test bundled -- -D warnings

metadata-fuzz-check:
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --bin fuzz_inventory --bin fuzz_container_metadata

metadata-inventory-oracle:
    INVENTORY_ORACLE_EXIFTOOL=exiftool cargo test -p zenjpeg --features inventory --test inventory_oracle -- --nocapture

# Reused PR210 filtering tests, independent of extended inspection and inventory.
metadata-filter-check:
    cargo test -p zenjpeg --no-default-features --lib container::metadata::filter::
    cargo test -p zenjpeg --features inventory --test inventory_feature
    cargo clippy -p zenjpeg --no-default-features --lib -- -D warnings

# Force a patch comparison: the local version has already been bumped to 0.9.
metadata-api-check:
    #!/usr/bin/env bash
    set -euo pipefail
    baseline=$(cargo read zenjpeg==0.8.4 --path-only)
    RUSTC_BOOTSTRAP=1 cargo rustdoc -p zenjpeg --lib --features inventory,extended-metadata,zencodec,ultrahdr -- -Zunstable-options --output-format json
    RUSTC_BOOTSTRAP=1 cargo rustdoc --locked --manifest-path "$baseline/Cargo.toml" --target-dir "$PWD/target/published-api/0.8.4" --lib --features zencodec,ultrahdr -- -Zunstable-options --output-format json
    cargo semver-checks check-release -p zenjpeg --current-rustdoc target/doc/zenjpeg.json --baseline-rustdoc target/published-api/0.8.4/doc/zenjpeg.json --release-type patch

metadata-integration-oracles:
    just metadata-oracle
    just metadata-inventory-oracle
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --doc
    just api-doc

metadata-hdr-check:
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --lib container::
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --lib codec::inventory
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --doc
    cargo clippy -p zenjpeg --features inventory,extended-metadata,ultrahdr --lib -- -D warnings
    just api-doc

metadata-hdr-feature-matrix:
    cargo clippy -p zenjpeg --lib --tests --benches --features "parallel,ultrahdr,zencodec,__test-utils" -- -D warnings
    cargo clippy -p zenjpeg --lib --tests --features "inventory,extended-metadata,ultrahdr,zencodec,__test-utils" -- -D warnings

metadata-ci-lib:
    cargo test -p zenjpeg --lib --features "parallel,ultrahdr,zencodec,__test-utils"
    cargo test -p zenjpeg --lib --features "inventory,extended-metadata,ultrahdr,zencodec,__test-utils"

# Populate corpus dependencies once before parallel metadata tests.
metadata-prefetch:
    cargo run -p zenjpeg --example metadata_corpus_prefetch

metadata-prefetch-check:
    just metadata-prefetch
    cargo test -p zenjpeg --features inventory,extended-metadata --test extended_metadata --test inventory_feature --test fuzz_regression

# Reconcile EXIF framing from the pending metadata source stack.
metadata-exif-check:
    cargo test -p zenjpeg --features zencodec --lib exif
    cargo test -p zenjpeg --features zencodec --test bundled metadata_integration
    cargo clippy -p zenjpeg --features zencodec --lib -- -D warnings

metadata-iso-check:
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --lib ultrahdr::decode
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --test bundled ultrahdr_roundtrip
    cargo test -p zenjpeg --features inventory,extended-metadata,ultrahdr --test bundled inventory_review
    cargo clippy -p zenjpeg --features inventory,extended-metadata,ultrahdr --lib -- -D warnings

metadata-rewrite-check:
    cargo test -p zenjpeg --no-default-features --features metadata-rewrite --test metadata_rewrite
    cargo clippy -p zenjpeg --no-default-features --features metadata-rewrite --lib --test metadata_rewrite -- -D warnings

metadata-rewrite-gainmap-check:
    cargo test -p zenjpeg --features metadata-rewrite,ultrahdr --test metadata_rewrite
    CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_RUNNER=env cargo test -p zenjpeg --no-default-features --features metadata-rewrite --test metadata_rewrite --target i686-unknown-linux-gnu

metadata-rewrite-oracle:
    #!/usr/bin/env bash
    set -euo pipefail
    output="$HOME/tmp/zenmeta-jpeg-rewrite-oracle"
    JPEG_METADATA_OUTPUT="$output" cargo test -p zenjpeg --features metadata-rewrite,ultrahdr --test metadata_rewrite scrubs_both_components -- --nocapture
    for suffix in "" "-map"; do
        djpeg -outfile "$output/before$suffix.ppm" "$output/before$suffix.jpg"
        djpeg -outfile "$output/after$suffix.ppm" "$output/after$suffix.jpg"
        cmp "$output/before$suffix.ppm" "$output/after$suffix.ppm"
    done
    exiftool -a -validate -warning -error "$output/after.jpg"

metadata-limits-check:
    cargo test -p zenjpeg --test metadata_suite metadata_limits::
    cargo test -p zenjpeg --features zencodec --test bundled metadata_integration
    cargo clippy -p zenjpeg --lib --features metadata-rewrite -- -D warnings

metadata-policy-check:
    cargo test -p zenjpeg --features ultrahdr --test bundled ultrahdr_roundtrip
    cargo clippy -p zenjpeg --features ultrahdr --lib -- -D warnings

metadata-dependency-check:
    cargo check -p zenjpeg --features ultrahdr --lib

metadata-gamut-check:
    cargo test -p zenjpeg --features ultrahdr --test bundled convenience_hdr_readers_retain_display_p3_primaries

metadata-lossless-check:
    cargo test -p zenjpeg --features ultrahdr --test lossless_suite --test metadata_suite -- lossless_mpf:: mpf_bounds:: lossless_coefficient_range:: lossless_edges::
    cargo test -p zenjpeg --features ultrahdr --lib lossless::
    cargo clippy -p zenjpeg --features ultrahdr --lib --test lossless_suite --test metadata_suite -- -D warnings

metadata-lossless-oracle:
    ZENJPEG_ORACLE_TOOLS=1 cargo test -p zenjpeg --features ultrahdr --test lossless_oracle -- --test-threads=1

metadata-lossless-feature-check:
    cargo check -p zenjpeg --no-default-features
    cargo test -p zenjpeg --no-default-features --lib gain_map_preservation
    cargo test -p zenjpeg --no-default-features --lib gain_map_decode_inherits
    cargo test -p zenjpeg --features metadata-rewrite,ultrahdr --test metadata_rewrite

metadata-lossless-fuzz-check:
    cargo test -p zenjpeg --features metadata-rewrite,extended-metadata,inventory --test fuzz_regression
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --bin fuzz_lossless --bin fuzz_metadata_rewrite

metadata-lossless-api-check:
    cargo fmt -p zenjpeg --check
    cargo clippy -p zenjpeg --no-default-features --lib -- -D warnings
    just api-doc

metadata-lossless-portability-check:
    CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_RUNNER=env cargo test -p zenjpeg --target i686-unknown-linux-gnu --test lossless_suite --test metadata_suite -- lossless_mpf:: mpf_bounds:: lossless_coefficient_range:: lossless_edges::
    actionlint .github/workflows/ci.yml

metadata-icc-parity-check:
    cargo test -p zenjpeg --features extended-metadata --test metadata_suite metadata_limits::
    cargo test -p zenjpeg --features extended-metadata --test extended_metadata icc_
    cargo clippy -p zenjpeg --features extended-metadata --lib --test metadata_suite -- -D warnings
    cargo clippy -p zenjpeg --no-default-features --lib -- -D warnings

metadata-lossless-regression-check:
    just metadata-ci-lib
    cargo test -p zenjpeg --features layout,ultrahdr --test bundled layout_pipeline
    cargo test -p zenjpeg --features layout,ultrahdr --test lossless_suite lossless_edges::

metadata-recompress-admission-check:
    cargo test -p zenjpeg --features recompress,__test-utils --test lossless_suite -- recompress_metadata:: recompress_api::
    cargo clippy -p zenjpeg --features recompress,__test-utils --lib --test lossless_suite -- -D warnings

# Approved gain-map alignment and explicit edge rejection contracts.
metadata-layout-contract-check:
    cargo test -p zenjpeg --features layout,ultrahdr --test bundled layout_pipeline
    cargo test -p zenjpeg --features layout,ultrahdr --test lossless_suite lossless_edges::

metadata-progressive-corpus-check:
    cargo run -p zenjpeg --example metadata_corpus_prefetch
    cargo test -p zenjpeg --test bundled codec_corpus_conformance::test_image_rs_progressive -- --exact

# Default compatibility, strict rejection, bounded extraction, and rewrite refusal.
metadata-mpf-compat-check:
    cargo test -p zenjpeg --features inventory,ultrahdr --test metadata_suite --test lossless_suite -- mpf_bounds:: lossless_mpf::
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled inventory_review
    cargo clippy -p zenjpeg --features inventory,ultrahdr --lib --test metadata_suite --test bundled -- -D warnings

metadata-final-regression-check:
    just metadata-mpf-compat-check
    cargo test -p zenjpeg --features parallel,ultrahdr,zencodec,inventory,extended-metadata,metadata-rewrite --lib --test bundled
    just metadata-lossless-oracle
    just metadata-lossless-portability-check
    just metadata-lossless-feature-check
    just metadata-icc-parity-check
    cargo fmt -p zenjpeg --check
    just api-doc

metadata-depth-bounds-check:
    cargo test -p zenjpeg --lib decode::depth::tests
    cargo test -p zenjpeg --test metadata_suite mpf_bounds::
    CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_RUNNER=env cargo test -p zenjpeg --target i686-unknown-linux-gnu --test metadata_suite mpf_bounds::native_mpf_offsets_do_not_wrap
    cargo clippy -p zenjpeg --lib --test metadata_suite -- -D warnings

metadata-admission-check:
    cargo test -p zenjpeg --features inventory,ultrahdr --lib codec::inventory
    cargo test -p zenjpeg --features inventory,ultrahdr --lib ultrahdr::decode
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled inventory_review
    cargo clippy -p zenjpeg --features inventory,ultrahdr --lib --test bundled -- -D warnings

metadata-orientation-check:
    just metadata-admission-check
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled orientation_descriptor
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled inventory_corpus
    cargo test -p zenjpeg --lib container::marker

metadata-extraction-policy-check:
    cargo test -p zenjpeg --features inventory,ultrahdr --lib metadata_policy_agrees
    just metadata-admission-check
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled orientation_descriptor

metadata-hdr-dispatch-check:
    cargo test -p zenjpeg --features inventory,ultrahdr --lib ultrahdr::decode::
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled codec_hdr_
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled inventory_review
    cargo test -p zenjpeg --features inventory,ultrahdr --test bundled orientation_descriptor
    cargo clippy -p zenjpeg --features inventory,ultrahdr --lib -- -D warnings

# Continue the final gate after the combined library/bundled suite.
metadata-final-oracle-check:
    just metadata-lossless-oracle
    just metadata-lossless-portability-check
    just metadata-lossless-feature-check
    just metadata-icc-parity-check
    cargo fmt -p zenjpeg --check
    just api-doc

metadata-legacy-icc-check:
    cargo test -p zenjpeg --features inventory --lib container::chunks::
    cargo test -p zenjpeg --features extended-metadata,metadata-rewrite,inventory --test metadata_suite metadata_limits::
    just metadata-icc-parity-check
    cargo clippy -p zenjpeg --features extended-metadata,inventory --lib -- -D warnings

# Typed rewrite migration plus the gain-map carrier and EXIF compatibility paths.
shared-contract-check:
    cargo test -p zenjpeg --features zencodec,inventory,metadata-rewrite --test shared_contracts
    cargo test -p zenjpeg --features zencodec,metadata-rewrite --test shared_contracts
    cargo clippy -p zenjpeg --features zencodec,inventory,metadata-rewrite --test shared_contracts -- -D warnings
    just metadata-rewrite-check metadata-rewrite-gainmap-check
    cargo clippy -p zenjpeg --features metadata-rewrite,ultrahdr,zencodec --lib -- -D warnings

# Include native EXIF helper tests and the independent fuzz dependency graph.
shared-contract-ci-check:
    cargo test -p zenjpeg --lib encode::exif::tests
    cargo clippy -p zenjpeg --lib --tests --benches --features parallel,ultrahdr,zencodec,__test-utils -- -D warnings
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --bins

# Refresh the shared codec/metadata interface in both standalone lockfiles.
sync-interface-locks:
    cargo update -p zencodec
    cargo update --manifest-path zenjpeg/fuzz/Cargo.toml -p zencodec

# Check the consumer-facing feature set after an interface revision change.
check-interface-pin:
    cargo clippy --locked -p zenjpeg --lib --features parallel,ultrahdr,zencodec,inventory,metadata-rewrite -- -D warnings

# Native settings must also survive the adapter with generic parallel defaults.
test-native-configuration:
    cargo test --locked -p zenjpeg --features parallel,ultrahdr,zencodec,__test-utils --test zencodec_suite streaming_encode::

check-native-configuration:
    cargo clippy --locked -p zenjpeg --features parallel,ultrahdr,zencodec --lib -- -D warnings
    cargo fmt -p zenjpeg --check

# Development-only causal profile and checked external-process worker.
coz-build:
    cargo build --release --locked -p coz-loop

coz-check:
    cargo fmt -p coz-loop -- --check
    cargo clippy --locked -p coz-loop --all-targets -- -D warnings

coz-worker +args:
    ./target/release/coz-loop {{args}}

# Optional output is caller-selected; the test always executes the full matrix.
coz-fixtures:
    test -n "$ZENJPEG_DC_FIXTURE_DIR"
    ZENJPEG_DC_BUILD_COMMIT="$(jj log -r "latest(ancestors(@) ~ empty())" --no-graph -T commit_id)" cargo test --locked -p zenjpeg --lib lossless::tests::dc_only_fixture_matrix -- --exact

# Independent readback; requires ImageMagick and never skips missing tools.
coz-fixtures-oracle:
    test -n "$ZENJPEG_DC_FIXTURE_DIR"
    python3 internal/coz-loop/check-fixtures.py "$ZENJPEG_DC_FIXTURE_DIR"

# Check compatibility after admitting the current archmage/magetypes beta.
beta-cohort-check:
    cargo fmt --check
    cargo clippy --locked --workspace --lib -- -D warnings
    cargo test --locked --workspace --lib --no-fail-fast

# Constructor spellings changed in examples and benches as well as the library.
beta-example-check:
    cargo check --locked --workspace --all-targets

# Header, native decode and inspection must agree on ICC chunk completeness.
metadata-header-check:
    cargo test -p zenjpeg --features zencodec,extended-metadata --test metadata_suite metadata_limits::
    cargo clippy -p zenjpeg --features zencodec,extended-metadata --lib --test metadata_suite -- -D warnings

# Qualified controlled JPEG route; the caller chooses the feature explicitly.
controlled-check:
    cargo test -p zenjpeg --test controlled_decode --test grayscale_geometry --test shared_contracts --features controlled-decode --locked
    cargo test -p zenjpeg --test zencodec_suite streaming_encode:: --features controlled-decode --locked
    cargo clippy -p zenjpeg --lib --test controlled_decode --test zencodec_suite --test grayscale_geometry --features controlled-decode --locked -- -D warnings

controlled-sync export:
    test ! -e "{{export}}/.git"
    test ! -e "{{export}}/.jj"
    mkdir -p "{{export}}/zenjpeg/src/codec/decode"
    cp Cargo.toml justfile "{{export}}/"
    cp zenjpeg/Cargo.toml "{{export}}/zenjpeg/"
    cp zenjpeg/src/codec/encode.rs zenjpeg/src/codec/decode.rs zenjpeg/src/codec/info.rs zenjpeg/src/codec/streaming.rs "{{export}}/zenjpeg/src/codec/"
    cp zenjpeg/src/codec/decode/controlled.rs "{{export}}/zenjpeg/src/codec/decode/"
    cp zenjpeg/src/encode/byte_encoders.rs zenjpeg/src/encode/streaming.rs "{{export}}/zenjpeg/src/encode/"
    cp zenjpeg/tests/controlled_decode.rs zenjpeg/tests/grayscale_geometry.rs zenjpeg/tests/zencodec_suite/profiled_encode.rs "{{export}}/zenjpeg/tests/"

controlled-lock:
    cargo update -p zencodec

# Gray input must keep header, entropy order and restart geometry in agreement.
gray-geometry-check:
    cargo test -p zenjpeg --test grayscale_geometry --features zencodec --locked
    cargo test -p zenjpeg --test zencodec_suite streaming_encode:: --features zencodec --locked
    cargo clippy -p zenjpeg --lib --test grayscale_geometry --test zencodec_suite --features zencodec --locked -- -D warnings

# Validate the temporary release dependency cut and remaining codec paths.
analysis-cut-check:
    python3 scripts/check-analysis-dependencies.py
    cargo fmt -p zenjpeg -- --check
    cargo clippy -p zenjpeg --all-features --lib -- -D warnings

analysis-cut-tests:
    cargo test -p zenjpeg --lib --tests --examples
    cargo check -p zenjpeg --benches
    cargo test -p zenjpeg --doc
    cargo test -p zenjpeg --features __recompress-expert,parallel,ultrahdr,zencodec,inventory,extended-metadata,metadata-rewrite --lib --tests
    just fuzz-check

# Shared 8/12-bit integer reconstruction and existing dispatch regressions.
precision-kernel-check:
    cargo test --locked -p zenjpeg --lib decode::idct_int::tests
    cargo clippy --locked -p zenjpeg --lib -- -D warnings

# Predictive JPEG differences share Huffman framing, but not DCT DC prediction.
lossless-entropy-check:
    cargo test --locked -p zenjpeg --lib entropy::decoder::tests
    cargo clippy --locked -p zenjpeg --lib -- -D warnings

# Native sample decode: mandatory oracle binaries are supplied by the caller.
native-precision-oracle:
    just native-components-oracle-build
    test -n "$ZENJPEG_TURBO_BIN"
    cargo test --locked -p zenjpeg --test native_precision -- --ignored --test-threads=1

native-precision-check:
    cargo test --locked -p zenjpeg --test native_precision
    cargo clippy --locked -p zenjpeg --all-features --lib --test native_precision -- -D warnings
    cargo test --locked -p zenjpeg --lib

native-decoder-regressions:
    cargo test --locked -p zenjpeg --lib --tests -- --test-threads=1

native-feature-regressions:
    cargo test --locked -p zenjpeg --features "parallel,ultrahdr,zencodec,inventory,extended-metadata,metadata-rewrite,layout" --lib --tests
    cargo test --locked -p zenjpeg --doc
    cargo clippy --locked -p zenjpeg --lib --tests -- -D warnings

native-integration-check:
    cargo test --locked -p zenjpeg --features "parallel,zencodec,inventory" --test native_precision
    just fuzz-check
    cargo clippy --locked -p zenjpeg --all-features --lib --test native_precision -- -D warnings
    cargo test --locked -p zenjpeg --doc

native-portability-check:
    cargo check --locked -p zenjpeg --lib --target wasm32-unknown-unknown
    cargo check --locked -p zenjpeg --lib --target i686-unknown-linux-gnu
    cargo clippy --locked -p zenjpeg --lib --tests -- -D warnings

# Compile the component-independent native row reader.
native-components-check:
    cargo check --locked -p zenjpeg --lib

native-components-oracle-build:
    test -n "$ZENJPEG_TURBO_BIN"
    cmake --build "$ZENJPEG_TURBO_BIN" --target jpegtran-static --parallel 2
    cc -Wall -Wextra -Werror -I"$ZENJPEG_TURBO_BIN" -I"${ZENJPEG_TURBO_SOURCE:-$ZENJPEG_TURBO_BIN/..}/src" zenjpeg/tests/support/native_components.c "$ZENJPEG_TURBO_BIN/libjpeg.a" -lm -o "$ZENJPEG_TURBO_BIN/native-components-oracle"

# Component counts, scan slots and per-component table selection.
multicomponent-check:
    cargo test --locked -p zenjpeg --test multicomponent

multicomponent-oracle-build:
    python3 scripts/build-component-oracle.py

multicomponent-oracle:
    cargo test --locked -p zenjpeg --test multicomponent -- --ignored ten_component_oracle_matrix

multicomponent-regressions:
    cargo test --locked -p zenjpeg --lib --test multicomponent --test native_precision --features inventory
    cargo clippy --locked -p zenjpeg --all-features --lib --test multicomponent -- -D warnings

# Reports include native-precision code from the parent PR as well as this stack.
multicomponent-coverage:
    cargo llvm-cov --no-report --locked -p zenjpeg --features inventory,parallel --lib --test native_precision --test multicomponent
    cargo llvm-cov --no-report --locked -p zenjpeg --features inventory,parallel --test native_precision -- --ignored
    ZENJPEG_TURBO_BIN="$ZENJPEG_COMPONENT_ORACLE_DIR/build" cargo llvm-cov --no-report --locked -p zenjpeg --features inventory,parallel --test multicomponent -- --ignored ten_component_oracle_matrix
    python3 scripts/component-allocation-check.py --coverage
    cargo llvm-cov report --lcov --output-path "$ZENJPEG_COVERAGE_REPORT"

multicomponent-coverage-gate base report:
    python3 scripts/check-component-coverage.py {{base}} {{report}}

multicomponent-allocation-check:
    python3 scripts/component-allocation-check.py

# Native component reader invariants, shared with the fuzz target.
native-hardening-check:
    timeout --kill-after=15s 10m cargo test --locked -p zenjpeg --features inventory --test multicomponent
    timeout --kill-after=15s 10m cargo test --locked -p zenjpeg --features inventory --test decode_suite native_hardening::
    timeout --kill-after=15s 10m cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --bin fuzz_native_components

native-fuzz-build:
    cd zenjpeg && timeout --kill-after=15s 15m cargo +nightly fuzz build fuzz_native_components

native-fuzz corpus artifacts seconds="300":
    cd zenjpeg && timeout --kill-after=15s $(({{seconds}} + 120))s cargo +nightly fuzz run fuzz_native_components {{corpus}} -- -artifact_prefix={{artifacts}}/ -max_total_time={{seconds}} -timeout=10 -rss_limit_mb=1024 -max_len=16384 -dict=fuzz/jpeg.dict -print_final_stats=1

native-fuzz-seeds:
    cc -Wall -Wextra -Werror -I"$ZENJPEG_TURBO_BIN" -I"$ZENJPEG_TURBO_SOURCE/src" zenjpeg/tests/support/native_components.c "$ZENJPEG_TURBO_BIN/libjpeg.a" -lm -o "$ZENJPEG_TURBO_BIN/native-components-oracle"
    just multicomponent-oracle-build
    python3 scripts/native-fuzz-seeds.py

# LLVM branch instrumentation requires nightly; use a dedicated target directory.
native-branch-coverage:
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --lib --test native_precision --test multicomponent
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test decode_suite native_hardening::
    just native-branch-oracles native-branch-allocation native-branch-compat

native-branch-oracles:
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test native_precision -- --ignored
    ZENJPEG_TURBO_BIN="$ZENJPEG_COMPONENT_ORACLE_DIR/build" timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test multicomponent -- --ignored ten_component_oracle_matrix
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"

native-branch-gate base report:
    python3 scripts/check-native-branches.py {{base}} {{report}} --require-complete

native-branch-fuzz-corpus:
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test decode_suite -- --ignored native_hardening::native_fuzz_corpus_replay
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"

native-pulse-check:
    timeout --kill-after=15s 10m cargo test -p zenjpeg --features inventory,parallel --test decode_suite native_hardening::

# Fast branch iteration; the complete recipe above remains the validation gate.
native-branch-targeted:
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --lib --test native_precision --test multicomponent -- --skip malformed_native_headers_are_bounded
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test decode_suite -- native_hardening:: --skip malformed_native_headers_are_bounded
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"

# The injector runs only in its isolated test subprocess; use matching LLVM tools.
native-branch-allocation:
    RUSTUP_TOOLCHAIN=nightly timeout --kill-after=15s 10m python3 scripts/component-allocation-check.py --coverage
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"
    cargo +nightly llvm-cov report --lcov --output-path "${ZENJPEG_BRANCH_REPORT%.json}.lcov"

# Existing buffered, row-callback and crop routes affected by retained cancellation.
native-branch-compat:
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test decode_suite decode_cancellation::
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test colorspace_paths -- buffered_fallbacks_ignore_caller_format_and_target
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test colorspace_paths -- wave_reader_f32_and_plane_reads
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features inventory,parallel --test colorspace_paths -- wave_reader_crop_and_formats
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"
    cargo +nightly llvm-cov report --lcov --output-path "${ZENJPEG_BRANCH_REPORT%.json}.lcov"

controlled-unit-check:
    cargo test -p zenjpeg --lib --features controlled-decode --locked

# Keep the standalone fuzz workspace on the same shared types as this codec.
controlled-fuzz-check:
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --all-targets --locked

# Packed byte semantics under a retained ICC, without descriptor relabeling.
profiled-encode-check:
    cargo test -p zenjpeg --features controlled-decode --test controlled_decode --locked
    cargo test -p zenjpeg --features controlled-decode --locked --test zencodec_suite -- profiled_encode:: streaming_encode::
    cargo clippy -p zenjpeg --features controlled-decode --lib --test zencodec_suite --test controlled_decode --locked -- -D warnings

# Align all standalone graphs before qualifying the reviewed shared contract.
controlled-integration-check:
    cargo update -p zencodec
    cargo update --manifest-path zenjpeg/fuzz/Cargo.toml -p zencodec
    just profiled-encode-check
    just controlled-fuzz-check

# Checked color handoff, native controlled route and coordinated public signatures.
checked-color-check:
    just profiled-encode-check
    just controlled-fuzz-check
    just api-doc

# Focused changed-code coverage before controlled-route refactoring.
controlled-branch-coverage:
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features controlled-decode,inventory,parallel --lib --test controlled_decode --test shared_contracts
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features controlled-decode,inventory,parallel --test zencodec_suite -- profiled_encode:: streaming_encode::
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features controlled-decode,inventory,parallel --test decode_suite -- native_hardening:: --skip malformed_native_headers_are_bounded --skip native_fixture_truncated_prefixes
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"
    cargo +nightly llvm-cov report --lcov --output-path "${ZENJPEG_BRANCH_REPORT%.json}.lcov"

# Whole production feature matrix; raw reports retain every measured outcome.
# Set CARGO_TARGET_DIR and ZENJPEG_BRANCH_REPORT to durable absolute paths.
library-branch-coverage:
    timeout --kill-after=15s 30m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --features parallel,ultrahdr,controlled-decode,inventory,__recompress-expert,layout --lib --tests
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"
    python3 scripts/check-native-branches.py HEAD "$ZENJPEG_BRANCH_REPORT" --whole-library

# Compile every feature, including research instrumentation and oracle test gates.
library-all-features-check:
    timeout --kill-after=15s 20m cargo check --locked -p zenjpeg --all-features --all-targets

# Includes research/diagnostic features. PATH must provide the pinned test oracles.
library-research-branch-coverage:
    timeout --kill-after=15s 30m cargo +nightly llvm-cov --branch --no-report --no-fail-fast -p zenjpeg --all-features --lib --tests
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"
    python3 scripts/check-native-branches.py HEAD "$ZENJPEG_BRANCH_REPORT" --whole-library

# Behavioral tests for research diagnostics and size-dependent raster output.
library-research-focused-check:
    timeout --kill-after=15s 15m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --all-features --lib
    timeout --kill-after=15s 10m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --all-features --test bundled -- compare_sizes::compare_420_sizes --exact

# Temporary exclusions only: use a disposable jj workspace, never the main checkout.
wasm-size-experiment workspace output:
    python3 scripts/wasm-size-experiment.py '{{workspace}}' '{{output}}'

wasm-size-experiment-simd workspace output:
    python3 scripts/wasm-size-experiment.py '{{workspace}}' '{{output}}' --simd

wasm-size-raster-check output:
    python3 scripts/wasm-size-raster-check.py '{{output}}'

# Both admitted feature sets preserve exact pixels and reject excluded formats.
extended-jpeg-check:
    timeout --kill-after=10s 5m cargo test -p zenjpeg --no-default-features --test extended_jpeg_feature
    timeout --kill-after=10s 5m cargo test -p zenjpeg --lib --test extended_jpeg_feature
    timeout --kill-after=10s 5m cargo test -p zenjpeg --test decode_suite native_hardening::native_fixture_raster_hashes -- --exact
    timeout --kill-after=10s 5m cargo clippy -p zenjpeg --no-default-features --lib -- -D warnings
    timeout --kill-after=10s 5m cargo clippy -p zenjpeg --lib -- -D warnings

extended-jpeg-branch-coverage:
    timeout --kill-after=10s 8m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --lib --test extended_jpeg_feature
    timeout --kill-after=10s 5m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --no-default-features --test extended_jpeg_feature
    timeout --kill-after=10s 5m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --test native_precision
    timeout --kill-after=10s 5m cargo +nightly llvm-cov --branch --no-report -p zenjpeg --test decode_suite native_hardening::
    cargo +nightly llvm-cov report --json --output-path "$ZENJPEG_BRANCH_REPORT"

# Measure the shipped capability, retaining all source implementations.
wasm-capability-size workspace output:
    python3 scripts/wasm-size-experiment.py '{{workspace}}' '{{output}}' --capability --simd
    python3 scripts/wasm-size-raster-check.py '{{output}}' --capability

# Advertised RGBA float output and retained decode contracts.
rgba-float-check:
    cargo test -p zenjpeg --features controlled-decode --test controlled_decode --locked
    cargo clippy -p zenjpeg --features controlled-decode --lib --test controlled_decode --locked -- -D warnings

# Owned completion metadata and native embedded-image preservation.
completion-details-check:
    cargo test -p zenjpeg --locked --features controlled-decode --test controlled_decode
    cargo test -p zenjpeg --locked --features controlled-decode --test metadata_suite mpf_bounds::
    cargo clippy -p zenjpeg --locked --features controlled-decode --lib --test controlled_decode --test metadata_suite -- -D warnings
    cargo check -p zenjpeg --locked --no-default-features --features controlled-decode

# Unstable encoder diagnostics and viewer.
diagnostics-test:
    cargo test --locked -p zenjpeg --features __diagnostics,__boundary-rd,parallel --test encode_suite diagnostics_capture::

diagnostics-wasm:
    cd zenjpeg-diagnostics-viewer/wasm && wasm-pack build --release --target web --out-dir ../web/wasm-pkg

diagnostics-viewer-build:
    cd zenjpeg-diagnostics-viewer/web && npm ci && npm run typecheck && npm run build

diagnostics-e2e:
    cd zenjpeg-diagnostics-viewer/web && npm run test:e2e

diagnostics-check:
    cargo fmt -p zenjpeg -- --check
    cargo clippy --locked -p zenjpeg --no-default-features --features __diagnostics --lib -- -D warnings
    just diagnostics-test

diagnostics-i686:
    cross test --locked -p zenjpeg --target i686-unknown-linux-gnu --features __diagnostics,__boundary-rd,parallel --test encode_suite diagnostics_capture::

# Native Pulse work accounting, interruption, and existing cancellation contracts.
pulse-progress-check:
    timeout --kill-after=15s 10m cargo test --locked -p zenjpeg --features inventory,parallel --test decode_suite -- pulse_progress:: decode_cancellation:: native_hardening::

# Focused Pulse phase and cancellation qualification on the frozen graph.
pulse-progress-focused-check:
    timeout --kill-after=15s 10m cargo test --locked -p zenjpeg --features inventory,parallel --test decode_suite -- pulse_progress:: decode_cancellation::

# Shared sibling sources, resolving both root and standalone fuzz workspaces.
sibling-cohort-resolve:
    cargo metadata --format-version 1 > /dev/null
    python3 -c 'import json,subprocess; metadata=json.loads(subprocess.check_output(["cargo","metadata","--format-version","1"])); old=any(p["name"] == "zenpixels" and p["version"] == "0.2.16" for p in metadata["packages"]); old and subprocess.run(["cargo","update","-p","zenpixels@0.2.16","--precise","0.3.1"],check=True)'
    cargo metadata --format-version 1 > /dev/null
    cargo metadata --manifest-path zenjpeg/fuzz/Cargo.toml --format-version 1 > /dev/null

sibling-cohort-check: sibling-cohort-resolve
    RUST_TEST_THREADS=1 cargo test -p zenjpeg --locked --lib --tests
    RUST_TEST_THREADS=1 cargo test -p zenjpeg --locked --lib --tests --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert
    cargo test -p zenjpeg --locked --doc --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert
    just sibling-cohort-lint

# Ambiguous package identities fail these inverse queries; retain source receipts.
sibling-cohort-tree:
    cargo tree --locked -p zenjpeg --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert -i zenpixels --depth 1
    cargo tree --locked -p zenjpeg --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert -i zencodec --depth 1

# Explicit f32 literals preserve the compiler's previous inferred values.
sibling-layout-check:
    RUST_TEST_THREADS=1 cargo test --locked -p zenjpeg --lib --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert layout::
    RUST_TEST_THREADS=1 cargo test --locked -p zenjpeg --test bundled --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert layout_pipeline::

# Match the existing CI public-surface toolchain without changing its baseline.
sibling-api-check:
    ZEN_API_DOC=check ZEN_API_DOC_TOOLCHAIN=nightly-2026-07-13 cargo test --locked --manifest-path apidoc/Cargo.toml

# Resume after the complete default/production runtime and doc gates.
sibling-cohort-finish:
    just sibling-cohort-resolve
    just sibling-cohort-tree
    just sibling-layout-check
    just sibling-cohort-lint

# Collect independent diagnostic failures without weakening the lint gate.
sibling-cohort-lint:
    cargo clippy --keep-going -p zenjpeg --locked --lib --tests --examples --benches --features parallel,ultrahdr,controlled-decode,inventory,layout,__recompress-expert -- -D warnings
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --locked --all-targets
    just sibling-api-check

# Exercise concrete zeros without changing generic initialization or error payloads.
zeroed-alloc-check:
    cargo test --locked -p zenjpeg --lib foundation::alloc::
    cargo clippy --locked -p zenjpeg --lib -- -D warnings

# Native 12/16-bit CMYK remains float unless eight-bit is explicitly named.
deep-cmyk-check:
    cargo test --locked -p zenjpeg --features zencodec,extended-jpeg --test zencodec_native_depth deep_raw_cmyk_leaves_as_f32_unless_cmyk8_is_named

# Synthetic edge/stride/partition oracles; no corpus or C++ jpegli required.
strip-padding-check:
    cargo test --locked -p zenjpeg --features parallel --lib padding_tests -- --nocapture
    cargo test --locked -p zenjpeg --features parallel --test strip_padding -- --nocapture

# Explicit selection: missing pinned tools is a failure, never a graceful skip.
strip-padding-oracle:
    test -n "$ZENJPEG_TURBO_BIN"
    cargo test --locked -p zenjpeg --features parallel --test strip_padding -- --ignored --nocapture

strip-padding-lint:
    cargo fmt -p zenjpeg -- --check
    cargo clippy --locked -p zenjpeg --features parallel --lib --test strip_padding --test strip_padding_hashes -- -D warnings

strip-padding-regressions:
    cargo test --locked -p zenjpeg --lib --tests
    cargo test --locked -p zenjpeg --features parallel,zencodec --lib --test strip_padding --test strip_padding_hashes --test grayscale_geometry
    cargo test --locked -p zenjpeg --features parallel,zencodec --test zencodec_suite -- streaming_encode:: encode_stop_reasons::
    cargo test --locked -p zenjpeg --doc
    cargo clippy --locked -p zenjpeg --features parallel --lib --tests -- -D warnings

strip-padding-oracle-build root:
    bash scripts/build-native-oracle.sh '{{root}}'

# Exact existing changed-line/branch gates, restricted to encoder witnesses.
strip-padding-coverage:
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report --locked -p zenjpeg --features parallel --lib -- padding_tests
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report --locked -p zenjpeg --features parallel --test strip_padding
    cargo +nightly-2026-10-12 llvm-cov report --lcov --output-path "$ZENJPEG_PADDING_LCOV"
    cargo +nightly-2026-10-12 llvm-cov report --json --output-path "$ZENJPEG_PADDING_BRANCHES"
    python3 scripts/check-component-coverage.py main "$ZENJPEG_PADDING_LCOV"
    python3 scripts/check-native-branches.py main "$ZENJPEG_PADDING_BRANCHES" --require-complete

strip-padding-i686:
    cross test --offline --locked -p zenjpeg --target i686-unknown-linux-gnu --features parallel --lib --test strip_padding --test strip_padding_hashes

# Versioned, fixed-settings scalar decode hashes; independent planes remain the oracle.
strip-padding-hashes:
    cargo test --locked -p zenjpeg --features parallel --test strip_padding_hashes versioned_padding_decode_hashes

strip-padding-hash-oracle:
    test -n "$ZENJPEG_TURBO_BIN"
    cargo test --locked -p zenjpeg --features parallel --test strip_padding_hashes independent_padding_decode_hashes -- --ignored --nocapture

# Writes a review candidate only; never replaces committed expectations automatically.
strip-padding-hash-candidate output:
    test -n "$ZENJPEG_TURBO_BIN"
    ZENJPEG_PADDING_HASH_CANDIDATE='{{output}}' cargo test --locked -p zenjpeg --features parallel --test strip_padding_hashes regenerate_padding_decode_hashes -- --ignored --nocapture

# Same native/turbo-validated RGB identity on 32-bit and 64-bit builds.
progressive-decode-check:
    cargo test --locked -p zenjpeg --test bundled progressive_encoding:: -- --nocapture

progressive-decode-oracle:
    test -n "$ZENJPEG_TURBO_BIN"
    cargo test --locked -p zenjpeg --features parallel --test strip_padding_hashes independent_progressive_decode_hashes -- --ignored --exact --nocapture

progressive-decode-i686:
    cross test --offline --locked -p zenjpeg --target i686-unknown-linux-gnu --test bundled progressive_encoding:: -- --nocapture

# Arbitrary pre-sampled planar row partitions, chroma phase and buffer state.
planar-streaming-check:
    cargo test --locked -p zenjpeg --features parallel --test planar_streaming -- --nocapture

planar-streaming-lint:
    cargo fmt -p zenjpeg -- --check
    cargo clippy --locked -p zenjpeg --features parallel --lib --test planar_streaming -- -D warnings

planar-streaming-i686:
    cross test --offline --locked -p zenjpeg --target i686-unknown-linux-gnu --features parallel --test planar_streaming --test strip_padding_hashes

planar-streaming-regressions:
    cargo test --locked -p zenjpeg --lib --tests
    cargo test --locked -p zenjpeg --features parallel,zencodec --lib --test planar_streaming --test strip_padding --test strip_padding_hashes
    cargo test --locked -p zenjpeg --features parallel,zencodec --test zencodec_suite -- streaming_encode:: encode_stop_reasons::
    cargo test --locked -p zenjpeg --doc
    cargo clippy --locked -p zenjpeg --features parallel --lib --tests -- -D warnings

# APP15 encode records, namespace isolation, metadata stripping and hash contracts.
encode-record-check:
    cargo test -p zenjpeg --release --features recompress,metadata-rewrite --test encode_suite encode_record::
    cargo test -p zenjpeg --release --lib detect::record::tests
    cargo test -p zenjpeg --release --test strip_padding_hashes

encode-record-progressive-check:
    cargo test -p zenjpeg --release --test bundled progressive_encoding::

encode-record-clippy:
    cargo clippy -p zenjpeg --release --features recompress,metadata-rewrite --lib --test encode_suite -- -D warnings

encode-record-minimal-check:
    cargo check -p zenjpeg --release --no-default-features --lib
    cargo test -p zenjpeg --release --no-default-features --features extended-jpeg --lib encode::byte_encoders::tests::test_finish_into -- --exact

encode-record-coverage-check:
    cargo test -p zenjpeg --release --lib record_
    cargo test -p zenjpeg --release --lib detect::record::tests
    just encode-record-check encode-record-clippy

encode-record-planar-check:
    cargo test -p zenjpeg --release --test encode_suite encode_record::planar_encodes_emit_app15_across_sampling_and_finish_paths -- --exact
    cargo test -p zenjpeg --release --test planar_streaming
    just encode-record-check encode-record-clippy

# GDepth and Dynamic Depth metadata: real JPEG/PNG carriers and unit/format matrix.
depth-metadata-check:
    cargo test -p zenjpeg --release --lib decode::depth::tests
    cargo test -p zenjpeg --release --features zencodec --test zencodec_suite encode_carrier_policy::
    cargo clippy -p zenjpeg --release --features zencodec --lib -- -D warnings

# Current-main source compatibility, unchanged pixel hashes, and depth metadata.
depth-cohort-check:
    just depth-metadata-check
    RUST_TEST_THREADS=1 cargo test -p zenjpeg --release --locked --lib --tests
    cargo test -p zenjpeg --release --locked --features parallel,zencodec --test planar_streaming --test strip_padding --test strip_padding_hashes
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --lib --test bundled --test controlled_decode
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --test zencodec_suite source_color_binding::
    cargo test -p zenjpeg --release --locked --doc --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert
    cargo clippy -p zenjpeg --release --locked --lib --tests --benches --features parallel,ultrahdr,zencodec,controlled-decode,__test-utils,__oracle-tests,metadata-rewrite,layout,__recompress-expert,__boundary-rd,__expert -- -D warnings
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --locked --all-targets

# Standalone viewer dependencies must follow the root codec/pixel source pins.
depth-viewer-check:
    cargo build --manifest-path zenjpeg-diagnostics-viewer/wasm/Cargo.toml --release --target wasm32-unknown-unknown

# Optional boundary-RD arithmetic uses the same explicit relaxed SIMD operations.
depth-boundary-check:
    cargo test -p zenjpeg --release --locked --features __boundary-rd --lib encode::boundary_rd::tests
    cargo clippy -p zenjpeg --release --locked --lib --tests --benches --features parallel,ultrahdr,zencodec,controlled-decode,__test-utils,__oracle-tests,metadata-rewrite,layout,__recompress-expert,__boundary-rd,__expert -- -D warnings

# Independent documentation and standalone fuzz compilation on the pinned graph.
depth-cohort-doc-fuzz-check:
    cargo test -p zenjpeg --release --locked --doc --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert
    cargo check --manifest-path zenjpeg/fuzz/Cargo.toml --locked --all-targets

# Current-main tone curve plus authoritative ICC transforms on all HDR readers.
depth-hdr-check:
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --lib ultrahdr::
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --test bundled ultrahdr_roundtrip::
    cargo clippy -p zenjpeg --release --locked --lib --tests --benches --features parallel,ultrahdr,zencodec,controlled-decode,__test-utils,__oracle-tests,metadata-rewrite,layout,__recompress-expert,__boundary-rd,__expert -- -D warnings

# Authoritative linear ICC conversion across all native row-feeding modes.
depth-linear-icc-check:
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --test zencodec_suite -- source_color_binding:: encode_carrier_policy:: row_planning:: streaming_encode::
    cargo clippy -p zenjpeg --release --locked --lib --tests --benches --features parallel,ultrahdr,zencodec,controlled-decode,__test-utils,__oracle-tests,metadata-rewrite,layout,__recompress-expert,__boundary-rd,__expert -- -D warnings

# Focused changed-line/branch evidence for depth and current-main color adapters.
depth-coverage-check:
    test -n "$ZENJPEG_DEPTH_COV_DIR"
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report -p zenjpeg --lib --features parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report -p zenjpeg --features parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils --test zencodec_suite -- source_color_binding:: encode_carrier_policy:: row_planning:: streaming_encode::
    just depth-coverage-report

# Resume the bounded HDR witnesses and report after the instrumented core run.
depth-coverage-report:
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report -p zenjpeg --features parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils --test bundled -- ultrahdr_roundtrip::
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report -p zenjpeg --features parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils --test bundled -- gain_map_render::
    cargo +nightly-2026-10-12 llvm-cov report --lcov --output-path "$ZENJPEG_DEPTH_COV_DIR/lcov.info"
    cargo +nightly-2026-10-12 llvm-cov report --json --output-path "$ZENJPEG_DEPTH_COV_DIR/branches.json"
    python3 scripts/check-component-coverage.py origin/main "$ZENJPEG_DEPTH_COV_DIR/lcov.info"
    python3 scripts/check-native-branches.py origin/main "$ZENJPEG_DEPTH_COV_DIR/branches.json" --require-complete

# Exact float-plane batch edges and profile/propagation coverage witnesses.
depth-edge-coverage-check:
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --lib
    cargo test -p zenjpeg --release --locked --features parallel,ultrahdr,zencodec,controlled-decode,layout,__recompress-expert --test zencodec_suite -- source_color_binding:: encode_carrier_policy:: row_planning:: streaming_encode::
    cargo clippy -p zenjpeg --release --locked --lib --tests --benches --features parallel,ultrahdr,zencodec,controlled-decode,__test-utils,__oracle-tests,metadata-rewrite,layout,__recompress-expert,__boundary-rd,__expert -- -D warnings

# Verify the corpus prefetch used before cross tests includes its shared helper.
depth-corpus-prefetch-check:
    cargo check -p zenjpeg --release --locked --example metadata_corpus_prefetch

# Exercise native dispatch and the scalar fallback without changing production inputs.
depth-vector-coverage-check:
    cargo +nightly-2026-10-12 llvm-cov --branch --no-report -p zenjpeg --lib --features parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils -- color::ycbcr::tests::float_plane_batch_remainders_match_complete_vectors
    cargo +nightly-2026-10-12 llvm-cov report --lcov --output-path "$ZENJPEG_DEPTH_COV_DIR/lcov.info"
    cargo +nightly-2026-10-12 llvm-cov report --json --output-path "$ZENJPEG_DEPTH_COV_DIR/branches.json"
    python3 scripts/check-component-coverage.py origin/main "$ZENJPEG_DEPTH_COV_DIR/lcov.info"
    python3 scripts/check-native-branches.py origin/main "$ZENJPEG_DEPTH_COV_DIR/branches.json" --require-complete

# The caller registers the exact test source in an owned frozen encoder closure.
jbrd-frozen-consumer-check manifest:
    cargo test --locked --manifest-path {{quote(manifest)}} -p jxl-encoder --features __expert,parallel,jpeg-reencoding --test zenjpeg_baseline_metadata_contract

jbrd-metadata-coverage manifest output:
    python3 scripts/jbrd_metadata_coverage.py {{quote(manifest)}} {{quote(output)}}

jbrd-metadata-mutations manifest output:
    python3 scripts/jbrd_metadata_mutations.py {{quote(manifest)}} {{quote(output)}}

jbrd-metadata-current-consumer output:
    python3 scripts/prepare_jbrd_consumer.py {{quote(output)}}

jbrd-metadata-consumer-check manifest:
    cargo test --locked --manifest-path {{quote(manifest)}} --no-default-features -- --test-threads=1
    cargo test --locked --manifest-path {{quote(manifest)}} --features parallel,cms -- --test-threads=1
    cargo clippy --locked --manifest-path {{quote(manifest)}} --all-targets --all-features -- -D warnings

# Production XYB kernels, without native C++ oracle dev-dependencies.
xyb-kernel-check:
    cargo test --release --manifest-path tools/xyb-kernel-check/Cargo.toml --lib

xyb-kernel-check-wasm:
    CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime RUSTFLAGS='-C target-feature=+simd128' cargo test --release --target wasm32-wasip1 --manifest-path tools/xyb-kernel-check/Cargo.toml --lib
