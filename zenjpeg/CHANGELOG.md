# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.0] - 2027-01-02

### Breaking Changes & Migration

- **Unified decoder output selection (`DecodeConfig::with_output`, #347):** Retired separate `output_format`, `output_target`, `idct_method`, and `dequant_bias` setters on `DecodeConfig` / `Decoder`. Select output in one call with `DecodeConfig::with_output(Output::...)`:
  - `Output::Pixels { format, target }` for source-space whole-image decoding (or pass a bare `PixelFormat` for byte output).
  - `Output::Source { format: Rows::..., via: Reconstruction::... }` for typed scanline reader methods (`Rows::Rgb8`, `Rows::Gray8`, `Rows::Components16`, `Rows::NativeStrip`, etc.).
  - `Output::Bounded { format, via }` and `Output::Extended { format, dequant }` for exact untagged `zenpixels::PixelFormat` output.
  Scanline readers now bind their output format at preparation time, refuse mismatched row reads without advancing the cursor, and bound restart-wave memory across borrowed and owned inputs.
- **Consolidated encoder scan, table, and downsampling controls (#349, #377):** Removed redundant configuration setters and preserved explicit progressive scan modes across effort selection. Removed the public `TinyFileMode` enum, `EncoderConfig::{tiny_file_mode, get_tiny_file_mode}`, `EncodePlan::tiny_file_active`, and dead `should_activate_tiny_file_mode*` helpers; exact automatic shared-table selection for small images remains always active internally.
- **Removed built-in CMS (`moxcms`) and `correct_color` (#332) and made `ultrahdr`/`zencodec` CMS backends opt-in (#378):** Removed the `moxcms` feature, `DecodeConfig::correct_color`, `decoder::TargetColorSpace`, and `color::icc::apply_icc_transform{,_f32}` (dropping `moxcms` and `pxfm`, ~3.5 MB of code). Decoupled ICC CMS backends from `ultrahdr` and `zencodec` into selectable `cms-lcms` (Pure safe-Rust `lcms`, preferred when both are enabled) and `cms-moxcms` (`moxcms`, unsafe SIMD) features without exposing `zenpixels-convert` in `zenjpeg`'s public types. Enable `cms-lcms` or `cms-moxcms` if you need ICC profile conversion in `ultrahdr` or `zencodec`; decoders continue returning source-space pixels alongside embedded ICC profiles, and XYB JPEGs still decode to sRGB without a CMS.
- **Double-underscored internal features (#332):** Renamed internal unstable features with a `__` prefix (`boundary-rd` → `__boundary-rd`, `recompress-expert` → `__recompress-expert`, `_dev` → `__dev`) and removed the unused `web-sys` feature. `__`-prefixed features are not covered by semver.
- **Removed unreachable decoder types (#325):** Removed `decoder::DecodedImage` and `decoder::DecodedImageF32`; decodes return `DecodeResult`.
- **Companion `zenyuv 0.3.0` (#379):** Workspace depends on `zenyuv 0.3.0` (which removes `Matrix::WebpEncoder`, dead `SharpYuvConfig::refine_y`/`with_refine_y()`, renames `_dev` → `__dev`, and adds fallible `YuvContext::encode_sharp_420_f32_from_f32`; see `zenyuv/CHANGELOG.md`).

### Added

- **Native 4-component CMYK and YCCK encoding (#368, closes #365):** Added `EncoderConfig::cmyk(quality)` (Adobe APP14 transform `0`, 4:4:4) and `EncoderConfig::ycck(quality, subsampling)` (Adobe APP14 transform `2`, 4:4:4 / 4:2:2 / 4:4:0 / 4:2:0) for `PixelLayout::Cmyk8` (Adobe-inverted `0 = 100% ink, 255 = 0% ink`), plus `JpegEncoderConfig::cmyk` / `JpegEncoderConfig::ycck` for `zencodec` with explicit polarity and CMYK ICC validation. Supports baseline, progressive, restart markers, 16-bit DQT downgrade, and custom/fixed/optimized Huffman tables; verified against libjpeg-turbo `djpeg -strict`.
- **Opt-in `analyzer-offer` chroma-subsampling routing (#370, #371):** Added opt-in `analyzer-offer` feature (`zenjpeg::encoder::content_routing`) for YCbCr `4:4:4` vs `4:2:0` routing from a caller-supplied `zenanalyze-api` offer with tuned Tier-2 routing and zero analyzer implementation or learned-picker dependencies.
- **QYbr perceptual encoding and Q.3 fractional IDCT (#353, #354, #358):** Added `EncoderConfig::qybr` encoding with automatic compact ICC v4 profile embedding, `IdctMethod::Fractional` (Q.3 SIMD decode for YCbCr/QYbr), and `IdctMethod::Auto` (Q.3 except all-1s 4:4:4 Q100) paired with optional neural restoration.
- **Optional neural JPEG artifact restoration:** Added `fast-restoration` and `smart-restoration` features backed by `zensr`.
- **Closed-loop spatial AQ (`MapAq`) and empirical `PatchRdo` auto-lambda (#366, #372):** Added `MapAq` spatial adaptive quantization (normalized by `ScoreScale` with `1.5×` default multiplier bounds), `AutoPick` quality/mode search with `zenpsy-api 0.1.3`, and `PatchRdo` coefficient refinement.
- **Borrowed strided f32 YCbCr planar encoding (#297):** Added `YCbCrPlanarEncoder::push_subsampled_view` for strided f32 `zenpixels::PlanarView` input, preserving chroma alignment across row batches.

### Fixed

- **Encoder input and mode validation (#376):** Reject `XYB` combined with `FixedAnnexK` Huffman tables explicitly instead of silently overriding, and reject non-finite (`NaN`/`±inf`) float encode inputs across byte and streaming encoders.
- **`zencodec` contract-honesty fixes (#367, closes #363):**
  - Enforced standalone `max_width`, `max_height`, and `max_memory` limits consistently on push, streaming, and `output_info()` decode paths, preserving typed `LimitKind` (`Width`, `Height`, `Pixels`, `Memory`, `InputSize`, `OutputSize`, etc.) in `LimitExceeded`.
  - Fixed decoded-view transcodes under `MetadataPolicy::DISCARD_ALL` so they no longer re-emit source ICC/CICP profiles while still stripping safely.
  - Enforced discovery-first header probes and preserved EXIF orientation semantics when `allow_exif = false` (including Ultra HDR reconstruction and controlled decode).
- **Encoder limits and metadata sharing (#348):** Enforced `EncodeRequest` output/memory/dimension limits consistently before allocation and unified metadata segment handling across packed and planar paths.
- **Ultra HDR and color-space correctness (#337, #345, #352):**
  - Refined decode peak bounds, probed XMP gain maps, and added direct `RGBF32` Ultra HDR encoding (#352).
  - Preserved CMYK ink passthrough and decode format preferences across `zencodec` paths, treated CMYK ICC on 1/3-component JPEGs as source metadata, and reported synthesized JPEG alpha as opaque (#345).
  - Fixed Ultra HDR luma gain maps (`encode_ultrahdr_luma`, `encode_ultrahdr_with_curve`) darkening tones below SDR white (`GainMapConfig::new()` boost range now starts at `0.5`).
  - Clamped linear float input to `[0, 1]` instead of tone-mapping above 1 (#317), fixed pre-converted `PixelLayout::YCbCr8`/`YCbCrF32` encoding (#318), and capped linear XYB input at `256` to prevent DC `i16::MIN` saturation (#319).
- **Decoder path parity and robustness (#301, #302, #303, #305, #311, #312, #326, #328, #339, #340, #343, #344):**
  - Fixed float-target scanline readers (`OutputTarget::*F32*`) on rotated readers, format switches, strict scan endings, wave-parallel `Precise` parity, cancellation checks, and `max_memory` accounting.
  - Fixed `scanline_reader()` deblocking (`DeblockMode::Boundary4Tap` / `Auto`) and gray reads (`read_rows_gray*` / `decode_rows(Gray)`) to match `decode()` pixel-for-pixel across orientations and sampling shapes; `DeblockMode::Auto` is now `Boundary4Tap` on every output; CMYK/YCCK gray output returns `UnsupportedFeature` consistently.
  - Aligned restart-marker `Strictness` and truncation handling across one-shot, strip, and wave-parallel decoders; enforced T.81's 10-block interleaved MCU limit under `Strictness::Strict` (`DecodeWarning::InterleavedMcuTooLarge`); fixed arithmetic-coded restart boundaries (#299) and fractional component ratios (3:2, 4:3); fixed trellis saturated DC quantization (#312).
  - Made `parallel` scanline readers serve gray, f32, YCbCr, and component reads bit-identically to single-threaded decode, stay sequential when wave memory exceeds `max_memory`, and reuse coefficient/plane buffers to lower peak decode RAM.

### Performance

- **XYB decode & Huffman clustering:** Avoided closures inside `#[attune]` SIMD decode helpers (~5× faster XYB decode) and added optimal 1/2/3-table Huffman clustering in sequential XYB.
- **Deblocking:** `Boundary4Tap` on 8-bit output is 4–6× faster (~1.3 ms at 2048×1360) with identical pixels.
- **Trellis & scan search:** Vectorized single-pass AC trellis (~2× faster) and RDO band trellis (~1.5–1.8× faster `HybridBaseline`), switched progressive scan search histograms to per-block bitmasks (~2× faster, 2.6× lower peak heap, exact refinement-scan pricing), and switched classic Huffman length construction to a heap (~1.25× faster small `MaxCompression`), all byte-identical except exact refinement-scan pricing.
- **Zero-allocation Sharp YUV & progressive counting buffer (#375):** Eliminated per-call full-frame scratch allocations in `zenyuv` Sharp YUV (`rgb_to_yuv444_y_only` stack chunks + 2-row `SharpYuvWorkspace` strip) and skipped refinement-bit storage in progressive token counting buffers.
- **WASM SIMD128:** Vectorized `zenyuv` RGB→YCbCr 4:4:4/4:2:0 kernels and removed NaN-fixup branches in AQ fuzzy erosion (~1.1–1.3× faster WASM encodes, byte-identical).
- **Cross-tier determinism (#324):** Identical encoder output across FMA tiers with exact tier tests under `__precise-fma`.

### Internal & Tooling

- `zjpeg` (unpublished CLI): `--apply-icc` now converts through `zenpixels-convert` (sRGB only, refuses non-RGB profiles), `--xyb` preserves its XYB ICC profile, added lossless `--trim` opt-in (#314), and deblocked output on the source JPEG block grid (#344).
- Grouped 63 integration tests into five subsystem suites and switched CI to a single `ci` test profile with `nextest` (#335).

## [0.9.1] - 2026-12-15

- Fixed `zencodec` push decoding of `GRAYF32_LINEAR`. Grayscale samples now use the same linear-light values as streaming reads, including padded output rows.
- Fixed Ultra HDR reconstruction when the SDR base carries a synthesized BT.2020 profile with the sRGB transfer curve. Ultra HDR base conversion and `zencodec` linear ICC encoding now use pure-Rust LCMS. Native `.correct_color()` and XYB decoding still use `moxcms`.
- Removed unused test dependencies and excluded research examples, regression data and a duplicate README from the crate package.

## [0.9.0] - 2026-12-10

### Changed

- Drop `ultrahdr-core` completely: power `zenjpeg::ultrahdr` directly on `zenpixels 0.6`, `zenpixels-convert 0.6.1`, `zentone 0.3.0`, `zenmeta 0.1`, and `linear-srgb 0.7.1`; unify `assemble_ultrahdr_jpeg` return type to `zenjpeg::error::Result<Vec<u8>>`; replace `ultrahdr_core::RowDecoder` with `HdrReconstructor`; remove no-op `ToneMapConfig` parameter from `encode_ultrahdr`.
- Adopt published crates.io `zenpixels 0.6`, `zenpixels-convert 0.6.1`, `zencodec 0.2`, `zencodec-io 0.1`, `zencodec-coroutine 0.1`, `zenmeta 0.1`, `linear-srgb 0.7.1`, `garb 0.3.0`, `zentone 0.3.0`, `zenresize 0.4.0`, `enough 0.4.5`, `whereat 0.1.5`, `how-far 0.1.0`, and `zenyuv 0.2.0`.
- Replace positional `JpegIncrementalDecoder::with_stream_threads(usize, f64, usize)` with `StreamThreadConfig` builder; add `Debug` impls to `JpegHeaderBoundNativeEncoder`, `JpegIncrementalDecoder`, and `JpegStreamingDecoder`.
- Support banded `PixelViewMut` decode sinks cleanly in `push_decoder_native`, `push_decoder_direct`, and `JpegIncrementalDecoder`; harden parallel streaming `dri < cols` guard and OOM byte reporting.
- Align XYB `linear_to_srgb_v8` with `linear-srgb 0.7.1` (`f32` fused Horner) for 0-bit scalar/SIMD parity across all tiers.
- Add native planar incremental streaming decode/encode with bounded memory and deferred EOI color finalization.

### Added

- Incremental (sans-I/O) decode: `dyn_incremental_decoder` returns
  `zencodec::helpers::WholeFileIncremental` and `DecodeCapabilities::incremental`
  is declared, so the zencodec-io drivers (files, streams, async sources) serve
  JPEG. The header is reported as soon as it probes; rows come from
  `push_decoder` once the whole file is offered. A native decoder that streams
  baseline MCU rows as bytes arrive is the next step.
- Streaming encode output (zencodec PR 149): `Encoder::begin` starts the row
  encoder and returns an `OutputTiming`. With fixed or custom Huffman tables
  and a sequential scan (`with_huffman(false)` plus `with_progressive(false)`
  or effort 0), the header and its metadata segments are pending at once and
  each MCU row follows as it is encoded, at most `2 x strip height - 1` rows
  behind (31 for 4:2:0, 15 for 4:4:4; measured: first scan bytes after exactly
  that many rows plus one). The bytes equal the one-shot encode's, with and
  without EXIF/XMP, for every strip height tested (`tests/streaming_encode.rs`).
  Optimized tables, progressive scans, XYB/RGB modes, target-quality loops and
  MPF gain-map indexes report `AT_FINISH`. The output-size limit counts bytes
  already handed out. Declares `EncodeCapabilities::streaming_output`.
- `JpegEncoderConfig::with_huffman`: optimized, fixed, Annex K or custom
  tables, overriding the effort preset's choice.
- `EncoderConfig::with_prefer_streaming(true)` (zencodec's codec-agnostic
  request): fixed tables and a sequential scan unless `with_huffman` /
  `with_progressive` chose otherwise; `prefers_streaming()` reports it.
- Streaming-output rules: a failed `begin` leaves the encoder unchanged (it
  used to keep the declared size, so a later `push_rows` silently started a
  non-streaming encode of it); a second `begin` says "called twice";
  `encode`, `encode_srgba8` and `encode_from` refuse after `begin` or
  `push_rows`; an image no taller than the lag reports `AT_FINISH`.

### Changed

- Rows pushed with a known canvas (`with_canvas_size`, now also `begin`) and
  `encode_from` encode with the configuration as given. They were silently
  re-encoded as baseline with fixed Huffman tables, so their output differed
  from `encode` for the same configuration; it now matches it.

### Fixed

- zencodec `Encoder::finish` after a push cut short by the job's stop token
  reported "encoding finished after N rows but image height is H" instead of
  the cancellation. It now checks the stop token first and returns the stop
  reason (`finish_after_a_cancelled_push_reports_the_cancellation`; fails
  without the fix with `Request(Invalid(State))`).
- `EncoderConfig::restart_mcu_rows` documents that the value is a minimum: small
  images get longer segments (at least 64 MCUs, markers at most 0.3% of an
  estimated 0.5 bpp file), down to one segment with no RST markers.
- `BytesEncoder::push` (and so the zencodec `push_rows`) required `rows x
  stride` bytes and rejected a strided view whose last row holds only its
  pixels, which is how a crop of a wider image ends; it now needs
  `(rows - 1) x stride + width x bytes per pixel`. Found by the end-to-end
  streaming bench feeding crops of a 4000x3000 photo
  (`strided_crops_push_without_a_trailing_stride`).
- `JpegEncoderConfig::with_progressive` and `from_preset` were overridden by
  the effort preset applied at encode time (effort 1, the default, always gave
  HybridProgressive): `with_progressive(false)` still wrote a progressive file
  and `from_preset("jpegli_baseline", ..)` a progressive one. Explicit settings
  now outrank the effort preset; a later `with_generic_effort` replaces a
  named preset.

### Added

- **BQuarter-aware XYB subsampling pick in `EncoderConfig::adaptive`** — when
  the adaptive oracle chooses XYB, it now picks Full vs BQuarter from
  zenanalyze's `xyb_bquarter_chroma_loss` (id 139, the per-color-sensitivity-
  weighted B-subsample loss) instead of hardcoding BQuarter. BQuarter stays the
  RD-smart default (wins/ties XYB-Full on ~94% of an all-GPU butteraugli RD
  sweep by spending the saved B-channel bytes on X/Y); the pick escalates to
  Full only where the source has blue-yellow detail the 2× B-subsample would
  drop (`xyb_bquarter_chroma_loss > 4.0`, recovering ~80% of the oracle RD gain
  held-out). Pareto-safe over always-BQuarter. Bumps the zenanalyze dependency
  to `13d40c3b` (adds ids 138/139, computed in the generic `analyze_features`
  path). `adaptive.rs::pick_xyb_b_subsampling`.

- **`recompress` module** — JPEG→JPEG recompression to a target zensim
  Profile A quality with no size regression, merged in from the standalone
  `zenjpeg-recompress` crate (2026-05-29). Single entry point
  `recompress::recompress` routing NoOp / Lossless / Preserve (coefficient-
  domain requant, incl. same-family Robidoux retargeting for
  mozjpeg/ImageMagick) / Tuned / Deblock, with per-encoder calibration
  (libjpeg-turbo, mozjpeg, jpegli) fit on 50 CID22-512 references.
  - **Features:** `recompress` (core router/strategies/calibration; needs
    only `decoder` + `trellis`, no heavy deps — base builds unaffected),
    `recompress-iqa` (the `Budget::MaxIterations`/`MaxTime` closed loop;
    pulls `zensim` for the generation-loss measurement), `recompress-expert`
    (unstable `recompress::expert` internals). The module reaches the
    codec's `pub(crate)` entropy/huffman/foundation/quant internals
    directly — no `__test-utils` exposure.
  - The closed loop's metric is pinned to `ZensimProfile::A` ("Profile A",
    the dial the recompressor targets) — a distinct profile, NOT any
    `PreviewV0_*` variant — and zensim is wired to the in-monorepo local
    crate (0.3.0), which carries Profile A (crates.io 0.2.x dropped it).
    Pinned to the `A` variant, not `latest()`, so a zensim rotation can't
    silently shift the baked tables.
  - Calibration validity confirmed post-integration: a full n=50 3-encoder
    revalidation under the local-zensim Profile A reproduces the committed
    gate **exactly** (turbo 8.6 % / mozjpeg 7.0 % / jpegli 3.6 % under-target,
    0 size regressions, aggregate byte ratios identical to 4 dp) — the
    calibration was always fit against this same local Profile A, and the
    zensim `avx512` default vs the calibration's scalar build flips no cell.
  - New workspace member `zjr-calibrate` (the calibration sweep CLI) and
    `recompress`-gated examples; methodology in
    `docs/recompress/RECOMPRESSION_COMPENDIUM.md`.

## [0.8.7] - 2026-05-28

### Fixed

- JBRD `reset_points` / `extra_zero_runs` emission now matches libjxl bit-for-
  bit. Adds a parallel signed `eobrun_signed: i32` tracker to
  `decode_ac_first_scan_tracked` and `decode_ac_refine_scan_tracked` that
  mirrors libjxl's `*eobrun` semantics from `enc_jpeg_data_reader.cc:602-617`
  (init -1, RST resets to -1, decrement at end of every non-fast-path block,
  EOB branches set to post-line-617 value). The reset_state predicate is now
  `k == Ss && eobrun_signed == 0` — the libjxl-exact condition. Pre-fix
  pushed a phantom reset_point at every AC-scan start AND shifted all
  subsequent indices by -1 from cjxl's emission. Verified on 3 representative
  JPEGs (10-scan progressive, 9-scan progressive, 1-scan baseline): per-scan
  reset_point counts AND cumulative indices now bit-identical to cjxl.
  Closes the +1.99% JBRD bloat regression introduced in 0.8.4-0.8.6 (the
  initial JBRD emission API): 50-file paired A/B `cjxl-rs` vs `cjxl` bench
  shows -0.50pp recovery (+2.15% → +1.65%); 200-file aggregate now +1.24%.

## [0.8.6] - 2026-05-28

### Added

- `BitReader::partial_byte_padding_bits()` returns the current partial-byte
  unconsumed bits in bitstream order (MSB-first), as a `Vec<u8>` of length
  `0..=7`. Read-only — does NOT mutate reader state. Mirrors libjxl's
  `BitReaderState::FinishStream` (`enc_jpeg_data_reader.cc:441-470`)
  `npadbits = bits_left_ & 7` extraction. Used by JBRD-aware decoding
  to capture the per-segment entropy padding bits a JPEG-XL transcoder
  needs to reproduce the source's exact bytes (some encoders pad with
  0-bits instead of the spec-recommended 1-bits).
- `EntropyDecoder::partial_byte_padding_bits()` forwards to the above.
- `JbrdMetadata` extended with two new public fields:
  - `has_zero_padding_bit: bool` — set iff the JPEG contains any non-1
    padding bit at any entropy-segment boundary (per-RST or end-of-scan).
  - `padding_bits: Vec<u8>` — concatenated MSB-first bit sequence across
    every entropy-segment terminator in bitstream order. Empty when
    `has_zero_padding_bit == false` (libjxl's compact-payload pattern,
    `jpeg_data.cc:368-380`).
- `decode_coefficients_with_jbrd_metadata` now populates the new
  `JbrdMetadata` padding-bit fields. Used by jxl-encoder task #11
  to byte-roundtrip baseline JPEGs whose source encoder uses
  non-spec zero-bit entropy padding.
- New tracking parameter on `EntropyDecoder::decode_ac_first_scan_tracked`
  and `EntropyDecoder::decode_ac_refine_scan_tracked`: an additional
  `Option<&mut Vec<u8>>` after the existing `jbrd: Option<&mut JbrdScanInfo>`
  for per-RST padding-bit accumulation. The non-tracked variants
  (`decode_ac_first_scan` / `decode_ac_refine_scan`) are unchanged —
  they continue to pass `None` for both tracking parameters.

### Compatibility

- The 0.8.5 public surface remains additive-compatible. `JbrdMetadata`
  was already declared `#[non_exhaustive]` in 0.8.5, so adding fields
  preserves construction-from-other-crates safety. Existing
  callers that just `.scans` are unaffected.
- The new `EntropyDecoder` tracking-parameter on the two
  `*_scan_tracked` methods IS a signature change, but those methods
  were added in 0.8.5 specifically for libjxl JBRD parity work — no
  other use case exists in tree.

## [0.8.5] - 2026-05-28

### Added

- `Decoder::decode_coefficients_with_jbrd_metadata(data, stop)` returns
  `(DecodedCoefficients, JbrdMetadata)` in a single decode pass. The new
  `JbrdMetadata` carries per-scan `reset_points` (block-scan indices where
  two end-of-block runs occur back-to-back) and `extra_zero_runs` (block
  indices and counts of ZRL symbols preceding a natural EOB in AC-first
  scans). These are the libjxl `JPEGScanInfo` fields a JPEG-XL transcoder
  needs to reconstruct the exact original entropy-coded bitstream from
  DCT coefficients (the "JBRD" box in the JXL spec). Existing
  `decode_coefficients()` / `decode_coefficients_with_extras()` are
  unchanged — zero overhead, no tracking. Used by jxl-encoder's
  `jpeg-reencoding` feature to close known-DIFF cases on progressive
  JPEGs with successive-approximation refinement scans (jxl-encoder task #10).
- New public types `zenjpeg::decoder::{JbrdMetadata, JbrdScanInfo}`.
- New public methods on `EntropyDecoder`:
  `decode_ac_first_scan_tracked` and `decode_ac_refine_scan_tracked` —
  tracking-aware variants that accept an `Option<&mut JbrdScanInfo>`
  parameter. The non-tracked methods (`decode_ac_first_scan` /
  `decode_ac_refine_scan`) are now thin shims that delegate with `None`,
  preserving zero overhead and back-compat.

### Compatibility

- The existing 0.8.4 public surface is preserved unchanged. No struct
  field additions on existing public types, no signature changes on
  existing methods. `DecodedCoefficients` is byte-for-byte identical.
  The new JBRD types live in a separate, additive namespace.

## [Unreleased]

### QUEUED BREAKING CHANGES

- Temporarily remove content-adaptive constructors/types, packed source-feature hooks, Zq variants/metrics, analyzer-seeded targeting, and the `target-zq`, `__picker-research`, `__zensim-research`, `recompress-iqa` features. Preserve the full integration at `to-revisit/zenanalyze` (`66584ad1`). Ordinary JPEG AQ and trellis remain; recompression uses its existing unmeasured one-shot path (`2f82374a`).
<!-- Breaking changes that will ship together in the next minor release.
     Until the next minor ships, keep adding here rather than releasing piecemeal. -->

- `JpegDecoderConfig::cmyk_output_raw(bool)` removed; replaced by
  `cmyk_handling(CmykHandling)` with a non-exhaustive enum (`Passthrough`,
  `BadRgb`). `Passthrough` is the new default — CMYK/YCCK JPEGs emit raw
  4-channel CMYK bytes plus the embedded ICC profile, where previously the
  default was naive (1-C)(1-K) CMYK→RGB conversion (295e7fc3).
- Raw CMYK output uses `zenpixels::PixelDescriptor::CMYK8` (ColorModel::Cmyk)
  rather than aliasing as RGBA8 layout. Callers inspecting the descriptor
  now see a true CMYK pixel format (f8bac4ca).

### Added

- `EncoderConfig::force_restart_markers(bool)` opt-in to emit RST markers in
  progressive mode. Default off — progressive suppresses RST markers because
  they provide no benefit and cost ~10% in overhead (5ddd8fc7).
- Internal-params bundle (`InternalParams`, `ColorPath`) and
  `EncoderConfig::with_internal_params(params)` setter under the new
  `__expert` cargo feature. Mirrors `zenwebp::InternalParams` so external
  pipelines (codec-calibration sweeps, picker training, learned auto-tuners)
  can drive every zen codec through the same shape. Re-bundles existing
  builder methods only — no new public knobs are exposed.

### Changed

- The `analyze` module (image content analyzers — variance, edges, chroma
  sharpness, DCT energy, derived likelihoods) was extracted into the new
  `zenanalyze` workspace crate so other zen codecs can share the same
  oracle-trained feature pipeline. `zenjpeg::analyze::*` paths still work
  via re-export shim — no source changes required for existing callers.
  `zenpixels-convert` is now a transitive dep through `zenanalyze` rather
  than a direct dep of `zenjpeg`.
- `decoder::IdctMethod` and `decoder::DeblockMode` are now public re-exports
  so callers can actually use `DecodeConfig::idct_method()` and `.deblock()`
  (89bb6b28).
- `codec-corpus` upgraded to 1.1.0, now builds on wasm32 (b280e43d).

### Changed

- Progressive mode no longer emits restart markers by default. Screenshots
  and graphics-heavy content are ~10% smaller progressive; parallel decode
  is unaffected because progressive was never parallelizable. Use
  `force_restart_markers(true)` if you need RST markers for decoder-side
  interop (c99bf81e via b0270db9).
- AC refinement tokenization uses SIMD masks across v3/neon/wasm128/scalar
  via magetypes, 13–36% faster progressive encode (67ffdd8c).
- JPEG marker detection uses SIMD `memchr` for the 0xFF scan, and baseline
  JPEGs skip the entropy-section rescan (8b69140a, 5343008d).
- `zenpixels` workspace dep bumped 0.2.2 → 0.2.8 (required for CMYK8).

### Fixed

- `encode_ultrahdr_with_curve` migrated off the retired
  `ultrahdr_core::gainmap::compute::compute_gainmap_tonemap` and
  `ultrahdr_core::gainmap::splitter::*` paths — the splitter (and its
  `LumaToneMap` trait) now lives in `zentone` and is re-exported at
  `ultrahdr_core`'s crate root for back-compat. The encode path now derives
  the SDR base via `LumaGainMapSplitter` then runs `compute_gainmap` on the
  (HDR, SDR) pair. Public API shape unchanged. (closes #16)
- `push_decoder_native` silently returned BGRA for 4-component JPEGs even
  when `cmyk_handling == Passthrough`, because the streaming ScanlineReader
  has no raw-CMYK path. Now falls back to the buffered decoder for that
  case and emits CMYK8 as expected (3cfb4acc).
- Commit `761ba077` silently deleted 543 lines across PR #81 (CMYK raw
  output) and PR #83 (progressive no-restart) while claiming to fix only a
  test path. Both features are restored; main history rewritten to remove
  the ghost-revert, preserving the intended test path fix as a separate
  one-line commit (ef14c3dd).
- Progressive encode path in `progressive.rs` SIMD refinement tokenization
  (0790bc50).
- CI: i686 cross-compile corpus skip, macOS `quality_matrix` temp-file race,
  rustfmt, and clippy `IccMatchTolerance` deprecated-allow (410b1b84).

## [0.8.4] - 2026-04-10

No user-visible changes. Test-harness-only re-release: `quality_matrix`
integration test now falls back to the zenjpeg decoder when `zune-jpeg`
(used as a cross-check reference) fails to decode some cjpegli 4:4:0
output on macOS ARM (b98e05ef).

## [0.8.3] - 2026-04-10

### Added

- **Fused parallel encoder**: `EncoderConfig::encode_bytes_parallel(data, width, height)`
  — single-pass symbol-stream architecture (per-segment quantize →
  frequency merge → cheap Huffman remap). 4.43× speedup on 4K Q85 4:2:0
  (36.4 ms → 8.2 ms) with −0.52% file size from integrated R-D
  optimization. Requires `parallel` feature, RGB8 input, baseline mode
  (ea854b02, d2f5515b).
- Fuzz infrastructure: curated seeds moved to `fuzz/seeds/`, bulk corpus
  gitignored, cargo-fuzz targets in `fuzz/` (98b4eb30, 7f043aa4, c7127b5a).

### Changed

- Bumped `zencodec` to 0.1.13 (26ff91ae).
- Fuzz differential harness upgraded `zune-jpeg` 0.4 → 0.5, restored
  progressive coverage (b7a0d099).

### Fixed

- Bounds-check progressive scanline buffer access (fixes #26, 3f958108).
- Normalize zune output to RGB in `fuzz_differential` (fixes #27, 95350e31).
- Skip progressive JPEGs in `fuzz_differential` to avoid zune-jpeg panic
  (8e68c308).
- Remove unimplemented dead-code SIMD functions (a189691b).
- Clippy warnings across all-features build, `issue27` test, heaptrack
  example, and check-cfg (5d1e93ae, 39ac1a2d).
- Mark `compare_scanline_vs_streaming_standard_444` as ignored pending
  investigation (8480362a).

## [0.8.2] - 2026-04-01

### Fixed

- Use `calloc` for fused parallel RGB output allocation — single zeroed
  allocation instead of `Vec::with_capacity` + fill loop (c7974af1).

## [0.8.1] - 2026-04-01

### Added

- **UltraHDR ISO 21496-1 primary APP2 marker**: encoder now emits the
  version-only APP2 segment in the primary JPEG when ISO format is
  enabled, matching Adobe Photoshop and libultrahdr 0.4.0 canonical
  output (4ff8c758).

### Fixed

- **UltraHDR / gain map security hardening** (4ff8c758):
  - Cap MPF entry count against actual data size (prevents OOM on
    crafted input with inflated `mp_entry_count`, max 256 images).
  - Guard `compute_gainmap_target` against zero primary dimensions.
  - Fix stride overflow in `tonemap_hdr_to_sdr` (`u32` wrap before
    `usize` cast).
  - Fix index overflow in `get_linear_rgb_safe` (saturating arithmetic).
  - Fix SOI/EOI scanning in `find_secondary_jpeg` and
    `find_secondary_jpeg_range` to correctly skip SOS entropy data
    (prevents false EOI matches).
- Pin `moxcms` to 0.8.1; crates.io rejects wildcard versions
  (pre-release commit on v0.8.1 tag).

## [0.8.0] - 2026-04-01

### Breaking Changes

- **`DecodeWarning::RestartMarkerResync` variant fields changed** — the `expected`/`found`
  fields were replaced with a single `count` field for correct RST marker resync reporting

### Changed

- **Progressive JPEG is now the default encoding mode** for both YCbCr and XYB color spaces
  - Progressive encoding produces 3-7% smaller files with no quality loss
  - XYB mode benefits even more: Rust now matches or beats C++ jpegli file sizes
    (previously 2-3% larger in baseline mode, now -0.3% to -4.3% smaller)
  - Use `.progressive(false)` to restore baseline mode if needed
- **Complete `wide` to `magetypes` SIMD migration** across encoder, decoder, and all hot paths
  - All SIMD code now uses archmage/magetypes generic dispatch (AVX2, NEON, WASM128, scalar)
  - Removes `wide` crate dependency from all non-benchmark code paths
- Removed dead trellis parameters (`trellis_use_lambda_weight_tbl`, `trellis_num_loops`)

### Added

- **WASM32 SIMD128 dispatch for forward DCT** and other hot paths
- **Magetypes-generic kernels** for quantize_block, fused_h2v2_box, fused_h2v2_hfancy, ycbcr_to_rgb
- **AVX2 SIMD for h1v2 (4:4:0) chroma upsampling**
- **OrientationHint enum** and `.orientation()` method on DecodeConfig
- **GainMapEncodingFormat control** for UltraHDR encoder
- **UltraHDR ISO 21496-1 API re-exports** (parse/serialize)
- RST marker resync for Balanced/Lenient decoder strictness modes
- Encoder regression test framework (replaces frymire_hash_locked)

### Fixed

- **CRITICAL: bounds-check segment skip to prevent OOB panic** on malformed input
- **CRITICAL: enforce MAX_ICC_PROFILE_SIZE on reassembled ICC profiles** to prevent OOM
- **HIGH: validate SOS/DRI marker lengths** to detect corruption and prevent parser desync
- **HIGH: validate dc_cat <= 16** to prevent huff_extend shift overflow
- Parser hardening: duplicate SOS component detection, DHT >256 symbols check, extraneous bytes handling
- Fused parallel decode now respects DecodeMode::Coefficient (was bypassing coefficient storage)
- Fused parallel h2v2 fancy chroma boundary fixup
- OOB read in rgb_to_ycbcr_8px_fma on last 8-pixel chunk
- UltraHDR gain map metadata placement for libultrahdr compatibility
- i686 compile fixes and test gating

### Performance

- SIMD sRGB transfer function via linear-srgb crate
- Magetypes dispatch eliminates wide crate overhead in hot paths

### Known Issues

- Progressive decoder has issues with very small images (<64 pixels) and some
  subsampled configurations. Use baseline mode (`.progressive(false)`) for reliable
  small image roundtrips. Encoder is unaffected.

## [0.3.1] - 2026-02-01

### Changed

- **`allow_16bit_quant_tables` now defaults to `false`** to match C++ cjpegli CLI behavior
  - At very low quality (Q<25), quantization values can exceed 255
  - With `false` (new default): values are clamped to 255, producing baseline JPEG (SOF0)
  - With `true`: values up to 32767 are allowed, producing extended JPEG (SOF1) when needed
  - C++ cjpegli CLI hardcodes `force_baseline=TRUE`, so this matches that behavior
  - Use `.allow_16bit_quant_tables(true)` to restore previous behavior

### Added

- **Locked values test infrastructure** (`tests/locked_values.rs`)
  - SHA-256 protected CSV files track expected encoder output hashes
  - Separate files per SIMD variant (`values_archmage.csv`, `values_wide.csv`)
  - Compile-time `#[cfg]` selection ensures each build validates its own variant
  - Requires `REGENERATE_LOCKED_VALUES=1` env var to update (always fails to force hash update)

## [0.2.0] - 2026-01-23

Renamed from `zenjpeg` with Quick Start documentation.

### Changed

- **Crate renamed from `zenjpeg` to `zenjpeg`**
  - Import path changed from `use jpegli::` to `use zenjpeg::`
  - After six rewrites and significant divergence from the original jpegli, the new name better reflects this is an independent project

- **`archmage-simd` feature is now enabled by default** for improved performance
  - Provides ~6% faster encoding on x86_64 via token-based safe SIMD intrinsics
  - *Note: As of v0.6+, archmage is a mandatory dependency and this feature flag is a no-op*

### Removed

- **Removed `spin` crate dependency** - Huffman encode tables now use `const fn` initialization
  - Reduces dependency count and improves compile times
  - No functional change; tables are computed at compile time instead of lazily at runtime

---

# Historical changelog from zenjpeg

## [0.11.1] - 2026-01-22

### Fixed

- Updated mozjpeg-rs to 0.5.1

## [0.11.0] - 2026-01-22

### Added

- **UltraHDR support** via `ultrahdr` feature
  - `ultrahdr::encode_ultrahdr()` - Encode HDR images with gainmaps
  - `ultrahdr::reencode_ultrahdr()` - Re-encode existing UltraHDR JPEGs
  - Streaming interfaces for low-memory processing
  - Requires `decoder` feature

### Fixed

- WASM compatibility: replaced `ln()` with polynomial approximation for browser support
- Various clippy warnings

## [0.10.1] - 2026-01-21

### Performance

- Removed unnecessary fuzzy erosion zeroing in AQ computation

## [0.10.0] - 2026-01-21

### Added

- WASM SIMD128 support - builds and runs with `RUSTFLAGS="-C target-feature=+simd128"`
- AArch64 NEON support via `#[multiversion]` runtime dispatch

### Changed

- All SIMD functions now use `#[multiversed]` for portable acceleration across x86_64, AArch64, and WASM

## [0.9.0] - 2026-01-20

### Breaking Changes

- **`EncoderConfig` API redesigned with separate constructors per color mode**
  - New constructors: `EncoderConfig::ycbcr(quality, subsampling)`, `EncoderConfig::xyb(quality, b_subsampling)`, `EncoderConfig::grayscale(quality)`
  - Removed `EncoderConfig::new()` - use the explicit constructors above
  - Removed `.xyb()`, `.grayscale()`, and `.ycbcr(subsampling)` builder methods
  - **Migration**: Replace `EncoderConfig::new(q, sub)` with `EncoderConfig::ycbcr(q, sub)`
  - **Migration**: Replace `EncoderConfig::new(q, sub).xyb()` with `EncoderConfig::xyb(q, XybSubsampling::BQuarter)`
  - **Migration**: Replace `EncoderConfig::new(q, sub).grayscale()` with `EncoderConfig::grayscale(q)`

- **New `XybSubsampling` enum for XYB B-channel subsampling**
  - `XybSubsampling::Full` - No B-channel subsampling (4:4:4)
  - `XybSubsampling::BQuarter` - B-channel at 2x2 downsampled (matches C++ default)

- **Removed deprecated `Quality` methods**
  - Removed `Quality::from_quality()`, `Quality::from_distance()`, `Quality::Traditional()`
  - Use `Quality::ApproxJpegli(f32)`, `Quality::ApproxButteraugli(f32)`, or `Quality::ApproxSsim2(f32)` instead
  - Quality can be passed as `f32` or `u8` directly to constructors (converts to `ApproxJpegli`)

- **`MozjpegTables::generate()` now returns `Box<EncodingTables>`** (was `QuantTableConfig`)
  - Uses `ScalingParams::Exact` since tables are already quality-scaled
  - **Migration**: Use `.tables(MozjpegTables::generate(...))` directly on `EncoderConfig`

- **Deprecated `ChromaDownsampling` in favor of `DownsamplingMethod`**
  - Both enums have the same variants, but `DownsamplingMethod` is the preferred type
  - `ChromaDownsampling` will be removed in a future version

- **Old `Encoder` and `StreamingEncoder` types made internal**
  - These are now `pub(crate)` instead of `pub`
  - Use `EncoderConfig` and its `encode_from_*()` methods instead

### Added

- **Overshoot deringing (enabled by default)**
  - Eliminates ringing artifacts on documents, screenshots, and graphics
  - No quality penalty for photographic content
  - Algorithm pioneered by [@kornel](https://github.com/kornelski) in [mozjpeg](https://github.com/mozilla/mozjpeg)
  - Uses Catmull-Rom spline interpolation to smooth hard edges
  - Disable with `.deringing(false)` if needed (not recommended)
  - See README "Overshoot Deringing" section for technical details

- **`TrellisConfig` API for mozjpeg-compatible trellis quantization** (requires `experimental-hybrid-trellis` feature)
  - `TrellisConfig::default()` - Standard trellis with AC and DC optimization
  - `TrellisConfig::disabled()` - No trellis (fastest)
  - `TrellisConfig::favor_size()` / `TrellisConfig::favor_quality()` - Presets
  - Builder methods: `.ac_trellis()`, `.dc_trellis()`, `.speed_level()`, `.rd_factor()`
  - Use via `EncoderConfig::ycbcr(...).trellis(TrellisConfig::default())`

- **`archmage-simd` feature for token-based safe SIMD**
  - Alternative to `unsafe_simd` using the archmage crate
  - Provides AVX2+FMA intrinsics with compile-time capability tokens
  - New SIMD functions for DCT, color conversion, and AQ computation
  - *Note: As of v0.6+, archmage is a mandatory dependency and this feature flag is a no-op*

- **New encoder methods**
  - `.force_baseline()` - Convenience method for maximum compatibility (SOF0)
  - `.allow_16bit_quant_tables(bool)` - Control extended sequential (SOF1) vs baseline
  - `.get_trellis()` - Accessor for trellis configuration

- **`EncodingTables` struct for quantization table experimentation**
  - `PerComponent<T>` wrapper with named accessors for YCbCr (Y/Cb/Cr) and XYB (X/Y/B)
  - `ScalingParams` enum: `Exact` (no scaling) or `Scaled { global_scale, frequency_exponents }`
  - `EncodingTables::default_ycbcr()` and `::default_xyb()` factory methods
  - Helper methods: `scale_quant()`, `blend()`, `to_quant_config()`, `to_zero_bias_config()`
  - `dct` module with `freq_distance()`, `IMPORTANCE_ORDER`, `to_zigzag()` helpers
  - Use via `EncoderConfig::ycbcr(...).tables(my_tables)` for custom tables
  - See README "Table Optimization" section for research methodology

### Changed

- **SIMD function names now match actual instruction sets used**
  - `extract_r/g/b_sse` → `extract_r/g/b_ssse3` (uses `_mm_shuffle_epi8`)
  - `transpose_8x8_avx2` → `transpose_8x8_avx` (uses only AVX)
  - `forward_dct_8x8_avx2` → `forward_dct_8x8_fma` (uses FMA)
  - `rgb_to_ycbcr_8px_avx2` → `rgb_to_ycbcr_8px_fma` (uses FMA)

- **AQ computation converted to FMA operations**
  - Patterns like `a * b + c` now use `mul_add()` for better precision
  - Tests use relative epsilon (1e-6) to handle FMA hardware differences

### Performance

- **Padded AQ buffers optimization** - 24-50% faster on some encoding paths
  - StreamingAQ now uses MCU-aligned `padded_width` for buffer stride
  - Enables full SIMD processing without edge case scalar fallbacks

### Fixed

- Separated `stride` and `img_width` parameters in AQ modulation for correct edge handling
- `hf_modulation_sum_8x8` now uses consistent 8-pixel rows (buffer is MCU-padded)

## [0.8.1] - 2026-01-19

### Added

- **`YCbCrPlanarEncoder` now fully implemented** for video pipeline integration
  - Previously `finish()` returned an error - was a stub
  - Uses streaming architecture with internal partial strip buffering
  - Push any number of rows - buffers internally until MCU-aligned (8 rows for 4:4:4, 16 for 4:2:0)
  - Automatic chroma downsampling when pushing full-resolution Cb/Cr planes
  - Supports ICC profile, EXIF, and XMP metadata injection
  - 13 comprehensive tests added

### Fixed

- **`ZeroBiasConfig::Default` now properly auto-selects based on color mode**
  - Previously always used YCbCr perceptual tables even in XYB mode
  - Now correctly uses: YCbCr tables for YCbCr mode, XYB tables (0.5/0.5) for XYB mode
  - This matches C++ jpegli behavior exactly

## [0.8.0] - 2026-01-18

### Breaking Changes

- **`ZeroBiasConfig` enum redesigned for clarity**
  - `Perceptual` renamed to `Default` - uses YCbCr perceptual tables
  - New `YCbCr` variant - alias for Default (explicit clarity)
  - New `Xyb` variant - use XYB 0.5 tables (for experimentation)
  - `Disabled` and `Custom` remain unchanged
  - **Migration**: Replace `ZeroBiasConfig::Perceptual` with `ZeroBiasConfig::Default`

## [0.7.3] - 2026-01-18

### Fixed

- **Critical XYB color conversion bug in SIMD inplace functions**
  - Three SIMD inplace functions had incorrect scaling formulas causing severe color distortion
  - Affected: `srgb_to_scaled_xyb_planes_simd_inplace`, `srgb_to_scaled_xyb_planes_simd_rgba_inplace`, `srgb_to_scaled_xyb_planes_simd_bgra_inplace`
  - Bug: Used `val * scale + offset` instead of correct `(val + offset) * scale`
  - B channel additionally missing `- y` term: used `b * scale + offset` instead of `(b - y + offset) * scale`
  - Impact: X channel error up to 33%, B channel (blue) significantly darkened
  - Non-inplace SIMD functions (`srgb_to_scaled_xyb_planes_simd`, etc.) were already correct

### Added

- Unit tests for B channel scaling verification (`test_b_channel_*`)
  - `test_b_channel_scaling_formula` - verifies correct scaling math
  - `test_b_channel_simd_inplace_vs_scalar` - SIMD matches scalar reference
  - `test_b_channel_rgba_bgra_inplace_vs_scalar` - RGBA/BGRA variants
  - `test_b_channel_blue_heavy_colors` - tests where bug was most visible

## [0.7.2] - 2026-01-18

### Breaking Changes

- **`QuantTableConfig` now has separate `cb` and `cr` fields** instead of shared `chroma`
  - `CustomBase { luma, chroma }` → `CustomBase { luma, cb, cr }`
  - `Exact { luma, chroma }` → `Exact { luma, cb, cr }`
  - Allows independent control of blue and red chroma quantization

### Added

- **`ZeroBiasConfig` API** for controlling coefficient rounding during quantization
  - `ZeroBiasConfig::Perceptual` (default) - quality-aware perceptual tuning
  - `ZeroBiasConfig::Disabled` - no zero biasing
  - `ZeroBiasConfig::Custom { luma, cb, cr }` - full control with per-component (mul, offset) arrays
  - New `.zero_bias(config)` builder method on `EncoderConfig`

- **`encoder::tables` module** exposing default quantization and zero-bias tables
  - `BASE_QUANT_YCBCR`, `BASE_QUANT_XYB`, `BASE_QUANT_STD` - base quantization matrices
  - `ZERO_BIAS_MUL_YCBCR_LQ/HQ`, `ZERO_BIAS_OFFSET_*` - zero-bias tables
  - Helper functions: `luma_from_192()`, `cb_from_192()`, `cr_from_192()`, `pack_192()`
  - Enables users to modify defaults rather than starting from scratch

## [0.7.1] - 2026-01-18

### Performance

- **59% faster linear RGB encoding** (RgbF32Linear, Rgb16Linear, etc.)
  - SIMD-accelerated linear→sRGB conversion using `linear-srgb` crate
  - 8-wide f32x8 processing with `#[inline(always)]` for hot paths
  - Optimized memory loads with `bytemuck::pod_read_unaligned`
  - 1024×1024 RgbF32Linear: 41ms → 17ms (2.4x faster)

### Changed

- Updated `linear-srgb` to 0.3.1 (improved SIMD performance)
- Updated `whereat` to 0.1.3

## [0.7.0] - 2026-01-18

### Breaking Changes

- **`EncoderConfig::new()` now requires quality and subsampling parameters**
  - Before: `EncoderConfig::new().quality(85)`
  - After: `EncoderConfig::new(85, ChromaSubsampling::Quarter)`
  - This makes quality and subsampling explicit required choices

- **Error type restructured with hierarchical categories**
  - Errors now use `thiserror` with location tracking (`#[track_caller]`)
  - Error variants reorganized into logical groups
  - No longer `Clone` or `PartialEq` (now contains stack traces)

- **`.exif()` method signature changed**
  - Before: `.exif(raw_bytes)` accepting `impl Into<Vec<u8>>`
  - After: `.exif(Exif::raw(bytes))` or `.exif(Exif::build().orientation(...))`
  - Compile-time separation between raw bytes and field-based building

### Added

- **Type-safe EXIF builder** with compile-time separation of raw vs field modes
  - `Exif::raw(bytes)` - use raw TIFF bytes
  - `Exif::build().orientation(Orientation::Rotate90).copyright("© 2024")` - build from fields
  - `Orientation` enum with all 8 EXIF orientation values
  - `ExifFields` builder for orientation and copyright tags

- **XMP metadata support**
  - `.xmp(data)` method on `EncoderConfig` for embedding XMP metadata
  - Proper APP1 marker with Adobe XMP namespace

- **Performance improvements**
  - Optimized Huffman encoding hot path (SIMD frequency collection)
  - Reduced memcpy overhead in streaming encoder
  - Lazy error evaluation in entropy encoder (13% speedup)

### Fixed

- Dead code warning for prerelease decoder API
- Build failures across targets and features
- Quality formula alignment with C++ jpegli

## [0.6.0] - 2026-01-15

_Internal refactoring release - no public API changes_

## [0.5.0] - 2026-01-14

_Internal refactoring release - no public API changes_

## [0.4.1] - 2026-01-11

### Added

- CI workflow testing on 6 platform targets (Linux/macOS/Windows x x64/ARM64)
- Benchmark tracking workflow with regression detection

## [0.4.0] - 2026-01-11

### Added

- **JpegEncoder API**: New recommended encoder with row-by-row input
  - `JpegEncoder::new(width, height).start()` - Builder pattern for configuration
  - `push_row()` / `push_rows()` - Incremental row input
  - `push_row_with_stop()` / `push_rows_with_stop()` - With cancellation support
  - `encode_all()` - Convenience method for single-call encoding
  - `estimate_memory_usage()` - Predict peak memory before encoding
  - ~50% lower peak memory vs legacy Encoder
  - 16-20% faster than legacy Encoder at 1080p+ resolutions
  - Full progressive mode support
- Multi-decoder compatibility test: validates zenjpeg output works with jpeg-decoder, zune-jpeg, and mozjpeg
- Butteraugli-based quality thresholds in decoder compatibility tests
- **Quality conversion API**: `QualityConversion` and `QualityComparisonMetric` for matching other encoders
  - `QualityConversion::mozjpeg_equivalent()` - Convert mozjpeg quality to equivalent jpegli quality
  - `QualityConversion::try_mozjpeg_equivalent()` - Same but returns `None` for unmapped values
  - Supports DSSIM, SSIMULACRA2, and Butteraugli metrics
  - Pre-computed tables for 4:4:4 and 4:2:0 subsampling modes
- `Encoder::jpegli_quality()` - Explicit method for setting jpegli native quality
- `Encoder::equivalent_quality()` - Set quality by matching another encoder

### Changed

- Updated butteraugli to 0.3.1 with `unsafe-perf` feature for 1.5x faster quality metrics
- Updated zune-jpeg to 0.5 (API changes for ZCursor wrapper)
- Updated mozjpeg-rs to 0.2.5
- Updated `enough` crate to 0.2.0 (Stopper moved to `almost-enough` crate)
- All encoder allocations are now fallible (returns `Error::AllocationFailed` instead of panicking)
- Eliminated HuffmanEncodeTable/HuffmanDecodeTable clones in hot paths

### Deprecated

- **`Encoder` struct** - Use `JpegEncoder` instead for better performance and lower memory usage
- `Encoder::quality()` - Use `jpegli_quality()` or `equivalent_quality()` instead

### Fixed

- Strip encoder edge padding for grayscale parity with full-plane encoder
- Progressive non-interleaved block count for non-MCU-aligned images
- Handle UnexpectedEof in progressive DC scans

### Notes

- **Decoder Laplacian biases (expected behavior)**: The zenjpeg decoder produces slightly
  different output than standard decoders (jpeg-decoder, zune-jpeg) because it uses Laplacian
  dequantization biases matching C++ djpegli. This shifts reconstructed values toward zero
  and typically improves quality for photographic content. For synthetic test images, this
  may result in higher (worse) butteraugli scores vs the original, but this matches the
  intended C++ jpegli behavior.

## [0.3.0] - 2026-01-02

### Added

- XYB progressive mode: proper support with APP14 Adobe marker and ICC profile embedding
- Restart marker sequence validation (RST0-RST7 cycling) matching libjpeg behavior

### Changed

- **BREAKING**: Renamed feature `hybrid-trellis` to `experimental-hybrid-trellis`
  - This feature is experimental and its parameters are not statistically validated
- Renamed dependency `mozjpeg-oxide` to `mozjpeg-rs`
- Updated hybrid trellis documentation with caveats about limited testing

### Fixed

- Restart marker decoding: explicit marker validation instead of silent skip
- Decoder now properly resets DC predictors and aligns to byte boundary at restart intervals

## [0.2.0] - 2025-12-28

### Added

- APP14 Adobe marker for XYB mode, improving decoder compatibility ([google/jpegli#135](https://github.com/google/jpegli/pull/135))
- `#[non_exhaustive]` attribute on all public enums for API stability:
  - `ColorSpace`, `PixelFormat`, `SampleDepth`, `Subsampling`, `JpegMode`, `Quality`
- `DecodedImage` helper methods: `dimensions()`, `bytes_per_pixel()`, `stride()`
- Re-exports at crate root: `JpegMode`, `Subsampling`, `DecodedImage`

### Changed

- Internal modules (`huffman`, `dct`, `entropy`, etc.) are now `#[doc(hidden)]`
  - Still accessible but not part of stable public API
- Renamed dependency from `butteraugli-oxide` to `butteraugli`

### Fixed

- Progressive JPEG decoder: AC refinement ZRL handling
- DC prediction in XYB Huffman table optimization

## [0.1.0] - 2025-12-27

### Added

- Initial release
- Pure Rust JPEG encoder with jpegli-compatible output
- Baseline and progressive JPEG encoding
- Adaptive quantization for perceptual optimization
- XYB color space support with ICC profile embedding
- Chroma subsampling: 4:4:4, 4:2:2, 4:2:0, 4:4:0
- Optimized Huffman table generation
- JPEG decoder with ICC profile support
- Optional CMS backends: lcms2, moxcms
- SIMD acceleration via `wide` crate
- Butteraugli quality metric integration

[0.4.0]: https://github.com/imazen/zenjpeg/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/imazen/zenjpeg/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/imazen/zenjpeg/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/imazen/zenjpeg/releases/tag/v0.1.0
