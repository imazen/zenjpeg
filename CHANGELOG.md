# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenjpeg/latest?style=flat-square)](https://github.com/imazen/zenjpeg/releases)

All notable changes to zenjpeg are documented here. Earlier history
(pre-2026-06) lives in `git log` and `docs/TUNING_HISTORY.md`.

## [Unreleased]

- Added opt-in `analyzer-offer` feature (`zenjpeg::encoder::content_routing`) for YCbCr chroma-subsampling routing (`4:4:4` vs `4:2:0`) from a caller-supplied `zenanalyze-api` offer. Depends solely on `zenanalyze-api` with zero analyzer implementation or learned-picker dependencies. On a 30-image full-resolution panel (120 encodes per arm, independently decoded with `djpeg 3.2.2`, 0 errors), routing crisp colored UI/text/hybrid screenshots to `4:4:4` while keeping photographs and smooth low-chroma artwork on `4:2:0` changes multi-metric BD-rate vs stock `4:2:0` by `-1.37%` on stock encodes (4/7 metrics, 9/30 images; 11 routed) and from `-2.73%` to `-3.88%` with `PatchRdo` (7/7 metrics vs stock `4:2:0`, same win count as unrouted `PatchRdo`). The non-photo thresholds were calibrated on a disjoint 350-image set (`0/192` photo false positives); the chroma-edge threshold (`>= 12.0`) was selected on the 30-image panel (the pre-fixed gate gave `-1.13%` stock and `-3.58%` with `PatchRdo`). No photo in the 30-image panel was routed to `4:4:4`.
- Fixed float-target scanline readers (`OutputTarget::*F32*`) on several entry points:
  - `read_rows_components16` on a rotated reader panicked on valid files; it now returns `UnsupportedFeature`, as the integer reader does.
  - `read_rows_components16`, `read_rows_cmyk16` and `read_rows_ycbcr_native_i16` after float rows silently skipped rows; they now refuse the switch, as the other reads do.
  - Rotated readers reported component IDs `[0, 0, 0]`.
  - `Strictness::Strict` float rows accepted a scan with no marker after it.
  - `LinearF32Precise` and `SrgbF32Precise` rows depended on the thread count: the wave-parallel route rounded them through 8-bit rows.
  - A float batch could return `Ok` after cancellation was requested between its rows.
- `max_memory` now covers the bias history of rotated Precise rows and the RGB image behind float gray output of RGB and XYB frames. `estimate_decode`'s upper bound for float formats includes that image.
- A wave-parallel reader's first `read_rows_ycbcr_native_i16` releases its RGB rows instead of holding both. A failed wave plane allocation no longer leaves a partial set behind for a retry to index.

- Fixed `scanline_reader()` with `DeblockMode::Boundary4Tap` (or `Auto` / `AutoStreamable`) returning different pixels from `decode()`. Streaming readers filtered each component before upsampling and moved only one side of each MCU-row boundary; buffered readers (CMYK, XYB, 4:1:1 and other shapes) and `Auto` gray reads at low quality were not filtered as `decode()` filters them. Every reader now filters RGB or gray rows after conversion, as `decode()` does, so 8-bit rows are identical from both paths, cropped or not.
  - `Auto` no longer makes `scanline_reader()` buffer the whole image at low quality; 8-bit `Auto` is `Boundary4Tap` on both paths.
  - Under an active filter, raw component reads (`read_rows_components16`, `read_rows_cmyk16`) return `UnsupportedFeature`, and `read_rows_ycbcr_native_i16` returns the unfiltered planes.
- `DeblockMode::Auto` is `Boundary4Tap` on every output; it no longer switches f32 decodes to Knusperli at low quality. Request `Knusperli` explicitly for it.
- `Boundary4Tap` on 8-bit output is 4-6x faster (about 1.3 ms at 2048x1360, down from 5-8 ms), with identical output. A NaN `BoundaryStrength` no longer panics `deblock::filter_interleaved_u8_boundary_4tap`.
- The progressive scan search and trellis RDO (`MozjpegMaxCompression`, `HybridMaxCompression`, `ProgressiveScanMode::ProgressiveSearch`) now price refinement scans exactly as the encoder codes them. Some encodes with these settings change: -0.19% to +0.01% in size on the measured corpus, with SSIMULACRA2 unchanged (81.439 vs 81.441 mean over the 9 encodes whose pixels changed). Other settings produce identical output.
- Fixed scanline gray reads (`read_rows_gray8`, `read_rows_gray16`, `read_rows_gray_f32`, `read_rows_gray_linear_f32`) and `decode_rows(Gray)` returning different pixels from `decode(Gray)`. Readers that hold decoded RGB took the luma of that RGB instead of the Y plane, up to 30 levels off. These readers cover every YCbCr frame under an orientation transform (including ordinary 4:2:0 files with an EXIF orientation under `auto_orient`), sampling shapes the strip does not serve (4:1:1, fractional, asymmetric), and Knusperli deblocking. They now decode the gray output on their first luma read, so gray rows match `decode(Gray)` on every entry point. A reader that never reads gray pays nothing.
- Gray output from CMYK and YCCK frames now returns `UnsupportedFeature` on every entry point, as jpegli and libjpeg-turbo do: scanline gray reads, `decode_rows(Gray)`, and `decode(Gray)` / `decode_into(Gray)` on 12-bit and lossless frames. They used to return the luma of an unmanaged CMYK to RGB conversion; 8-bit `decode(Gray)` already refused. Read RGB or CMYK rows instead.
- Restart markers now follow `Strictness` on every decode path. A misnumbered restart marker decodes with `DecodeWarning::RestartMarkerResync` at every level but `Strict`, which refuses it. Before, scanline, multi-component and lossless readers refused it at every level, and parallel and wave-parallel decoding accepted it under `Strict`. Truncated scans agree across paths too: `Strict` scanline readers refuse a cut scan instead of zero-filling it, wave-parallel readers refuse a scan with no EOI, and parallel decoding of a scan a marker cuts short returns the sequential decoder's pixels.
- **Breaking:** zenjpeg no longer does colour management. The `moxcms` feature, `DecodeConfig::correct_color`, `decoder::TargetColorSpace` and `color::icc::apply_icc_transform{,_f32}` are removed. Decoders return pixels in the file's colour space with its ICC profile (`DecodeResult` extras, `read_info(..).icc_profile()`); convert with a CMS such as `zenpixels-convert` (`ConvertPolicy::with_cms`). XYB JPEGs still decode to sRGB without a CMS. Dropping the feature removes `moxcms` and `pxfm` (about 3.5 MB of code) from builds that enabled it.
- **Breaking:** Internal features renamed with a `__` prefix: `boundary-rd` → `__boundary-rd`, `recompress-expert` → `__recompress-expert`, `_dev` → `__dev`. `__`-prefixed features are unstable and not covered by semver.
- **Breaking:** Removed the `web-sys` feature. It enabled an optional dependency that no code used.
- zjpeg (unpublished CLI): `--apply-icc` converts through zenpixels-convert and accepts only `srgb`; the `p3` and `rec2020` targets wrote pixels with the source profile stripped, which mislabelled them.
- zjpeg: `--apply-icc` refuses files whose profile is not RGB (Gray, CMYK). It used to strip those profiles without converting the pixels, relabelling them as sRGB.
- zjpeg: `--xyb` keeps the XYB ICC profile under `--strip icc` and `--apply-icc`; both used to strip it, leaving files whose colours ICC-aware decoders could not read.
- Fixed Ultra HDR luma gain maps (`encode_ultrahdr_luma`, `encode_ultrahdr_with_curve`) restoring tones below SDR white too bright, by up to 0.76 stops: `GainMapConfig::new()` now starts the boost range at 0.5 instead of 1.0, so the map can darken the levels the luma curve brightens.
- Removed `decoder::DecodedImage` and `decoder::DecodedImageF32`. Nothing could create or return either; decodes return `DecodeResult` (`pixels_u8`/`into_pixels_u8`, `pixels_f32`/`into_pixels_f32`, `extras`, `warnings`).
- Sped up wasm32 (SIMD128) encodes that use adaptive quantization: the AQ fuzzy erosion no longer compiles `f32::min/max` to slow NaN fix-up sequences. In Chromium (V8) at 1 MP, ~1.3x faster encodes without trellis and ~1.1x faster default encodes, byte-identical output.
- Fixed pre-converted YCbCr input. `PixelLayout::YCbCr8` was converted to YCbCr a second time, as if it were RGB, and `PixelLayout::YCbCrF32` was sized as 3-byte RGB, so every push failed. Both now encode as given; `PixelFormat::from(PixelLayout::YCbCrF32)` returns `RgbF32`. Pre-converted f32 samples (planar and `YCbCrF32`) are clamped to [0, 255.5], NaN to 0; out-of-range values used to quantize to `i16::MIN` and write unreadable files.
- Fixed XYB encodes of linear float input that produced unreadable files: samples far above white (1e30, `f32::MAX`, infinity) and negative samples beside large ones, such as (-531, 256, 0), saturated a DC coefficient to `i16::MIN` (a panic in debug builds). Linear XYB input is now clamped to [0, 256]; within that range every coefficient fits XYB's SOF1 frames.
- `Strictness::Strict` now rejects interleaved scans with more than the 10 blocks per MCU that T.81 allows, as libjpeg-turbo and jpegli do. Other levels still decode them and report the new `DecodeWarning::InterleavedMcuTooLarge`.
- Fixed incorrect pixels after restart markers in arithmetic-coded JPEGs (#299).
- Added `YCbCrPlanarEncoder::push_subsampled_view` for strided f32 `zenpixels::PlanarView` input. It borrows the planes directly and preserves chroma alignment across row batches. All planar methods expect centered Y, Cb and Cr samples.
- Sped up classic (progressive / mozjpeg-style) Huffman code-length construction, which histogram clustering and the progressive scan search run many times: up to ~20% faster `MozjpegMaxCompression` encodes of small images and ~5% faster small progressive encodes, byte-identical output.
- Sped up the progressive scan search (`MozjpegMaxCompression`, `HybridMaxCompression`, `ProgressiveScanMode::ProgressiveSearch`): its histogram estimates now work from per-block bitmasks, up to ~2x faster encodes with byte-identical output.
- Sped up the sequential RDO trellis pass (`HybridBaseline`, and the first pass of `HybridMaxCompression`) with exact SIMD: ~1.5-1.8x faster `HybridBaseline` encodes and ~1.15x faster `HybridMaxCompression` encodes, byte-identical output.
- Sped up the single-pass AC trellis (Mozjpeg presets, explicit `.trellis(...)`, streaming encodes with trellis, and Hybrid presets above the 128 MiB RDO raw-DCT cap, e.g. 24 MP 4:4:4) with exact SIMD: up to ~2x faster encodes, byte-identical output.
- Fixed misplaced samples in JPEGs with fractional component ratios such as 3:2 and 4:3. Nearest and triangle upsampling now follow the frame geometry.
- With `parallel`, multithreaded scanline readers of baseline 4:2:0 / 4:2:2 JPEGs with restart markers (nearest-neighbour chroma) now serve `read_rows_gray8`, `read_rows_gray16`, `read_rows_gray_f32`, `read_rows_gray_linear_f32`, `read_rows_ycbcr_f32`, `read_rows_rgba_f32` and `read_rows_components16` instead of returning `UnsupportedFeature`. Output is bit-identical to `num_threads(1)`. Entropy decoding and the IDCT run on the thread pool: on a 4096x4096 4:2:0 photo, `read_rows_gray8` takes 13.6 ms against 29.4 ms with one thread and `decode_rows(Gray)` 25 ms against 40 ms; float reads gain about 8%, since their conversion runs on the reading thread.
- Parallel scanline readers no longer fail with "internal error: wave decode ended before the last row" on baseline files cut off before their last restart marker. Those files now decode as with `num_threads(1)`: the missing rows are padded or refused, as the strictness says.
- Scanline readers: `read_rows_ycbcr_native_i16` after a row read that stopped inside an MCU row now resumes row reads after the MCU rows it served. Before, the single-thread reader returned rows from that point while counting from the old cursor, dropping the frame's last rows, and the parallel reader served the wrong MCU row or panicked.
- Parallel scanline readers stay sequential when one restart segment exceeds the ~6 MB wave buffer or a wave would exceed `max_memory`, and size 4:2:2 waves by their planes. Empty or past-the-end plane reads no longer allocate.
- Decode estimates account for output precision, MCU padding, progressive side tables and float planes. Streaming estimates distinguish a reusable row batch from collected output. Float reconstruction now charges its planes and output to `max_memory`.
- Progressive row decoding now transfers coefficient storage in place, removing a temporary component-sized allocation. Full-sampling CMYK and YCCK conversion reuses four eight-row planes.

## [0.9.1] - 2026-12-15

- Fixed `zencodec` push decoding of `GRAYF32_LINEAR`. Grayscale samples now use the same linear-light values as streaming reads, including padded output rows.
- Fixed Ultra HDR reconstruction when the SDR base carries a synthesized BT.2020 profile with the sRGB transfer curve. Ultra HDR base conversion and `zencodec` linear ICC encoding now use pure-Rust LCMS. Native `.correct_color()` and XYB decoding still use `moxcms`.
- Removed unused test dependencies and excluded research examples, regression data and a duplicate README from the crate package.

## [0.9.0] - 2026-12-10

- Drop `ultrahdr-core` completely: power `zenjpeg::ultrahdr` directly on `zenpixels 0.6`, `zenpixels-convert 0.6.1`, `zentone 0.3.0`, `zenmeta 0.1`, and `linear-srgb 0.7.1`, with unified `zenjpeg::error::Result` on `assemble_ultrahdr_jpeg`, `HdrReconstructor`, and `#[non_exhaustive]` `GainMapConfig` builders.
- Adopt published crates.io `zenpixels 0.6`, `zenpixels-convert 0.6.1`, `zencodec 0.2`, `zencodec-io 0.1`, `zencodec-coroutine 0.1`, `zenmeta 0.1`, `linear-srgb 0.7.1`, `garb 0.3.0`, `zentone 0.3.0`, `zenresize 0.4.0`, `enough 0.4.5`, `whereat 0.1.5`, and `how-far 0.1.0`.
- Replace positional `JpegIncrementalDecoder::with_stream_threads(usize, f64, usize)` with `StreamThreadConfig` builder; add `Debug` impls to `JpegHeaderBoundNativeEncoder`, `JpegIncrementalDecoder`, and `JpegStreamingDecoder`.
- Support banded `PixelViewMut` decode sinks without panicking (`push_decoder_native`, `push_decoder_direct`, `JpegIncrementalDecoder`), fix parallel streaming `dri < cols` guard and OOM size calculation, and clear `--features parallel` dead-code warnings.
- Bump companion `zenyuv` crate to `0.2.0` (strided plane API, `#[non_exhaustive]` `SharpYuvConfig` with builder setters, and pre-release polish).
- Finalize incremental JPEG color against primary-image metadata at EOI.
  Deferred packed collectors can receive early rows. Legacy sinks receive
  the authoritative descriptor after buffered decode.
- Add a header-bound native planar writer. Early output uses the ordinary
  checked header, and decoder completion must match its color and retained
  metadata before the writer returns EOI.

- Remove the independently proven unreachable arrival-rate finite check after
  restart integration (`131bc97d`); retain zero-duration handling and unchanged
  adaptive scheduling arithmetic and assertions.

- Extend restart scanner/native-wave admission and delivery witnesses with
  independent decode, exact planar/marker comparisons and unchanged refusals.

- Exercise native grid/declaration refusals, sequencing and batch fallbacks,
  strip cancellation, sink errors and direct-buffer mismatches with paired
  valid outputs and unchanged codec/oracle assertions.

- Run the existing native, batch, Gray, adaptive and fancy-row streaming
  witnesses in package coverage, sharing their exact samples, stride checks
  and independent decoder oracles with the standalone tool.

- CI fetches public dependencies without a personal-token URL rewrite, preserving all platform and parity jobs.


- Gate private native-streaming helpers with their adapter features while retaining parallel restart scanning and scanner unit tests; default-feature strict Clippy remains enforced (`c718c91c`).


### QUEUED BREAKING CHANGES

- Reconstruct gain maps through the borrowed zenpixels 0.6 `ImageView`, with
  the same pending orientation registered on base and map before baking.
  Keep the legacy UltraHDR test oracle on its original immutable core source.
  Verified rational metadata, ICC/gamut, streaming reconstruction and all eight
  orientations with unchanged assertions; API snapshots reflect the 0.6 raster types.
- Adopt the zenpixels 0.6 and unpublished zencodec 0.2 pixel contracts (including Stage A2
  `zenmeta` split and Stage C2-light/C4 `RowEncoder` / `with_fidelity`).
  Gain-map XMP writing returns a typed error when the parameters cannot be
  represented.
- Pre-release public API polish:
  - `Error` is now an opaque `#[non_exhaustive]` newtype (inner `At<ErrorKind>` field is private; use `.kind()`, `.into_kind()`, `.at()`, `.into_at()`).
  - `DecodeConfig`, `DecodeResult`, `GainMapResult`, and `JpegInfo` fields are now private with getters (`DecodeConfig::get_*`, `DecodeResult::{width,height,format,gain_map,take_gain_map,into_pixels_u16}`, `GainMapResult::{jpeg,into_jpeg,pixels,into_pixels,width,height}`, `JpegInfo::*`) and `#[non_exhaustive]`. `DecodeConfig::output_format` now accepts `impl Into<Option<PixelFormat>>`.
  - Removed dead `DecodeInfo`, unused `JpegEncoding`/`JpegDecoding` aliases, and `JpegDecoderConfig::job_static`; renamed `JpegDecoderConfig::deblock` → `with_deblock`, `cmyk_handling(self, ...)` → `with_cmyk_handling`, and `is_cmyk_handling(&self)` → `cmyk_handling(&self)`.
  - Re-exported `decoder::{OrientationHint, ParallelStrategy, DecodedPixels, OwnedDecodedPixels, JbrdMetadata}` and `encoder::{EncoderSegments, EncodingTables}`; added `#[non_exhaustive]` on `Strictness`, `CropRegion`, `DecodedPixels`, `OwnedDecodedPixels`; added `#[must_use]` on `DecodeConfig`, `JpegEncoderConfig`, `JpegDecoderConfig`; added `Debug` impls on `JpegEncodeJob`, `JpegDecodeJob`, `JpegEncoder`, `JpegDecoder`.
  - Fixed `JpegEncoderConfig::with_subsampling` wiping other configured settings, made `EncoderConfig::progressive()` / `huffman()` order-independent, fixed `auto_optimize(false)` to clear trellis while `auto_optimize(true)` preserves explicit Huffman strategy, and wired cancellation checks into `JpegDecodeJob::probe` and `output_info`.

### Sequential streaming

- Refuse native multi-scan color before whole-file fallback while preserving
  ordinary incremental decoding. Compile complete native HTTP-body caller
  examples with lazy sampling discovery and explicit EOF; pin the pixel cohort
  to reviewed git `15c63d81`. (`d4959918`)
- Lend native Y/Cb/Cr or Gray8 strips through zenpixels 0.6; bypass RGB conversion
  and resampling for compatible native re-encoding. Reconstruct RGB directly
  into caller-owned strided buffers when requested. (`4d0ca864`)
- Stream triangle-upsampled sequential RGB with one MCU row of chroma lookahead.
  Incrementally scan RST boundaries and choose native restart decode/encode
  batches from measured ingress speed and ready work. (`4d0ca864`)
- Encode complete fixed-Huffman sequential restart segments concurrently with
  continuous AQ context and reusable bitwriters. Add `restart_mcu_rows_exact`
  for checked, exact DRI cadence without changing the normal overhead heuristic.
  (`4d0ca864`)

- Harden restart wave geometry and global modulo-eight numbering before
  dispatch; preserve configured restart recovery through serial continuation.
  Reject surplus boundaries and handle opening RST fill bytes. (`4d38d79e`)
- Validate full U8 packing, absolute chroma phase and JPEG-compatible siting
  centrally before any native single/batch strip processing. Unspecified
  siting retains the JPEG-centered default. (`4d38d79e`)
- Keep native batches, wave buffers, owned worker strips, geometry tables and
  marker capacities charged during subsequent input/metadata growth; bound
  marker allocation before reserve. Widen exact DRI products before checked
  u16 narrowing. Pin the pixel source to git `31d2025e`. (`4d38d79e`)
### Added

- The `zencodec` adapter resolves shared effort and decode-complexity requests
  for JPEG. It supports adaptive presets, baseline output with optimized or
  fixed Huffman tables, and `encoder::JpegCustomParams` for JPEG-specific
  settings. Operating points report effective settings and can be replayed
  through concrete and type-erased jobs.

### Performance

- Compact retained raw DCT buffers for adaptive/trellis RDO from `Block8x8f`
  (256 B/block) to `[i16; 64]` (128 B/block) with SIMD packing, cutting 8.06 MPx
  4:4:4 `Default` peak heap by 27.0% (`179.86M -> 131.34M` via `heaptrack`).
- Speed up progressive/hybrid AC & DC trellis DP (`best_below` fast paths,
  `last_nz` truncation, `active_prev` nonzero tracking, hoisted
  `BlockLambdaParams`, contiguous `[bi * num_candidates + k]` DC trellis layout
  with `rate_by_bits`, and parallel Y/Cb/Cr DC trellis), single-pass
  `tokenize_ac_first_scan`, and parallel per-scan progressive tokenization and
  replay (~2.0–2.6× faster `Default` encoding at 1T/8T on 8.06 MPx).
### Fixed

- Suppress automatic restart-marker injection in progressive mode when
  `restart_interval == 0` under parallel encoding, fix XYB trellis luma/chroma
  table mapping, B-channel DC trellis stride (`b_blocks_w`), and extended XYB
  DC clamp (`16383`), and add zero-copy DC trellis scratch buffers plus
  deterministic row-parallel AC trellis (`e479a0d4`).
- Preserve original ICC and EXIF across HDR orientation baking. Report the
  active linear gamut and diffuse white on the pixels, and measure content
  light in native-gamut MaxRGB for both float output precisions.
- Decode ISO gain map sample arity from the JPEG frame. A gray map can drive
  three different parameter records in full-frame and streaming readers.
- Refuse a retained ICC that conflicts with explicit pixel primaries before
  writing a JPEG header. Honor inverted CMYK8 preferences on deep raw exits.
- Retain baseline Huffman scan records and trailing ZRL positions for optional
  JPEG reconstruction metadata without changing ordinary coefficients
  (`02d16937`).

- Validate limits and native geometry before ICC conversion-row allocation; preserve resource error categories for CMS buffer allocation failures.

- Keep float-plane YCbCr conversion identical for partial and complete SIMD batches by using the same arithmetic for tails.

- Preserve linear ICC encode inputs with row-bounded profile preparation across one-shot, declared, implicit and accumulated row feeding. Validate rejected batch geometry before color-state changes, and accept the default gray CICP after an untagged declaration.

- Honor authoritative base ICC transforms in native/codec HDR reconstruction when profile identification permits metadata use only. Enable the shared moxcms backend for UltraHDR, retaining identified working primaries. Adopt current zentone's physical-unit BT.2446C parameters with white/transfer/inverse controls.

- Correct absent GDepth/Dynamic Depth format to RangeInverse, normalize millimeter ranges to meters, and reject unknown format/unit labels. Preserve the explicit enum constructor default.

- Buffer arbitrary pre-sampled planar row pushes, preserve chroma phase across odd row boundaries, and validate layouts before consuming input. Full-resolution/pre-sampled modes may alternate at complete-strip boundaries. (`de36a483`)

### Fixed: zencodec decoder keeps depths above 8 bits

- The zencodec decoder advertises and honors `RGB16_SRGB`, `RGBA16_SRGB` and `GRAY16_SRGB` on one-shot, push and streaming paths. A frame above 8 bits with no supported preference, or a preference list offering U16 or F32 anywhere, now leaves deep instead of narrowing to U8; a list offering only U8 still gets U8. Samples are canonical U16 (nearest `code * 65535 / max`, every code recoverable) with `ExactDepth` on the one-shot and streaming results. Deep raw CMYK leaves as `CmykF32Inverted`, since no U16 CMYK descriptor exists, unless inverted CMYK8 is named. Eight-bit frames widen by exactly 257 when U16 is asked for and are otherwise unchanged.
- Behavior change for callers passing no preference: 12-bit and lossless deep JPEG now returns U16 from `decode`, `push_decoder` and `streaming_decoder`, and `output_info` says so.

- Concrete zeroed byte, f32 and DCT-block buffers request allocator-zeroed storage in every policy. Preserve helper-specific overflow/allocation errors and arbitrary Default/Clone fill contracts; correct reserve/fill implementation comments.

- Align root/fuzz codec and pixel sources (`4a7e774e`), lock the paired research dev-tools
  and compatible resize source; retain all numeric gates and public API
  snapshots. [Qualification receipts](benchmarks/sibling_cohort_2026-11-05.pointer.md).


### Changed

- Make zenjpeg's optimal compression settings the default for
  `EncoderConfig::ycbcr`, `EncoderConfig::xyb`, and `EncoderConfig::grayscale`:
  `QuantTableConfig::Zen` (split DC scaling exponents: YCbCr luma DC 0.90 /
  chroma DC 0.70, XYB luma DC 1.00 / X,B DC 0.70), `AqMode::Zen` (4:2:0
  distance-tapered AQ and O(width) streaming 5-point cross-smoothed AQ on
  4:4:4), and `HybridProgressive` (`EmpiricalFast` progressive-aware trellis
  with DC trellis). `EncoderConfig::rgb` passthrough stays non-trellis exact
  jpegli/Annex-K. Callers wanting exact C++ jpegli parity can select
  `OptimizationPreset::JpegliBaseline` / `OptimizationPreset::JpegliProgressive`
  (or `QuantTableConfig::Jpegli` + `AqMode::Jpegli`); callers wanting 1× fast
  non-trellis encoding with Zen tables/AQ can select
  `OptimizationPreset::ZenBaseline` / `OptimizationPreset::ZenProgressive`.
- Upgrade `Effort::Fast` and `JpegEncoderConfig` `effort = 0` to
  `OptimizationPreset::ZenBaseline`, and upgrade `auto_optimize(true)` to match
  `HybridProgressive` (full-Q `EmpiricalFast` trellis with DC trellis).
- Buffer `HuffmanStrategy::Custom` when two-pass empirical trellis RDO is active
  so harvested baseline Huffman tables remain symbol-complete and
  pixel-identical across re-encodes, and align `zencodec` streaming lag planning
  for 4:4:4 `AqMode::Zen` (23 rows with 5-point AQ lookahead, 15 rows for
  `AqMode::Jpegli`).
- Upgrade hybrid and auto-optimized trellis presets with exact progressive
  successive-approximation empirical rate modeling (`T3b`), sequential
  empirical rate modeling (`T3a`), empirical DC trellis (`T4`), per-component
  independent 3-band progressive scan search (`R8` inspired by
  Galaxy4594/jpegli-redux, BSD-3-Clause), cached scan-matched RDO with
  parallel scan trials, and step-ratio distortion tilt on YCbCr 4:4:4
  (`860f262f`).
- Upgrade `OptimizationPreset::HybridMaxCompression` with an O(width)
  sliding-IDCT perceptual seam/activity RDO layer (damped norm, 3×3 spatial
  activity + chroma saturation prior, and stripe-parallel closed-loop seam
  visibility feedback) maintaining `1T == MT` byte-exact determinism and
  bounded ~0.20 GiB peak RSS on 8 MPx 4:4:4 (`031d51ba`).

- Process packed RGB8, RGBA8 and BGRA8 in fixed-size blocks during forward
  XYB conversion. [Performance and parity checks](benchmarks/xyb_forward_2026-11-28.md).

- Use IMI's binary32 quartic and nearest-even rounding for XYB RGB8 decode.
  [Performance and pixel comparison](benchmarks/xyb_rgb8_transfer_2026-11-28.md).

- Vectorize XYB decoding's existing f64 sRGB transfer and exact u8 packing,
  skip unused bias statistics, and reuse full-resolution component planes
  (`a8353447`, `70f0ed20`, `d997142e`). Preserve u8/f32 output; see
  [measurement and verification](benchmarks/xyb_decode_2026-11-24.md).

- Share built-in Huffman construction and entropy block code, and cache linear conversion dispatch outside strip loops (`fb63c10c`). [Size, throughput and exact-output qualification](benchmarks/dispatch_and_size_2026-11-23.md).

- Upgrade `archmage` and `magetypes` to `0.9.33` and advance patched sibling revisions (`zenresize`, `zenflate`, `zenpixels`, `zenpixels-convert`, `linear-srgb`, `zensim`/`zensim-regress`) to Wave A `main`.
- Refresh codec, pixel, resize, color and metric git pins to current main revisions in root and fuzz graphs; use current associated ICC helpers with stable SIMD dependencies.

- Accept the archmage and magetypes 0.9.31 stable release.

- Show the diagnostics viewer’s actual resolved encoder plan and expose the codec auto optimizer (`45b17a35`).
- Report buffered JPEG scan work and output rows in separate Pulse phases when planning is supported; unplanned and native paths retain their documented reporting limits (`9fd31988`).
- Enforce checked JPEG metadata retention through later configuration, refusing unsupported or conflicting carriers before output (`ad1c6d90`).

- Consolidate diagnostics settings, expose codec defaults, and add configurable quality sweeps with Butteraugli (`92245a70`).
- Organize diagnostics settings around quantization mode, color path and sampling, showing only applicable tuning controls (`34be6adb`).
- Make the diagnostics viewer responsive, with floating settings and quantization cell editors (`3c959181`).

### Added

- Add `encoder::AqMode` (`Zen` default vs `Jpegli`) with
  `EncoderConfig::aq_mode` and `EncoderConfig::get_aq_mode`,
  `QuantTableConfig::Zen` (new default) and `QuantTableConfig::ZenSharedChroma`
  (plus `QuantTableConfig::zen_chroma_scale` and `is_zen`),
  `detect::record::TableSource::Zen` and `TableSource::ZenSharedChroma`, and
  `OptimizationPreset::ZenBaseline` / `OptimizationPreset::ZenProgressive`
  (including `"zen_baseline"` / `"zen_progressive"` in
  `JpegEncoderConfig::from_preset`).
- `IdctMethod::LibjpegFast`: libjpeg-turbo's fast-integer IDCT (`JDCT_IFAST`) as its x86-64 SSE2 kernel computes it, with the turbo upsampling biases and colour tables; byte-exact with mozjpeg-sys `JDCT_IFAST` on every u8 decode path (`tests/libjpeg_fast_idct_parity.rs`, `__ffi-tests`), the decode TensorFlow's `decode_jpeg(dct_method="INTEGER_FAST")` produces (#256).
- Encoder parameter record (#189): every encode writes an APP15 `ZENJ` segment
  carrying the quality dial on its native scale, quant-table family, AQ /
  trellis / deringing / scan flags, pre-blur and a CRC-32 of the DQT tables, as
  an append-only chain across generations; `detect::probe` returns it as
  `JpegProbe::record` (`detect::EncodeRecord`, `verified` when the newest entry
  matches the file's tables). `EncoderConfig::encode_record(false)` disables it;
  `EncoderConfig::record_history` carries a source chain forward, which all three
  `recompress` strategies do. Field choice is measured, not enumerated: zensr
  `benchmarks/zenjpeg_knobs_2026-10-30.md`.
- Add opt-in, unstable per-block encoder diagnostics (`5e273409`) and a WASM viewer (`cfc11316`) for AQ, quantization tables, and interactive comparison.

### Fixed

- Replicate strip chroma at the stride and resolution consumed by DCT, including fused/gamma-aware bottom edges, pre-sampled right/bottom edges and standard even-height 420/440 tails. Repair separate fused-parallel chroma storage, bottom rows and padded AQ geometry (`c4ca511e`). [Qualification](benchmarks/encode_strip_padding_2026-11-10.md).

- `YCbCrPlanarEncoder::push_subsampled` reads strided complete strips in place without copying them into contiguous scratch buffers; output is byte-identical to tightly packed planes. A stride below the width on `push_subsampled` or `push` returns `StrideTooSmall`.

- Show that progressive diagnostics encodes always optimize Huffman tables, and preserve the sequential choice (`db4de0fb`).

- Controlled decoding now returns final owned details through `take_details`,
  preserving configured metadata, native extras and embedded MPF image bytes
  without a second pixel decode. Details remain unavailable before success.

- Respect ranked decode precision preferences: an RGB8/RGBA8 choice before a
  float alternative keeps U8 output; float-first preferences remain linear F32.

- Honor the advertised RGBAF32 decode preference for RGB JPEGs. The adapter
  retains each decoded RGB sample bit and appends opaque alpha, rather than
  returning RGBF32. The expansion allocation is fallible; no memory-bound or
  early descriptor-admission guarantee is added.

- `metadata` cargo feature (default-on) gates the XMP container stack:
  `container::xmp`, GContainer `Container:Directory` items, gain-map and
  Dynamic-Depth detection, and the `detect` encoder-identification probe.
  `default-features = false` drops roxmltree/zenmeta-xmp from the binary
  (−186 KB code, −25 KB data, −78 KB gzip-9 on wasm32-wasip1+simd128).
  Pixel decode/encode, ICC extraction, MPF and EXIF orientation are
  unaffected; `DecodedExtras::probe()` and friends are feature-gated, and
  `container::types::parse_container_items` returns empty without the
  parser. `ultrahdr`, `layout`, `recompress`, `inventory`,
  `controlled-decode` and `metadata-rewrite` pull `metadata`.

- Preserve non-square JFIF pixel aspect in shared header and decoded metadata.
  Unknown units remain distinct from physical DPI; square default aspect needs
  no override. Native serializer/decoder tests cover both axis orders and bounds.

- Align the controlled route, metadata services, testkit and fuzz graph on the
  checked resolution contract at zencodec `008b93c3`. Native controlled decode,
  profiled encode, streaming equivalence, strict Clippy and fuzz target builds
  pass with one shared-trait copy. No JPEG density implementation is implied.

- Move the zencodec graph to the 0.2 family revision (ideal-api `79676215`,
  after `f5a7fd46`: Pulse operation controls and the coroutine retained-batch
  fix). zenjpeg depends on ultrahdr-core unconditionally
  and crates.io ultrahdr-core 0.6.0 requires zencodec ^0.1, so the workspace
  and fuzz manifests patch ultrahdr-core to the imazen/ultrahdr review commit
  `cc57c57a`, which pins the same revision (without it every feature set
  carries a second zencodec, and `ultrahdr` fails with E0308). The tests'
  zenpng 0.1.x stays on crates.io zencodec 0.1 in its own graph, so its
  compatibility patch is dropped. Review pins only: not for main until
  zencodec 0.2 ships.

- The zencodec 0.2 family enters through version edges (`zencodec`
  `>=0.2.0, <0.3.0`, `zencodec-io`, `zencodec-coroutine`, `zenmeta`); direct
  git pins made a consumer that repins core carry two families, and a 0.1
  floor let a graph holding crates.io zencodec 0.1.26 resolve to it. The workspace and fuzz roots
  patch every family crate (and `zencodec-testkit`) to ideal-api `a15c28fd`,
  and ultrahdr-core to imazen/ultrahdr `7e9d296c`, whose manifests use the same
  version edges. zencodec-io, zencodec-coroutine and zenmeta are not on
  crates.io, so releases stay gated on publishing them.

### QUEUED BREAKING CHANGES

- `detect::JpegProbe` gained the public field `record`; struct-literal constructors outside the crate must add it (#189).

- Native `Decoder::decode_with_pulse` and `Decoder::scanline_reader_with_pulse`
  accept `Option<&dyn how_far::Pulse>`; `None` adds no per-call control.
  Metadata rewrite services receive the original optional request control.
  Matching root graph, native controlled decode, metadata rewrite and row
  planning controls pass (`9353f757`). API snapshots are generated and checked;
  the standalone fuzz graph is paired and all fuzz bins compile.
  Qualification scope: `docs/OPTIONAL_PULSE.md` (`fabf3715`).
- An encode whose policy forbids EXIF now refuses a non-identity orientation
  (`ErrorKind::EncodePolicyRejected`, category `Policy(Encode)`) instead of
  dropping JPEG's only orientation carrier.
- The zencodec adapter refuses encodes it previously relabelled: job colour
  metadata contradicting the pixels' explicit colour context, metadata that
  describes linear samples for linear input, XYB with non-sRGB pixels, linear
  input whose profile cannot be identified, and policies that leave no ICC for
  colour identified as non-sRGB (an unidentified metadata ICC can still be
  stripped).
- Row encodes (planning, `begin`, canvas-sized `push_rows`, `encode_from`)
  refuse a configured pre-blur on RGB8 input instead of skipping it.

### Added

- `ErrorKind::EncodePolicyRejected` / `Error::encode_policy_rejected`: encode-side
  policy refusals categorize as `Policy(Encode)`; `PolicyRejected` stays
  decode-side.

- Effective-job planning through zencodec's shared hooks (ideal-api `f5a7fd46`):
  `EncodeJob::plan_encode` returns the `EncodePlan` that `Encoder::begin_declared`
  returns for the same retained job and `EncodeDeclaration` (descriptor, colour
  context, destination access). Both run one preparation (validation, limits,
  colour binding, native builder geometry); startup checks the native encoder
  against the plan before exposing a byte, and planning starts no pixel or
  coefficient storage. Plans are one row pass with carriers unreported. This
  replaces the experimental inherent `JpegEncodeJob::plan_rows` and
  `JpegEncoder::begin_declared(width, height, …)`, which never shipped.

- Checked encode jobs qualify verbatim color emission without silently accepting
  unqualified policy fields. Refusal leaves the previous job policy intact;
  typed and erased baseline/progressive row paths retain ICC interpretation.

- Add optional borrowed `Option<&dyn how_far::Pulse>` decoding and scanline
  methods, preserving cancellation reasons through native, buffered and parallel
  wave paths. Minimal reference fixtures and a shared native-component
  fuzz/regression harness cover stride, malformed input and precision (initial
  required-control implementation: `935f6fbe`; optional source migration:
  `fabf3715`).
- Native component decoding for up to ten channels, per-component quantization
  table retention across scans, and all sixteen arithmetic conditioning slots.

- Decode 12-bit DCT and 2–16-bit predictive lossless JPEG into native integer samples, including strided scanline reads. Sample equality is checked against libjpeg-turbo 3.2.0 (`0d3ec53e`).

- Native raw-component and typed CMYK16 row readers, lossless CMYK and two-component decoding, and additional integral 12-bit sampling layouts (`9a38de32`).
- Twelve-bit coefficient-preserving sequential/progressive transcoding and spatial transforms using the existing lossless encoder (`c8f54f56`).


- Default-off `controlled-decode`: required interpretation suspension through native jobs, erased jobs and stored requests, admitted input/row staging, structured refusal reasons and terminal cleanup. See `docs/CONTROLLED_DECODING.md` for qualification limits.

### Fixed

- An encode whose policy forbids the ICC profile (`embed_icc: false`) while
  the profile was the image's only colour carrier refused with an ICC error
  categorized as `Request(CmsRequired)`; it is now a policy refusal
  (`ErrorCategory::Policy(Encode)`), as is the refusal for profile-tagged
  bytes whose profile the policy forbids.
- With no ICC written (policy or plan), only descriptions identified as
  non-sRGB refused: an unidentified colour context profile, or an
  unidentified job profile over Display P3 pixels, was stripped and read back
  as sRGB. Every description that is not the sRGB default now refuses. The
  deprecated best-effort `with_policy` keeps its earlier behaviour for job
  metadata on pixels without a colour context: a profile zenpixels cannot
  identify is still dropped unless the job code points or the pixels' own
  interpretation would go with it. Checked policies and colour context
  profiles never drop it. `tests/encode_carrier_policy.rs`.

- A field-only orientation (`Metadata::orientation` with no EXIF blob: a
  caller-set field, or one from a format whose orientation is a container
  property) was dropped: EXIF was written only from `metadata.exif`. The
  adapter now writes a minimal EXIF holding the tag. `tests/orientation_carriage.rs`
  reads it back with jpeg-decoder and kamadak-exif.

- Reader construction overflowed 2 MiB threads in consumers' unoptimized
  builds (test harness, tokio and rayon threads): two inline Huffman table
  sets (about 18 KiB) were moved by value through every `Result` from the
  controlled decoder down to the scanline reader, about 2.1 MB of frames. The
  parser, its scan handoff and the component-row reader hold boxed sets,
  allocated fallibly; the scanline reader holds them only on the streaming
  route. At opt-level 0, `tests/stack_demand.rs` (one-shot, streaming and
  controlled decodes of baseline, progressive and gray files) needed
  2,158-2,164 KiB before and 574-581 KiB after; `just stack-demand-check` and
  CI run it on 1 MiB threads.

- `BytesEncoder::push` and `YCbCrPlanarEncoder::push`/`push_subsampled`
  reported every stop as `Cancelled`, so a deadline surfaced as a cancellation
  through the zencodec adapter (found by the zenpipe lane's `pulse_retention`).
  Their stop checks now keep the stop's own reason. `tests/encode_stop_reasons.rs`
  stops one-shot, row, packed, strided and planar encodes at every poll.

- The zencodec adapter wrote its ICC carrier from job metadata only (issue 154):
  a checked `EncodeRequest`, which carries no metadata, wrote Display P3 pixels
  untagged. The carrier now describes the stored samples: the pixels' context
  ICC verbatim, or a profile synthesized for their code points or descriptor
  primaries. Linear input is stored sRGB-encoded, so its carrier follows that
  transform. `tests/source_color_binding.rs` reproduced 7 of 8 cases with
  jpeg-decoder before the fix.
- sRGB-encoded 16-bit input (`RGB16_SRGB` and its RGBA/gray forms) was encoded
  as linear light: stored (200, 40, 40) decoded as (229, 111, 111). Its rows are
  now decoded to linear f32 on the way in and encode at their stored values;
  16-bit linear descriptors are advertised as well. One-shot encodes convert one
  16-row strip at a time, row encodes each pushed batch; both write identical
  bytes (`sixteen_bit_one_shot_bytes_equal_row_encodes`).
- A configured pre-blur (`EncoderConfig::pre_blur`) filtered one-shot and
  accumulated RGB8 encodes but was skipped by row encodes, which wrote a
  different file for the same pixels. Row encodes now refuse it before any
  output (`row_encodes_refuse_a_pre_blur_they_cannot_apply`).

- Qualify RGB/RGBA/BGRA byte input under a retained RGB ICC profile in the shared JPEG encoder. Profile-tagged one-shot and strided row paths produce identical bytes to the established packing path; conflicting profiles, discarded ICC, premultiplied alpha and unqualified XYB/HDR modes refuse (issue 241).

- Retain the established configuration-specific output-lag bound for gray input after correcting its coding geometry. Images within that bound still expose no bytes before finish; streaming and one-shot bytes remain identical.

- Gray input under a color configuration now uses one-block MCU geometry for coefficient order, Huffman counts and restart intervals. Independent decoder readback and exact native equivalence cover edge and aligned dimensions in baseline and progressive output.

- Float RGB scanline batches compact RGBA storage before publishing RGB; linear float outputs keep linear labels, and gray float rows use the linear read. The separate one-shot/strip float IDCT gap remains tracked in issue 239.
- One-shot RGBX/BGRX decoding preserves the selected filler-channel descriptor.
- Checked decode policy application supports qualified metadata/progressive fields and refuses unqualified strictness/partial-success policies without mutating the job.

- `probe_full_metadata` walks recognized metadata through the primary image EOI, including inter-scan/post-scan ICC, EXIF and XMP. It rejects incomplete primary input and retains decode-policy filtering; trailers and nested images are outside its scope.

- Header ICC extraction now uses the native decoder chunk validator: missing, duplicate, inconsistent, empty and out-of-range chunk sets no longer become partial profiles. Complete legacy zero-of-one profiles remain readable. Header scope still ends at the first SOS; this does not certify trailing or nested metadata (`5cd725b7`).

### Dependency compatibility

- Admit archmage/magetypes 0.9.31-beta.1 and use token-explicit constructor aliases in the WASM examples/tests (`3381cc2f`). Workspace library lint/tests and the all-target build check pass on the current main base; existing ignored tests remain unchanged.

### QUEUED BREAKING CHANGES

- `default-features = false` now excludes arithmetic, 12-bit DCT and predictive
  lossless decoding (`133801af`). Enable `extended-jpeg` to retain them. Normal defaults
  include the capability; ordinary 8-bit Huffman and XYB decoding remain available.

- `ScanlineReader` and `UltraHdrReader` no longer automatically implement `UnwindSafe` / `RefUnwindSafe` because readers can borrow unrestricted Pulse callbacks. Send/Sync and existing Stop signatures are retained (`935f6fbe`).

- Add `sample_precision` to `DecodedCoefficients` and `TransformedCoefficients`; struct constructors must supply 8 or 12 (`c8f54f56`).

- Add `OutputTarget::Native16` and `U16` variants to `DecodedPixels` / `OwnedDecodedPixels`; exhaustive matches must handle native samples (`0d3ec53e`).

- Temporarily remove content-adaptive constructors/types, packed source-feature hooks, Zq variants/metrics, analyzer-seeded targeting, and the `target-zq`, `__picker-research`, `__zensim-research`, `recompress-iqa` features. Preserve the full integration at `to-revisit/zenanalyze` (`66584ad1`). Ordinary JPEG AQ and trellis remain; recompression uses its existing unmeasured one-shot path (`2f82374a`).


### Development

- Add a checked fixed-batch Coz worker and explicit DC-only fixture matrix with independent readback tooling (`786f905d`, `87d12dbc`). No production optimization is included.

### Dependency integration

- Align the controlled route, testkit, metadata and standalone fuzz workspace on zencodec `14726d91`, with the prepared conversion implementation from zenpixels `f8596aae`. Profiled native encode, controlled decode, streaming equivalence and all fuzz target builds pass together.

- Align codec, metadata and testkit with independent metadata-channel capability probes (`d327434b`), retaining a single shared interface source.

- Align codec, metadata and testkit revisions with the intrinsic-color conformance correction (`802952b7`), keeping the consumer graph on one shared interface source.


### Changed

- `PixelFormat::Bgr` output from YCbCr frames uses the fused upsample+convert
  kernels with a per-row R/B swap, and the swap itself goes through garb's SIMD
  `rgb_to_bgr_inplace`: Bgr now costs 2-3.5% over Rgb on 2048x1360 4:2:0,
  4:2:2, 4:4:0 and 4:4:4 (it was up to 1.42x on 4:4:0 triangle before);
  `benchmarks/bgr_output_round3_2026-10-17.txt`. The unclamped store of the
  AVX2 w16 libjpeg IDCT, which skipped the level shift and bound, is removed.
  (`854301df`, `fe648db5`, `b91228a9`)
- Decoder colour model: the stored component model (gray, YCbCr, RGB, XYB,
  CMYK, YCCK) is decided once, when SOF is parsed, with jpegli's `ProcessSOF`
  rule, and every path and report reads that one value
  (`docs/DECODER_PATHS.md`, "Colour model and sampling shape"). Behaviour
  changes:
  - Three components: an Adobe APP14 transform of 3 or more means YCbCr (was
    RGB; 1 and 2 already meant YCbCr). A JFIF APP0 means YCbCr whatever else
    the file says: with an APP14 transform 0 (was RGB), and with component IDs
    `'R','G','B'` and no APP14 (was RGB, in decode and report).
  - An APP0 or APP14 placed after SOF no longer changes the decision
    (libjpeg-turbo, which decides at the first SOS, still honours it). This
    also applies to four components: a YCCK file whose APP14 follows SOF now
    decodes as CMYK (jpegli does the same). An ICC profile anywhere before the
    first SOS still counts for XYB, as before.
  - Reporting: `JpegInfo::color_space` reports `Rgb` for an APP14 transform 0
    with any component IDs, and `YCbCr` for IDs `'R','G','B'` with an APP14
    transform 1 (decode was already YCbCr). `ScanlineInfo::color_space` reports
    the model (`Rgb`, `Xyb`, `Cmyk`; it was always `YCbCr` or `Grayscale`).
  - XYB needs the RGB decision: an XYB ICC profile on a YCbCr-signalled frame
    decodes and reports YCbCr, and on a one- or four-component frame reports
    `Grayscale` / `Cmyk` with `is_xyb == false` (it reported `Xyb`). (`2b78891a`)
- Which decode path serves a frame is decided from the model, one exact
  sampling classification and whether the first scan is interleaved. Shapes no
  MCU-walking kernel models (4:4:0 and 4:1:1 under the fused/wave parallel
  paths, fractional ratios, asymmetric chroma, chroma sampled above luma,
  oversampled grayscale) take the sequential paths (the per-component path,
  or the fast integer path and the strip for 4:4:0) instead of a kernel built
  for another shape. Rare shapes lost a parallel path (performance only):
  (2,2)/(1,2)/(1,2) and (4,1)/(2,1)/(2,1) no longer take the fused kernels
  (they take the threaded fast integer path), and the planar wave state
  (`read_rows_ycbcr_native_i16` with threads) is no longer attached for
  4:4:0, (1,2)x3, (2,1)x3, (2,2)/(1,2)/(1,2) and (2,2)/(2,1)/(2,1). (`2b78891a`)
- One row-kernel family converts IDCT planes to pixels on every MCU- or
  strip-walking integer path (streaming, fused, wave, fast integer, scanline
  strip); the fast integer coefficient path writes the requested layout directly and
  its sequential and parallel variants share one per-range routine. Streaming
  4:2:2 nearest-neighbour decode converts straight from the half-width chroma
  rows, as the fused and wave paths do (same pixels, one pass fewer). (`2b78891a`)
- Scanline reads derived from decoded RGB use one formula set in every reader
  mode: `read_rows_gray8` is libjpeg-turbo's rounded `rgb_gray_convert` luma
  (was a truncated `(299 R + 587 G + 114 B) / 1000` in buffered mode),
  `read_rows_ycbcr_f32` uses the exact BT.601 matrix (buffered mode used
  three-digit coefficients), and integer samples linearize through the exact
  8-bit table on every path (`read_rows_gray_linear_f32` and grayscale/RGB
  `read_rows_rgba_f32` used the f32 polynomial in streaming mode). (`2b78891a`)
- The per-component integer path (CMYK/YCCK, and shapes no fast path serves)
  chose its IDCT by upsampler: jpegli's 12-bit kernel under nearest-neighbour
  and libjpeg's islow under the triangle filter, whatever `IdctMethod` said.
  It now uses the configured method (default `Libjpeg`), as every other path
  does. Pixels change by up to 3 on such files for nearest-neighbour with the
  default method and for the triangle filter with `IdctMethod::Jpegli`.
  `Decoder::decode_to_ycbcr_f32` had the same rule and never applied the
  decoder's method; its Y plane now equals the scanline `read_rows_gray8`. (`2b78891a`)
- Owned scanline readers (`scanline_reader_cow(Cow::Owned)`) of progressive
  YCbCr/RGB files use the same coefficient reader as borrowed ones (they
  decoded to RGB first, so their gray and YCbCr reads were lossy
  re-derivations). (`2b78891a`)
- Scanline readers on the coefficient route (progressive, non-interleaved)
  honour `output_target` like the streaming route; they always used the 8-bit
  target. With an f32 target the strip keeps the unclamped IDCT output, and
  8-bit reads convert it and clamp the result. `read_rows_gray_f32` and
  `read_rows_ycbcr_f32` of gray and YCbCr frames return those samples
  unclamped, so on progressive files under an f32 target they can now leave
  [0, 1] (and [-0.5, 0.5] for chroma), as on the streaming route. (`2b78891a`)
- Borrowed scanline readers of progressive YCbCr 4:1:1 and chroma-above-luma
  files hold decoded RGB (the strip no longer serves those shapes), so their
  `read_rows_gray8` and `read_rows_ycbcr_f32` derive luma and YCbCr from R, G,
  B instead of returning the Y/Cb/Cr planes. (`2b78891a`)
- `read_rows_ycbcr_native_i16` is an explicit unsupported feature where there
  are no YCbCr planes to return: XYB frames (it returned the XYB planes on
  baseline files), CMYK/YCCK, and readers that hold decoded pixels
  (progressive grayscale, sampling shapes the strip does not serve,
  transform and deblock fallbacks), which failed with "internal error:
  missing Y quantization table". Borrowed progressive YCbCr 4:1:1 and
  chroma-above-luma readers returned planes from the coefficient strip and now
  get this error, since the strip no longer serves those shapes. (`2b78891a`)
- Wave-parallel (`parallel`, nearest-neighbour 4:2:2 / 4:2:0, MCU-row DRI)
  readers of YCbCr frames refuse `read_rows_rgba_f32` with
  `UnsupportedFeature`, like the other reads that need the planes (it failed
  with "internal error: missing Y quantization table").
  `decode_rows(Gray)`, `decode_rows_f32` and the zencodec gray / f32 streaming
  decode build their reader without the wave-only route, so they no longer
  fail in that configuration. (`2b78891a`)
- zencodec, zenmeta and the testkit share revision `023a65c7`. This lets consumers use the current shared interface without introducing a second zencodec trait identity.

- zenpixels/zenpixels-convert pinned to main 1d3ddd21 (converged 0.2.17), from e3fab915. HDR metadata types come from `zenpixels::hdr` instead of the root aliases 0.2.17 deprecates.

### Fixed

- PR 237 round-3 review and follow-up fixes:
  - 4-component frames with any non-zero Adobe APP14 transform byte now decode
    as YCCK, matching jpegli and libjpeg-turbo (`ColorModel::decide` previously
    matched only `Some(2)`).
  - `Decoder::decode` and `Decoder::decode_into` now support `PixelFormat::Gray`
    on 3-component frames across streaming, fast-integer, and f32/per-component
    paths (YCbCr frames return the Y plane; RGB and XYB frames return BT.601
    luma), matching `ScanlineReader::read_rows_gray8`.
  - Fused-parallel (`build_fused_state`) and wave-parallel (`build_wave_state`)
    decode return `Error::missing_quant_table` when a scan component references
    an undefined quantization table instead of substituting `[1; 64]`.
  - DC-only blocks in `StripProcessor` (`pipeline.rs`) and `fused_parallel.rs`
    route through the configured tiered IDCT so extreme `|DC * q[0]|` values
    are properly clamped/widened instead of wrapping in `i16`.
  - `upsample_h2v2_libjpeg_row` (scalar, AVX2, and magetypes generic) uses
    `bias_left` at column 0 (and `(bias_left, bias_right)` on single-column
    rows) instead of hardcoded `8`, matching the padded column-sum kernels on
    lower rows under `H2v2Bias::Alternating` (`IdctMethod::Jpegli`).
  - `ScanlineReader` with `DeblockMode::Boundary4Tap` filters all MCU rows on
    both streaming (`prepare_streaming_bottom` / preloaded rows) and coefficient
    (`decode_mcu_row_from_coefficients`) routes.
  - Recompress `Preserve` sequential emitter (`emit_preserved`) preserves the
    source's component IDs in SOF and SOS instead of numbering `1..=N`, so RGB
    sources signalled by `'R','G','B'` component IDs remain RGB after sequential
    preservation.
  - `ScanlineReader` returns `ErrorKind::UnsupportedFeature` when
    `read_rows_ycbcr_native_i16` is called with a crop region and
    `ErrorKind::InvalidBufferSize` when a destination row buffer is narrower
    than the output width (was `ErrorKind::InternalError`).

- Preservation of post-scan JFIF, Adobe and ICC markers: single-scan lossless
  writers refuse a conversion they cannot retain with both metadata and its inert
  interpretation. Progressive rewrites retain the segments; recompress
  Preserve chooses progressive output when necessary. Identity orientation
  retains its byte-preserving fast path.

- Preserve the explicitly supplied native parallel mode when the generic job uses its default parallel policy.

- Native settings supplied through `JpegEncoderConfig::inner_mut` survive the adapter: its generic effort preset no longer replaces an explicitly selected scan mode or Huffman strategy. Streaming preference also leaves the native configuration intact.
- Ultra HDR SDR bases with BT.709 primaries and the BT.709 transfer now carry an ICC profile; they went out untagged, and readers decoded them with the sRGB curve, which differs across the whole range (encoded 0.5 is linear 0.2140 under sRGB, 0.2597 under BT.709). zenpixels is repinned to `e3fab915`, which adds the (1,1) profile and refuses the primaries-10 profiles whose matrix was singular (zenpixels#88). Test: `bt709_base_is_tagged_only_when_its_curve_is_not_srgb`. (8cdb53d2)

- Ultra HDR SDR bases in Display P3 or BT.2020 now carry an ICC profile that says what the base holds (zenjpeg#233; zenpixels#86, #87). zenpixels is repinned to `8bec0afe`, whose `synthesize_icc_for_cicp` serves the exact, `cicp`-tagged profile: a BT.2020 base with the sRGB transfer got a profile with the BT.709 curve, and a Display P3 base got a profile libultrahdr does not recognise (it decoded the base and the HDR rendition as BT.709). The `ultrahdr` feature now enables zenpixels-convert's `icc-db`, which those profiles come from; without `zencodec` a BT.2020 + sRGB base had no profile at all. libultrahdr's `readIccColorGamut` reads the new P3 profile as DISPLAY_P3 and the BT.2020 one as BT_2100. (0dd6cc4e)

- `EncoderConfig::grayscale` with colour input (every RGB/BGR/RGBX/RGBA layout, 8-bit, 16-bit and f32) wrote a three-component JPEG; it now writes the luminance only, as documented (#235). The streaming encoder decided the component count from the input format alone; `ComputedConfig::writes_gray` now also covers the grayscale mode. Test: `tests/grayscale_from_colour.rs`. (f7940623)

- `zjpeg` exits with a failure status when any file fails (`process` and the deprecated `optimize`, `transform` and `restructure`); it printed the error and exited 0. (d71a2d1f)

- `zjpeg process --search-ssim2` / `--search-distance`: the bisection set its next bounds from the best attempt so far instead of the attempt just measured, so after an attempt on the other side of the band it moved away from the band (attempts 50, 75.5, 88.25, 94.6, … where SSIM2 jumps across the band at q70). (0b86b09c)

- `zjpeg process`, lossy path (any quality, crop, resize or encoder option) (596d6bdb):
  - the EXIF orientation was applied to the pixels and the tag kept, so viewers rotated the output a second time; the tag is now reset to 1. `--orient keep` was ignored (the decoder orients by default) and now keeps pixels and tag as stored.
  - `--rotate` and `--flip` were ignored when combined with a lossy option; they now apply after the EXIF orientation.
  - crop and resize were computed on the stored dimensions, not the oriented ones, so an EXIF-rotated photo came out with swapped proportions.
  - a gain map (and any other MPF secondary image) was copied unchanged through orientation, rotation, flip and crop, misaligned with the primary. It now gets the primary's transform and proportionally scaled crop, and is re-encoded at quality 90 with its own metadata; `--pad` with a kept gain map is refused (`--strip gainmaps` to drop it).
  - the deprecated `optimize --auto-orient` resets the tag too, and refuses files with a gain map (it cannot rotate one; `process` can); without `--auto-orient` it no longer orients the pixels.

- Progressive AC-first scans report an invalid Huffman code and a run past Se as every other scan path does (#224). An invalid code fails the decode at Strict and Balanced (lenient levels take it as EOB with `InvalidHuffmanCode` and keep decoding); it was taken as an EOB with no error or warning at every level, and the rest of the scan was skipped as stray bytes. A run past Se now consumes its value bits, as libjpeg-turbo does, and reports `AcIndexOverflow` (Strict rejects); it ended the block silently, before its value bit on the slow lookup path. The structural inventory follows. The 177-file conformance corpus decodes the same at every strictness level. (1a57962d)

- Lossless output for two legal sampling layouts decoded to wrong pixels (found by the new `fuzz_lossless` coefficient oracle; libjpeg-turbo now decodes both to the input's pixels) (bcb37b97):
  - one-component frames that declare sampling factors other than 1x1 (e.g. 4x1): the sequential writer (`transform`, `apply_exif_orientation`, sequential `restructure`) walked the padded grid in multi-block MCUs, but a one-component scan is non-interleaved, one block of the true grid per MCU (T.81 A.2.2); libjpeg-turbo reported extraneous bytes and wrong rows. `RestartInterval::EveryMcuRows` counts that frame's MCUs the same way.
  - progressive `restructure` when a component other than the first has the largest sampling (luma 1x1 with chroma 2x1, as `cjpeg -sample 1x1,2x1,1x1` writes): the DC scan was interleaved as if every component were 1x1.
  Tests: `tests/lossless_sampling_layouts.rs`, with two 24x16 fixtures in `tests/crash_repro/`.

- Lossless transforms, `restructure` and `apply_exif_orientation` carry every byte after the primary image or fail; they dropped some silently and refused others that lose nothing (4a833318). Carried now: a `GCamera:MicroVideo` or Motion Photo video, and any other trailer, copied verbatim at the end of the file (MicroVideo was dropped; a Motion Photo directory item was refused), with the directory's lengths rewritten; an `hdrgm` gain map that the MPF index does not list, transformed and added to the index (dropped); files with Adobe-style extended XMP, whose directory is now read from the standard packet (every call failed with "invalid XMP directory"); an MPF index whose images were stripped, passed through with the XMP as it was and the dangling index not written (refused). A JPEG inside a video after the primary is no longer taken as the gain map (it was, and the rest of the video was dropped). Refused now instead of dropped: a signalled gain map that cannot be read (no EOI, or larger than the primary) when transforming, and non-fill bytes between secondary JPEGs. Transformed secondaries are bounded by the primary (each at most its pixels, all together at most four times), so a 2 KB file declaring sixteen 50 MP secondaries is refused at once instead of taking 3.75 s. Tests: `tests/mpf_bounds.rs`. This is the carry policy decided on 2026-10-11 (refuse only real loss).

- A DHT that defines a DC symbol above 15 is rejected when it is defined, at every strictness (Permissive skips the segment), as libjpeg-turbo and jpegli do. DC categories end at 15 (16 exists only in lossless coding); category 16 was accepted and decoded two ways (`decode_value` gave the extra bits, `huff_extend` the bits plus one). The structural inventory applies the same rule. (00c4c2f1)

- The streaming `UltraHdrReader`, `Decoder::decode`'s gain-map extraction (`GainMapHandling::PreserveRaw` / `Decode`) and the scanline reader's `gain_map_jpeg` find an MPF-listed gain map that carries its own metadata (its ISO 21496-1 record or its `hdrgm` XMP) when the primary image signals neither, as `UltraHdrExtras::is_ultrahdr` and libultrahdr 1.4.0 do. They reported no gain map for such files. (96395139)

- A JPEG whose XMP nests elements deeply no longer aborts the process. zenmeta's XMP reader handed the packet to roxmltree, whose parser recurses per element: a 30 KB packet nesting 10,000 elements overflowed a 2 MiB thread stack in the default zencodec decode (and in `UltraHdrExtras` and the lossless and rewrite paths, which read XMP the same way). zenmeta now rejects nesting past 64 levels before parsing; zencodec, zenmeta and the testkit are pinned to zencodec `f7f21dc7`. (1b0dd9f0)

- Caller segments no longer contradict the colour model an encode writes (`EncoderConfig::with_segments`, `add_segment`, `EncoderSegments::set_jfif` / `set_printer_dpi`, preserved `DecodedExtras`, and for ICC the request's `icc_profile`) (305c2119):
  - RGB and XYB output carry no caller JFIF APP0 (JFIF means YCbCr to libjpeg-turbo and jpegli, so the file decoded with the YCbCr matrix applied to R, G, B or XYB planes); its pixel density goes with it, as libjpeg-turbo omits JFIF for RGB output. YCbCr and grayscale output keep it.
  - No output carries a caller's Adobe APP14. A preserved transform 0 (any Adobe-RGB JPEG, or zenjpeg's own RGB output re-encoded with its metadata) made YCbCr output decode as RGB; RGB and XYB output carry only the encoder's own APP14.
  - XYB output carries only its own ICC profile; a caller's was written as a second profile set.

- `Decoder::decode_into` on baseline 4:2:0 / 4:2:2 files with MCU-row restart markers, built with `parallel`, returned "coefficient data unavailable" (#215): it took the coefficient fast path, but the fused parallel decode those files take holds pixels, not coefficients. It now uses the fused result, as `decode` does. (7e24ddb7)

- `zjpeg`: `--strip` applies on every pipeline, after the output is written (e8615a8f). On the default lossless path (no lossy option; `--orient` defaults to auto) and on restructure, every `--strip` value was ignored: `--strip exif` wrote the input back byte-identical, EXIF included. On the re-encode path, `--strip gainmaps` wrote the EXIF APP1 header twice (ExifTool: "Malformed APP1 EXIF segment"), left the gain-map XMP naming the removed map, and failed on an ICC profile or XMP larger than one segment. Stripping gain maps removes the MPF index, the ISO 21496-1 records, the images after the primary and an XMP packet that declares the `hdrgm` namespace (whole: there is no XMP editor; a note says so), and refuses when other data follows the primary.

- UltraHDR encode, standard-range base (de525a8b):
  - an XYB base takes sRGB pixels and no caller ICC profile: XYB writes its
    own profile, and a P3 or BT.2020 base (or a caller profile) got a second,
    conflicting profile set next to it; these are now errors;
  - `GainMapEncodingFormat::Iso21496` drops a caller XMP that signals a gain
    map (hdrgm properties or a GContainer directory, as one preserved from an
    Ultra HDR source does), as `Xmp` and `Both` replace it; it was written
    with the source map's stale `Item:Length`;
  - a BT.709 base with a transfer other than sRGB/BT.709 (linear, gamma 2.2,
    PQ, HLG) gets a profile or is an error; it was written untagged, which
    reads as sRGB.

- `layout` lossy edits of Ultra HDR files carry the gain map correctly (033f010c):
  - the map takes the primary's plan, scaled to its own size: the crop, the
    orientation (EXIF auto-orient included) and the resize; it was only
    resized to the output's proportions, so a crop or rotation misregistered it;
  - it is resampled in its stored values, not linear-light sRGB, which moved
    the boost wherever the map has detail (a 2x downscale of a checkerboard
    map shifted its mean from 110 to 143 code values);
  - a one-component map stays one component, and it keeps its ISO 21496-1
    record; the primary keeps its ISO version record and its GContainer
    `Item:Length` names the new map (zenmeta's directory editor; a directory
    that does not match one gain map is an error);
  - the gain map is found as every reader finds it, so an ISO 21496-1-only
    file keeps its map (it was dropped) and an unreadable map is an error
    rather than a silent drop.

- Decode builds again on every non-x86-64 target (aarch64, i686, wasm32): the
  4:4:0 strip output and the DC-only shortcut referred to the x86-64-only AVX2
  token. The 4:4:0 path now runs everywhere (its fused AVX2 row kernel stays
  x86-64), and the 16-bit DC-only shortcut is taken exactly when the matching
  16-bit full-block IDCT is. Lints for AVX2-only scratch are scoped to other
  targets; the internal API snapshot records `quant::dequantize_natural_i32_into`.

### Streaming encode output (zencodec PR 149)

- `Encoder::begin` streams with fixed or custom Huffman tables and a sequential
  scan: the header (every metadata segment included) is pending at `begin`, and
  each strip's whole bytes once the strip is entropy-coded, byte-identical to the
  one-shot encode. The lag is 2 x strip - 1 rows (31 for 4:2:0, 15 for 4:4:4).
  Optimized tables, progressive scans and images no taller than the lag report
  `AT_FINISH` (`tests/streaming_encode.rs`).
- `Encoder::take_output` moves the scan writer's buffer into an empty destination
  (`BitWriter::take_buffer`) instead of copying it.
- `JpegEncoderConfig::with_huffman` (new public API) chooses optimized or fixed
  tables; `with_prefer_streaming(true)` selects fixed tables and a sequential scan
  unless the caller chose either explicitly.
- `begin` validates the declaration before storing any of it; a second `begin`,
  and `encode` / `encode_from` after `begin` or `push_rows`, are refused. The
  output-size limit counts bytes already handed out.
- Behaviour changes: explicit `with_progressive` / `with_huffman` settings now
  survive the effort preset (the preset used to override them), and the canvas
  `push_rows` and `encode_from` paths follow the configuration (they used to force
  a baseline, fixed-table encode). `BytesEncoder::push` accepts strided rows whose
  last row holds only its pixels (it required `rows x stride` bytes).

### Dependency integration

- Align temporary zencodec/zenmeta/testkit pins with the checked fidelity and operation-matrix contracts (`4fda4391`). Replace coordinated git pins with released versions before publication.


### Tests

- Shared codec-testkit checks cover checked policy admission, inventory boundaries
  and rewrite limits/retention, with independent JPEG pixel decoding.
- `fuzz_differential` compares pixels with zune-jpeg only on streams `Strictness::Strict` accepts, as the replay in `tests/fuzz_regression.rs` already did: on a malformed stream both decoders recover, by different policies, and `fuzz/regression/truncation-ac-overflow-slow-path` crashed the target with a difference of 27 (#198). (3903c729)
- `fuzz_lossless` (and its replay in `tests/fuzz_regression.rs`) checks that an
  output holds no more JPEG streams than its input and that, without a
  transform, every block the image covers keeps its coefficients; its size
  bound counts MPF secondaries without an EOI, and only the primary is capped,
  so large declared secondaries are exercised instead of skipped.
  (e1d390bb)


### Shared rewrite contract

- Keep child-image rewrite mutations within their input contexts and assemble
  primary/gain-map plans under a fresh parent. The shared provenance checks now
  validate both borrowed input identity and translated report offsets.
- Delegate existing EXIF serialization/filtering calls to zenmeta compatibility
  helpers instead of deprecated zencodec writers.

- Migrate unpublished metadata rewrite errors to shared typed `LimitKind` values.
  Pin zencodec/zenmeta to `47895ac4`; configured input/output and metadata caps
  retain rejection behavior without string matching.

- Reconcile PR210 component filtering with PR225 inspection: filtering remains
  available without extended inspection or inventory; both retain their
  `container::metadata` API paths. Preserve typed inventory part-limit causes.

### QUEUED BREAKING CHANGES (published 0.8.4 audit)

- Existing at `0476605d`: lost encoder auto traits and shifted discriminants in
  `DecodeWarning`, `EncoderFamily`, and `ProgressiveScanMode`. The forced-patch
  audit also confirms removed scanline methods (`2620bec5`) and quant-table
  variant/method changes (`6be36880`), in addition to the Pattern-B breaks below.
  [Full audit and metadata validation](zenjpeg/docs/METADATA_INTEGRATION.md).
- Lossless transforms, `restructure` and `apply_exif_orientation` fail where
  0.8.4 wrote output: on files they cannot carry whole (a nested secondary
  under a transform, an MPF entry that is not a separate JPEG after the
  primary, an unreadable signalled gain map, unindexed bytes between secondary
  JPEGs, a directory image item that is not a secondary JPEG), and with
  `ImageTooLarge` when the secondaries to transform exceed the primary's
  pixels (one) or four times them (all). 0.8.4 dropped or misaligned those
  images. Same signatures.

### Changed
- Default decoding preserves a real-world single ICC chunk numbered 0 of 1
  only when it has a complete ICC header and matching declared payload size.
  Duplicate, incomplete and oversized chunks remain rejected; strict decode,
  structural inspection and rewriting retain 1-based sequence validation.
  Existing malformed-chunk and corpus-inspection expectations are unchanged.
- Apply requested HDR output gamut conversion after gain-map reconstruction,
  and enforce progressive-image policy on the HDR path. Pixel parity is checked
  against native reconstruction followed by the shared row converter.
- HDR reconstruction resolves ISO/XMP metadata through the same native resolver
  instead of testing a literal XML prefix. ISO-only and namespace-aliased files
  reconstruct HDR; base primaries/transfer and mastering primaries are retained.
  Denied ICC required by HDR reconstruction returns a policy error. The existing
  corpus's Display P3 profile is recognized by an unpublished zenpixels fix
  pinned at `8f7ee871`; no JPEG public signatures change.
- Recover lossless MPF handling: transform secondary JPEGs with the primary,
  rebuild MPF offsets, update GContainer lengths by semantic through zenmeta,
  reject ambiguous/nested secondary layouts, and preserve EXIF byte
  offsets when resetting orientation. Shared metadata revision: `a81daf76`.
  (What is carried and what is refused changed again; see the first Fixed
  entry.)
- Add `lossless::apply_exif_orientation_with_edge_handling`; the existing entry
  point remains. The recovered default rejects implicit edge trimming; callers
  can explicitly select proportional trimming. This is a behavior change from
  published 0.8.4, not a removed signature.
- Raw/decoded gain-map extraction works without enabling HDR rendering; it
  inherits decoder limits and cancellation. JPEG ISO framing is shared by the
  native extractor and HDR convenience reader.
- Reuse the recovered lossless/coefficient/MPF tests and independent jpegtran,
  djpeg and ExifTool checks. Shared lossless and metadata-rewrite fuzz checks
  also run against every existing committed regression/metadata seed.
- Verify the EXIF boundary explicitly: zencodec metadata is bare TIFF; native `DecodedExtras` retains the APP1 `Exif\0\0` prefix.
- Require ultrahdr-core 0.6.0 when enabling Ultra HDR; the encoder uses its `f16` feature, which 0.5 does not provide (`70211a96`).
- Add default-off `metadata-rewrite` with codec-owned `metadata::rewrite`, moved
  from zencodecs (`aa21cba0`). zencodec owns its public request/plan types;
  zenmeta owns shared EXIF/service/plan processing. Gain-map scrubbing repairs
  MPF/XMP references and rejects ambiguous ISO/XMP parameters. This is additive
  relative to 0.8.4. Shared unpublished dependencies advance to `a31a9b68`.
- Reconcile the pending metadata stack (`1581bf08`, `da8d2982`, `e008374e`):
  secondary ISO 21496-1 gain-map parameters take precedence over XMP, with
  malformed-ISO fallback; buffered/streaming readers agree. Inventory now
  identifies the selected ISO record. This changes accepted metadata behavior
  relative to published 0.8.4; existing signatures remain.
- ISO-only gain-map output omits generated hdrgm XMP. SDR-base encoding retains
  caller EXIF/ICC/IPTC/comments and synthesizes supported wide-gamut ICC when
  absent; unsupported unsignaled gamut/transfer pairs return an error.
- CI now fetches metadata corpora serially before tests and mounts the host
  cache into cross, avoiding uncached corpus failures on Windows ARM and i686.
- Gain-map XMP parsing/generation and GContainer XML now delegate privately to
  zenmeta, retaining JPEG-owned public types. The strict PR210 validation
  (`74e727f`) is owner-approved: malformed numeric values, ambiguous properties
  and invalid XML are rejected instead of silently substituting defaults.
  XML namespace aliases remain supported; `XmpError::Invalid` is additive to
  the existing non-exhaustive error enum.
- Progressive encode's token replay batches its bit-writes: Huffman code
  and sign bit now emit as one write, refinement bits append in packed
  <=24-bit chunks instead of one call per bit, and first-scan tokens use
  `write_code_and_extra`. Measured `profile_encode` -2.4% instructions on
  top of the ScanTokenInfo hoist; output remains bit-identical.
- Progressive AC refinement tokenization holds the active scan's
  `ScanTokenInfo` outside `scan_info` for the scan's duration instead of
  re-acquiring `last_mut()` per emitted token, refinement bit, EOB run and
  restart marker, and appends refinement bits via `extend_from_slice`.
  Measured `profile_encode` -6.5% instructions (refinement scan -20.4%);
  encoded output is bit-identical (perf_manifest 35,376/42,948 rows, 0 diffs).
- Migrated to magetypes/archmage 0.9.30 `_t` SIMD constructors (`splat_t`,
  `zero_t`, `load_t`, `from_array_t`, `from_slice_t`, `load_8x8_t`); a
  mechanical rename with no behavior change.

### Fixed

- RGB-as-RGB JPEGs (Adobe APP14 transform 0, or component IDs `'R','G','B'`
  without APP14 or JFIF) decode to their R, G, B samples on every path: fused
  parallel (4:4:4, box, h2v1, fancy), wave-parallel scanline, the fast integer
  coefficient path (sequential and threaded), `decode_into`, every scanline
  read, `decode_to_ycbcr_f32` (BT.601 conversion of the R, G, B planes, was the
  planes relabelled Y, Cb, Cr) and `read_rows_ycbcr_native_i16` (now an error
  naming RGB). Several of these applied the YCbCr matrix to R, G, B. (`2b78891a`)
- `decode()` and `decode_into()` with `PixelFormat::Bgr` returned RGB order on
  the streaming baseline path. (`2b78891a`)
- `ScanlineReader::read_rows_gray8`, `read_rows_gray_f32` and
  `read_rows_gray_linear_f32` on baseline YCbCr 4:2:0 and 4:4:0 files returned
  the wrong luma for the last row of every MCU row (the row the streaming
  strip reader defers for chroma context): on a 2048x2048 4:2:0 file 258,848
  gray8 pixels differed from libjpeg-turbo's grayscale decode, by up to 246. (`2b78891a`)
- `ScanlineReader::read_rows_bgr8` used a separate per-pixel f32 conversion and
  differed from `read_rows_rgb8` by 1 on YCbCr files. (`2b78891a`)
- XYB files read through borrowed scanline readers of progressive files (the
  coefficient strip) got the YCbCr matrix instead of the XYB conversion, and
  `ScanlineReader::info()` reported `YCbCr` for XYB files. (`2b78891a`)
- Baseline XYB files with MCU-row DRI over 1024 MCUs or more failed to decode
  with `parallel` ("no decoded data"): the fused path took them and the output
  stage then skipped its result for XYB. (`2b78891a`)
- The scanline strip readers built the next MCU row's first chroma row before
  replicating the last real chroma column over the MCU padding: with 4:2:0, the
  triangle filter and an even width that is not a multiple of 16, the last
  column of the last row of each MCU row was off by up to 8 from libjpeg-turbo
  (`zj_040_decode_diff_2.jpg`). (`2b78891a`)
- The threaded fast integer path (buffered decodes of 2,000,000 px and up) skipped the
  right-edge chroma replication its sequential twin did, so the last column of
  even, non-MCU-aligned 4:2:0 / 4:2:2 images differed between `num_threads(1)`
  and the default. (`2b78891a`)
- Crafted sampling no longer panics or diverges across thread counts: a
  fractional horizontal ratio (3x1 luma over 2x1 chroma) indexed past the
  chroma strip in the fused box path; YCbCr 4:4:0 and 4:1:1 reached the
  4:2:x box kernel; oversampled grayscale (a non-interleaved scan) reached the
  scanline strip and fused kernels, which assume an interleaved MCU. (`2b78891a`)
- Non-interleaved sequential files (one scan per component) reached the
  scanline strip and wave readers, which walk interleaved MCUs, and came out
  as garbage (max diff 255 on ~99% of bytes) while `decode()` refused the
  streaming path for them. Interleaving is part of the path plan now. (`2b78891a`)
- `decode_into` with RGBA/BGRA output, nearest-neighbour upsampling and a
  progressive 4:2:0 file wider than 8192 pixels panicked
  (`row too wide for box-filter 4bpp tail`). (`2b78891a`)
- `decode_into` with `parallel` consumes a fused-parallel result instead of
  failing with "coefficient data unavailable". (`2b78891a`)
- `decode_into(PixelFormat::Gray)` failed with "unsupported color conversion"
  on grayscale JPEGs: baseline at every thread count, progressive, and
  oversampled (sampling above 1x1), while `decode()` to `Gray` succeeded. Every
  `decode_into` now converts exactly as `decode()` does. (`2b78891a`)
- The fused parallel path no longer charges its output buffer against
  `max_memory` before deciding it cannot run (the fallback path then charged
  again). (`2b78891a`)
- Wave-parallel scanline readers serve every 8-bit RGB-family read (`bgr8`,
  `rgbx8`, `bgrx8`, ...) and crop; they served only `read_rows_rgb8` and
  ignored crop. For RGB frames they also serve the derived and f32 reads; for
  YCbCr frames those need the planes and fail with an error that says so.
  Wave-only readers of 4:2:2 frames reported `Subsampling::S420`. (`2b78891a`)
- The AVX2 YCbCr kernels zero-extended Y while the AVX-512 kernel and the
  scalar tail sign-extended it. Strip rows from the unclamped IDCT (an f32
  `output_target` with `IdctMethod::Jpegli`) go below 0, so 8-bit scanline
  reads turned ringing below black into white specks in each 16-pixel SIMD
  block, and `read_rows_rgb8` and `read_rows_rgbx8` disagreed on AVX-512 hosts. (`2b78891a`)
- Scanline strip and wave readers of grayscale frames used the IDCT method as
  configured, while `decode()` uses `Libjpeg` for one-component frames (#154):
  with `IdctMethod::Jpegli` their gray rows differed from `decode()`. (`2b78891a`)
- `read_rows_ycbcr_f32` panicked when the planes held fewer than the requested
  rows; it reads the rows that fit, and a plane shorter than one row is an
  `InvalidBufferSize` error. A stride below the width is `StrideTooSmall` (was
  an internal error). (`2b78891a`)
- Wave-parallel scanline readers ignored `output_target` and the deblock mode:
  the wave decodes with the clamped IDCT and never filters, so under an f32
  target or `Boundary4Tap` their rows differed from `num_threads(1)`. Readers
  with an f32 target or a deblock mode no longer take the wave route. (`2b78891a`)
- Strip rows from the unclamped IDCT (f32 `output_target`) are bounded to
  +/-2047. A legal block with extreme chroma rang past that and overflowed the
  i16 sums of the AVX2 upsamplers and the chroma centring, so 8-bit reads of
  one file differed between SIMD tiers. (`2b78891a`)
- `read_rows_ycbcr_native_i16` from the planar wave filled the chroma padding
  columns past the image with decoded padding instead of repeating the last
  real column as the sequential strip does, so those columns depended on the
  thread count. (`2b78891a`)
- The scanline fallbacks for orientation transforms and coefficient deblocking
  decoded with the caller's `output_format` and `output_target`, then read the
  bytes as RGB: with `Bgr`, `read_rows_rgb8` returned B, G, R; with `Rgba` rows
  were read at a 3-byte stride; with an f32 target the reader failed. (`2b78891a`)
- A TEM marker (`FF01`) or a stray RST marker between SOF and the first SOS:
  the `decode()` loop read TEM as a segment with a length and the scan locator
  read both that way, while the header walk skipped them, so the walkers could
  disagree on which SOS came first (a scanline reader walked a non-interleaved scan as
  interleaved MCUs). Every walker now treats both as standalone (T.81 B.1.1.3),
  and a file whose first scan disagrees with the header walk is rejected. (`2b78891a`)
- Lossless transforms (`transform`, `apply_exif_orientation`), progressive
  restructuring and recompress `Preserve` wrote every preserved APPn/COM
  segment right after SOI. A JFIF or Adobe segment the source carried between
  SOF and SOS moved in front of SOF and changed the output's colour model
  (jpegli: max diff 207). Each preserved segment now keeps its side of SOF. (`2b78891a`)
- The same rewrites still moved colour markers that sat after the first SOS
  (between scans) in front of SOF, and placed every segment before SOF when a
  stray byte preceded SOF: the output decoded RGB as YCbCr or the reverse
  (fixtures differed by 168). The source is now walked the way the decoder
  reads it (stray bytes skipped), and a segment that sat after the first SOS
  goes before the second scan header of a progressive output; a single-scan
  output keeps it after the frame header, except JFIF, Adobe and ICC, which had
  no effect on the source and are dropped. (`2789c717`)
- A lossless transform of an Ultra HDR file whose GContainer XMP sat after SOF
  copied the XMP with the source's `Item:Length` next to a transformed gain map
  of a different length; the rewrite (or its refusal) now applies on both sides
  of SOF. (`2789c717`)
- The colour-model check accepted `JFIF` followed by any byte; it now requires
  `JFIF\0`, as libjpeg-turbo and this crate's segment parser do. (`024d3cfd`)
- Honor decode EXIF/ICC/XMP extraction flags across probe, buffered decode, streaming metadata, attached native extras and inventory. Remove the adapter's unconditional preserve-all override; denied XMP is also excluded from gain-map parameter fallback. No public signatures change (follow-up to `0975076b`).

- Pixel auto-orientation and inventory select the first reported EXIF packet, including post-scan EXIF; fill bytes cannot redirect lookup into another segment's payload. Streaming metadata uses that same packet and reports transformed dimensions. First-EXIF-without-orientation no longer falls through to a later packet. Published signatures are unchanged; these are accepted-input/output corrections (follow-up to `5aa258c1`).

- Accept standalone TEM markers after the frame header; inventory leaves following bytes separate. Components decoding treats ordinary XMP without gain-map properties as absent gain-map metadata, preserving base pixels instead of failing. Signatures are unchanged (follow-up to `ebb4dfe1`).

- Dynamic Depth extraction honors primary GContainer padding with checked offsets; native MPF parsing checks IFD/entry offsets on 32-bit targets and allocates its bounded image list fallibly. No signatures change (follow-up to `aa77bf15`).

- Preserve default decoding of MPF JPEGs embedded inside the primary APP payload; strict mode rejects that layout. Inventory and native extraction share range admission, retaining duplicate-copy bounds. Lossless rewriting checks relocation independently and refuses unsupported embedded layouts. This restores the existing default acceptance; published signatures are unchanged (follow-up to `f317459b`).

- Prefetch the exact progressive JPEG corpus key used by i686 tests; codec-corpus 1.1.0 caches the parent and nested requests separately.
- Lossy recompression refuses auxiliary-image inputs that its single-image emitters cannot preserve. MPF, ISO gain-map and namespace-aware XMP signaling share an admission guard; lossless restructuring remains available. The expert coefficient emitter refuses dangling auxiliary metadata too. Published signatures are unchanged.
- Native `DecodedExtras::icc_profile` and extended inspection share chunk validation. Native decoding now returns `None` for incomplete, duplicate, inconsistent, or empty ICC chunks instead of returning a partial profile; published signatures are unchanged.
- Ultra HDR convenience readers and streaming reconstruction retain resolved base-image ICC primaries instead of hardcoding BT.709. Profiles requiring a CMS now return an unsupported error; existing signatures remain.
- Reject oversized EXIF/APP/COM metadata with an encode error before writing output; raw EXIF is no longer silently truncated. Forward request-level `EncoderSegments` into the encoder instead of omitting them. Published signatures remain unchanged.

- Reuse metadata commits `ea224f98`/`a76f7c41`: EXIF encoding accepts a TIFF
  structure or JPEG APP1 payload and writes the `Exif\0\0` prefix once.
  The zencodec boundary now exposes bare TIFF; native `DecodedExtras::exif`
  retains its APP1-payload behavior. This is an observable metadata-byte change
  relative to published 0.8.4, without a signature change.
- Gate inventory-only Ultra HDR helper imports on `inventory`, so ordinary
  Ultra HDR/zencodec builds also pass warnings-as-errors (`6c2c4c69` follow-up).
- MPF offset arithmetic and entry-list allocation failures from PR 225
  (`897af486`) now return errors, including overflowing offsets on 32-bit hosts.
- The workspace no longer enables archmage's `testable_dispatch` for every
  member's normal dependency. Cargo unifies features, so it reached every build
  that depends on zenjpeg or zenyuv (published 0.8.4 included) and turned each
  archmage `summon()` there into a cache read, even the x86-64 baseline token's.
  zenjpeg's unit tests keep it through a dev-dependency, so their token
  permutations are unchanged; the tier benches keep it through `_dev`.
- Gamma-aware chroma conversion now interprets linear f32/u16 and BGR/BGRA
  input layouts correctly. 4:2:0 retains the zenyuv refinement kernel and
  preserves fractional samples through a float-input path; RGB8/RGBA8 retain
  their byte path. 4:2:2 and 4:4:0 use format-aware scalar readers.
- `lossless`: the dimension-swapping transforms (`Transpose`, `Rotate90`,
  `Rotate270`, `Transverse`) now write transposed quantization tables. They
  transpose every coefficient block but copied the source DQT through, so any
  asymmetric table — most camera JPEGs — decoded to wrong pixels after these
  transforms, including via `apply_exif_orientation` (#205).
- XYB decode now describes its already converted RGB output as sRGB in both
  buffered and streaming descriptor selection. Source ICC metadata remains
  intact; pixel conversion and public signatures are unchanged.
- Zq AQ correction preserves unit scales instead of clamping legitimate
  strengths to 0.20, and the controller now sees the final image strip.
  Global quality correction no longer panics for a fractional q between 99
  and 100. Existing no-controller encoding is unaffected.
- `target_quality::search_target` now selects FLOAT qualities (new
  `TargetOptions::quality_step`, default 0.25; `1.0` restores the old integer
  grid). The previous integer rounding rested on a false premise ("JPEG
  quality is integer-valued") — zenjpeg quality is `f32` end to end — and
  imposed a ~1-quality quantization floor on target-hitting error.
  `encode_with_target`'s trial cache is now keyed by `f32` bits.

### Added
- Restore the unreleased `encode_with_gainmap_metadata` policy entry point from the metadata integration stack, delegating filtering to zenmeta and assembly to the shared format-aware encoder.


- Default-off `inventory` feature reusing PR 221 (`2c963974`) and the
  zencodec-owned inventory contract. Disabled calls return typed unsupported;
  enabled calls preserve typed input-limit causes and follow the configured decode
  job, polling cancellation during
  marker traversal and entropy counting. No zenmeta types enter codec signatures.
- Default-off `extended-metadata` inspection and validated ICC, extended-XMP and
  Photoshop reassembly from PR 225 (`897af486`). The implementation is excluded
  when disabled. JPEG-specific framing and decoder-consumption rules stay here.
- Temporary pinned zencodec review dependencies for metadata integration;
  replace with released versions before publishing. The existing queued API
  breaks relative to crates.io 0.8.4 remain listed separately.

- `__oracle-tests` (internal feature) and `just colorspace-oracles`:
  libjpeg-turbo (Pillow), IJG libjpeg 9 `djpeg` and jpegli `djpegli` decode
  the colour-model fixtures; each must interpret them by its documented rule
  and match zenjpeg's decode of that interpretation within a measured bound
  the test prints (0 for libjpeg-turbo, 1 where zenjpeg's per-component f32
  path serves the layout; 0 for IJG on RGB, 1 on YCbCr; 1 for jpegli against
  `dequant_bias(true)`). zenjpeg's decode of each
  fixture must equal its decode of the twin jpegli's rule picks. CI compiles
  the test under clippy; running it needs the tools. (`fa092a6c`)
- `__zensim-research` and the recovered `zq_rd_probe` example bind the existing
  Zq loop to complete Rust candidate scoring/current attribution, with explicit
  seeds, scalar/neutral/active controls, per-pass engagement traces and terminal
  byte verification. See `docs/zensim-candidate-binding-2026-09-08.md` for exact
  scope and evidence; this is not replacement-model qualification.

- **Fuzz build gate + stable crash-seed replay.** This repo had 13 fuzz targets
  and no Fuzz workflow at all. `zenjpeg/fuzz/` is a standalone Cargo workspace
  excluded from the root, so nothing in `ci.yml` ever compiled a line of it,
  and it broke silently. Two new pieces close that:
  - `.github/workflows/fuzz.yml` — Linux-only, `push` + `pull_request`. Job
    `targets` runs `cargo check --all-targets` in `zenjpeg/fuzz` on **stable**;
    job `regression` replays the committed crash seeds. `cargo check` rather
    than `cargo fuzz build` on purpose: `cargo fuzz` needs nightly plus
    `-Zsanitizer=address` and codegens the whole graph with sanitizer coverage
    per target, while every rot this class produces is a plain resolution or
    type error — measured at ~0.2 s warm for all 13 targets here. It clones
    only `zenanalyze`, the one sibling the fuzz graph path-patches (proven with
    `cargo metadata`: 62 packages, one external path package), and deliberately
    does **not** route through zen-workspace's setup action, which rewrites
    manifests and deletes `patch.crates-io` sections — that would mask the
    exact failure the gate exists to catch.
  - `zenjpeg/tests/fuzz_regression.rs` — replays all 10 seeds in
    `zenjpeg/fuzz/regression/` through **every** entry point the 13 targets
    drive (decode matrix, limits, push/streaming rows, `read_info`, the
    truncation prefix sweep, all four container parsers, encode + roundtrip,
    and the zune-jpeg differential) under the same tight limits, on stable. It
    rides plain `cargo test -p zenjpeg --tests`, so ci.yml picks it up on all
    six platforms for free. Asserts the corpus exists, is non-empty, holds
    non-zero bytes, and that the replay loop actually visited every seed — no
    `|| true`-shaped escape hatch, so an emptied corpus fails loudly instead of
    passing vacuously (verified live: pointing it at an empty directory fails
    both tests).
  - `just fuzz-check` / `just fuzz-regression` run the two gates locally and
    are now part of `just ci`.

### Fixed (docs)

- **`Decoder::max_memory`'s "Measured cost per pixel" table now has six measured cells,
  not five.** The 4:4:4-streaming cell (3.00 B/px) had been read off the charge site
  (`width * height * out_bpp`, no coefficient storage on that path) rather than measured,
  so the heading claimed slightly more than the evidence supported. Measured it instead of
  softening the heading: `tests/decode_memory_limit.rs::streaming_444_charges_three_bytes_per_pixel`
  binary-searches the smallest `max_memory` that still admits a baseline 4:4:4 decode
  through the default `decode()`. **The documented 3.00 B/px is confirmed exactly**
  (589,824 bytes for 512×384). The assertion is `==`, not `<=`, so it fails if the
  streaming path ever starts charging for coefficient storage it does not use.

  Worth recording: the first version of that test measured **9.42 B/px** — because
  `EncoderConfig::ycbcr()` emits a *progressive* file by default (verified: the encode
  emits SOF2/`0xFFC2`) even though `ProgressiveScanMode`'s own `#[default]` is `Baseline`.
  9.42 is exactly the table's progressive 4:4:4 cell, so the wrong measurement looked like
  a plausible answer rather than an obvious error — it would have "disproved" a correct
  number. The test now forces `.progressive(false)` and asserts the fixture is SOF0. That
  accident independently corroborates the progressive 4:4:4 cell.

### Known issues

- **zenjpeg cannot be published at all right now, and it is not a CI problem.**
  With the manifest-load rot fixed, `Release`'s `Publish (dry run)` finally ran and
  reported the real blocker (run 33264805311, 2026-08-29):

      error: failed to verify manifest at `.../zenjpeg/Cargo.toml`
      Caused by: all dependencies must have a version requirement specified when
        publishing. dependency `zensim` does not specify a version

  `zensim` is pinned as a git rev with no `version` (workspace root: the rev carrying
  `ZensimProfile::A`, which the crates.io 0.2.x line dropped). That rev is **zensim
  0.3.0**, and **crates.io tops out at zensim 0.2.7** — 0.3.0 was never published. So
  there is no version string that is both true and resolvable: `version = "0.3.0"`
  publishes a crate nobody can resolve, and `version = "0.2.7"` points consumers at a
  zensim that lacks the profile the recompressor targets. Note zenjpeg 0.8.4 on
  crates.io carries `zensim ^0.2` only as a **dev**-dependency; the normal optional
  `zensim` dep is newer than that release.

  Deliberately **not** worked around. The two ways to make the gate pass — inventing a
  version, or stripping `zensim` and silently dropping `target-zq` / `recompress-iqa`
  from the published crate — are a falsehood and a public-API change respectively.
  Resolving it is a decision for the owner: publish zensim 0.3.0 to crates.io, or
  decide the published zenjpeg should not carry the zensim-backed features.

### Fixed

- **`Benchmark`'s last two steps had outlived their configuration.** With the manifest
  fixed, the benchmarks themselves ran clean and two real failures surfaced (run
  33264806779, fresh logs — the 2026-03-31 logs are long past retention):
  - `Build WASM benchmark` passed `--features "std,decoder"`, but zenjpeg has neither
    feature any more (`default = []`), so it failed outright with `error: the package
    'zenjpeg' does not contain these features: decoder, std`. Dropped the list;
    verified locally that `--no-default-features` builds the example clean. The same
    stale invocation appeared twice in `zenjpeg/examples/wasm_bench.rs`'s own doc
    comment and was corrected there too.
  - `Store benchmark results` died with `fatal: couldn't find remote ref gh-pages` —
    `benchmark-action/github-action-benchmark` fetches that branch before doing
    anything, even with `auto-push` false, and this repo has no `gh-pages` branch.
    `skip-fetch-gh-pages: true` was **not** sufficient (measured): the action then
    fails one step later on `git switch gh-pages` with `fatal: invalid reference:
    gh-pages`. Switched to `external-data-json-path`, the documented way to make the
    action store results in a file and not use a git branch at all.
    **This stops the failure; it does not restore regression tracking** — the data
    file lives only for the life of the job, so the alert threshold has no history to
    compare against, and `auto-push` is dead config besides (the workflow is
    `workflow_dispatch`-only, so `github.event_name == 'push'` is never true). Real
    tracking needs somewhere durable for that file *and* a push trigger; both are
    owner decisions.
  - `Parse benchmark results` understood only criterion output, so the wasm leg — which
    runs `examples/wasm_bench.rs`, not `cargo bench` — parsed **zero** results and
    handed `[]` to the action, which reported the unhelpful `No benchmark result was
    found`. The parser now handles both formats, and an empty parse fails loudly at
    the parser with the reason instead of two steps later. Both patterns were checked
    against real captured output from run 33265431868 (8 wasm results, 22 criterion),
    including the `µs` → ns conversion.

- **`Release` and `Benchmark` were both dead, from the same rot that killed zenyuv CI.**
  This repo carried FOUR hand-maintained copies of the sibling-clone + manifest-strip
  recipe (`ci.yml`, `zenyuv-ci.yml`, `release.yml`, `benchmark.yml`). Only `ci.yml` was
  ever kept current; the other three rotted identically and died at manifest load, and
  nobody noticed because a per-repo CI check only ever looks at the repo's *newest* run —
  which is green. `release.yml` and `benchmark.yml` clone three siblings (not
  `zenanalyze`) and their strip lacked the `-e '/zenpredict.*path/d'` that `ci.yml`'s
  i686 job has carried, and passed with, the whole time. Since `zenjpeg` path-deps the
  unpublished `../../zenanalyze/zenpredict`, cargo could not parse the workspace at all:

      error: failed to load manifest for workspace member `.../zenjpeg`
      Caused by: failed to load manifest for dependency `zenpredict`
      Caused by: failed to read `.../zenanalyze/zenpredict/Cargo.toml`

  Measured, not inferred: a `workflow_dispatch` of Release on 2026-08-29
  (run 33264097169) failed at "Run tests" with exactly that, and a scaffolded local
  repro reproduced it byte for byte. Both workflows now call one composite action,
  `.github/actions/prepare-zenjpeg-workspace`, which carries the recipe once and ends
  with a guard that fails loudly if any out-of-checkout path dep survives the strip.
  Deleting the dep rather than cloning `zenanalyze` is deliberate — `cargo publish`
  rejects a versionless path dep, and the graph still resolves a single
  `zenanalyze 0.2.0` through the workspace-root `[patch.crates-io]` git entry (verified
  with a full `cargo metadata`: 275 packages, no sibling checkout).

- **`Release` could create a GitHub Release for a version it then failed to publish.**
  On 2026-06-01 (run 26756503782) the job ran the tests, built the docs, created the
  GitHub Release for v0.8.4, and only then died on its last step with `error: failed to
  publish zenjpeg v0.8.4 ... Caused by: please provide a non-empty token`. crates.io has
  0.8.4 only because a human published it by hand afterwards — this workflow has never
  successfully published anything. Added a `CARGO_REGISTRY_TOKEN` preflight as the
  job's **first** step, scoped to the real publish path so dry runs and tag-less
  dispatches are unaffected. **This repository still has no repository secrets at all**
  (the only org secret visible to it is `CODECOV_TOKEN`), so releasing remains blocked
  until someone adds `CARGO_REGISTRY_TOKEN` under Settings → Secrets and variables →
  Actions; the difference is that it now fails in five seconds saying so, instead of
  twenty minutes in with a release half-made.

- **`decode_into()` silently dropped crop, deblocking and ICC correction.**
  `decode_into` has a "direct" path that decodes straight into the caller's
  buffer, bypassing every post-decode stage, and a fallback that runs the
  ordinary `decode()` and copies. The direct-path eligibility check excluded
  lossless transforms, non-sRGB output targets and the coefficient-domain
  deblock modes — but not three settings that also live after the decode loop.
  All three were accepted and then discarded, with no error:
  - **`crop_region`.** `.crop(..).decode_into(..)` with a destination sized for
    the full frame wrote and reported the **whole 18432-byte uncropped image**,
    byte-identical to an uncropped decode, where `.crop(..).decode(..)` returns
    32x32 / 3072 bytes. With a correctly crop-sized destination it instead
    failed with an *internal* error (`dst too small for fast i16 subsampled`)
    — the fast path trying to write the full frame into the caller's smaller
    buffer.
  - **`DeblockMode::Boundary4Tap` / `AutoStreamable`.** Only `Knusperli` and
    `Auto` were excluded. The two streaming-compatible modes were admitted and
    then not applied: 4819 of 18432 bytes wrong (max delta 10) at Q25 against
    `decode()`.
  - **`correct_color`.** The correction runs on the assembled output, so the
    direct path skipped it — while `codec::info::decode_descriptor` still
    stamps the result `Cicp::SRGB` whenever `correct_color` is `Some`. A
    wide-gamut JPEG therefore reached a zencodec sink as source-gamut pixels
    *labelled sRGB*, which nothing downstream can detect. Measured with a
    Display-P3-primaries source corrected to sRGB: **17417 of 18432 bytes
    wrong, max delta 108**. `codec/decode.rs`'s push-decoder path uses
    `decode_into`, so this was reachable from the zencodec API.

  All three now fall through to `decode_into_via_decode`, which delegates to
  `decode()` and copies — correct output at the cost of one intermediate
  buffer, exactly as `Knusperli`/`Auto` already did. The fast path is
  unchanged for the configurations it was actually valid for.

  Gate: `zenjpeg/tests/decode_into_parity.rs` — `decode_into` must be
  byte-identical to `decode` for the same configuration, across crop (aligned,
  unaligned, percent), all five deblock modes, ICC correction, crop+deblock
  combined, and four pixel formats at two subsamplings. Each stage-specific
  test is paired with a guard proving the stage changes pixels at all, so none
  of them can pass vacuously. Mutation-verified: restoring each of the three
  eligibility conditions fails exactly its own test.

- **`Decoder::max_memory()` was inert — it is now enforced.** The setting had a
  field, a `Default` (512 MB), a `Debug`, two setters, a getter, two
  `codec/decode.rs` sites that wrote it, an
  `enforces_max_memory(true)` capability advertised to zencodec consumers, and
  a `fuzz_decode_limits` target that set it — and **no reader anywhere in the
  decode implementation**. `MemoryTracker`, the type built for this, was
  constructed only in its own unit tests.

  Measured on the pre-fix code path (peak RSS via `/usr/bin/time -l`, release
  build): a **265-byte** header declaring 15000x8000 (120 MP, exactly the
  `max_pixels` default, so the pixel cap does not catch it) decoded to a peak
  of **716 MiB**, against **2.7 MiB** for the same header at 64x64. The
  `max_memory(64 MB)` in the fuzz target changed nothing.

  `JpegParser` now carries the budget and charges it *before* each allocation
  whose size comes from the header-declared dimensions: full-frame coefficient
  storage (baseline, arithmetic, progressive) with its per-block count and
  nonzero-bitmap side tables, and the full-frame pixel output on every path
  (streaming, fused parallel, buffered). Charges accumulate across the whole
  decode, so a multi-scan file cannot spend the budget repeatedly. Exceeding it
  returns `ErrorKind::ResourceLimitExceeded` with `zencodec::LimitKind::Memory`.
  `O(width)` per-MCU-row strip scratch is deliberately not charged — a small
  header cannot amplify it — so the cap bounds dimension-driven growth, not
  exact peak RSS. `0` and `u64::MAX` both mean unlimited, matching `max_pixels`.

  **Behaviour change the owner should review.** The 512 MB default was
  previously decorative; it now rejects decodes. Measured budget per pixel:

  | path | 4:2:0 | 4:4:4 |
  |---|---|---|
  | baseline, streaming (default `decode()`) | 3.00 B/px | 3.00 B/px |
  | baseline, buffered (coefficients, transforms, non-interleaved scans) | 6.03 B/px | 9.05 B/px |
  | progressive | 6.22 B/px | 9.42 B/px |

  So the default admits ~179 MP of streaming baseline but only ~89 MP of 4:2:0
  buffered, ~86 MP of 4:2:0 progressive and ~57 MP of 4:4:4 progressive —
  while `max_pixels` still defaults to 120 MP. **The two defaults no longer
  agree**: frames between roughly 57 MP and 120 MP pass the pixel cap and are
  then refused by the memory cap. Reconciling them (raising
  `DEFAULT_MAX_MEMORY`, lowering `DEFAULT_MAX_PIXELS`, or leaving the
  asymmetry as an explicit policy) is a defaults decision and was left alone
  here. No test in the suite trips the new cap.

  Gate: `zenjpeg/tests/decode_memory_limit.rs` — 6 tests building the
  amplification header from scratch in-test (no fixture; it is 265 bytes of
  markers) across baseline-interleaved, baseline-non-interleaved and
  progressive, asserting the typed error, that raising the cap admits the same
  file, that the sentinels mean unlimited, that charges accumulate across
  scans, and that ordinary images are unaffected. Mutation-verified: making
  `charge_memory` a no-op reproduces the pre-fix behaviour and fails 4 of the
  6. `fuzz/fuzz_targets/fuzz_decode_limits.rs` now exercises a real cap.

- **Sequential JPEGs split into non-interleaved scans decoded to garbage.** A
  frame may legally be written as one scan per component (`Ns=1`, ISO/IEC
  10918-1 A.2.2): `cjpeg -scans` with a `0;\n1;\n2;` script emits exactly that,
  and the reference testdata already carried two
  (`internal/jpegli-cpp/testdata/jxl/flower/flower_small.q85_{420,444}_non_interleaved.jpg`).
  Every whole-frame decode path treated such a scan as if it were interleaved:
  - `can_use_streaming()` inspected only frame-level fields, so a three-scan
    4:2:0 file matched the `(2,2,1,1)` arm. The streaming decoder then read the
    luma-only scan as though each MCU carried Y+Cb+Cr, left the chroma strips at
    their allocated zeros, and latched `streaming_rgb` — after which the Cb and
    Cr scans were decoded into coefficients that the output stage discarded.
  - `try_fused_parallel_decode()` gated on MCU count and DRI alignment but never
    on scan shape, so `--features parallel` hit the same wrong reading.
  - `decode_scan()` and `decode_arithmetic_scan()` walked the frame's
    MCU-padded grid, but a non-interleaved scan holds `ceil(x_i/8)*ceil(y_i/8)`
    data units in raster order over the component's own grid — 11x7 rather than
    12x8 at 88x54 4:2:0.

  Measured before the fix, 88x54 4:2:0/4:2:2/4:4:4 pairs from `cjpeg`: up to
  **255** channel delta on **99.6%** of output bytes vs libjpeg-turbo's `djpeg`
  (not a greyscale image — saturated garbage, because Y was descrambled against
  a zeroed chroma plane). After: byte-identical to `djpeg` on all three, and to
  the interleaved encoding of the same coefficients.

  The single-component case is the same rule, so this also corrects
  `grayscale_24x16_sampling2x2.jpg` (a 1-component frame with `Hi=Vi=2`, whose
  `3x2` true grid is not the MCU grid's `4x2`): **576 of 1152 output bytes were
  wrong, max delta 246**; now byte-identical to `djpeg`. That is the only
  existing corpus output this change moves —
  `grayscale_16x24_sampling2x2.jpg`, `non-interleaved-mcu.jpg`, `mjpeg.jpg`,
  `blank_800x280.jpg` and `Reconyx_HC500_Hyperfire.jpg` were verified
  byte-identical to `djpeg` both before and after.

  Gate: `zenjpeg/tests/non_interleaved_scans.rs` — 8 tests over committed
  `cjpeg`/`djpeg`-verified fixture pairs (4:2:0, 4:2:2, 4:4:4, partially
  interleaved `{Y}{Cb,Cr}`, arithmetic SOF9, grayscale `Hi=Vi=2`, and a
  264x264+DRI pair large enough to reach the fused parallel decoder). Each pair
  is the same source at the same quality and sampling differing only in scan
  layout, so identical coefficients must give byte-identical pixels; `djpeg`
  confirms the oracle on every pair. The non-interleaved block geometry is now
  one shared `parser::component_block_grid` used by the baseline, arithmetic
  and progressive paths instead of three copies.

- **Pushes to `main` now cancel their superseded CI runs.** `ci.yml` and
  `zenyuv-ci.yml` keyed their concurrency group on
  `${{ github.head_ref || github.run_id }}`. `github.head_ref` is populated only
  for `pull_request` events, so on a push it was empty and the group fell through
  to `github.run_id` — unique per run, so no two pushes ever shared a group and
  `cancel-in-progress` could never fire. Measured here, not theorised: three
  commits pushed 74 seconds apart on 2026-08-28 (20:28:56 / 20:29:44 / 20:30:10)
  each ran a full matrix to completion with none cancelled, and the same pattern
  repeated at 17:07–17:09 on 08-27. Both matrices carry `macos-latest` plus
  `macos-26-intel`, so the waste landed on the scarcest runner pool. Both now key
  on `${{ github.ref }}`, which is set for both event types (`refs/heads/main` on
  push, `refs/pull/N/merge` on a PR): PR cancellation is unchanged and
  consecutive pushes supersede each other. This matches the form `coverage.yml`
  and `fuzz.yml` already used correctly.
- **"zenyuv CI" had been red on every leg for 74 days** (2026-06-16 .. 2026-08-29,
  11 consecutive failed runs), and not from a code regression: all six jobs died at
  manifest load with `failed to load manifest for workspace member .../zjr-calibrate`
  → `failed to read .../zenanalyze/zenpredict/Cargo.toml`. `zenyuv-ci.yml` clones no
  siblings (by design — `zenyuv` is a leaf crate) and reduced the workspace with a
  **deny-list** sed naming four members to delete, copy-pasted verbatim into all six
  jobs. Workspace member #5 `zjr-calibrate` path-deps `zenjpeg`, which path-deps the
  unpublished sibling `../../zenanalyze/zenpredict`; none of the six copies were
  updated, so cargo could not parse the workspace for `cargo fmt --check` either.
  Replaced with an **allow-list** — `.github/actions/zenyuv-only-workspace`, one
  composite action used by all six jobs, that reduces `members` to exactly
  `["zenyuv"]` and fails loudly if it cannot. Member #6 and everything after it is
  stripped the day it lands, with no edit to CI.

- **`zenjpeg/fuzz` could not resolve at all** — every fresh resolve died before
  compiling a line with `failed to select a version for the requirement
  zenanalyze = "^0.2.0"` (crates.io tops out at 0.1.0). `4f2b3390` (2026-08-29)
  moved `zenanalyze` from a git rev pin to a crates.io version resolved through
  a `[patch.crates-io]` at the **repo-root** manifest — the right shape there —
  but a `[patch]` table is only read from the workspace root of the build being
  performed, and `zenjpeg/fuzz` is its own `[workspace]` consuming zenjpeg by
  `path = ".."` (the member crate), so the root's table never applied. Carried
  the entry into `zenjpeg/fuzz/Cargo.toml` and refreshed that workspace's stale
  lock (which still pinned `zenanalyze?rev=13d40c3be60e` and held archmage /
  magetypes at 0.9.26 against the 0.9.27 floor the current zenanalyze needs).
  Same failure and fix as zenpipe `7040aa6a` / zenjxl `1ae0da79`.

  Patched **by path**, not git like the root table: the `../../../zenanalyze`
  checkout is mandatory here regardless, because zenjpeg declares `zenpredict =
  { path = "../../zenanalyze/zenpredict", optional = true }` and Cargo loads a
  path dependency's manifest during resolution even when the activating feature
  is off (verified with a minimal repro). A git patch would fetch a second,
  independently resolved copy of the same repo alongside it. `zenanalyze-api`
  is deliberately **not** patched — `cargo metadata` shows no such node in this
  graph, and an entry for a non-existent edge only emits "patch … was not used
  in the crate graph" on every invocation. Both notes are recorded in the
  manifest, along with the removal condition (zenanalyze 0.2.x publishing).

  **All 13 targets compiled clean once resolution was fixed** — no `Limits`-style
  API drift of the kind that had rotted eight of zenpipe's targets. The
  resolution failure was the whole of the breakage.

- Stale fuzz docs: `just fuzz` listed only 8 of the 13 targets (`cargo fuzz run`
  on a name with no `[[bin]]` fails, so the five container/push-decode targets
  were unrunnable via the recipe), and `zenjpeg/fuzz/README.md`'s target table
  listed 5. Both now list all 13.

### Changed

- **Third-party lockfile refresh — 45 packages, `Cargo.lock` only.** Run as
  `cargo update -p …` naming each of the 236 third-party packages individually,
  with every zen-family crate excluded (`zenpng`, `zensim`, `zenanalyze`,
  `zenanalyze-api`, `zenpixels*`, `zencodec*`, `zenresize`, `zenblend`,
  `zenpredict`, `zentone`, `zenyuv`, `zenbench`, `zenjpeg-bench-utils`,
  `archmage`, `magetypes`, `garb`, `linear-srgb`, `whereat`, `enough`,
  `almost-enough`, `butteraugli`, `fast-ssim2`, `mozjpeg-rs`, `codec-eval`,
  `codec-corpus`, `ultrahdr-rs`, `ultrahdr-core`, `jpegli-internals-sys`), so
  nothing in the sibling graph moved and no manifest requirement changed.
  No package was removed from the graph.

  The moves that touch arithmetic are the ones worth naming: **`wide` 1.5.0 →
  1.7.0** and **`safe_arch` 1.1.0 → 1.2.0** (the SIMD primitives under the DCT
  and colour paths), **`yuv` 0.8.16 → 0.8.17** (the YUV conversion comparison
  path), and `zune-core` 0.5.1 → 0.5.3 (the reference decoder). Also
  `thiserror` 2.0.19 → 2.0.20, `imgref` 1.12.2 → 1.12.3, `flate2` 1.1.9 →
  1.1.10, `crc32fast` 1.5.0 → 1.5.1, `cc` 1.4.0 → 1.4.4, plus
  wasm-bindgen/clap/syn/zerocopy.

  Verified against the refreshed lock with
  `--features "parallel,moxcms,ultrahdr,zencodec,boundary-rd,__expert"`:
  **2465 tests pass, 0 fail** (130 pre-existing `#[ignore]`s that need external
  corpora, testdata or a C++ jpegli build). The byte-identity gates
  specifically re-run clean — `boundary_rd_hash_lock`,
  `libjpeg_idct_all_paths_parity` (the all-SIMD-paths IDCT check, which is
  exactly what a `wide` bump would break), `lossless_dispatch_parity`,
  `decode_path_dispatch_parity` and `decode_into_parity` — so the SIMD moves
  are pixel-neutral here. Four of CI's five clippy invocations,
  `cargo fmt -p zenjpeg -p zenjpeg-bench-utils --check`, and
  `cargo hack check -p zenjpeg --rust-version` (MSRV) are all clean.

  Two host-specific limitations, both reproduced identically on the *pre-update*
  lockfile and therefore not caused by this refresh: `jpegli-internals-sys`
  ships a GNU-format static archive that will not link on macOS
  (`ld: archive member 'adaptive_quantization.cc.o' not a mach-o file`), so
  these runs used the sanctioned `ZENJPEG_SKIP_CPP=1` opt-out and the C++
  parity suite was not executed on this host; and
  `cargo clippy -p zenjpeg --lib -- -D warnings` reports
  `upsample_h2v2_libjpeg_row_scalar` as never used on aarch64, because that
  function's call sites and its `allow(dead_code)` are both
  `target_arch = "x86_64"`-gated (`src/decode/upsample.rs:632`). CI's Clippy
  job runs on `ubuntu-latest`, so neither affects CI.

  Not taken: `bincode` `1.3` → `3.0.0`. It is a dev-dependency used to
  serialize test data, and 3.0 is two major versions on from 1.3 with a
  rewritten API — a port, not a routine bump. `moxcms` still resolves two
  instances (0.8.1 and 0.9.0); the isolated 0.8.1 comes from the `ultrahdr-rs`
  dev-dep and is already documented at length in the workspace manifest — it is
  a zen-family constraint and out of scope for a third-party pass.

  The two **nested** tracked lockfiles were refreshed under the same
  constraint: `zenjpeg/fuzz/Cargo.lock` (30 packages) and `apidoc/Cargo.lock`
  (22 packages — `camino` 1.2.5, `rustdoc-types`, `serde`, `syn`). The fuzz
  workspace is the one CI actually compiles (`fuzz.yml`,
  `working-directory: zenjpeg/fuzz`, `cargo check --all-targets`) and it still
  checks clean; `apidoc/` is the CI-free snapshot runner and also checks clean.

- **`zencodec` / `zenpixels` / `zenpixels-convert` / `zencodec-testkit`
  requirements widened to span the published minor and the next.** Five
  requirement lines across three workspaces:

  | manifest | was | now |
  |---|---|---|
  | `Cargo.toml` (workspace dep) | `zencodec "0.1.26"` | `">=0.1.26, <0.3.0"` |
  | `Cargo.toml` (workspace dep) | `zenpixels "0.2.16"` | `">=0.2.16, <0.4.0"` |
  | `Cargo.toml` (workspace dep) | `zenpixels-convert "0.2.16"` | `">=0.2.16, <0.4.0"` |
  | `zenjpeg/Cargo.toml` (dev-dep) | `zencodec-testkit "0.1.0"` | `">=0.1.0, <0.3.0"` |
  | `zenjpeg/fuzz/Cargo.toml` | `zenpixels "0.2.10"` | `">=0.2.10, <0.4.0"` |

  The fuzz crate keeps its own lower floor (0.2.10) — only the ceiling moves.

  Why: a caret requirement on a `0.x` crate caps at the *next* minor, so a
  consumer on `0.2.x` and a consumer on `0.3.x` are semver-incompatible and
  Cargo resolves **two copies**. Two copies of `zenpixels` means `PixelSlice`
  from one is not `PixelSlice` from the other, and types stop unifying across
  the crate boundary — the same failure mode the `zenanalyze` rev-pin entry
  below describes, reached by a different route. zenjpeg sits in a dependency
  graph with ~20 sibling crates that have already been widened; leaving these
  five narrow is what would split the graph once `zencodec 0.2.0` exists.

  Verified per workspace, not assumed — `zenjpeg/fuzz` and `apidoc` are their
  own workspaces and do **not** inherit the root `[patch.crates-io]`:
  - root: `cargo metadata --locked` rc=0, one `zencodec` (0.1.26), one
    `zencodec-testkit` (0.1.0), one `zenpixels` (0.2.16), one
    `zenpixels-convert` (0.2.16)
  - `zenjpeg/fuzz`: rc=0, one `zencodec` (0.1.26), one `zenpixels` (0.2.16),
    one `zenpixels-convert` (0.2.16)
  - `apidoc`: rc=0, no `zen*` packages in its graph at all
  - all three tracked lockfiles byte-identical before and after — every lock
    was already at the newest version in the widened range, so resolution does
    not move.

- **`zenanalyze` / `zenanalyze-api` unified to crates.io versions + one
  workspace-root `[patch.crates-io]`; the picker's offer reuse is now
  version-pinned per feature.** Owner directive 2026-08-28: "zenanalyze-api
  should be the sole contract and intermediary so different zenanalyze versions
  can compile together" (`docs/sole-contract.md` in imazen/zenanalyze).

  Both were **git-rev pins** — and, oddly, two *different* revs of the same repo
  (`zenanalyze` 13d40c3, `zenanalyze-api` 47b4d0f5) — with a comment claiming
  that pinning the same rev across codecs keeps the contract type unified. It
  does the opposite: Cargo unifies by source, so a rev pin is its own source.
  zenavif carried 47b4d0f5, zensquoosh 7b84d53c, zenpipe/zencodecs the registry
  form; any graph combining them resolved several incompatible `Offer` types
  (zenpipe recorded the E0308 in its manifest). A rev pin also cannot reach
  `zenanalyze`'s own internal `{ version, path }` dep on the contract, which a
  root patch rewrites along with everything else.

  The 47b4d0f5 pin was additionally old enough that this crate compiled against
  a **superseded contract API** (`Request::new(names, analyzer_version,
  defs_version, config_hash)`), a shape absent from the published crate.

  `pick_config_from_offer` now gates reuse twice: the baked model's
  `analyzer_version` / `config_hash` stamps must match the offer's `Provenance`
  (compared unconditionally, exactly as the old key did — an unstamped bake
  therefore declines reuse and runs its own pass), and then every wanted column
  must be present at the code version THIS build defines for it, matched on the
  contract's qualified `name@hex8`. `Select::Features`, never `Select::Names`:
  these values feed coefficients fit against those exact definitions, so a
  drifted column must miss rather than be silently substituted. The per-feature
  gate subsumes the old whole-build `feature_defs_version` stamp at a finer
  grain — one re-defined column declines reuse instead of one upstream bump
  invalidating every offer. New test coverage for exactly that case.

  Verified: `cargo test -p zenjpeg --features __picker-research --lib`
  (1,116 pass).


### QUEUED BREAKING CHANGES (Pattern-B error envelope)

- **BREAKING:** the `zencodec::encode::EncoderConfig` / `EncodeJob` / `Encoder` /
  `zencodec::decode::DecoderConfig` / `DecodeJob` / `Decode` / `StreamingDecode`
  trait impls in `crate::codec` switch `type Error` from `crate::error::Error`
  to `whereat::At<zencodec::CodecError>` (36574227, "Pattern B"). Any downstream
  code naming the associated `Error` type directly (rather than going through
  `?`/`.into()` or the codec-agnostic `CategorizedError` trait) must update to
  the new envelope type.
- **BREAKING:** the 4 delegating convenience methods built on those trait impls
  change return type accordingly: `JpegEncoderConfig::encode` and
  `JpegDecoderConfig::{decode, probe_header, probe_full_metadata}` now return
  `Result<_, At<CodecError>>` instead of `Result<_, crate::error::Error>`.
  Recover the native `Error` detail via `CodecError::detail`
  (`zencodec::CodecError`) when needed.
- Landed on `main` in 36574227 without an accompanying version bump, so `main`
  could otherwise publish this break as a patch release. **Defensive pre-bump:**
  crate version advanced 0.8.7 → 0.9.0 (e966c566, Cargo.toml only — not a
  publish/tag/release; those still need the owner's explicit go-ahead) so a
  future `cargo publish` from `main` reflects the break in its version number.
  `cargo semver-checks` itself cannot currently run against this crate (see
  below) — the break was confirmed by direct inspection of the trait `type
  Error` and convenience-method return-type changes in 36574227.
  - **Known limitation:** `cargo semver-checks check-release -p zenjpeg` fails
    to even build the "current" side — it extracts the crate standalone
    (`cargo add --path`), which loses the workspace's `[patch.crates-io]`
    override that currently supplies the unreleased `zencodec`
    `CategorizedError`/`ErrorCategory`/`LimitKind`/`CodecError` API this crate's
    error taxonomy depends on. This is a pre-existing condition of the Pattern-B
    work (36574227), not something introduced by the fixes in this entry.
    **Update:** `zencodec` 0.1.26 published, but the `[patch.crates-io]` entry
    was not immediately droppable — see the "zencodec 0.1.26" entry below.
    **Update 2:** `zencodec-testkit` 0.1.0 is now published and the
    `[patch.crates-io] zencodec` entry is dropped, removing this blocker
    (semver-checks not yet re-run — verify before the next release).

### Changed

- **Ultra HDR measured-nits pass (zensim campaign appendix AA).**
  (1) `ReconstructHdr`'s envelope `content_light_level` is now MEASURED from
  the reconstructed pixels via the zenpixels owner
  (`zenpixels_convert::CllMeasure::measure_max`, MaxRGB per CTA-861.3,
  BT.2408 anchor) instead of being derived from the gain map's declared
  capacity — a range bound that over-states content whenever the range isn't
  fully used — and MaxFALL is filled from the same scan (f16 output keeps the
  capacity-derived fallback; the mastering-display peak deliberately stays
  capacity-derived — it describes what the encoding can express).
  (2) `encode_ultrahdr_luma`'s `Bt2446C` constants now state FACTS — the
  per-transfer input normalization of the fused splitter's rows
  (`curve_input_scale_nits`: linear/sRGB → 203, PQ → 10 000, HLG → 1) and the
  curve's calibrated ~100-nit SDR reference — instead of an assumed
  1000-nit content peak + a mis-slotted 203-nit "SDR peak". VERSION FACT: the
  published zentone 0.1.0 this build resolves reserves both params (curve is
  input-relative), so (2) is byte-neutral today; the
  `bt2446c_params_inert_at_zentone_0_1` pin fails loudly when a zentone bump
  makes them live, forcing conscious re-verification. zenpixels /
  zenpixels-convert min 0.2.16 (+`hdr-experimental` under the `ultrahdr`
  feature). The declared-grid-vs-quantization-basis defect in the fused
  metadata is tracked separately (#193) and untouched here.
- **zencodec encode memory pre-flight now gates on the calibrated peak
  estimate (26edba9a).** With `ResourceLimits::max_memory_bytes` set, all
  zencodec encode entry points compare the budget against
  `heuristics::estimate_encode(..)`'s `peak_memory_bytes` (the
  VmHWM-calibrated working set, a safe upper bound from the 2026-06-23
  sweep) plus the held input buffer — the same convention
  `estimate_encode_resources` reports — instead of just the `w*h*bpp`
  input buffer (1024×1024 RGB8: 3 MiB claimed vs ~9-12 MiB real peak).
  Encodes near a tight budget that previously slipped through now fail up
  front with `ErrorCategory::Resource(Limits(Memory))`; raise
  `max_memory_bytes` if the honest estimate rejects a budget you know is
  sufficient. No thread-count hook: zenjpeg's one-shot encode is measured
  serial (`encode_threading_info()` = SERIAL), so there is no
  thread-memory axis to cap.
- **The default decoder IDCT is now `IdctMethod::Libjpeg`, not `Jpegli`
  (closes #86).** Out of the box, `Decoder::new()` is now **byte-for-byte
  identical to libjpeg-turbo / mozjpeg / djpeg** — the default
  `ChromaUpsampling::Triangle` already selected turbo's fancy-upsampling, and
  `Libjpeg` switches the remaining two stages (islow IDCT + turbo's 16-bit
  YCbCr→RGB tables). Decoded pixels change by up to 2-3 levels per channel for
  **color** images that did not set `.idct_method()` explicitly; grayscale is
  unaffected (1-component sources already forced `Libjpeg`, #154). Opt back in
  with `.idct_method(IdctMethod::Jpegli)`.
  - **Why:** `Jpegli`'s 2-3 level drift broke every downstream regression
    baseline captured against libjpeg-turbo — 8 of 15 remaining imageflow
    failures in its zen-codecs-only build traced to it (#86). It is also the
    *less accurate* kernel: measured against an f64 reference it carries a
    systematic +0.002..+0.004 bias (the extra `+512` in its pass-2
    `SCALE_BITS`), where islow is unbiased.
  - **Cost:** ~3% of decode wall time (`benches/decode_zenbench.rs`). #86 held
    this open citing a "~37% decode overhead" — that figure was stale, from
    before the guarded SIMD islow kernel landed (28.1 ns vs 23.4 ns per dense
    block, i.e. +20% on the kernel alone, which is a few % end-to-end). The
    stale claim has been removed from the `idct_method()` docs.
  - `IdctMethod::Jpegli` is a **misnomer** and its docs now say so: it is the
    stb/zune 12-bit Loeffler, not what C++ jpegli uses (jpegli decodes with a
    float IDCT — zenjpeg's f32 path, which XYB/`dequant_bias` route to).
  - Pinned by `default_decoder_is_byte_exact_with_libjpeg_turbo`
    (`__ffi-tests`), which asserts a bare `Decoder::new()` == mozjpeg across
    sizes × chroma regimes × subsampling × baseline/progressive. Nothing pinned
    the old default — every prior check either set the method explicitly or
    tolerated `max_diff <= 3`, which 0 trivially satisfies.

- **build: unreliable C++ jpegli compilation no longer breaks the Rust test
  suite.** The `jpegli-internals-sys` build script previously aborted the whole
  workspace build whenever the C++ jpegli toolchain failed — a flaky/absent
  compiler, a missing system header, or the submodule on the wrong branch —
  because `cc`'s `.compile()` calls `process::exit(1)` and `cmake`'s `.build()`
  panics. It now uses `cc::Build::try_compile` and wraps the `cmake` step in
  `catch_unwind`, so ANY C++ build failure degrades to an empty crate (the
  `missing_jpegli_cpp` cfg) with a clear `cargo:warning` instead of a hard
  failure; `cargo test` still builds and runs the full Rust suite. Set
  `ZENJPEG_SKIP_CPP=1` to skip the C++ build intentionally. `zenjpeg-bench-utils`
  degrades in lockstep by reading the sys crate's new `available` build metadata
  (`DEP_JPEGLI_INTERNALS_FFI_AVAILABLE`), so its `cjpegli-ffi` helpers surface a
  runtime error rather than a compile failure. Only the `--features __ffi-tests`
  C++-parity tests are disabled when C++ is unavailable; the happy path
  (C++ present + healthy toolchain) is byte-for-byte unchanged.

- **deps: `zencodec` 0.1.25 (pre-release git pin) → 0.1.26 (released).** The
  workspace `zencodec` dep is now `{ version = "0.1.26" }` against the real
  crates.io release. The `[patch.crates-io] zencodec` entry is *retargeted*,
  not dropped: it now points at git tag `v0.1.26` (commit `998edf5f`, content-
  identical to the published crate) instead of the old pre-release rev.
  `zencodec-testkit` (in `zenjpeg/Cargo.toml`) is unpublished and path-deps
  `zencodec` internally (`{ path = "..", version = "0.1.21" }`); dropping the
  patch entirely splits the graph into two non-unified `zencodec` instances
  (registry 0.1.26 vs. the testkit checkout's path copy), which fails to
  compile every conformance test that passes zenjpeg's own types into
  `zencodec_testkit`'s generically-bound checks (`E0277`, "perhaps two
  different versions of crate `zencodec` are being used?" — confirmed via
  `cargo update -p zencodec` producing two `[[package]]` entries in
  `Cargo.lock` before this fix). Both the workspace patch and the
  `zencodec-testkit` dev-dep now pin the same `v0.1.26` tag so the graph
  unifies on one `zencodec` again. Drop the patch for good once
  `zencodec-testkit` publishes.
- **deps: `zencodec-testkit` 0.1.0 published — `[patch.crates-io] zencodec`
  retired** (follow-up to the entry above, 2266dc9e). The testkit dev-dep is
  now the plain crates.io `"0.1.0"` (its `zencodec ^0.1.26` requirement
  resolves from the registry, so the graph unifies on one `zencodec` with no
  patch), and the workspace `[patch.crates-io] zencodec` tag-pin is removed.
  Only the pre-existing `ultrahdr-core` patch remains.
- **deps: `ultrahdr-core` bumped to `>=0.5, <0.7` — the remaining
  `[patch.crates-io]` entry noted above is now retired too** (e841f9bd).
  `ultrahdr-core` 0.6.0 published on crates.io (imazen/ultrahdr) already
  contains the git-rev this workspace was patched to (`3ac20f99`, confirmed
  via `git merge-base --is-ancestor`), so the patch is redundant. Also picks
  up `zenpixels`/`zenpixels-convert` 0.2.16 (now published), which fully
  unifies this workspace's own `moxcms` dependency onto a single `v0.9.0`
  instance in the *shipped* graph. `ultrahdr-core` 0.6.0 made
  `HdrOutputFormat::LinearF16` opt-in behind a new `f16` feature (was
  unconditional); forwarded `ultrahdr-core/f16` through this crate's own
  `ultrahdr` feature to keep `ReconstructHdr`'s `wants_f16` output path
  compiling. One isolated `moxcms 0.8.1` instance remains, confined to the
  `ultrahdr-rs` *dev*-dependency subtree (test-only, never ships) — it
  requires `zenjpeg 0.9.0` itself to publish first (see QUEUED BREAKING
  CHANGES above), a circular dependency this repo can't unblock alone.
- **deps: `codec-eval` bumped to `0.3.3`, eliminating the second isolated
  `moxcms 0.7.11` dev-dependency instance.** codec-eval 0.3.1/0.3.2 both
  required `fast-ssim2 = "^0.7.2"`, and fast-ssim2 0.7.2/0.7.3 are both
  yanked with no 0.7.4 ever published — codec-eval >0.3.0 was unresolvable
  from crates.io at all, so this workspace's Cargo.lock was stuck on 0.3.0,
  whose moxcms pin predated codec-eval's own later `moxcms = "0.8"` bump.
  Published codec-eval 0.3.3 (bumps fast-ssim2 past the yanked range, widens
  its own moxcms range to cover 0.9.0); `cargo update -p codec-eval@0.3.0`
  picked it up here. The shipped `moxcms` graph is unchanged (was already
  unified at 0.9.0) — this only removes dev-dependency graph bloat. Only the
  `ultrahdr-rs` 0.8.1 instance above remains.

### Changed

- **Auto-orient / explicit-transform permute delegates to
  `zenpixels_convert::orient::apply_orientation_into`** under the `zencodec`
  feature (#150), which now also enables zenpixels-convert's `fast-transpose`
  (AVX2 / NEON transposing kernels for every pixel width; no new dependency —
  archmage + magetypes are already mandatory). Covers u8 (1/3/4 bpp) and f32
  (1/3/4 ch) buffers; the scalar gather stays as the fallback for builds
  without `zencodec` and is held byte-identical to the delegate by
  `permute_delegation_matches_scalar_gather` (7 transforms × 6 pixel widths ×
  7 shapes incl. partial tiles). Measured with the new
  `benches/decode_orient_zenbench.rs` (12 MP, sequential, aarch64 laptop,
  noisy CV 30–70%, record in `benchmarks/decode_orient_delegation_2026-08-27.txt`):
  the Rotate90 overhead over an upright decode drops from ≈ +52 ms (RGB8) /
  +46 ms (BGRA8) to ≈ +4.6 ms / +5 ms — paired CI +9.7–19.1% vs +58–77%
  before. Rotate180 (memory-bound flip) is roughly unchanged (≈ +31/+35 ms vs
  +39/+41 ms). Default-feature builds keep the previous scalar permute.
- **Decode pipeline is monomorphized once, in zenjpeg, instead of once per
  `Stop` type in every dependent crate** (#190). Every public decode entry
  point (`decode`, `decode_into`, `decode_rows`, `decode_rows_f32`,
  `decode_coefficients`, `decode_coefficients_with_jbrd_metadata`,
  `decode_coefficients_with_extras`, `decode_to_ycbcr_f32`) keeps its
  `impl Stop` signature but is now a thin shim over a non-generic
  `&dyn Stop` body (`decode_rows*` also take the row callback as
  `&mut dyn FnMut`). No public signature changed. Measured with
  `cargo llvm-lines -p zjpeg` (the in-workspace CLI consumer, dev profile):
  total 315,269 → 247,052 LLVM lines (−21.6%); `zenjpeg::decode` internals
  instantiated in the consumer 51,658 lines / 268 fns → 2,680 / 87 (−95%) —
  previously every consumer got TWO copies of the pipeline (`Unstoppable`
  and `&Unstoppable`). Cancellation checks are per-row/per-scan so the
  indirect call is noise. Gate: `tests/decode_cancellation.rs` (a counting
  token reaches every entry point through the `dyn` boundary; a never-firing
  token is byte-identical to `Unstoppable`). The `lossless::*` pipeline
  (`encode_from_coefficients`, `restructure`, `transform`) still instantiates
  per caller (~4k lines in `zjpeg`) — a follow-up of the same shape.

### Fixed

- **`quant::identify::jpegli_luma_table` did not reproduce what the encoder
  emits**, so tables zenjpeg itself writes at low distances were not
  identifiable. Two causes, both found by testing the helper against the
  encoder's own `generate_quant_table_with_distance` instead of against itself:
  it omitted the `clamp(1, 32767)` that every emitted table passes through in
  `quant::create_quant_table`, and it grouped the multiplication as
  `(base * global_scale) * freq_scale` where the encoder uses
  `base * (freq_scale * global_scale)` (`f32` multiplication is not
  associative). Without the clamp the law rounds to **0** below distance 0.23 —
  a quantizer value that is a division by zero in the decoder and that no
  encoder may emit — and identification consequently accepted zero-bearing
  tables as exact jpegli matches while answering real encoder tables in
  0.125..0.225 with a distance up to 25% off. The two now agree on every one of
  32,000 sampled (distance, subsampling) points; they disagreed on 160 of them
  before.
- **`Public API surface` CI job was red on `main`** since 36f7e09a added
  `TargetOptions::seeded_for_image` + `zq_seed::predict_q0_from_image`
  (user-approved) without regenerating `docs/public-api/zenjpeg.txt`; the
  snapshot is regenerated. The #92 decoder helpers (`BitReader::starved`,
  `EntropyDecoder::read_restart_marker_tolerant`) are `pub(crate)` so the
  `__test-utils` internal surface is unchanged.
- **Four ways a longer prefix of a decodable stream came back as a
  *corruption* error** (#92; each found by `fuzz_truncation` on the fixed
  decoder, each fixed and re-fuzzed until a 200 s / 35k-input session ran
  clean). (1) `skip_segment` / `process_app_or_com` reported a declared body
  running past the data as `InvalidJpegData("segment length exceeds data")`,
  which the between-scans recovery does not cover, so a prefix ending inside
  a trailing COM/APPn (MPF / Ultra HDR trailers) or a COM between
  progressive scans errored while shorter and longer prefixes decoded; now
  `TruncatedData` → `TruncatedBetweenScans` (`Strict` still errors). (2) The
  same for an over-long DRI body. (3) A restart-marker resync that scanned
  to the END of the data reported `could not resync to restart marker`; that
  is a cut, and is now `TruncatedData` (the 4096-byte window running out
  with data still ahead stays corruption). (4) **AC run past the block was
  policy-split by decode path**: the fast_ac path silently tolerated
  `run + index >= 64` (as libjpeg-turbo does — its natural-order table has
  16 dummy slots for it) while the regular and bit-by-bit paths errored
  unless `Lenient`, so a cut that starved the 9-bit peek and forced the slow
  path onto such a symbol errored on a stream that decodes in full. All
  paths (four baseline block decoders + progressive AC-first) now consume
  the value bits, end the block, and report `DecodeWarning::AcIndexOverflow`
  — `Strict` rejects at scan end on EVERY path (it used to pass the fast_ac
  case silently), `Balanced` now warns instead of erroring on the slow
  paths. Gates in `tests/decode_truncation.rs`: two every-prefix fixtures
  with a COM after scan data (`baseline-444-com-before-eoi`,
  `progressive-420-com-between-scans`) and `fuzz_found_prefix_regressions`
  over the four fuzz inputs (`fuzz/regression/truncation-*`, 0.5–2.5 KB).
  The fuzz target's monotone-acceptance check is now the precise contract:
  a longer prefix must never fail with `TruncatedData`, and on a stream that
  decodes in full it must not fail at all — a longer prefix of a *mutated*
  stream may legitimately fail with a corruption error.
- **A growing-prefix decode could flip from partial image back to error**
  (#92): under `Balanced`/`Lenient`/`Permissive`, a stream cut *inside* a
  table or metadata segment between scans (mid-DHT/DQT/DRI/APPn/COM before
  the next scan) errored with `TruncatedData`, while both the shorter prefix
  (ending after the previous scan) and the longer one (ending in the next
  scan's data) decoded. The between-scans recovery now covers segment bodies
  too, reporting `DecodeWarning::TruncatedBetweenScans { scans_decoded }`
  exactly as for a cut at the marker boundary (no scan had started). Found by
  the new `tests/decode_truncation.rs`, which decodes EVERY byte prefix of
  baseline / restart-interval / progressive / grayscale fixtures and asserts:
  no panic, header dimensions on every `Ok`, monotone acceptance (a longer
  prefix of a decodable stream must decode), `Strict`-accepted prefixes are
  pixel-identical under `Balanced`, and any prefix that lost scan data
  carries a `Truncated*` warning. Progressive fixtures fail at prefix 364 of
  881 before the fix.
- **Truncated scans no longer decode phantom data past the cut** (#92). The
  bit reader zero-extended past the END OF THE DATA exactly as it does at a
  marker, so every decode path kept "decoding" the rest of a cut scan out of
  synthetic zero bits: each block below the cut became whatever symbol the
  all-zero code maps to (an optimized AC table's `0x01` → a `-1 << al`
  coefficient in every block; 66k phantom coefficients on one 800×600
  progressive prefix), and a cut mid-symbol handed the residual bits to the
  NEXT block as its DC. Now: past the data with no marker the reader serves
  only the real bits (`BitReader::starved` flags the first read that asked
  for more), `Truncated` drops the unfinished residue, and the AC-refinement
  scan returns "not complete" instead of finishing a code/sign bit against
  zeros. Zero-extension at a *marker* is unchanged (a conformant segment's
  last symbol still decodes against padding). Consequences that were also
  bugs: the streaming baseline paths `continue`d past a truncated block and
  shipped whatever the previous MCU row had left in the strip (now the
  documented zero block); the speculative padding-block arm rewound on
  `Truncated` as if the encoder had omitted the block; a cut exactly at a
  restart-marker boundary errored (`read_restart_marker_tolerant`: a stream
  that ENDS where the marker belongs is a truncation, wrong bytes there are
  still corruption); `scan_rst_markers` reported `entropy_end = len - 1` on a
  marker-less tail (the last byte carries coded bits) and did not re-examine
  the second `0xFF` of a fill run as a marker prefix; and the fused parallel
  4:2:0 fancy path (`--features parallel`) left the junction below the cut
  unblended and, because the last present segment nominally ran to the end
  of the image, saved a grey row as its boundary — the fused output differed
  from sequential on the two pixel rows around the cut. Gates, all in
  `tests/decode_truncation.rs`: coefficient-domain monotone convergence over
  EVERY byte prefix (a coefficient may never move away from its final value
  — the phantom-data detector), zero fill two MCU rows below a baseline cut,
  the issue's 8-chunk progressive-arrival simulation (each arrival strictly
  improves at least one coefficient, pixel RMS-to-final non-increasing,
  final arrival byte-identical to one-shot), and fused-parallel vs
  sequential byte-identity over 257 spread cuts + 512 consecutive cuts
  through two DRI fixtures; plus `foundation::bitstream::tests` for the
  reader contract and `rst_scan::tests` for the scanner. This supersedes the
  issue's proposal 3 (per-scan rollback): a partially received progressive
  scan now contributes exactly the bits that arrived and nothing invented,
  which is the libjpeg-turbo partial-scan behaviour the issue called the
  more expensive option. Hot-path cost: none measured — `decode_zenbench`
  `progressive_4:2:0_Q85` (10 CID22 512² images, 200 rounds, interleaved
  with mozjpeg as the reference lane; M-series laptop shared with another
  build agent, so only the ratio is meaningful): before, zenjpeg 12.6 ±0.5
  ms at +9.5%..+13.2% vs mozjpeg; after, 11.8 ±0.3 ms at +1.9%..+5.2%.

### Added

- **`recompress` preserve strategy ships the smaller of sequential and
  progressive** (#143 item 2): `preserve_emit::emit_preserved` serializes
  the edited coefficients sequentially and, when that lands at or below
  `ENTROPY_TRIAL_MAX_BYTES` (32 KiB — the same gate as the main encoder's
  trials; the issue body's 16 KiB was wrong), also serializes the SAME
  coefficients progressively through the lossless pipeline's emitter
  (`lossless::restructure::encode_progressive_from_coefficients`, jpegli
  scan script) and returns the shorter stream. Pure rate decision —
  coefficients are preserved by construction either way. The edited planes
  are moved, not cloned, into the trial. Gate:
  `preserve_emit::smallest_trial_tests::preserve_emit_ships_the_smaller_of_sequential_and_progressive`
  (identical coefficient planes for both candidates and vs the source; the
  shipped bytes equal the shorter candidate; progressive wins on all three
  fixtures, e.g. 1830 → 1118 B). This closes the last open item of #143.
- **Per-image exact 8-bit DQT downgrade for `allow_16bit_quant_tables(true)`
  users** (#143 item 1): once every block is quantized, the buffered builder
  checks each 16-bit table's >255 positions against that table's component
  blocks (Cb+Cr for a shared chroma table, all three for RGB passthrough);
  if no nonzero coefficient sits there, the 8-bit clamp is emitted instead —
  pixel-identical by construction (zero coefficients dequantize to zero
  under any divisor), 64 fewer DQT bytes per table, and SOF0 when no 16-bit
  table remains. Tables whose positions ARE used keep 16-bit. Only the
  buffered (Huffman-optimized, the default) builder can do this; the
  streaming-through path writes its headers first and keeps the plan's
  precision. Default configs (`allow_16bit` off) are byte-unchanged. Gates:
  `dqt_downgrade_is_exactly_the_dominance_check` (unit, every branch) and
  `tests/dqt_downgrade.rs` (DC-only chroma at Q50 → all-8-bit DQT + SOF0;
  2×2-cell colour checkerboard → 16-bit kept).
- **`fuzz_truncation` target** (#92, proposal 6): drives the decoder over
  several cuts of each input (including one steered by the last byte) and
  checks the same contract as `tests/decode_truncation.rs` — no panic,
  header dims, monotone acceptance, Strict==Balanced pixels — plus the
  `decode_rows` / `decode_coefficients` routes. Wired into `just fuzz` and
  `fuzz/README.md`. Still open from #92: a rows/bytes-consumed completeness
  signal (proposal 4) — a public-API decision, see the issue. Proposal 3
  (per-scan rollback) is superseded by the no-phantom-data fix above.

### Fixed (continued)

- **`QuantTableConfig::PiecewiseV4` anchors were non-monotonic across quality**
  (#12): the 20 SA-optimized anchors were each optimized independently, so
  1,265 of the 3,840 `(position, anchor)` cells quantized COARSER at the next
  higher quality (luma DC q90=5 → q95=37 → q100=6; Cb DC q100=81, coarser than
  q5's 66), and the lerp inherited the wobble — file size went DOWN with
  rising q at 30 of 98 steps on a 512² noise+patches sweep (0 for the jpegli
  tables). The public `ANCHOR_LUMA/CB/CR` are now the raw anchors passed through
  a compile-time per-cell L2 isotonic regression (pool-adjacent-violators)
  enforcing non-increasing quant values as q rises; the raw data stays in-tree
  as `RAW_ANCHOR_*`. **This moves the opt-in tables' bytes:** 67% of cells
  changed, mean |Δ| 7.8, max |Δ| 113 (the L2-minimal monotone fit). The raw
  anchors' pareto figures (+6.602 training / +6.09 holdout vs jpegli) have NOT
  been re-measured on the smoothed tables — the module doc now says so and no
  longer recommends the family as `adaptive()`'s default. Gates: per-cell and
  whole-q-range monotonicity unit tests plus the q1–q99 size sweep in
  `tests/piecewise_v4.rs` (all mutation-verified against the raw anchors).
  Default behaviour (`QuantTableConfig::Jpegli`) is unaffected.
- **`recompress` feature lint debt** (#143 item 3): `cargo clippy --features
  recompress -- -D warnings` had 16 failures nobody saw because no CI job
  compiled the opt-in module. Items reachable only through the
  `recompress-expert` re-export (the `aq` diagnostics, `TableId` /
  `CellEstimate::preferred` / `CellCi::{Tight,Empty}`, `StrategyParams::ci`,
  `SourceAnalysis` fields, `StrategyOutcome::measured_zensim_a`, the
  `EmitConfig` builders) now carry
  `#[cfg_attr(not(feature = "recompress-expert"), allow(dead_code))]` with a
  reason; the unwired forward `per_encoder::lookup` is documented as such and
  the measured jpegli `*_RATIO` tables stay referenced rather than deleted; a
  stray cast in `tests/recompress_api.rs` and a helper placed after the test
  module in `preserve_emit.rs` are fixed. CI gains a `Clippy (recompress)` step
  (plain `recompress`, deliberately without `-expert` so the re-export cannot
  mask dead code). Items 1 (per-image 8-bit DQT downgrade proof) and 2
  (`preserve_emit` smallest-trial) of #143 are still open.
- **`target-zq` bucket detection requested the full `FeatureSet::SUPPORTED`
  analysis** (#135, as re-scoped in its triage comment): `detect_bucket`
  (`encode/zq.rs`) now requests `adaptive::BUCKET_FEATURES` — exactly the 12
  features `infer_bucket` reads — instead of the picker's 108-feature input
  vector. Bucket output is unchanged (gated by
  `bucket_features_cover_every_feature_infer_bucket_reads`, which also fails if
  a feature `infer_bucket` reads is ever dropped from the set). The picker's
  own `SUPPORTED` request is untouched: narrowing it would misalign the MLP.
  The issue's original 51-feature / v2.2 framing and its per-call ms savings
  were measured against a bake that no longer ships and are not carried over.
- **Ultra HDR fused encode wrote under-boosted files** (#193, the ultrahdr#33
  defect class): `encode_ultrahdr_with_curve` / `encode_ultrahdr_luma` quantized
  gain-map bytes on the CONFIG boost grid (`compute_gain_row`) but
  `build_gainmap_metadata` declared the content's OBSERVED gain range as the
  per-channel `min`/`max`. Readers dequantize on the declared range, so any
  image whose gain range was narrower than the configured one reconstructed
  under-boosted in every conformant reader — with the default grid
  (`max_boost = 6`) a flat 4× patch came back at 2.9× (−27%). The metadata now
  declares the config grid; the observed accumulator only widens
  `alternate_hdr_headroom` (mirror of ultrahdr-core `a09478f0bfaa`).
  Regression gate: `tests/ultrahdr_gainmap_grid.rs` (declared range == grid
  structurally, plus a full-weight round-trip peak check). **Interop note:**
  files written by earlier versions are mis-declared and cannot be repaired by
  readers (the file does not record the true grid) — re-encode from source.
- **Three more count/emit divergence bugs in the main encoder** (sweep issue
  #197, verified by adversarial review; same #194 mechanism): (1) the three
  XYB/RGB-passthrough frequency-counting passes carried DC prediction across
  the whole image while their paired emitters reset it at every restart
  interval — a post-restart DC category the count never saw got no code and
  was emitted as ZERO bits (undecodable output for XYB + restart markers,
  the default `restart_mcu_rows(4)` included); counting now mirrors
  `check_restart` exactly. (2) With `--features parallel`, the emitter alone
  silently substituted restart interval 64 when the config said 0: RST
  markers with no DRI header plus histogram/emission divergence. The
  documented auto-selection now happens ONCE at config computation
  (`resolve_restart_rows(4, ...)`), so the DRI header, frequency counting,
  and segmented emission all agree. (3) Custom Huffman tables (harvested-table
  reuse, #77) still pass through byte-identically, but can no longer
  silently corrupt: the block-array paths coverage-verify the caller's
  tables against the exact symbol stream (same traversal as the
  optimizers), and the streaming emitter errors loudly on any codeless
  symbol instead of writing zero bits; previously `.huffman(...)` with
  tables the content exceeds (e.g. Annex K under XYB's SOF1 range)
  silently produced undecodable streams. The built-in XYB fixed-table families are
  now completed against the extended range too (the #196 completion had
  floored DC at category 11). Progressive replay fallbacks that could write
  zero bits or silently skip promised extra bits on eobruns underrun now
  return internal errors. Regression gates: `tests/huffman_consistency.rs`
  (XYB/YCbCr restart matrices with DC-slamming content, decode-validated;
  parallel restart-0 consistency; custom-table rejection).

- **`optimize_huffman(false)` baseline encodes silently produced undecodable
  JPEGs on content outside the training-corpus distribution** (found
  2026-08-26 by the missing-symbol debug_assert added with the #194 fix; the
  frymire hash-lock suite had locked corrupt bytes for every `huffman=fixed`
  row — mozjpeg djpeg and zenjpeg's own decoder both reject them). Root
  cause: the corpus-trained built-in Huffman tables were baked from observed
  frequencies only, so 324 of 360 tables lacked codes for 13,238 legal
  baseline symbols (large DC categories, rare run/size pairs), and
  `HuffmanEncodeTable::encode` emits ZERO bits for a codeless symbol. Fix:
  `builtin_tables::select_tables` now completes every table — incomplete
  tables are re-derived from frequencies synthesized to preserve the baked
  ranking (freq = 2^(24-len), floor 1 for missing legal symbols), so common
  symbols keep near-identical code lengths and rare symbols get valid long
  codes. Measured cost on photo-like content: +0.06..+0.5% size (mostly the
  fuller DHT markers), speed equal-or-faster on every measured cell.
  Regression gate: `selected_tables_cover_all_legal_symbols` +
  `audit_builtin_table_symbol_coverage` in `huffman/builtin_tables.rs`.
- **Hash-lock/byte-identity encoder tests now also decode every stream they
  hash** (locked_values — check AND regenerator, ycbcr_locked,
  boundary_rd_hash_lock, parity_reference_locked, encoder_regression
  dispatch-parity, lossless_dispatch_parity). A hash lock alone blesses
  whatever bytes the encoder produced — that is exactly how the corrupt
  fixed-table streams stayed locked-green. The regenerator now refuses to
  lock undecodable bytes. New `.github/workflows/regen-locked-values.yml`
  (workflow_dispatch) regenerates `values_archmage.csv` on an x86_64 runner.

- **Lossless transforms/restructure emitted corrupt or silently-wrong JPEGs
  in four distinct ways** (issues #194, #195; fixed in e25465e3, verified
  against mozjpeg 4.1.5 `jpegtran`/`djpeg`): (1) Huffman frequency counting
  walked blocks in raster order while entropy encoding walked MCU-interleaved
  order, so a DC category unique to encode order got a zero-length code and
  silently desynced the stream — the whole of #194 (Transpose/Transverse on
  subsampled chroma, 97-99% wrong pixels) plus #195's sequential Rotate90/270
  "bad Huffman code"; (2) emitters recomputed grid geometry from pixel dims
  while the decoder produces MCU-padded grids, scrambling blocks via a stride
  mismatch on non-aligned dimension-swapping transforms; (3)
  `TrimPartialBlocks` transformed the full padded grid and only shrank the
  declared dimensions, leaving relocated padding blocks inside the visible
  region (decoded cleanly, ~87% wrong pixels vs `jpegtran -trim`); (4)
  progressive restructure tokenized padded grids where T.81 A.2.2
  non-interleaved scans need exactly ceil(comp_dim/8) data units, producing
  "extraneous bytes before marker" on every non-MCU-aligned input. Fix: new
  `lossless/geometry.rs` validates every component grid against the declared
  dimensions and provides the single interleaved-scan traversal shared by
  frequency counting and encoding; trims now crop grids per-dimension BEFORE
  transforming (swap transforms no longer over-trim the dimension that could
  stay partial); progressive tokenizes true grids. Lossless re-encode of
  other-than-1/3-component JPEGs (e.g. Adobe CMYK) is now a loud
  `unsupported_feature` error instead of a silently corrupt scan. After the
  fix, all 21 #194 cells are pixel-identical to `jpegtran` and trim outputs
  are pixel-identical to `jpegtran -trim`; the unified traversal is also
  3-5% faster (transform Rotate90 2000x1333 4:2:0: 37.5 → 35.8 ms median).

### Added (lossless regression coverage, same change)

- `tests/lossless_matrix.rs`: conformance matrix over 5 subsampling modes ×
  5 dimension-alignment classes × all 8 transforms × both edge modes ×
  seq/prog output × noisy + flat-chroma content, with four oracle layers
  (exact coefficient roundtrip, exact D4 Cayley composition, ±measured-envelope
  spatial placement via box upsampling, jpeg-decoder + zune-jpeg
  cross-decoder conformance) (e25465e3 follow-up).
- `tests/lossless_dispatch_parity.rs`: the integer-only lossless pipeline must
  be BYTE-identical across every archmage SIMD token permutation.
- `lossless::tests::trim_sentinel_tests`: synthetic-coefficient oracle proving
  trimmed output equals the pre-trimmed twin and padding-block content can
  never leak into the visible region.
- `HuffmanEncodeTable::encode` now `debug_assert`s the symbol has a code
  (zero release cost) — any future count/encode traversal divergence fails
  loudly in tests instead of silently corrupting the stream.

- **Four `quality_matrix` progressive tests were disabled for a bug that was
  already fixed** (3ab019ab). The 4:4:4 / 4:2:2 / 4:2:0 / 4:4:0 progressive tests
  were `#[ignore]`d citing *"issue #23: progressive Q10 ~2.8% size excess vs C++
  jpegli"*. #23 was closed COMPLETED on 2026-04-15, but the ignores were never
  removed — so the tests sat dead for ~3 months. All four pass: Q10 progressive
  is +1.4..+2.4% size while scoring **+3.1..+4.1 SSIM2 better** than C++ jpegli,
  i.e. the bytes buy quality. They now run by default. (`#[ignore]` is a test
  relaxation; it hid live coverage, not a live bug.) The sibling #78 (baseline
  4:2:0 Q10 ~2.0%) is genuinely still live and stays ignored.
- **Truncation warnings no longer report `0 of 0` blocks** (#92, 3ab019ab). Both
  top-level `TruncatedScan` emit sites hardcoded `blocks_decoded: 0,
  blocks_expected: 0`, contradicting the variant's own contract ("indicate how
  much data was recovered") — `0 of 0` reads as total loss while carrying no
  information. Truncation *between* scans now reports the new
  `DecodeWarning::TruncatedBetweenScans { scans_decoded }` (every scan that
  started also finished, so there is no partial scan to count); truncation where
  a scan recovered nothing now reports the real denominator (`0 of N`) via
  `JpegParser::total_mcus()`. Mid-scan truncation already self-recovered inside
  `parse_scan` with real counts and is unchanged.

### Added

- **Diffmap-guided per-block refinement for closed-loop recompression**
  (`recompress-iqa`). When the closed loop's winning candidate is Preserve, was
  measured, and clears the target with iteration budget left, remaining passes
  now convert measured overshoot into bytes: the zensim diffmap is pooled to
  per-8×8-block means and drives an AQ zero-bias depth ladder — blocks in the
  measured low-error tail (≤ p40) deepen one rung (64→48→32→16 zigzag), blocks
  the map flags (≥ p95 and > 2× median) get their mask cleared (the measured
  veto of the energy heuristic in `recompress::aq`). Refined candidates re-run
  only the coefficient-domain emit + one measurement, and are kept only when
  strictly smaller AND still clearing the target under the loop's own
  calibration arithmetic; MCU-padding/edge-sliver blocks are never touched.
  Requires a calibrated encoder class (gexp table); otherwise refinement is
  skipped. Also: closed-loop measurement now builds the source reference
  pyramid ONCE per `recompress` call (`measure::MeasureCtx`) instead of
  re-decoding the source and rebuilding the pyramid on every pass.

- **`Quality::ZqPicker(f32)` — realtime one-shot perceptual target** (#134). The
  distilled source-feature picker predicts the RD-optimal config (subsampling ×
  progressive × sharp-yuv × effort) plus a starting quality, then encodes
  **once** — no decode, no zensim, no correction pass. `EncodeMetrics::achieved_score`
  is `NaN` (predicted, not measured); cost is ~one feature pass + one encode, for
  a realtime / CDN hot path. This makes the `zq*` family a caller choice:
  `ZqPicker` (predict once) vs `Zq` / `ZqExplicit` (measure-and-correct loop).
  Both are gated on `target-zq`, which now pulls the picker runtime
  (`zenpredict` + `zenanalyze-api`) alongside `zensim` — one umbrella feature.
  Without `target-zq`, `ZqPicker` degrades to a plain encode at the fallback
  starting quality, exactly like `Zq`. New `Quality::is_perceptual_target()` and
  `Quality::zq_picker_target()` accessors. The picker warm-start (previously
  `__picker-research`-only) now also seeds the iterative loop under `target-zq`;
  `__picker-research` is a thin alias for `target-zq`. Tests:
  `zq_picker_one_shot_predicts_without_measuring`,
  `zq_picker_one_shot_differs_from_iterative_loop` (`tests/zq_target.rs`).
- **`zenjpeg::decode::Unstoppable`** is now re-exported (#168, 3ab019ab). `Stop`
  already was, but `Unstoppable` — the no-op token callers must actually pass to
  invoke a decoder — was reachable only via `zenjpeg::encoder`, forcing
  decode-only users to import from `encoder` to call a *decoder*. Additive.
- **`DecodeWarning::TruncatedBetweenScans { scans_decoded }`** — see above.
  (`DecodeWarning` is `#[non_exhaustive]` and documents that variants may be
  added in minor releases.)

### Removed

- **All 4 remaining `#[deprecated]` public items** (breaking; ships with the
  0.9.0 break already queued above — no separate bump, per "accumulate breaks so
  they ship as one version bump"). Per the API policy: *no deprecation shims or
  legacy aliases — delete old APIs*. Zero in-tree callers besides one test.
  - `ScanlineReader::read_rows_ycbcr_planes` (deprecated 0.5.0) → use
    `read_rows_ycbcr_f32`. Was a pure delegating alias.
  - `ScanlineReader::read_rows_planar_i16` (deprecated 0.5.0) → use
    `read_rows_ycbcr_native_i16`. Was a pure delegating alias.
  - `TrellisConfig::speed_level(u8)` (deprecated 0.7.0) → use
    `speed_mode(TrellisSpeedMode::Level(n))`.
  - `TrellisConfig::get_speed_level()` (deprecated 0.7.0) → use
    `get_speed_mode()`.
  - Behavior note: `speed_level()` clamped on the way in
    (`Level(level.min(10))`); `speed_mode()` stores the mode verbatim. This is
    NOT a behavior change — `TrellisSpeedMode::get_limits` already clamps
    (`level.min(10)`) at the point of use, so an out-of-range `Level(15)`
    encodes identically to `Level(10)`. The old `test_speed_level_clamping`
    pinned the setter's clamp; it is replaced by `test_level_is_clamped_in_get_limits`,
    which pins the clamp that actually governs encode behavior, across the
    `nonzero_count` domain.
  - Also drops 5 stale `#[allow(deprecated)]` attributes in `encode/streaming.rs`
    + `encode/progressive.rs` that suppressed nothing (verified: removing them
    produces no warnings).
- **The deprecated no-op feature flags `decoder`, `trellis`, and `cms`**
  (breaking for manifests that still name them; ships with the 0.9.0 break
  already queued above). All three had zero `cfg` sites — the decoder and
  trellis are always compiled, and icc-db synthesis rides `zencodec`.
  All run-command references in test/example doc comments were scrubbed.
- The stale root `CONTEXT-HANDOFF.md` (wide→magetypes migration notes from
  March; the migration landed long ago and is recorded in
  `docs/TUNING_HISTORY.md`).

### Added

- **RGB passthrough encoding — `EncoderConfig::rgb(quality)` / `ColorMode::Rgb`
  (issue #185).** Stores channels verbatim as JPEG components R, G, B at 4:4:4
  with no RGB→YCbCr transform, signaled via component IDs 'R','G','B' plus an
  Adobe APP14 marker with transform=0 (libjpeg `JCS_RGB` convention; no JFIF).
  For channel-packed data (e.g. fluorescence microscopy) where cross-channel
  bleed from a color transform is unacceptable. Matches C++ jpegli's non-XYB
  `JCS_RGB` behavior: one shared Annex-K-luma quant table with linear
  `DistanceToLinearQuality` scaling, flat 0.5 zero-bias, AQ on the G channel,
  one shared optimized Huffman pair; baseline SOF0 and progressive SOF2 both
  supported. 8-bit RGB-family input layouts only. Decodes correctly in
  zenjpeg, libjpeg-family, jpeg-decoder, and zune-jpeg. (9c5fb061)

### Fixed

- **`zjpeg --trellis on` was a silent no-op.** The CLI's trellis arm was
  cfg-gated on a `trellis` feature the zjpeg crate never declared, so the
  code never compiled (and had bit-rotted against the current API). Exposed
  by the no-op-feature removal; now enables `TrellisConfig::default()`.
- **`YCbCrPlanarEncoder` silently ignored a configured trellis** — its
  builder bridge simply never forwarded `config.trellis`. Fixed as a side
  effect of deduplicating the two encoder builder bridges (review R6).
- **XYB bottom-partial-strip vertical padding used the wrong stride (issue
  #186).** When `width % 8 != 0` and the bottom strip was partial, the
  perceptual-Y plane's pad rows were replicated at packed stride into a
  padded-layout buffer (phase-shifted padding, corrupted last-row tail), and
  the B plane kept the previous strip's stale rows. Bottom-edge error on a
  vertical-stripe probe: XYB-Full 130×67 last-band/interior ratio 1.15 → 1.00.
  Locked frymire hashes unaffected (its bottom row is a uniform border).
  Regression test: `tests/bundled/xyb_edge_padding.rs`. (44777f1b)

### Fixed (caterr Pattern-B follow-up bugs)

- **Adopted zencodec's origin-first two-level `ErrorCategory` reshape**
  (imazen/zencodec#116, branch `caterr-reshape`; `[patch.crates-io] zencodec`
  bumped rev `c3220d51` → `2427387f`, CI green, not yet merged/published).
  The flat 17-variant `ErrorCategory` is now
  `Image(ImageError)` / `Request(RequestError)` / `Resource(ResourceError)` /
  `Policy(PolicyKind)` / `Lifecycle(StopReason)` / `Io(CodecIoKind)` /
  `Internal(InternalKind)`, each with its own sub-kind (e.g. the old
  `MalformedImage` is now `Image(ImageError::Malformed)`,
  `UnsupportedImageFeature` is `Image(ImageError::Unsupported(
  UnsupportedImageKind::Feature))`). All four `CategorizedError::category()`
  maps (`crate::error::ErrorKind`, `detect::ProbeError`,
  `recompress::error::Error`, plus the delegating `crate::error::Error`) were
  rewritten to the new shape. Additive/non-breaking — `ErrorCategory` and its
  sub-enums are `#[non_exhaustive]`; no zenjpeg public variant renamed or
  removed. (e5c11727)
- Four categorization gaps closed during the rev-bump audit (all additive,
  same commit e5c11727):
  - **Split `ErrorKind::UnsupportedFeature{feature}` by origin.** This single
    flat variant conflated genuine JPEG-bitstream feature gaps (arithmetic
    coding, DNL, 12-bit precision, non-standard block sizes — stays
    `Image(Unsupported(Feature))`) with caller/API-entry-point-specific
    restrictions (~30 messages: scanline-reader component limits, encoder
    config combinations, `GainMapRender` modes, `decode_rows()`/
    `decode_rows_f32()` dtype mismatches — now
    `Request(Invalid(Parameters))`) via a new
    `unsupported_feature_is_request_origin()` substring classifier (no
    `zencodec::UnsupportedOperation` variant fits most of these
    zenjpeg-specific messages; that enum is closed to a handful of
    cross-codec operations). Four call sites were migrated to more precise
    existing constructors instead of the classifier: `descriptor_to_layout`'s
    and the streaming-decode fallback's pixel-format mismatches now
    construct `zencodec::UnsupportedOperation::PixelFormat` directly;
    `encode_from`'s missing-`with_canvas_size` guard now uses
    `Error::invalid_state`; `encode_from`'s internal pixel-buffer
    construction and the gain-map JPEG SOI invariant check (both operate on
    values this crate itself just computed/encoded, never caller input) now
    use `Error::internal`.
  - **Added `ErrorKind::NotAJpegFile`**, distinct from `InvalidJpegData` —
    the main decoder's SOI check (`decode/parser/mod.rs`) now reports
    `Image(Unsupported(Type))` for missing-SOI input instead of
    `Image(Malformed)`, mirroring `detect::ProbeError::NotJpeg` (which
    already made this distinction, but only on the lightweight header-probe
    path, never on the main decode path).
  - **`TooManyScans` now routes to `Resource(Limits(LimitKind::Scans))`**
    (the new structural-cap `LimitKind` variant) instead of
    `Image(Malformed)` — an anti-DoS ceiling on well-formed scan count, not
    bitstream corruption.
  - **Judged `AllocationFailed`/`SizeOverflow` to stay merged** under
    `Resource(OutOfMemory)`: the shared `foundation::alloc` helpers (~20
    call sites) are invoked from both encode- (caller-declared dimensions)
    and decode- (image-declared dimensions) driven sizes with no reliable
    per-call-site provenance in the flat `context: &'static str` payload;
    mirrors zenpng's existing overflow → `OutOfMemory` convention.

- `JpegEncoderConfig::generic_effort()` echoed the *clamped* effort value
  instead of what was actually passed to
  `with_generic_effort()`, breaking the fleet accept-signal idiom
  (set-then-get to confirm accepted input). The raw value is now stored
  verbatim and echoed back by the getter; the 0..=2 tier clamp is applied
  only at point-of-use in `effective_config()`. Round-trip test extended to
  cover out-of-tier inputs (99, -7). (2f90181d)
- Error-category reclassifications in `crate::codec` and `crate::error`
  (additive — `ErrorKind`/`recompress::Error` are `#[non_exhaustive]`, no
  variant renamed or removed):
  - Configured `ResourceLimits` cap hits (`max_memory_bytes`,
    `max_output_bytes`, `max_input_bytes`, encode- and decode-side) no longer
    route through `AllocationFailed`/`OutOfMemory` — they use the new
    `ErrorKind::ResourceLimitExceeded { kind: zencodec::LimitKind, .. }`,
    categorizing as `ErrorCategory::LimitsExceeded(kind)`. Also fixed the
    equivalent bug in `From<zencodec::LimitExceeded> for Error`'s `Memory`
    arm and its `InputSize`/`OutputSize`/`Duration`/`TotalPixels` arms (the
    latter previously fell through to `decode_error` → `MalformedImage`).
  - `check_progressive_policy`'s decode-policy rejection (and its inlined
    duplicate) no longer report `UnsupportedFeature`/`UnsupportedImageFeature`
    — they use the new `ErrorKind::PolicyRejected`, categorizing as
    `ErrorCategory::PolicyRejected` (the request was understood and declined,
    not malformed or unimplemented).
  - `push_rows`'s width/format-mid-stream-change guard and `finish()`-without-
    `push_rows()` now use the new `ErrorKind::InvalidState` (category
    `InvalidState`) instead of `UnsupportedFeature` — these are caller
    API-protocol violations, not missing codec features.
  - `push_decoder`'s pixel-descriptor-negotiation-failed fallback arm now
    uses the new `ErrorKind::UnsupportedPixelDescriptor` (category
    `UnsupportedPixelFormat`) instead of `UnsupportedFeature`.
  - One existing test (`codec::tests::effort_levels`) pinned the old clamped-
    echo behavior and was updated together with its fix, per commit message.
  (2f90181d)
- `recompress::error::Error` no longer flattens the typed cause to a `String`
  before categorizing: `detect::ProbeError::{TooShort,Truncated}` now produce
  the new `Error::ProbeTruncated` (category `UnexpectedEof`) instead of
  `Error::Probe` (`MalformedImage`); `From<crate::encoder::Error>` and the
  decode-for-scoring call site in `measure.rs` now capture the source error's
  real `zencodec::ErrorCategory` via the new `Error::ZenjpegCategorized`
  variant instead of collapsing every zenjpeg encode/decode failure to
  `Internal`. (2b2663cf)
- Stale rustdoc on `SweepBuilder::with_budget`: dropped "extra color modes"
  from the shed-ladder description (color mode + subsampling is a mandatory
  axis, never shed by the ladder) and documented that the budget is
  best-effort — `SweepPlan::over_budget` is reported rather than the mandatory
  cross being silently dropped to fit. (13acd93d)

### Changed
- **zencodec trait impls now return the `At<zencodec::CodecError>` envelope
  (Pattern B).** The `EncoderConfig` / `EncodeJob` / `Encoder` / `DecoderConfig` /
  `DecodeJob` / `Decode` / `StreamingDecode` impls in `crate::codec` (and the
  delegating `JpegEncoderConfig::encode` / `JpegDecoderConfig::{decode,
  probe_header, probe_full_metadata}` convenience methods) switch their
  `type Error` from `crate::error::Error` to `At<CodecError>`. This makes the
  coarse `ErrorCategory` **and** the codec name (`Some("zenjpeg")`) recoverable by
  a generic consumer *through `Dyn*` dispatch*: once the concrete error is erased
  to `zencodec::decode::BoxedError`, `CodecErrorExt::error_category()` /
  `codec_error()` downcast it back to the envelope (under the prior Pattern A
  `type Error = Error`, the erased `dyn Error` carried no `CategorizedError`
  vtable, so both returned `None`). The native `crate::error::Error`
  (`Error(At<ErrorKind>)`) is unchanged and remains the rich error for direct
  (non-`zencodec`) callers; it is now the envelope's `detail` + category source,
  bridged by `From<Error>` / `From<ErrorKind> for At<CodecError>`. Builds on the
  #103 `CategorizedError` adoption below.

### Docs
- README overhauled and split into a GitHub `README.md` (full badge row) and a generated badge-free `README.crates.md` for crates.io (the crate `readme` field now points at it); corrected the feature table (the `decoder`/`trellis` flags are documented as always-compiled no-ops), refreshed the crosslink footer, and added `benchmarks/README.md` reproduction methodology.

### Added
- **Conformance test: `check_decode_truncation_series` (zencodec-testkit)** — the
  truncation/EOF half of the codec error-taxonomy check (zencodec PR #112). Feeds a
  valid JPEG, truncates it at a deterministic prefix series, and asserts every
  dyn-erased decode categorizes as incomplete input (never panic/OOM/Internal).
  Wired as `bundled/decode_truncation_series.rs` under the `zencodec` feature; the
  `[patch.crates-io] zencodec` + `zencodec-testkit` dev-dep both pin rev `c3220d51`.
- **`zencodec::CategorizedError` implemented for the public error type** (zencodec
  #103 taxonomy adoption). `crate::error::Error` and its inner `ErrorKind` — the
  type behind `zenjpeg::decoder::Error` / `encoder::Error` / `DecodeError` /
  `EncodeError` and the `zencodec` `EncoderConfig`/`DecoderConfig` adapter's
  `type Error` — now report `codec_name() -> Some("zenjpeg")` and a **total**
  `category() -> ErrorCategory` mapping every variant: malformed bitstream →
  `MalformedImage`, truncation → `UnexpectedEof`, unsupported JPEG feature →
  `UnsupportedImageFeature`, pixel-format negotiation → `UnsupportedPixelFormat`,
  caller dials/config → `InvalidParameters`, buffer geometry → `InvalidBuffer`,
  push/finish sequencing → `InvalidState`, ICC-synthesis failure → `CmsRequired`,
  pixel-limit → `LimitsExceeded(Pixels)`, alloc / size-overflow → `OutOfMemory`,
  I/O → `Io`; the `Cancelled(StopReason)` and `UnsupportedOperation` arms delegate
  to the wrapped zencodec cause types. `recompress::Error` (feature `recompress`)
  is categorized too. Codec-agnostic consumers can now route zenjpeg failures
  (HTTP status, retry policy, logging) without naming a zenjpeg type. The match is
  exhaustive, so a future `ErrorKind` variant must be categorized or the build
  fails. **TEMP dev patch:** the workspace `Cargo.toml` pins `zencodec` to the
  `cancellation-classification-99` git branch (PR #103) until `zencodec 0.1.26`
  ships this API — revert the `[patch.crates-io]` entry and bump the dep at
  landing.
- **`AllocPreference` honored per decode allocation site + `estimate_decode_resources`.**
  The zencodec decode boundary now threads
  `ResourceLimits::prefer_fallible_allocations` (a 3-mode `AllocPreference`:
  `CodecDefault` / `Fallible` / `Infallible`) into the internal decode config and
  down to every untrusted decode allocation. `foundation::alloc` gains
  `resolve_fallible(pref, site_default)` plus runtime-flag `*_pref` variants of
  the existing fallible helpers. Per-site defaults: big untrusted-sized buffers
  (full output pixel buffer, full-frame DCT-coefficient storage, full-image
  accumulators) default to the fallible `try_reserve` path (graceful
  `Error::AllocationFailed` on a malicious SOF); small bounded MCU strip / chroma
  upsample / context-row scratch defaults to the fast infallible `vec!` path. An
  explicit `Fallible` / `Infallible` overrides every site; `CodecDefault` (the
  default, and the direct non-zencodec `DecodeConfig` API) keeps each site's
  default, so behaviour is unchanged unless a caller opts in. Also adds
  `JpegDecoderConfig::estimate_decode_resources(&ImageCharacteristics,
  &ComputeEnvironment)`, overriding the `zencodec::DecoderConfig` default by
  delegating to the existing `heuristics::estimate_decode` (peak = output buffer
  + MCU strips, plus full-frame coeff storage for progressive/subsampled; SERIAL,
  `at_cores`-scaled). New decode byte-identity tests across baseline 4:2:0 /
  4:4:4 / progressive under all three modes, plus `alloc_util`-level helper tests.
- **vCPU-aware resource estimation via zencodec's unified `estimate` API.**
  `JpegEncoderConfig::estimate_encode_resources(&ImageCharacteristics, &ComputeEnvironment)`
  overrides the `zencodec::EncoderConfig` default, delegating to the calibrated
  `heuristics::estimate_encode` and folding in available cores via
  `ResourceEstimate::at_cores`. `heuristics::encode_threading_info()` now returns
  the shared `zencodec::estimate::ThreadingInformation` (`SERIAL` — the one-shot
  zenjpeg encode does not parallelise); the short-lived local `ThreadingInfo`
  copy and `estimate_encode_threaded` are removed.
- **`ErrorKind` is now public, re-exported as `zenjpeg::decoder::ErrorKind` and
  `zenjpeg::encoder::ErrorKind`** (closes #155). The decode/encode error is
  `Error(pub At<ErrorKind>)` with `.kind() -> &ErrorKind`, but `ErrorKind` lived
  in the `pub(crate) error` module and was re-exported through zero public paths,
  so a caller could invoke `.kind()` yet could not *name* any variant to `match`
  on it — error classification (e.g. 413 too-large / 400 corrupt / 500 OOM)
  collapsed to `to_string().contains(...)` substring matching. `ErrorKind` is
  `#[non_exhaustive]`, so this re-export is additive and future variants stay
  non-breaking. New `tests/error_kind_public.rs` matches `.kind()` against named
  variants through the public path.
- **Sweep generator: `scalar_dense` preset + compute-resource constraint**
  (`encode::sweep`, `__expert`; VARIANT_GENERATION.md patterns 17–18).
  `SweepAxes::scalar_dense()` emits dense, isolated single-axis ladders over the
  continuous knobs (trellis λ₁, AQ-coupling scale, jpegli chroma-distance scale,
  pre-blur σ) — the data a trained *scalar head* (per-knob continuous regression)
  needs; pair with new `SweepBuilder::with_max_deviations(1)` (main-effects only)
  and `QualityGrid::TrainingDense` for clean per-knob response curves without a
  cartesian blow-up. New `compute_tier(&EncoderConfig) -> u8` (ordinal cost proxy)
  + `SweepBuilder::with_compute_limit(max_tier)` bound a sweep by compute budget,
  with dropped cells reported in `SweepPlan::compute_tier_skipped` (no silent
  caps). All additive, behind `__expert`.
### Fixed
- **Crate-root rustdoc decoder example now compiles and runs** (closes #155, item
  2). The top-of-page `lib.rs` decoder snippet showed a stale 1-arg
  `Decoder::new().decode(&jpeg_data)?` plus `image.pixels() -> &[u8]`; the real
  signature is `.decode(data, stop)` returning a `DecodeResult` whose bytes come
  from `.pixels_u8()`. Replaced the `rust,ignore` block with a real, compiling
  doctest (encode a tiny image, decode it round-trip) and added a second doctest
  showing `match err.kind() { ErrorKind::… }` for error classification.
### Changed
- **Located public errors: no reshape needed for the #103 guidance.** zenjpeg's
  encode/decode error is already `Error(pub At<ErrorKind>)` carrying a `whereat`
  location trace, with crate info registered via `whereat::define_at_crate_info!`
  and `#[track_caller]` constructors capturing the origin. The `CategorizedError`
  adoption above is therefore purely additive (classification only) — **not** a
  breaking error-type or signature change. (The one error type still without a
  trace is the feature-gated `recompress::Error`, a plain enum; making it located
  would be a separate, isolated change.)
- **BREAKING: `ErrorKind::Cancelled` now carries the `enough::StopReason`**
  (`Cancelled(enough::StopReason)`, was a unit variant) (20d864d4). The wrapped
  reason distinguishes an explicit cancel (`StopReason::Cancelled`) from a
  timeout (`StopReason::TimedOut`); `Display` delegates to it via
  `#[error("{0}")]`. `From<enough::StopReason>` for both `Error` and `ErrorKind`
  now preserves the reason instead of discarding it; `Error::cancelled()` keeps
  its no-arg form (defaults to `StopReason::Cancelled`), so existing call sites
  are unchanged. Match arms on the unit `ErrorKind::Cancelled` must become
  `ErrorKind::Cancelled(_)`. The literal
  `#[error(transparent)] Cancelled(#[from] enough::StopReason)` form isn't used
  because `enough::StopReason` (0.4.4) does not implement `core::error::Error`
  (required by thiserror's `#[from]`/`transparent` for `source()` forwarding);
  the hand-written `From` impls supply the same `?` ergonomics.
- **deps: migrate to published `zencodec 0.1.24` estimate API; drop the temporary
  git-rev patch.** Removed the workspace-root `[patch.crates-io] zencodec = { git,
  rev = "0f71295" }` now that `zencodec 0.1.24` is on crates.io. Updated the
  `estimate_encode_resources` mapping for the refined `ResourceEstimate`:
  `new(peak, wall_ms: u64)` (was `f32`), `with_peak_max(max)` (the `min` arg is
  gone), and dropped the removed `with_output_bytes`.
- **Default max-pixels limit raised 100 MP → 120 MP** (`DEFAULT_MAX_PIXELS` in
  `foundation/alloc.rs`). 108 MP phone-camera photos are common and were rejected
  by the old 100 MP cap; 120 MP admits them with headroom. Non-breaking: a looser
  default limit. Callers that set an explicit `max_pixels(...)` are unaffected.
  Updated the decoder/`Limits` default docs and README examples to match.

### Tests
- **All decode paths verified byte-identical under `IdctMethod::Libjpeg`.** New
  `tests/libjpeg_idct_all_paths_parity.rs` asserts that `decode()` (streaming),
  `scanline_reader()` (pull-based), and the multi-threaded fused-parallel path
  produce **byte-for-byte identical** u8 RGB under `IdctMethod::Libjpeg`, across
  4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 × baseline/progressive × MCU-aligned and
  non-aligned sizes. Previously only 4:2:0 baseline `decode()` vs
  `scanline_reader()` was covered; this widens the lock to the full matrix, so a
  caller gets the libjpeg-turbo-exact reconstruction regardless of which path the
  decoder auto-selects. Under `--features __ffi-tests` it additionally asserts
  every path is byte-identical to **real libjpeg-turbo** (`mozjpeg-sys`) across
  4:2:2 / 4:4:0 / 4:4:4 too — extending the prior 4:2:0-only FFI exactness check
  to every subsampling on every path (verified `max_diff == 0` throughout).
  (The f32-output path routes the same unclamped libjpeg islow IDCT but in f32
  precision, so it is intentionally not byte-exact with the u8 paths — guarded
  loosely. The `force_f32_idct` transform path and Knusperli deblocking use the
  f32 IDCT by design and are out of scope.)

### Fixed
- **docs(readme): unify `Unstoppable` import path + quality arg type, name
  `Strictness`, add end-to-end decode→encode example — fixes first-try compile
  gaps found by insulated-developer test.** An external-developer usability test
  (given only the README, no source) found the README would not compile first
  try: it mixed `use enough::Unstoppable` (an undocumented direct dep) with the
  dependency-free `zenjpeg::encoder::Unstoppable` re-export; mixed int and float
  quality args (`ycbcr(85, …)` vs `ycbcr(85.0, …)`); named `.strictness(Balanced)`
  without ever naming/importing the `Strictness` type; imported `TargetColorSpace`
  from the crate-private `zenjpeg::color::icc` path; and had no single
  decode→re-encode example. Now: all snippets use `zenjpeg::encoder::Unstoppable`
  (the only path reachable for both decode and encode); all quality args are float;
  `Strictness` (`zenjpeg::decoder::Strictness`) and `Limits`
  (`zenjpeg::encoder::Limits`, with a real `.limits(Limits)` call) are named and
  imported; `TargetColorSpace` uses the public `zenjpeg::decoder` re-export; and a
  copy-pasteable "decode → re-encode at quality 80, with limits + cancellation"
  example sits at the top. The `Stop`-trait cancellation snippet now shows the real
  `check() -> Result<(), StopReason>` signature and adds `enough = "0.4"` for that
  one case. Filed an API-ergonomics issue: `Unstoppable`/`Stop` are not re-exported
  from `zenjpeg::decoder` (or `zenjpeg::ultrahdr`), so decode-only users must reach
  into the `encoder` module — a footgun a docs pass can only paper over.
- **Progressive decode infinite loop (DoS) on a marker-less restart drain (fuzz
  zenpipe#47).** A small progressive JPEG with a restart interval but a missing
  RST marker spun forever in the AC-scan restart-drain loop: past EOF,
  `BitReader::refill()` keeps claiming synthetic zero bits (overread), so
  `bits_available() >= 32` stays true while `marker_found()` never fires, and
  `while self.reader.marker_found().is_none() { … }` never terminates. Both the
  first-scan (`decode_ac_first_scan_tracked`) and refine-scan
  (`decode_ac_refine_scan_tracked`) drains now also break on
  `is_exhausted()`; `read_restart_marker` then reports the missing marker
  cleanly. Found via the fuzz farm (`fuzz_job_decode` → zencodecs → zenjpeg),
  symbolized with `perf`. Regression:
  `tests/progressive_drain_hang_regression.rs` +
  `fuzz/regression/timeout-progressive-restart-drain-hang`.

### Changed
- **`heuristics::estimate_encode` now models trellis + boundary-rd cost from
  real measurement** (was guessed jpegli throughput). A new
  `examples/jpeg_probe` measures the marginal working set (`VmHWM` delta) +
  wall + user/sys CPU (`/proc/self/stat`, single-thread), swept by
  `scripts/jpeg_resource_calibrate.py` over 4 classes × 512–2048 px ×
  q{50,85} × the 4 trellis×boundary-rd combos
  (`benchmarks/jpeg_resource_2026-06-14.tsv`). Findings: trellis quantization
  **dominates** encode cost (~6.2× time, ~2× working set), boundary-rd adds
  ~1.55×, and the two are **not** multiplicative (both-on ≈ 6.5×). The
  baseline (no-trellis) throughput was also re-centered on measurement
  (16.6/67.6/84.4 MP/s complex/typical/simple) — the prior 8/15/40 were
  ~4–5× too pessimistic. The estimate reads `config.trellis` /
  `config.boundary_rd_mode` and applies the measured multipliers; decode is
  near-free (~0.01 µs/px). New tests pin the trellis (~6×) and boundary-rd
  (~1.55×) factors.
- **4:2:2 (h2v1) fancy chroma upsampler is now SIMD on all arches** — it was
  pure scalar everywhere (confirmed via `cargo asm`: 177 scalar instrs, 0
  vector — LLVM did not autovectorize it). New magetypes-generic interior
  (AVX2 / NEON / wasm128) with the scalar path kept for narrow rows + edges,
  byte-for-byte identical to the old output (`h2v1_generic_matches_scalar_
  bit_exact`, 11 widths × strides × odd out-widths × 10 SIMD tiers).
  Measured (`benchmarks/h2v1_upsample_ab_2026-06-13.txt`): **+18-20% on x86**
  (1.77 vs 1.43 Gpx/s, Ryzen 9 7950X) and **+42-46% on aarch64 NEON**
  (≈800 vs ≈550 Mops/s, Hetzner). Decode output unchanged (full suite 2184
  pass). Affects 4:2:2 (`Subsampling::S422`) decodes only.
- **4:2:0 (h2v2) fancy chroma upsampler is now SIMD on non-x86** — the
  follow-on to the h2v1 work above, for the most common JPEG subsampling.
  x86 keeps its hand-tuned AVX2 kernel; non-x86 (NEON/wasm128) was scalar and
  now uses a `#[magetypes]`-generic interior, byte-for-byte identical to the
  scalar row (`h2v2_row_generic_matches_scalar_bit_exact`, verified on real
  aarch64). Measured on Hetzner arm-big (Neoverse-N1,
  `benchmarks/h2v2_upsample_ab_2026-06-14_arm.txt`): **+15% (≈770 vs 670
  Mops/s)** across 256²/1024²/4096² tiles. Note: the kernel had to load each
  column-sum **once** per chunk — the naive form re-gathered the two input
  planes across the prev/this/next windows (6 scalar-widen gathers/chunk) and
  was measured **−37% (a regression)** on NEON before the fix; the load-once
  form is the +15% win. Serves both the default (`Alternating` bias) and
  libjpeg-compat (`Turbo` bias) fancy 4:2:0 decode paths. Decode output
  unchanged.


### Fixed
- **wasm32 without simd128: IDCT used a slow magetypes scalar emulation**
  (`decode/idct_int.rs`). On a no-simd128 wasm build the `*_auto`/tiered IDCT
  dispatchers fell to the magetypes-generic kernel, which can't select its
  wasm128 tier and degrades to a lane-by-lane scalar emulation of a
  transpose-heavy 8-wide algorithm — measured ~60-68% slower than the
  dedicated scalar i64 IDCT under wasmtime (2026-06-13). The two are
  bit-identical, so the new `idct_int_portable` helper routes no-simd128 wasm
  to the dedicated scalar kernel (and `idct_int_libjpeg_auto` likewise). Pure
  speed routing, cfg-isolated to `wasm32 + not(simd128)` — x86, aarch64, and
  the production simd128 wasm config (where the wasm128 tier wins, +10-37%
  over scalar) are byte-for-byte and behavior unchanged. Part of the ARM/WASM
  SIMD audit; the wasm128 production paths were confirmed optimal (no
  scalar-beats-SIMD cliff like ARM has).


### Removed
- **Dead/broken hand-NEON + hand-WASM DCT scaffolding** (`encode/arm_simd.rs`,
  `encode/wasm_simd.rs`, ~800 lines, both `#[doc(hidden)]` internal, zero
  production callers). A statistically-rigorous A/B on real aarch64
  (`benchmarks/arm_simd_audit_2026-06-13.md` follow-up) proved the hand-NEON
  forward DCT `neon_forward_dct_8x8` does NOT compute a DCT — it emits zeros
  for whole rows (max abs diff 101.49 vs the correct generic) and its own doc
  said "a simplified version… demonstrates the pattern". Its apparent ~100x
  speed was LLVM eliding the garbage. The live ARM/WASM DCT runs the correct
  `#[magetypes]`-generic path, unaffected. Builds verified on
  default + aarch64 + wasm32.


### Documentation
- **h1v2 (4:4:0) upsampler stays scalar on non-x86 — magetypes migration
  measured and REJECTED.** The natural follow-on after h2v1/h2v2 would be a
  `#[magetypes]` generic for the 4:4:0 vertical upsampler too, but on real
  aarch64 (Hetzner arm-big, `benchmarks/h1v2_upsample_ab_2026-06-15_arm.txt`)
  the scalar loop **autovectorizes to 3.4–4.7 Gops/s**, vs ~1.0 for a
  hand-written i16x16 generic (−70 to −78%, a large regression). h1v2 is a
  trivial elementwise map (`(near*3+far+bias)>>2`, no inter-element
  dependency) that LLVM vectorizes optimally; a hand generic can only match
  that, never beat it — unlike h2v1/h2v2, whose prev/this/next window
  dependencies defeat autovec (same "scalar wins on ARM" case as the YCbCr
  plane converters). Locked in with a code comment at the h1v2 dispatcher to
  prevent a future "wire-the-generic" regression. x86 keeps its AVX2 kernel.
- **ARM SIMD audit + real-hardware benchmark** (Hetzner aarch64;
  `benchmarks/arm_simd_audit_2026-06-13.md`): verified every SIMD kernel's
  dispatch and measured NEON-vs-scalar on real silicon. Key finding — the
  scalar i16 YCbCr→RGB plane loop autovectorizes ~2.3× FASTER than the
  magetypes-generic converter on aarch64, so the plane converters' scalar
  fallback is already optimal there (the const-generic dispatch is x86-SIMD
  / ARM-scalar, correct on both). Locked in with code comments at
  `ycbcr_planes_i16_to_rgb_u8`/`_xrgba_u8` to prevent a future
  "wire-the-generic" regression. Default jpegli-12bit IDCT gains only 6-7%
  from NEON (scalar transpose between passes caps it) vs ~4× on x86; NEON
  still wins for the libjpeg-13bit IDCT (1.3-1.5×) and the fused box convert
  (1.6×). Identified ~800 lines of dead hand-NEON/WASM kernels
  (`encode/arm_simd.rs`, `encode/wasm_simd.rs`, zero callers) as deletion
  candidates pending a maintainer call.


### Fixed
- **`recompress` Preserve emit corrupted 16-bit-DQT (web-quality) sources**
  (`recompress/strategies/preserve_emit.rs`): `emit_preserved` errored
  outright on any quant table with a value > 255 ("16-bit quant tables not
  supported"), and the `UniformScale` quant builder hard-clamped tables to
  255 — so IDENTITY-preserving a low-quality source (Q < ~87, which uses
  16-bit DQT) both lost precision AND made the old/new requant ratio ≠ 1.0,
  requantizing coefficients that should pass through (non-identity output).
  Since recompress targets web-quality JPEGs, this broke the common case.
  Fix: `write_dqt` emits Pq=1 (16-bit, big-endian) tables and the frame
  header becomes SOF1 when any value exceeds 255; the `UniformScale` ceiling
  is now `max(255, old[i])` so a source's own 16-bit values pass through
  unchanged while scaled-up 8-bit tables still clamp at 255 (preserving the
  lossy-recompress confidence calibration). New regression test
  `preserve_identity_emit_handles_16bit_dqt` (Q20 4:4:4 + 4:2:0,
  pixel-identical roundtrip with a verified 16-bit table on both sides).
  Note: zenjpeg does NOT do full trellis rewinding in the Preserve path —
  it is a straight lossless coefficient re-emit.


### Changed
- **Turbo YCbCr→RGB converter is now const-generic, not a separate slow
  kernel** — closes the perf gap from the prior commit. The turbo color
  path is now `<const TURBO: bool>` monomorphizations of the existing
  hand-tuned AVX-512/AVX2 kernels (RGB / RGBA-BGRA / fused-box), so it
  reuses their SIMD pack+interleave; `TURBO == false` const-folds to
  byte-identical default code. Measured (Ryzen 9 7950X): turbo went from
  **2.6–4.3× slower** than default to **within ±2% on RGB and ~17% FASTER
  on BGRA/fused-box** (`benchmarks/ycbcr_turbo_2026-06-13_constgeneric.txt`).
  The slow magetypes-generic turbo kernels (`turbo_rgb4`, the three
  `*_turbo_impl`) are deleted; non-x86 turbo uses a turbo-aware scalar
  fallback (matching the pre-existing non-x86 default, which is also
  scalar). Dead `fused_h2v2_hfancy_*` converters removed (no production
  callers). Default (`IdctMethod::Jpegli`) output unchanged (locked hashes
  pass); turbo still byte-exact with mozjpeg (max_diff=0) and bit-exact
  across all SIMD tiers.

### Changed
- **`IdctMethod::Libjpeg` is now byte-for-byte identical to mozjpeg/djpeg**
  (max_diff=0 on decoded RGB). The final residual — YCbCr→RGB — now has a
  libjpeg-turbo-exact 16-bit converter (`build_ycc_rgb_table` constants,
  jdcolor.c) selected by `IdctMethod::Libjpeg`, replacing the ±1 from the
  default zune-style 14-bit math. With the IDCT (islow) and chroma
  upsampling (turbo bias) already bit-exact, all three stages now match, so
  `IdctMethod::Libjpeg` + Triangle equals mozjpeg fancy and + box equals
  mozjpeg box, verified max=0 over sizes×qualities×{4:2:0,4:4:4}
  (`test_idct_method_libjpeg_fancy_matches_mozjpeg_exact`,
  `test_idct_method_libjpeg_matches_mozjpeg`, both `__ffi-tests`). The turbo
  converter is a self-contained magetypes-generic (v3/NEON/WASM/scalar) kernel
  per output layout (RGB / RGBA-BGRA / fused-box), bit-exact with the turbo
  tables across all SIMD tiers (`turbo_converters_match_libjpeg_tables`);
  wired through every decode path (streaming, scanline, coefficient,
  parallel, fused-parallel) via a `turbo` flag the compiler forces every
  call site to pass. The **default** path (`IdctMethod::Jpegli`) keeps its
  hand-tuned AVX-512/AVX2 14-bit converter, byte-identical to before
  (default suite incl. locked hashes unchanged: 2184 pass).

### Changed
- **Libjpeg-exact IDCT is now SIMD** (`idct_int_libjpeg_auto`: AVX2
  intrinsics on x86_64 + magetypes v3/neon/wasm128/scalar tiers): same
  Loeffler islow butterfly and descale rounding in i32 lanes, bit-identical
  to the scalar i64 kernel on every input via two range guards (inputs and
  pass-1 outputs confined to the i16 window; worst-case L1 = 61214, so
  61214 × 32768 + bias < 2^31 — derived and asserted in
  `test_islow_i32_guard_bound_analysis`). Out-of-guard blocks
  (near-adversarial streams only) fall back to the scalar kernel, so decoded
  pixels never change anywhere. Covers `IdctMethod::Libjpeg`, all
  1-component decodes (#154), and the Triangle-mode coefficient path.
  Kernel: 28.1 ns/block vs 111.7 scalar (4.0x, Ryzen 9 7950X dense blocks);
  the #154 gray A/B (10 MP scan, Q85) goes 22.4 → 15.8 ms median vs the
  14.7 ms 12-bit-kernel ceiling — 85% of the regression recovered, the
  rest is the exactness guards. New `idct_kernels` zenbench bench.

### Changed
- **`IdctMethod::Libjpeg` now also selects libjpeg-turbo's fixed h2v2
  fancy-upsampling biases** (`H2v2Bias::Turbo`, monomorphized plane/row
  variants chosen at setup — zero hot-loop cost): the upsampler becomes
  bit-exact with turbo's `h2v2_fancy_upsample` (asserted against an exact
  reference port), so Triangle + Libjpeg decodes match mozjpeg within
  **max_diff <= 1** (was <= 2; the residual is 14-bit vs 16-bit YCbCr→RGB
  rounding — regression gate tightened in issue7_repro). Wired through all
  decode paths (streaming, scanline/strip, coefficient, parallel, fused
  boundary fixups); a new cross-path test pins decode() == scanline_reader()
  under the mode. Default decode output (IdctMethod::Jpegli, alternating
  bias) is byte-identical to before.

### Added
- **Direct YCbCr plane parity proof vs mozjpeg**
  (`test_libjpeg_idct_ycbcr_planes_match_mozjpeg`, `__ffi-tests`): mozjpeg's
  actual runtime post-upsample planes (`JCS_YCbCr`) pushed through
  zenjpeg's 14-bit converter reproduce `IdctMethod::Libjpeg` decoded RGB
  byte-for-byte across 4 sizes × 3 qualities × {4:2:0, 4:4:4} — zenjpeg's
  internal post-IDCT/post-upsample Y/Cb/Cr planes are bit-identical to
  libjpeg-turbo's, and the only RGB-level residual is the documented
  YCbCr→RGB table rounding.

### Documentation
- **Chroma upsampling parity vs libjpeg-turbo pinned and corrected**: the
  Triangle h2v2 (4:2:0) upsampler is NOT bit-identical to turbo's fancy
  upsampling as its comments claimed — turbo uses fixed +8/+7 rounding
  biases on both rows of a pair (jdsample.c) while zenjpeg row-alternates
  to +7/+8 (like turbo's own h1v2). Measured: even output rows bit-exact,
  ~6.7% of odd-row pixels differ by ±1, both schemes equally accurate vs
  the exact filter (max err 0.5, ~zero bias; checkerboard vs column-stripe
  half-case structure). h2v1 (4:2:2) and h1v2 (4:4:0) ARE bit-identical to
  turbo. The integer YCbCr→RGB (zune-style 14-bit) vs turbo's 16-bit
  tables over the full 256³ cube: R identical, G 0.179% / B 0.104% differ
  by ±1 — this is the residual in "box + Libjpeg IDCT matches mozjpeg
  within max=1". New pinning tests: `h2v2_triangle_vs_libjpeg_turbo_reference`,
  `h2v2_bias_schemes_accuracy_vs_ideal` (upsample.rs),
  `int_ycbcr_vs_libjpeg_turbo_tables` (ycbcr.rs); docs updated with the
  measured ±1 decomposition.

### Added
- **SCALAR sweep-ladder densification** (`__expert` planner; dense-sweep
  program / `zenpicker-train --scalar-axes`, zenmetrics `docs/PLAN_SWEEPS.md`
  §5): aq_coupling.scale gains the ±2 mid-points and the +8 bound endpoint —
  symmetric 6-point ladder {−8, −4, −2, +2, +4, +8}, every step clamped ±1.0;
  coupling.exponent gains the 0.5 probe, completing the historical
  {0.5, 1, 2} grid. New values ride the existing `cpl<scale>[e<exp>]cl<adj>`
  id grammar and fingerprint. The doc-flagged "jpegli AQ strength" scalar is
  recorded as **axis blocked on encoder knob** (`aq_enabled` is bool-only; the
  AQ-field shape bakes `K_AC_QUANT × dampen` internally — a continuous axis
  needs an ExpertConfig strength knob first). Harness re-run ALL HARD CHECKS
  PASSED; all new steps live at 90 % diff with monotone byte direction
  (`benchmarks/sweep_validate_2026-06-12.tsv`).

### Removed
- Dead `custom_aq_map` chain: the `ComputedConfig`/`StreamingEncoderBuilder`
  field, the pub(crate) `aq_map()` setter, and the orphaned
  `get_aq_map_or_compute` / `create_trellis_ctx` helpers — all fed only
  the never-integrated XYB block-based encoding path; nothing public
  could populate the map and setting it changed no encode. Caller-supplied
  AQ maps are re-scoped as a `CustomMapController` behind the #113
  `AqController` hook, gated on a validation experiment (#147). Closes #76.


### Fixed
- `decoder::Decoder` with `auto_orient(true)` — the DEFAULT — produced
  massively wrong pixels on EXIF-rotated 4:2:0 JPEGs (#149): on a
  4000x3000 EXIF-Orientation-6 phone photo, 88% of bytes differed from
  decode-upright-then-rotate (max abs diff 252, ~36% of pixels >2% off
  vs an ImageMagick reference). Root cause: orientation was applied as
  a DCT-coefficient-domain transform on the MCU-padded coefficient
  grid, but the post-transform crop was computed at 8-px granularity
  while 4:2:0 storage pads to 16-px MCUs — Rotate90 moved the bottom
  padding block row to the left edge uncropped, shifting the whole
  image 8 px and desyncing chroma. Dimension-swapping transforms also
  forced the f32 IDCT, diverging from the default integer-IDCT decode
  by up to 9 channel steps even on MCU-aligned images. Decode-time
  orientation (EXIF auto-orient and explicit `transform()`) is now a
  lossless pixel-domain permutation of the upright decode — output is
  byte-identical to `auto_orient(false)` + an external orientation
  bake for all 8 orientations, all subsampling modes, and all sizes,
  and the upright decode keeps the streaming fast path. The scanline
  reader routes transforms through the same path; DCT-domain
  transforms remain for the lossless re-encode pipeline
  (`lossless::transform`). New regression matrix:
  `tests/bundled/auto_orient_pixel_parity.rs`.
- `container::mpf::parse_mpf` now tolerates two in-the-wild MP Index
  quirks from the same writer family (#148): the MPFVersion UNDEFINED×4
  value written out of line (value field zeroed, ASCII `"0100"` spliced
  after the 12-byte entry, shifting later entries by 4 — the IFD walk is
  now cursor-based and resyncs past it) and an IFD-relative B002 MPEntry
  offset (declared 0x2E for entries physically at TIFF+0x36 — the
  declared offset is sanity-checked by the first entry's image size and
  falls back to the structural post-next-IFD position). Previously such
  files — including the 7.6 KB `ultrahdr_sample.jpg` fixture in
  zencodecs/ultrahdr-rs — errored with "MPF declares zero images" despite
  carrying a fully self-consistent two-image index, which aborted
  `ultrahdr_rs::Decoder` entirely (imazen/ultrahdr#26) and silently cost
  consumers the HDR rendition. Conformant files are byte-for-byte
  unaffected (existing roundtrip + property tests unchanged).
- zencodec decode-path `ImageInfo` now populates
  `source_color.bit_depth` (SOF sample precision) and `channel_count` —
  previously only the probe path set them, so precision-aware callers
  saw `None` after a full decode (#146).

### Added
- `DecodedCoefficients::huffman_tables()` — harvest the decoded
  stream's DHT tables as an encoder-ready `HuffmanTableSet` for
  transcode-time table reuse via `EncoderConfig::huffman()` (single-pass
  re-encode with the source's symbol distribution). `HuffmanDecodeTable`
  now stores its DHT `bits` histogram and exposes `to_bits_values()`.
  Baseline Y/C slot convention; grayscale falls back chroma→luma;
  progressive captures final post-scan state. Closes #77.

### Changed
- `encoder::ExifFields::to_bytes()` delegates serialization to
  `zencodec::exif::Exif` (canonical authoring path: 32M+ fuzz
  executions, kamadak-exif differential tests); the private
  `build_exif_tiff` / `write_ifd_entry` TIFF writer is deleted. Public
  API unchanged. Out-of-line odd-length values now gain a TIFF 6.0
  even-offset pad byte. Floor bump zencodec 0.1.21 → 0.1.22. Closes
  #145.
- The decoder is always compiled; the `decoder` feature is a deprecated
  no-op (kept so downstream `features = ["decoder"]` keeps resolving,
  e.g. zenpipe/zencodecs). The flag gated encoder features that need
  decode roundtrips — `target-zq`'s re-decode loop, `boundary-rd`'s
  candidate IDCTs, `recompress` — and split the build for no real win.
  ~74 cfg gates removed; `default` is now empty; `boundary-rd` /
  `ultrahdr` / `zencodec` / `target-zq` / `recompress` / `layout` no
  longer pull a `decoder` feature.
- `zencodec` feature now always carries zenpixels-convert's `icc-db`
  (~36 KB bundled profile blob): CICP-described colors (incl PQ/HLG)
  always synthesize a real embedded ICC; only off-grid (reserved H.273)
  CICPs are an encode error. The `cms` feature is a deprecated no-op —
  zenpixels-convert 0.2.13 ships icc-db in its defaults, so any
  default-features consumer in a build graph (e.g. the zenpng dev-dep
  chain) flipped the capability on via feature unification regardless
  of zenjpeg's flag, making the opt-in contract untestable (Coverage CI
  red since fc1df7ba) and environment-dependent.

### Fixed
- `container::xmp::parse_xmp` now parses hdrgm per-channel fields
  written as XMP elements in rdf:Seq form (`<hdrgm:GainMapMax><rdf:Seq>
  <rdf:li>…`) — Adobe Camera Raw output. Previously these parsed as
  `min = max = gamma = 0.0`, so `apply_gainmap` silently reconstructed
  HDR == SDR and `zencodec` validation rejected the params. Unparseable
  values now leave spec defaults intact instead of writing zeros.
  Fixes #144. (a9c71449)

### Documentation
- `docs/VARIANT_GENERATION.md`: added the wrapped-engine patterns (8–13)
  from the zenavif adoption — encode-pinned resolution mirrors,
  ambient-machine-default pins, the three knob-liveness lies
  (neutral-value no-ops / envelope-dead / class-conditional), the
  single-deviation probe axis, resolved-state MLP feature emission, and
  two-tier validation sizing. Adoption table updated (zenavif landed);
  the absolute-valued-knob known limit now points at the proven
  delta-vs-grid-q pattern.


### QUEUED BREAKING CHANGES

- `encode::trellis::HybridConfig` removed — `TrellisConfig` gained
  `aq_coupling: AqCoupling` (`scale == 0.0` ≡ the old standalone mode,
  bit-identical). `EncoderConfig::hybrid_config()` and the 3-field
  `encode::ExpertConfig` overlay + `.expert()` are gone;
  `EncoderConfig::trellis()` is the single coefficient-opt entry
  (last-set-wins, no cross-clearing). `InternalParams::hybrid` →
  `InternalParams::trellis`. (eaf6e4fc→ada52eea)
- `encode::search` module renamed to `encode::expert`;
  `encode::search::ExpertConfig` → `encode::expert::ExpertConfig`
  (re-exported as `encoder::ExpertConfig`). (b66d525f)

### QUEUED BREAKING CHANGES (continued — knob discrimination wave)

- `QuantTableConfig` variants now carry their live knobs:
  `Jpegli { chroma_distance_scale }`, `JpegliSharedChroma { chroma_distance_scale }`,
  `MozjpegRobidoux { chroma_quality }`, `GlassaLowBpp` (unit — quality now
  derives from the config's `Quality`, clamped to the trained 3–25 range).
  `EncoderConfig::{chroma_distance_scale, chroma_quality}` fields, setters
  and getters are gone — the knobs exist only on the families where they
  have an effect.
- `EncoderConfig::validate()` rejects XYB + `JpegliSharedChroma` /
  `MozjpegRobidoux` (YCbCr-only table layouts; previously produced
  undefined-meaning tables).
- XYB + `chroma_distance_scale` semantics FIXED: the scale now applies to
  the chroma-like X and B channels; previously it scaled components 1,2 =
  **Y and B**, leaving X at the luma distance. Output changes for
  XYB + scale≠1.0 (no callers in-tree; the combination was mislabeled).
- `Custom` tables no longer receive per-component scaled distances —
  callers own the chroma policy via their per-component base matrices.
- `AqCoupling::quality_adaptive` removed (and the `dampen` parameter with
  it): the only call site hardwired `dampen = 1.0`, so the knob multiplied
  by 1.0 in every live path since the old `HybridConfig` days.
  `ExpertConfig::aq_trellis_quality_adaptive` removed accordingly.

### Added

- `SweepAxes::moz_chroma_deltas` — the relative chroma-quality form the
  playbook queued: probes resolve `clamp(q + delta, 1, 100)` per cell
  (curated −10/−20 from mozjpeg's two-quality idiom; ladder sheds the
  axis first; only the follow-luma moz family crosses it). Cell ids stay
  q-free (`moz[cqd-10]`); `config_from_cell_id` resolves against the
  cell's own q, fingerprint-equal to the absolute spelling it denotes at
  each grid point (test-pinned). Closes the absolute-knob known-limit.
- Harness brought into compliance with its own playbook patterns 14/15
  (added by the zenjxl/zenavif adoptions): every cell now decode-verified
  at every quality (undecodable = hard failure; previously only q85's
  NaN was gated), and the corpus gained a 509×381 CID crop — all prior
  images were MCU-aligned, leaving JPEG's partial-MCU edge paths
  structurally unexercised. 197 cells × 8 images, ALL HARD CHECKS
  PASSED. Playbook updated in step: duplicated consumers block removed,
  checklist step 6 carries the decode/topology gates, adoption statuses
  made concrete (zenjxl steps 1–6 + zenavif full checklist landed).
- Playbook adoption table finalized: all five zen codecs (jpeg, avif,
  jxl, webp, png) landed across all eight checklist rows, with both
  zenmetrics execution models wired (chunk mode + content-addressed
  job system) through the one `{cell, fp, plan}` identity contract.
- `docs/VARIANT_GENERATION.md` revised into the complete codec-neutral
  playbook: pattern 7 (cell ids as durable ledger identity — lossless
  numbers, additive-only grammar, roundtrip-totality, executor-side fp
  verification), a "where each piece lives" layering section
  (codec/executor/fleet/image + the two execution models and when each),
  supremum-contract and adversarial-safety rules for search modes and
  curated steps, harness-design gotchas (degenerate fixtures,
  content-relative floors, completion-order rows, id attribution), an
  8-step gated adoption checklist, and a live zenjxl adoption status.
- `encode::sweep::config_from_cell_id(base_id, q)` — reconstructs the
  exact `EncoderConfig` from a plan-cell stratum id. The id grammar is
  now a documented durable identity contract (fleet ledgers store these
  ids; zenmetrics verifies the carried fingerprint after parsing), with
  a grammar-totality roundtrip test over every id the planner can emit.
  Trellis numbers in ids switched from fixed precision to shortest-
  roundtrip `Display` so ids are lossless (`tr14.7500` → `tr14.75`,
  `cpl-4.0` → `cpl-4`) — done before any durable consumer existed.
- `examples/sweep_validate.rs` — empirical validation harness for the
  curated sweep axes: encodes the default stratum + every
  single-deviation stratum of `modes_full` on mixed content (CID22
  photos + adversarial synthetics) and hard-fails on inert steps,
  fingerprint-contract violations, exact-trial contract violations, and
  queue-ordering breakage; soft direction checks per the provenance
  table. First run (results: `benchmarks/sweep_validate_2026-06-10.tsv`)
  caught the five defects fixed below.


- `zencodec::GainMapRender` wired through the decode trait path (`ultrahdr`
  feature): `BaseOnly` (default, SDR base), `Components` (surfaces the decoded
  gain map as `zencodec::decode::DecodedGainMap` extras — pixels + ISO 21496-1
  params), and `ReconstructHdr { target_headroom }` — zenjpeg applies the gain
  map itself and `DecodeCapabilities::reconstructs_hdr()` honestly says so.
  Reconstruction outputs linear f32 (or f16 when preferred) RGBA at the
  requested headroom (`None` = the gain map's encoded maximum) and fulfills
  the envelope obligation: `content_light_level` (derived peak) +
  `mastering_display` (from the alternate-image capacity) on the output
  `ImageInfo`. A plain JPEG under `ReconstructHdr` decodes as its (complete)
  base image; without the `ultrahdr` feature `ReconstructHdr`/`Components`
  are an honest `UnsupportedFeature` error — never SDR-silently-labeled-HDR.
  Tests: `tests/bundled/gain_map_render.rs` (4 cases).
- `cms` feature: ICC synthesis for the color-emit path via
  `zenpixels-convert?/icc-db` (a bundled LZ4 profile blob + pure-Rust
  lz4_flex decoder — **no moxcms**; distinct from the `moxcms` feature, which
  stays for `correct_color`/XYB), weak passthrough — takes effect with
  `zencodec`, covering the full ITU-T H.273 grid incl PQ/HLG. Requires
  `zenpixels-convert` 0.2.13 (unreleased — adds the `icc-db` feature). Failing
  to synthesize a needed (off-grid) ICC is an encode **error**
  (`ErrorKind::IccError`),
  not a silent skip: JPEG has no CICP carrier, so an embedded APP2 ICC is the
  only way the color survives. Tests
  `emit_cicp_pq_without_cms_is_an_encode_error` /
  `emit_cicp_pq_with_cms_synthesizes_icc`; CI's maximal feature line gains
  `cms` while the base zencodec line keeps the no-cms error path covered.
- zencodec 0.1.21 color-emit integration (`zencodec` feature): the trait
  encode path resolves which color description to embed via
  `resolve_color_emit` under the caller's `ColorEmitPolicy`. JPEG's only
  color carrier is an APP2 ICC profile (no CICP carrier), so a CICP-only
  source (e.g. Display-P3) synthesizes an embedded ICC via zenpixels-convert
  `synthesize_icc_for_cicp` instead of silently emitting an untagged
  sRGB-assumed JPEG; grayscale encodes suppress RGB synthesis. Deps:
  zencodec 0.1.21, zenpixels-convert 0.2.12 (optional, behind `zencodec`).
  Tests: `tests/bundled/emit_integration.rs` (6 cases incl. P3 synthesis
  oracle vs the bundled `DISPLAY_P3_V4` profile). Supersedes the parked
  pre-release `resolve_emit` dogfooding worktree (the scenario/EmitFacts
  machinery never shipped; its codec-level subset became 0.1.21's API).
- `encode::sweep` queue ordering + scalar coverage: cells now emit
  main-effects-first (all-defaults stratum, then single-deviation
  strata, then interaction combos; q ascending within a stratum so
  truncation never strands a partial RD curve; `SweepCell::deviations`
  exposes the class). `modes_full()` gains provenance-documented scalar
  steps: λ₁ ladder {13.5–16.0}, λ₂ probes {16.0, 17.0}, coupling
  {−8+clamp, −4, +4, exponent-2 probe}, delta_dc 1.0 probe, per-channel
  chroma scales {[0.5,0.5],[2,2],[1,2],[2,1]}, pre_blur 0.4. The budget
  ladder sheds one value at a time (was whole-axis: a 2000-cell budget
  now keeps 1818 cells vs 909 before) with coalesced drop reports.
- `docs/VARIANT_GENERATION.md` — the variant-generation playbook in
  codec-neutral terms (discrimination, dominance/trial/metric taxonomy,
  byte-domain gates, resolve-plan introspection, fingerprint dedup,
  budgeted ordered sweeps) with a per-codec adoption table for
  zenwebp/zenjxl/zenavif/zenpng.
- `ProgressiveScanMode::SmallestSearch` — Smallest's sequential/tiny
  trials composed with the 64-candidate scan-script search as the
  progressive candidate (the search always includes the default jpegli
  script, so SmallestSearch ≤ both `Smallest` and `ProgressiveSearch`
  at identical pixels). `adaptive()` `Effort::Max` now emits it; the
  Smallest×Search open avenue is closed. Search remains skipped for XYB
  (existing emission rule); sequential trials still apply there.
- Recompress exact emission: `tuned`/`deblock` strategies add
  `.progressive(SmallestSearch)` on top of the RD-ablated
  HybridMaxCompression param set (entropy-stage only); the `lossless`
  strategy trials both `OutputMode`s under the shared 16 KiB gate and
  ships the exact min (`ENTROPY_TRIAL_MAX_BYTES` now module-scoped).
  `preserve_emit` (own scan emitter), the per-image 8-bit DQT downgrade
  proof, and recompress clippy debt are logged in imazen/zenjpeg#143.
- `adaptive()` emits `ProgressiveScanMode::Smallest` for Fast/Balanced
  effort (Max keeps `ProgressiveSearch`; Smallest × Search composition
  is an open avenue; `allow_progressive(false)` keeps Baseline). Output
  is strictly ≤ the previous Progressive emission at identical pixels.

### Changed

- `ENTROPY_TRIAL_MAX_BYTES` raised 16 KiB → 32 KiB: `sweep_validate`
  found a real-photo counterexample above the old gate (CID22 1044329
  q10 — 19.8 KB progressive, baseline 2.0 % smaller). Counterexample and
  margin recorded at the constant.
- `ScanStrategy::Search` now also trial-encodes the canonical mozjpeg
  scan script, making `ProgressiveSearch`/`SmallestSearch` byte-supersets
  of `ProgressiveMozjpeg` (it had won by 0.09 % on a CID22 photo at q70).
- `encode::sweep::trellis_coupled()` clamps λ-adjustment to ±1.0 and the
  curated coupling steps are all clamped: the unclamped form reproduced
  the historical screenshot-destruction mode on noise (SSIM2 −31, −90 %
  bytes at q85). Unclamped remains constructible explicitly.


- `TinyFileMode::Auto` grayscale arm: structural DOMINANCE, not trial —
  single-component tiny mode is pure header pruning (~208 B) with no
  shared-table cost, so Auto takes it at every size without a gate
  (restores the pre-trial always-on grayscale behavior; pinned by a
  640×640-noise dominance test).
- `TinyFileMode::Auto` is now an exact byte-gated trial, not a
  pixel-count heuristic: the plain sequential stream is emitted, and
  when it lands ≤16 KiB the tiny shared-table variant is also
  serialized and the smaller wins (identical pixels). The legacy
  64²/128² crossover rules are gone — a 144×144 solid (legacy: no
  tiny) now ships the tiny stream because it measures smaller, and a
  degenerate large-dimension flat image is no longer mis-gated by its
  pixel count. `Force`/`Off` unchanged. All locked-hash suites pass
  unchanged. `EncodePlan.tiny_file_active` now reports only the
  structural `Force` case (a static plan cannot know a trial outcome);
  `should_activate_tiny_file_mode*` remain as legacy estimators.

- `ProgressiveScanMode::Smallest` — smallest-output entropy-stage
  selection. Coefficients are computed once; at ≤256×256 pixels they are
  serialized as up to three candidates (sequential, sequential+tiny-file
  when eligible and not `Off`, progressive jpegli script) and the exact
  min(bytes) is emitted — a pure rate decision (identical pixels),
  replacing tiny-file's pixel-count crossover heuristic with the exact
  answer. The trial gate lives in the BYTE domain: the progressive
  candidate is serialized first, and only when its output is ≤16 KiB —
  where every observed sequential win lives (~10% at 200×160 q10 noise
  at 2.3 KB; tiny-file ~1.2 KB; sweeps found zero wins above) — do the
  sequential candidates run. Pixel count was a proxy that degenerate
  (near-flat, large-dimension) content breaks; bytes are self-measuring
  and self-cost-limiting (small progressive output ⇒ little entropy
  content ⇒ cheap extra passes). Above the gate: one serialization.
  Documented at `SMALLEST_TRIAL_MAX_PROGRESSIVE_BYTES` with provenance.
  Sequential candidates are restart-free (strictly additive bytes; the
  progressive alternative cannot restart-parallel-decode either);
  `force_restart_markers(true)` restores RSTs in sequential winners.
  Tests pin: exact equality with min(explicit restart-free modes) below
  the gate, byte-identity with Progressive above it, pixel-identity
  across candidates, DRI presence under force.
  `encode::sweep::rd_core()` uses `Smallest` as its scan value — the
  scan axis leaves heuristic space.

### Fixed

- Sweep fingerprint now hashes `TrellisSpeedMode`: it bounds the trellis
  coefficient search, so it changes output bytes (582-byte divergence on
  512² noise at q95) — the prior "output-neutral" exclusion violated the
  equal-fingerprint ⇒ identical-bytes contract.
- Sweep cell ids disambiguate λ₂, delta-DC, coupling-exponent, and
  coupling-clamp deviations (the λ₂/delta-DC/exponent probes used to
  render identically to their base configs; ids now unique across
  `modes_full`, enforced by test).
- Example lint debt cleared so `clippy --all-targets -D warnings` is
  green on default and full feature sets: migrated six examples off
  deprecated `decode_jpeg_to_rgb` (XYB-capable ones to
  `decode_jpeg_with_icc`), fixed `zensim_regress` API drift
  (`ToleranceSpec`, `latest_preview()`), and misc one-line lints.


- `codec.rs` zencodec tests use `.with_metadata_policy(meta,
  PreserveExact)` again: the interim revert to deprecated
  `.with_metadata(meta)` assumed the API was unpublished, but it shipped
  in zencodec 0.1.21 (now the workspace dep) — no 0.2 wait needed.

- `encode::sweep`: `rd_core()` is progressive-only (baseline never sits
  on the RD front at normal sizes — same coefficients, better entropy
  structure; it stays in `modes_full()` for the tiny-size bucket where
  sequential-only tiny-file mode wins). Boundary-RD is a sweep axis when
  built with `--features boundary-rd` (`rd_core` carries Off/On-default);
  the fingerprint hashes the RESOLVED flat knobs and only on the
  non-trellis path, so boundary × trellis cells dedupe with their
  trellis-only twins (the engine skips boundary-rd under trellis).
- `encode::sweep` (`__expert`): budgeted sweep-plan builder over the knob
  space. Strata (`SweepAxes::rd_core`/`modes_full`) × quality grids
  (`Step5` floor / `TrainingDense`), with byte-identity fingerprint
  dedup over the RESOLVED state — aliased cells (Glassa/Piecewise anchor
  clamps, `allow_16bit` where tables fit 8-bit, `auto_optimize` vs its
  explicit spelling, output-neutral speed modes) collapse before any
  encode is spent (rd_core: 1008 candidates → 816 cells). Budget ladder
  collapses mode axes lowest-tier-first with an explicit `dropped`
  report, coarsens the q-grid uniformly (endpoints kept, ≥11 points),
  and sets `over_budget` rather than sampling silently. Invalid strata
  (XYB × YCbCr-only families) are reported, not lost.
  `SweepPlan::encodes(images, sizes)` gives the real encode count.
  Demo: `cargo run --example sweep_plan --features __expert`.

- `QuantTableConfig::PiecewiseV4` — the SA-piecewise v4 anchor tables
  (CID22-512-trained, +6.602 mean pareto vs jpegli on training, +6.09 on
  the 41-image holdout) are now a selectable 3-table family. Quality
  derives from the config's `Quality` knob; YCbCr only (rejected for XYB
  in `validate()`). `adaptive()` does NOT yet pick it — the
  piecewise×trellis and piecewise×subsampling interactions are unswept;
  that calibration is the documented next step, and per-anchor zero-bias
  SA / per-content anchor sets remain open retraining avenues.
- Per-channel chroma distances: the jpegli families' knob widened to
  `chroma_distance_scales: [f32; 2]` (`[Cb, Cr]` in YCbCr, `[X, B]` in
  XYB; each clamped to [0.1, 5.0]); `QuantTableConfig::jpegli_chroma_scale(s)`
  keeps the uniform one-liner. Internal `ResolvedQuality` (per-component
  distance vector) is now the single quality currency feeding tables and
  zero-bias.
- Per-channel zero-bias (§9.6.5): when chroma scales are non-neutral,
  each channel's zero-bias derives from that channel's own effective
  distance (new `quant_table_to_distance_component`). Neutral scales keep
  the joint three-component inversion **bit-identically** (C++-parity
  path, enforced by the locked suites). Divergent-scale outputs change vs
  the previous global-inversion behaviour — previously chroma zero-bias
  barely responded to the chroma distance at all.
- `EncodePlan.table_family` (the `QuantTableConfig` with its live knobs)
  and `EncodePlan.quality_drives_tables` (false only for
  `Custom`+`ScalingParams::Exact` tables — where changing `Quality`
  changes gates, not bytes).
- `EncoderConfig::resolve_plan(width, height) -> EncodePlan` — pure
  introspection of every resolved knob (per-component distances, table
  family + DQT precision, trellis λ-policy + AQ coupling, scan/SOF,
  restart, tiny-file). Quant tables resolve through the same function
  the streaming encoder uses, so the plan cannot drift from reality.
- `AqCoupling` on `TrellisConfig`: per-block AQ→lambda coupling with
  `exponent` / `threshold` / `max_adjustment` / `chroma_mul` /
  `multiplicative` / `quality_adaptive` knobs. Unlike the old hybrid
  path, `speed_mode` and `delta_dc_weight` are forwarded in coupled
  mode too.
- `encoder` facade now exports the expert tier: `ExpertConfig`,
  `TrellisConfig`, `TrellisSpeedMode`, `AqCoupling`, `EncodePlan`,
  `SofMarker`.

### Changed

- The `trellis` cargo feature is now an empty no-op: trellis code is
  always compiled and data-gated at runtime (default output unchanged,
  enforced by locked-hash tests). Existing `--features trellis`
  invocations keep working. (02853daa)
- `cargo update`: archmage/magetypes 0.9.23 → 0.9.26 (sibling
  zenpixels-convert 0.2.12 requirement); no SIMD rounding drift
  (locked suites verified). (4f405945)

### Removed

- `HybridConfig` presets (`favor_size`/`favor_quality`/`balanced`/
  `aggressive_compression`/`safe_compression`/`quality_boost`) and the
  AQ-mean image-type heuristics (`should_use_hybrid`,
  `detect_image_type`, `adaptive_config`, `texture_adaptive_coupling`,
  `estimate_hybrid_improvement`) — all documented as derived from ~5
  images, unvalidated. The measured envelope lives in
  `docs/ENCODER_KNOB_SPACE.md`.
- `hybrid_auto_detect` example (used the deleted heuristics).

- `detect`: Windows GDI+/WIC encoder detection
  (`EncoderFamily::WindowsImaging`, `QualityScale::WindowsQuality`).
  Windows emits byte-exact IJG tables (GDI+ quality maps to index
  `q - 1` except multiples of 25; WIC integer `ImageQuality` maps to
  `q` except 53/59 — same engine, identical headers at equal index);
  detection keys on the JFIF 96×96 DPI density stamp vs
  libjpeg-turbo's 1×1 aspect ratio, and is subsampling-agnostic (WIC
  emits 4:2:0/4:4:4/4:2:2). Verified against real q=1..=100 sweeps
  for GDI+ and WIC×3 subsampling modes (400/400 family + quality
  recovery; fixtures in `zenjpeg/tests/testdata/windows_encoder/`,
  analysis in `docs/quality_estimation_research.md`).
- `jpeg_inspect`: `--detect` flag prints encoder family + estimated
  quality.

### Controlled decode auxiliary discovery (2026-10-25)

- Full probes now establish absence of known embedded JPEG gain-map content for
  a plain single image, while retaining unresolved gain-map/MPF signals and
  multi-image scope. Discovery scans beyond the first SOS. Header-only probes
  retain Unknown; disabling HDR reconstruction does not erase auxiliary facts.

### Controlled decode fuzz graph (2026-10-25)

- Align the standalone fuzz workspace's direct/patch zencodec revisions with
  the codec's controlled-decode dependency. Two shared-trait copies previously
  prevented the inventory target from compiling; no fuzz target is disabled.
