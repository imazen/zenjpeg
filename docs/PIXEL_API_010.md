# JPEG pixels in 0.10

**Implementation status.** Select one destination with `DecodeConfig::with_output`.
Readers default to RGB8. A mismatched read leaves the cursor and destination
unchanged, including on the first call. Open separate readers for separate formats.
Borrowed data and an owned `Vec` now follow the same preparation path. A stop
token passed through `request` or `request_cow` stays live until the reader drops.

| Request | Use |
| --- | --- |
| `Output::Bounded` or `Output::Extended` | Exact untagged RGB, YCbCr or gray conversion. `ScanlineReader::output_format()` returns the declared format. |
| `Rows::Gray8`, `Rows::NativeI16`, `Rows::NativeStrip` | Read JPEG Y, native planes, or sequential borrowed strips. Choose `Output::Source` for a specific reconstruction method. |
| `Output::Pixels` | Select channel layout and output target together for source-space decoding, including tagged input and raw CMYK. A bare `PixelFormat` selects byte output. |

The separate `output_format`, `output_target`, `idct_method` and `dequant_bias`
setters have been retired. For precise floating reconstruction, use
`Dequantization::Laplacian`. For a specific integer kernel, use
`Reconstruction::Integer(method)`. Use `Reconstruction::Unclamped(method)`
for source rows that need signed integer IDCT values before conversion.
This requires a scanline reader with 8-bit DCT strips and a kernel that
retains overshoot. Whole-image decode and routes that buffer converted
pixels reject this request.

For floating-point pixels, deblocking and sampling layouts that cannot be
served as strips use the full floating-point reconstruction. The reader
reports this via `is_buffered()`. For integer reconstruction followed by
conversion to linear RGBA, select `Rows::RgbaF32` directly.

Integer output supports sRGB gray, RGB, BGR, RGBA, BGRA and BGRX. Float output supports encoded or linear gray, RGB and RGBA with deblocking off. Native gray and RGB codes require U16 words with packing matching the source precision. The decoder refuses a request that would need a profile conversion, unsupported reconstruction or another layout.

The rest of this document describes the proposed 0.10 design. The `StripSource` and `pipe_into` examples, general color conversion, encoder migration and removal of legacy types remain proposals.

Keep JPEG reconstruction, the meaning of each sample and the output guarantee independent. A proxy should be able to request linear RGB with headroom, process it, and clip once on SDR encode. A display client should still get the fast integer path. Neither should have to know which row kernel ran.

## One pixel model

Keep `zenpixels` mandatory in every build. It already is. Make its types the native signatures as well as the adapter signatures. Import them from `zenpixels` directly.

| Question | Authority |
|---|---|
| What is stored and what does it mean? | `PixelFormat` with `SampleLayout`, packing and `ColorSpace`. Include transfer, primaries or ICC, signal range, channel roles and alpha. |
| Who owns the rows? | `PixelView` / `PixelViewMut` for packed pixels, `PlanarView` / `PlanarViewMut` for planes. Keep stride, crop and band boundaries. |
| How does a stream describe itself? | `FrameInfo`, `SignalInfo`, `StripSource` and `StripEntry`. Use `PixelSink` for caller-owned packed destinations. |
| What about multiple signals? | `ImageSignalView` for one signal, `ImageView` for a primary and auxiliary groups. Retain gain maps and their descriptors separately. |
| What is known about these values? | `SampleClaims`, including `FloatClaims` and `ExactDepth`. Keep `ColorOrigin`, HDR metadata and orientation separate. |
| What belongs to JPEG? | Frame precision, component IDs and sampling factors, coefficient reconstruction, chroma upsampling, JPEG matrices, XYB coding, restart geometry and encoded markers. |

Replace `decoder::PixelFormat` and `encoder::PixelLayout` with `zenpixels::PixelFormat`. Use `zenpixels::ChromaSubsampling` for standard grids. Validate supported factors at preparation. Retain SOF factors for unusual grids and per-plane XYB sampling. Never round an unsupported grid to the nearest common one.

Make the minimal `zenpixels-convert` dependency mandatory **internally** for shared validation and row conversion. Today it is optional in production. In an isolated no-default-feature consumer, adding 0.6.2 without defaults added two normal packages, `zenpixels-convert` and `once_cell`. That measures dependencies only. Check build time, linked bytes, no-default and WASM before landing. Keep ICC engines, HDR rendering and the zencodec adapter opt-in. A feature may enable a requested operation. Enabling one must leave unrequested operations unchanged.

Use shared `RowPlan`, `ConvertPolicy` and validators internally. Leave general-purpose rendering, named gamut policies, alpha compositing, dither, tone mapping and custom CMS selection in the shared converter. Callers can use a prepared `RowPlan` directly. For resident views, `ConvertPlan::convert_signal_into_with_options` accepts a packed or planar signal, a caller sink, an explicit peak source and a pulse. Preserve typed JPEG failures at this boundary. No mirrored policy enums, converter re-exports or generic color engine in zenjpeg.

## Decode request

The only reason for the split below is that the integer and native code paths cannot recover discarded headroom. Only floating reconstruction can promise to preserve it.

```rust
// Proposed decoder module, abbreviated. PixelFormat comes from zenpixels.
enum Dequantization { Midpoint, Laplacian }

enum Reconstruction {
    Integer(IdctMethod),
    Float(Dequantization),
    Native,
}

enum Output {
    Extended { format: PixelFormat, dequant: Dequantization },
    Bounded { format: PixelFormat, via: Reconstruction },
}
```

`Extended` preserves finite undershoot and overshoot through the requested transform. `Bounded` requests nominal values at delivery. For full-range SDR floats that means inclusive [0, 1]. Neither variant selects a transfer, primaries, bit depth or HDR rendering. Those come from the actual format and the requested operation. The distinction covers an identity copy too.

```rust
let working = Output::Extended {
    format: PixelFormat::RGBF32_LINEAR,
    dequant: Dequantization::Midpoint,
};
let display = Output::Bounded {
    format: PixelFormat::RGB8_SRGB,
    via: Reconstruction::Integer(IdctMethod::Libjpeg),
};
let bounded_linear = Output::Bounded {
    format: PixelFormat::RGBF32_LINEAR,
    via: Reconstruction::Float(Dequantization::Laplacian),
};

let mut rows = DecodeConfig::new()
    .with_output(working)
    .scanline_reader_with_pulse(input, Some(pulse))?;
let info = StripSource::info(&rows);        // zenpixels::FrameInfo
inspect(&info);
while let Some(batch) = rows.next_strip()? {
    consume(batch.start_y, batch.strip)?;   // borrowed until the next read
}
```

`DecodeConfig::with_output(self, output: Output) -> Self` replaces one complete request. Setter order never changes a second field. Without a request retain the source-aware defaults, including integer RGB for ordinary 8-bit photos. Resolve the actual source interpretation before selecting a default. A request for sRGB on P3 input requires a real conversion or an explicit error. A caller retaining P3 can request the source format identified at probe.

Implement `StripSource` on `ScanlineReader`. Use the qualified trait call above because the existing inherent `info()` returns JPEG-specific `ScanlineInfo`. For push delivery, `ScanlineReader::pipe_into(self, sink: &mut impl PixelSink) -> Result<SampleClaims>` checks shape and format before the first write. Return the final `SampleClaims` on success even for a borrowed sink whose `sink_finish` does nothing. A reader is single pass. Start piping before pulling any rows. Supply limits and cancellation at preparation, including for rows consumed through an adapter.

### Admission and migration

| Request | Contract |
|---|---|
| `Srgb8` | Bounded U8 with integer IDCT on supported 8-bit Gray, RGB and YCbCr. Keep the existing integer rounding, upsampling and libjpeg compatibility. Select float reconstruction explicitly for a float-to-byte render. |
| `SrgbF32` | Extended, midpoint. For actual sRGB use `PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB)?`. For a tagged source retain its real color space unless correction is requested. |
| `LinearF32` | Bounded, float midpoint for the previous intent. Extended linear is an explicit alternative. Changing transfer kernels can change low bits even in range. |
| Both `Precise` variants | Same destination and bounds, select `Laplacian`. Retire `is_precise` and the setter that switches the destination when bias changes. |
| `Native16` | Bounded native reconstruction with the actual U16 packing. A 12-bit unexpanded code uses `BitPacking::U12_LSB`. Canonical full-range U16 is a different format. |
| Raw components | Keep the component reader distinct. Use `SampleEncoding` and `CodePlane` / `CodePlaneMut` for integer codes. Preserve component order, precision and sampling. No inferred RGB, profile transform or normalization. |

`Midpoint` and `Laplacian` both use f32 IDCT on the ordinary 8-bit DCT route. Only Laplacian may collect statistics and bias eligible coefficients. Preserve the same warmup, eligible components and reduction order across scans, batches and thread counts. If a parallel route cannot do that, select an exact sequential route. Bias is an estimator with a cost and an image-dependent effect. It promises no quality ordering.

- For 8-bit YCbCr, reconstruct the requested planes, upsample with the declared siting and apply JPEG BT.601 in encoded coordinates. Direct JPEG Y and RGB-derived luminance are different operations. Expose Y through the plane route. Give converted gray an explicit shared luma domain and coefficients.
- For RGB skip the YCbCr matrix. For gray avoid expanding to RGB unless requested. RGBA adds exactly opaque alpha. BGR swaps channels only.
- XYB requires its inverse transform. Admit float midpoint where implemented. Refuse unsupported bias, integer shortcuts and extended promises on any path that clips internally.
- For deep DCT or lossless sources use `Native` for the supported code reconstruction. Normalize once by the source maximum for a requested float rendering. Preserve actual CMYK polarity and precision. Native codes cannot recover DCT overshoot lost before conversion. Refuse extended and Laplacian requests there.
- Keep raw CMYK separate from YCCK inversion and profile-based RGB rendering. Requested correction defaults to rejecting a bad profile. Explicit RGB fallback assumes sRGB. The broader fallback also permits the documented CMYK approximation. Never use either fallback for cancellation, limits, allocation failure or raw passthrough.
- A gain-map reconstruction is a separate HDR operation with its own headroom. Never apply the SDR unit clamp to reconstructed HDR. Require explicit rendering for HDR to SDR.

Validate format-dependent choices after the header, before pixel effects. Refuse extended integers, ordinary integer IDCT to float, unsupported channel layouts, unavailable CMS transforms and any requested extended route whose stages cannot preserve range. A ranked zencodec offer takes the first satisfiable **whole** request. A required choice cannot silently fall through. Report extended preservation only when every stage supports it, including when evaluating `PolicySet::require_extended_range(true)`.

## Encode request

Keep `EncoderConfig` for the JPEG coding mode, quality and sampling. `EncodeRequest` binds one source and its metadata. Let `FrameInfo` describe the source once. Require strips to agree with it and advance contiguously, from row zero to the declared height. No second source descriptor on the encoder.

```rust
// Proposed push API. 'source' implements zenpixels::StripSource.
let cfg = EncoderConfig::ycbcr(85, ChromaSubsampling::Yuv420);
let mut enc = cfg.request().stop(stop).begin(&source.info())?;
while let Some(batch) = source.next_strip()? {
    enc.push(batch)?;
}
enc.finish_into(&mut jpeg)?;
```

Reuse the request’s stop token through finish. The proposed `EncodeRequest::begin(self, source: &FrameInfo<'_>) -> Result<Encoder<'a>>` borrows that token for the request lifetime and owns the resolved declaration so the immutable borrow ends before the first pull. `Encoder::push(&mut self, batch: StripEntry<'_>) -> Result<()>` borrows pixels for the call. Accept packed and supported planar bands without flattening. A caller with a view can use the shared strip adapters. Never infer a transfer from `f32`, depth from storage width or HDR from values above one.

**SDR default.** Validate external float color and alpha. Reject NaN and either infinity before transform, quantization or clamping. For the new checked route I propose requiring opaque alpha, including when a caller asserts opacity. Ignore explicitly undefined padding. For a transparent source require explicit discard or linear compositing using the shared converter first. This tightens existing alpha-dropping entry points and needs a migration test.

For RGB and gray in the intended storage primaries, saturate finite SDR excursions to [0, 1] at the last working-color boundary before the JPEG transfer or component transform. Already encoded RGB clamps in encoded units. Linear RGB clamps before the output transfer. For an admitted gamut conversion, keep extended values through the conversion into the destination primaries. Clip once there. Use the same rule for gray, ordinary and gamma-aware subsampling, SharpYUV and the SDR input to XYB. Never tone-map a single channel merely because it exceeds one. The current linear helper maps `1.0` to white but applies `x / (1 + x)` to `1.0f32.next_up()`, producing about code 188. Both must reach white.

For strict input call `view.check_nominal_samples()?` before handing each packed band to the encoder. This rejects excursions instead of repairing them. It costs a read pass unless validation is already part of the producer. For HDR, explicit color rendering or custom gamut mapping, feed the output of the corresponding shared operation. Do not add a parallel `FloatEncodePolicy`. A caller requiring end-to-end extended preservation must be refused for an SDR JPEG destination.

| Source | Admission |
|---|---|
| Packed U8, U16, F32 | Admit qualified format and mode pairs only. Preserve U16 and float precision through DCT input. Reject unsupported direct RGB float coding until implemented. Never insert an 8-bit staging conversion. |
| Planar YCbCr | Retain `push_subsampled_view` for JPEG-centered f32 codes. Subtract 128 from **all three** unsigned channels, including Y, before calling it. Validate finite samples, BT.601, full range, siting, grid, phase, orientation and stride. No unit clamp. |
| Generic planar signal | A `PlanarView` alone does not specify the JPEG level shift. Never route an arbitrary f32 YCbCr view to the centered entry point by shape. Require explicit preparation or refuse. |
| ICC or wide gamut | Label the samples actually stored. Resolve the source context once. Reject contradictory or unavailable transformations. An embedded source profile cannot be copied unchanged after changing its transfer. |

## What a claim buys

The format describes the representation. Claims describe current sample values. An extended output may happen to contain only nominal values. A unit-interval claim says nothing about the transfer, source precision, SDR intent or permission to clip.

1. **Plan from guarantees.** Reading `attached_claims()` is constant work and touches no samples. `NONE` means unknown. `with_assumed_claims` is a caller assertion. It does not identify who verified the data. Treat public input as untrusted even if a previous decoder produced it. Do not pass unchecked assertions to `with_source_claims` or implicitly merge them through a converter.
2. **Check only what is needed.** For packed input, `check_samples(SampleBounds::Format)` checks tagged float finiteness and alpha semantics. `Nominal` adds nominal color bounds for supported formats. Check opacity separately when required. JPEG code planes and untagged numeric channels need their own domain checks. Use `verify_claims` for an explicit evidence audit and `measure_float_claims` to discover facts. Neither belongs in every decode.
3. **Exploit local proof.** Inside a single prepared operation, a bounded producer can prove `UNIT_INTERVAL` by construction. A successful nominal check can establish it for covered channels of that immutable span. Pass only that proof into a compatible converter. A finite check alone permits negative values, overshoot and subnormals. Avoid claiming `NORMAL_UNIT_INTERVAL` without ruling out subnormals. Do not use untrusted facts to skip a required check or select a numerically different shortcut.
4. **Publish conservatively.** Promise `FINITE` on successful extended color output and `UNIT_INTERVAL` on bounded full-range SDR floats. Check any stage that can overflow or produce nonfinite results, including CMS output. Validate before clamping. Carry `RowPlan::output_claims()` only for satisfied preconditions. Drop stale depth, grayscale, opacity and binary-alpha facts. Synthesize opaque and binary alpha for a filled alpha channel. `ExactDepth` describes a demonstrated canonical grid, never SOF precision alone.
5. **Respect lifetimes.** `FrameInfo::claims` covers every future strip. A delivered view can carry stronger local facts. Merge distinct strips starting with the first via `SampleClaims::union_disjoint_regions` or zencodec `RowMetadata::merge`. Reserve `intersect_same_buffer` for simultaneous evidence about the same unchanged samples. A crop keeps valid guarantees. Mutable access invalidates affected evidence. Publish final claims only on success.

Public decode followed by public encode crosses a trust boundary. Even a perfectly valid attached claim cannot remove that check under this design. A private decode-to-encode pipeline retaining exclusive control of the rows can reuse its own proof. No trust flag, hidden full-frame verification or warmup scan.

## One numerical contract, several implementations

Prepare the same private plan for native readers, push sinks, collected wrappers and zencodec. Resolve the frame, request, effective color operation, evidence, limits and allowed features once. Select the kernel outside the pixel loop. Keep the plan independent of batch size and thread count.

1. Reconstruct components in frame coordinates. Apply JPEG-specific upsampling, matrix or inverse XYB as appropriate. For floating YCbCr keep fractions and excursions through this step.
2. Use a prepared shared conversion for transfer, primaries, ICC, depth and layout as needed. Preserve extended values through floating conversion. A shared conversion from rounded RGB8 cannot reconstruct discarded JPEG fractions.
3. For bounded float output apply `clamp(extended_result, 0, 1)` in destination coordinates, after validating finiteness. In-range f32 bits must be identical to the extended route, including signed zero. Define integer rounding and saturation once at the integer destination. Keep the established integer IDCT pipeline as its own reference.
4. Deliver active samples and the evidence the final operation established. A shared plan with `is_identity()` may still need validation, a clamp, alpha handling or a copy. In the probe, an identity linear RGBF32 plan with `GamutPolicy::Clip` copied −0.125 and 1.25 unchanged. `RangePolicy` addresses full versus narrow coding.

A fused implementation must match this order, rounding, channel interpretation, edge extension and failure behavior. An unfused implementation materializes the same intermediate in bounded row scratch. An alternative polynomial, fused multiply-add, LUT or pre-transfer clamp can change low bits. Require exact agreement with the selected reference before enabling that shortcut. Keep the unfused reference callable in tests. No public fusion switch.

| Route | Added work and memory |
|---|---|
| Direct integer or native | Select the kernel once. No float scan, converter plan, clamp pass or conversion scratch. Existing JPEG work remains. |
| Borrowed identity | Zero copying only if storage, lifetime, layout, color and required checks permit borrowing. Executing a memcpy plan or filling a separate sink still moves active bytes. |
| Fused delivery | Fold checks, clamp or packing into a required write. Extra comparisons and instructions remain. No extra row for those operations if the result may be written directly. |
| Split delivery | Reuse one scratch row per live intermediate per worker. A separate RGBF32 clamp pass adds 12 bytes per pixel of stores and 12 of reloads. |
| Standalone validation | Read active samples, skip padding. Checking a predicate can cost less than measuring all facts. Collect failure coordinates only on error. |
| Conversion or CMS | Charge planning, profile parsing, tables and worker state once per actual instance. Execute per row with `convert_row_at` and stable image coordinates. Avoid planning an unused stage. |

Peak incremental RAM is the maximum simultaneous live plan state, aligned row strides times live row counts per worker, queued strips and any sink staging. Add that to overlapping JPEG buffers, including coefficients, chroma halos and bias statistics. Count caller storage separately. Use checked arithmetic, fallible allocation and the same worker cap for estimation and execution. Expose the total through existing resource estimates. Refuse an over-budget plan before output. Unknown backend workspace cannot be advertised as a hard bound.

Propagate typed errors and cancellation throughout planning and row work. Poll within long rows as needed. Untrusted transforms with fallible validation must stage a row before committing it to a sink. On failure, stop delivery, invalidate unfinished output and return the first error. Already delivered rows remain visible. Atomic whole-image publication requires caller staging.

## What the row operations cost

Run `cargo bench --locked -p zenjpeg --bench pixel_boundary -- --rounds=32 --cpu-policy=unrestricted --format=csv`. These are exploratory medians for one hot 2,048-pixel RGBF32 row on a Ryzen 9 7900X, pinned to one logical CPU. Rust 1.99.1, zenbench 0.1.12, zenpixels 0.6.0, zenpixels-convert 0.6.1. The deterministic input has 6,144 nominal samples and NaN stride padding. The packing benchmark uses small reference loops. The validators and transfer plans are the real shared implementations.

| Operation | Median µs | Median absolute deviation, µs |
|---|---:|---:|
| Read attached claims | <0.001 | <0.001 |
| Format check | 0.398 | 0.003 |
| Nominal check | 0.390 | 0.003 |
| Measure float facts | 3.250 | 0.014 |
| Verify unit claim | 3.250 | 0.010 |
| Expand RGB to opaque RGBA | 0.771 | 0.004 |
| Clip during expansion | 1.186 | 0.004 |
| Clip to scratch then expand | 1.709 | 0.003 |
| Check format then clip during expansion | 1.633 | 0.005 |
| Check finiteness and clip in expansion loop | 2.457 | 0.007 |
| Build and drop default transfer plan | 0.092 | 0.003 |
| Execute sRGB to linear | 48.153 | 0.280 |
| Same, unit claim | 47.979 | 0.087 |
| Same, `Accelerators::WEB_SDR` | 1.516 | 0.095 |
| Same, accelerated with unit claim | 1.554 | 0.167 |

The read measures a tiny inlined field access near the timing floor. Treat it as evidence of constant work. Some rows had large timing outliers. No small differences, end-to-end JPEG speedup or portable speed ratios are established here.

- Fusing the clamp saved a 24 KiB temporary row and about 0.52 µs. The separate shared format check followed by clipped packing beat the combined validation loop. Measure both. The checked loop writes to private output and discards it on failure.
- All four transfer plans matched bit for bit on this row. Adding a claim did not establish a speed benefit. Never pay for a verification pass just to supply this hint without measuring the full pipeline. Qualify the accelerated shared path first.
- The benchmark also exercises out-of-range identity copies, signed zero, subnormals, a partial vector and nonfinite rejection outside the timed loop. These samples do not qualify accelerated transfer on extended inputs.

## Landing order and acceptance

1. Freeze integer references and the ordinary versus biased f32 reconstruction split. Pin the white discontinuity and full versus streamed discrepancies with failing tests before changing pixels. Review each intentional difference from 0.9 separately.
2. Introduce one private preparation path. Map old requests into it where representable. Switch native and zencodec streams together. Replace local public pixel types and the target setter family in the approved breaking release, update the API snapshot and examples, then remove the adapters.
3. Establish unaccelerated shared conversion and explicit final bounds as the oracle. Measure scratch, allocation failures and cancellation. Enable a fused or accelerated route only after exact comparisons and a sequential end-to-end benchmark. Prefer the faster qualified route within the budget.
4. Run full, cropped, strided, pull and push paths with one-row and odd splits, baseline and progressive, with and without restart markers, one and multiple workers, scalar and supported SIMD. Include flat DC-only chroma across MCU boundaries and high-frequency chroma. Cover Gray, RGB, YCbCr grids, XYB, CMYK/YCCK and supported 8/12/16-bit sources. Exercise every admitted pair and assert explicit refusal for unsupported ones.
5. Compare every active f32 bit or integer code, format, origin, claims, row coordinates and error category. Compare JPEG bytes across valid input representations of the same samples. Vary absent, correct, partial, stale and deliberately false claims. Cover both signs of zero, subnormals, transfer knees, neighbors of zero and one, large finite excursions, NaN, infinities, alpha, padding, bad ICC and trailing partial strips. Verify published claims against actual pixels independently. Check peak simultaneous allocations against estimates.
