# JPEG metadata scope

| Reader | What the result establishes |
| --- | --- |
| Header probe | A provisional interpretation using complete carriers available before the first scan. |
| Full probe | Recognized, allowed primary carriers through EOI. A missing EOI returns truncation. Auxiliary discovery can still report unknown content. |
| Buffered, push and pull decode | Final primary metadata on complete input. A tolerant row decode can use the header when EOI is missing. |
| Incremental decode | Early color and metadata can be provisional. Use the completion event for final metadata. |
| Inventory | Byte ranges and dispositions, including dropped carriers, secondary images and trailers. Use this for disclosure review. |

A complete ICC sequence can arrive out of order or span scans. Every numbered
part must occur once and agree on the count. A strict full probe rejects
malformed sequences. Tolerant extraction reports no usable profile, with a
compatibility exception for a single complete, size-matched 0-of-1 profile.
A late profile in the result does not establish that a color transform ran.
Row adapters reject unsupported ICC conversion before exposing rows.

The full probe charges the raw carrier, segment descriptor and a second
payload allowance for projected EXIF, XMP and ICC before retaining each
segment. This includes a conservative allowance for framing. Caller input,
allocator overhead, XML parser scratch and downstream copies of returned
metadata are outside that calculation.

## Where validation belongs

- zenjpeg walks JPEG markers and scans, determines primary boundaries, applies
  policy and limits, assembles APP chunks and checks MPF offsets against the
  actual images. Its native preservation check compares the carriers with the
  reported metadata. Generic metadata parsing cannot establish these facts.
- zenmeta owns TIFF/EXIF structure, namespace-aware XMP parsing, container
  directories and gain-map payloads. Native preservation uses its EXIF parser
  and, with `metadata`, its bounded XML parser. XML well-formedness alone
  cannot establish the meaning of every vendor property.
- zenpixels validates assembled ICC structure. Profile application is a
  separate rendering operation.

Use zenmeta for new TIFF tag interpretation and XML property edits. Keep
JPEG-specific extended XMP chunk layout, offset rebasing, and carrier
precedence here. In particular, legacy extended XMP concatenation is a
separate compatibility behavior from validation of a single native packet.

With `metadata`, full probes and native preservation ask zenmeta for RDF
properties by namespace and for GContainer directory items. A gain-map
reference keeps the full probe from declaring absence, even after a scan.
Native preservation refuses ambiguous properties and unresolved references.
Full probes retain the legacy byte hints for unreadable XML. Without
`metadata`, only those hints are available. The allocation-free container
probe always reports hints.

Regression controls live in `tests/native_streaming/color.rs`,
`tests/controlled_decode.rs` and the native carrier tests in `src/codec/info.rs`.
