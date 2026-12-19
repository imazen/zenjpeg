# Decode working memory

The [96 paired runs](decode_memory_2026-12-15.tsv) use separate Linux processes
for fixture generation and each decode. The baseline is 8a4ce976 with the same
probe. The comparison uses the updated estimator, float accounting and in-place
coefficient transfer. All 96 checksums agree before and after for the same
route. The float row and full routes still reconstruct pixels differently here.

For 2049 × 1537 progressive RGB8 rows, peak RSS above pre-decode RSS fell from
27,208 to 20,968 KiB for 4:4:4 and from 17,540 to 11,236 KiB for 4:2:0. In
both cases transferring the coefficient vector removes the largest temporary
component. The 4:4:4 full RGB float route reached 95,560 KiB above baseline.
These are single observations. Linux page residency and allocator reuse affect
the delta, especially for small images. The TSV also records total process peak.

To reproduce, build the probe with the optimized dev profile. Generate each
of 257×129, 1025×769, 2049×1537 with 444, 422, 420 and 440 sampling, each
in base and prog mode. One example follows.

```sh
cargo build -p zenjpeg --example mem_probe_decode
probe=target/debug/examples/mem_probe_decode
"$probe" estimate 2049 1537
"$probe" gen target/fixture.jpg 2049 1537 444 prog
for mode in scanline full scanline-f32 full-f32; do
    "$probe" target/fixture.jpg "$mode"
done
```

The estimate models allocations in bytes. The hard cap charges frame-sized
storage using the parsed sampling grid. A row consumer retains a batch while
a collector additionally retains its output. Full float decode retains component
planes and expanded chroma alongside its output. Neither estimate includes
process startup, compressed input, separate metadata, or allocator overhead.

## Reading the estimates

The TSV pairs observations with the typical and upper layout estimates,
rounded up to KiB. For 2049 × 1537 RGB8 rows the baseline model is 449 KiB.
The progressive allowance brings it to 20,538 KiB, compared with 20,968 KiB
of additional resident memory for 4:4:4. The estimate includes three padded
component grids and their per-block side tables. The 4:2:0 case retains
fewer blocks. The same dimensions give the same estimate before parsing.
Small images show a proportionally larger difference from process RSS.

The streaming estimator assumes an RGB8 batch. The float row entries are
marked NA because applying that model to an RGBA float batch would undercount
the output and reconstruction scratch. Full float entries use RGBF32.
Full-sampling CMYK and YCCK decoding separately reuses four eight-row planes.
The odd-edge tests check exact output under a budget too small for four
full-resolution planes.
