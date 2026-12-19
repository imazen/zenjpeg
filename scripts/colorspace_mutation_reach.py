#!/usr/bin/env python3
"""Path-reach check for tests/colorspace_paths.rs.

A passing test does not show it reached the path it names: gates send frames
elsewhere silently. This corrupts one planes-to-pixels or derived-read site at
a time, in a COPY of the source tree, re-runs colorspace_paths and records
which tests fail. Every site must fail at least one test.
(`zenjpeg/docs/DECODER_PATHS.md`, "Proving a test reaches a path".)

    just colorspace-mutation-reach            # copy the tree, run every site
    just colorspace-mutation-reach list       # list the sites

or by hand:

    rsync -a --exclude target --exclude .jj --exclude .git ./ ../zenjpeg-mutant/
    python3 scripts/colorspace_mutation_reach.py ../zenjpeg-mutant OUT_DIR list
    python3 scripts/colorspace_mutation_reach.py ../zenjpeg-mutant OUT_DIR [START [END]]

`MUTATION_SET=float-icc` swaps in the float and ICC sites (FLOAT_ICC_PATTERNS)
and runs FLOAT_ICC_TESTS instead, on the dev profile with the CI feature set:

    MUTATION_SET=float-icc just colorspace-mutation-reach

`MUTATION_TESTS` (space-separated test target names, `--lib` for unit tests)
replaces FLOAT_ICC_TESTS, e.g. to check what one new test file catches.

Never point it at a working checkout: it edits files (and restores them).
`MUTATION_CMD_PREFIX` (split like a shell word list, not run through a shell)
is prepended to the cargo command, e.g. a resource limiter; `CARGO_TARGET_DIR`
is honoured. Results: OUT_DIR/NN.log and OUT_DIR/NN.diff (the one-line
change) per site, OUT_DIR/results_START_END.json, and OUT_DIR/src, a copy of
the unmutated zenjpeg/src the site line numbers refer to.
"""
import json
import os
import re
import shutil
import shlex
import subprocess
import sys

HELPERS = '''
// MUTATION-HARNESS (temporary; removed by colorspace_mutation_reach.py)
impl RowKernel {
    pub(crate) fn row_mutated(self, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
        self.row(c0, c1, c2, out);
        if let Some(b) = out.first_mut() { *b ^= 0x40; }
    }
    pub(crate) fn row_h2_mutated(self, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
        self.row_h2(c0, c1, c2, out);
        if let Some(b) = out.first_mut() { *b ^= 0x40; }
    }
}
pub(crate) fn rgb8_row_mutated(src: &[u8], layout: Layout8, out: &mut [u8]) {
    rgb8_row(src, layout, out);
    if let Some(b) = out.first_mut() { *b ^= 0x40; }
}
pub(crate) fn gray8_row_mutated(src: &[u8], layout: Layout8, out: &mut [u8]) {
    gray8_row(src, layout, out);
    if let Some(b) = out.first_mut() { *b ^= 0x40; }
}
pub(crate) fn relayout_u8_mutated(src: &[u8], source: Layout8, dst: &mut [u8], target: Layout8) {
    relayout_u8(src, source, dst, target);
    if let Some(b) = dst.first_mut() { *b ^= 0x40; }
}
pub(crate) fn rgb_to_ycbcr_normalized_mutated(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let (y, cb, cr) = rgb_to_ycbcr_normalized(r, g, b);
    (y + 0.25, cb, cr)
}
pub(crate) fn xyb_planes_to_srgb_u8_mutated(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    crate::color::xyb::xyb_planes_to_srgb_u8_simd(c0, c1, c2, out);
    if let Some(b) = out.first_mut() { *b ^= 0x40; }
}
pub(crate) fn ycbcr_planes_f32_to_rgb_u8_mutated(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    crate::color::ycbcr::ycbcr_planes_f32_to_rgb_u8(c0, c1, c2, out);
    if let Some(b) = out.first_mut() { *b ^= 0x40; }
}
pub(crate) fn xyb_planes_to_srgb_f32_mutated(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [f32]) {
    crate::color::xyb::xyb_planes_to_srgb_f32_simd(c0, c1, c2, out);
    if let Some(v) = out.first_mut() { *v += 0.25; }
}
pub(crate) fn ycbcr_planes_f32_to_rgb_f32_mutated(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [f32]) {
    crate::color::ycbcr::ycbcr_planes_f32_to_rgb_f32(c0, c1, c2, out);
    if let Some(v) = out.first_mut() { *v += 0.25; }
}
'''

# (file under zenjpeg/src, pattern, replacement, label). Every occurrence of
# the pattern on a non-comment, non-definition line before `mod tests` is one
# site.
PATTERNS = [
    ('decode/parser/scan.rs', 'kernel.row(', 'kernel.row_mutated(', 'RowKernel::row'),
    ('decode/parser/baseline_streaming.rs', 'kernel.row(', 'kernel.row_mutated(', 'RowKernel::row'),
    ('decode/parser/baseline_streaming.rs', 'kernel.row_h2(', 'kernel.row_h2_mutated(', 'RowKernel::row_h2'),
    ('decode/fused_parallel.rs', 'kernel.row(', 'kernel.row_mutated(', 'RowKernel::row'),
    ('decode/fused_parallel.rs', 'kernel.row_h2(', 'kernel.row_h2_mutated(', 'RowKernel::row_h2'),
    ('decode/parser/fast_integer.rs', 'kernel.row(', 'kernel.row_mutated(', 'RowKernel::row'),
    ('decode/parser/fast_integer.rs', 'kernel.row_h2(', 'kernel.row_h2_mutated(', 'RowKernel::row_h2'),
    ('decode/scanline.rs', 'kernel.row(', 'kernel.row_mutated(', 'RowKernel::row'),
    ('decode/scanline.rs', ' rgb8_row(', ' crate::color::planes::rgb8_row_mutated(', 'rgb8_row'),
    ('decode/scanline.rs', ' gray8_row(', ' crate::color::planes::gray8_row_mutated(', 'gray8_row'),
    ('decode/parser/output.rs', 'relayout_u8(', 'crate::color::planes::relayout_u8_mutated(', 'relayout_u8'),
    ('decode/parser/output.rs', 'rgb_u8_swap_rb_inplace(chunk);',
     'rgb_u8_swap_rb_inplace(chunk); chunk[0] ^= 0x40;', 'in-place RGB->BGR'),
    ('decode/parser/output.rs', 'let q = |v: f32| (v + 128.0).round()',
     'let q = |v: f32| (v + 129.0).round()', 'f32 path u8 RGB arm'),
    ('decode/parser/output.rs', '(r + 128.0) / 255.0,', '(r + 129.0) / 255.0,', 'f32 path f32 RGB arm'),
    ('decode/scanline.rs', 'rgb_luma_f32(', '0.25 + rgb_luma_f32(', 'derived luma f32'),
    ('decode/scanline.rs', 'rgb_to_ycbcr_normalized(',
     'crate::color::planes::rgb_to_ycbcr_normalized_mutated(', 'derived ycbcr f32'),
    ('decode/scanline.rs', 'srgb_to_linear(', '0.25 + srgb_to_linear(', 'derived linear'),
    ('decode/scanline.rs', 'linear_srgb::default::srgb_to_linear(',
     '0.25 + linear_srgb::default::srgb_to_linear(', 'f32 linearize'),
    # Plane reads that return the gray / Y / Cb / Cr samples themselves.
    ('decode/scanline.rs', 'a as f32 / 255.0,', '(a as f32 + 64.0) / 255.0,', 'ycbcr_f32 YCbCr arm'),
    ('decode/scanline.rs', 'put(px, (v as f32 / 255.0, 0.0, 0.0));',
     'put(px, ((v as f32 + 64.0) / 255.0, 0.0, 0.0));', 'ycbcr_f32 gray arm'),
    ('decode/scanline.rs', '*o = v as f32 / 255.0;', '*o = (v as f32 + 64.0) / 255.0;', 'gray_f32 gray/Y arm'),
    # The per-component path (f32 planes): u8 and f32 output by model.
    ('decode/parser/output.rs', 'crate::color::xyb::xyb_planes_to_srgb_u8_simd(',
     'crate::color::planes::xyb_planes_to_srgb_u8_mutated(',
     'per-component u8 XYB arm'),
    ('decode/parser/output.rs', 'ycbcr_planes_f32_to_rgb_u8(',
     'crate::color::planes::ycbcr_planes_f32_to_rgb_u8_mutated(',
     'per-component u8 YCbCr arm'),
    ('decode/parser/output.rs', 'gray_f32_to_gray_u8(&planes_f32[0][off..end], &mut output[off..end]);',
     'gray_f32_to_gray_u8(&planes_f32[0][off..end], &mut output[off..end]); output[off] ^= 0x40;',
     'per-component u8 gray arm'),
    ('decode/parser/output.rs', 'gray_f32_to_rgb_u8(&planes_f32[0][off..end], &mut rgb[off * 3..end * 3]);',
     'gray_f32_to_rgb_u8(&planes_f32[0][off..end], &mut rgb[off * 3..end * 3]); rgb[off * 3] ^= 0x40;',
     'per-component u8 gray->RGB arm'),
    ('decode/parser/output.rs', '&planes_f32[3][off..end],', '&planes_f32[2][off..end],',
     'per-component CMYK/YCCK arm (K <- plane 2)'),
    ('decode/parser/output.rs', 'crate::color::xyb::xyb_planes_to_srgb_f32_simd(',
     'crate::color::planes::xyb_planes_to_srgb_f32_mutated(',
     'per-component f32 XYB arm'),
    ('decode/parser/output.rs', 'ycbcr_planes_f32_to_rgb_f32(',
     'crate::color::planes::ycbcr_planes_f32_to_rgb_f32_mutated(',
     'per-component f32 YCbCr arm'),
    ('decode/parser/output.rs', 'gray_f32_to_gray_f32(&planes_f32[0][off..end], &mut output[off..end]);',
     'gray_f32_to_gray_f32(&planes_f32[0][off..end], &mut output[off..end]); output[off] += 0.25;',
     'per-component f32 gray arm'),
    ('decode/parser/output.rs', 'gray_f32_to_rgb_f32(&planes_f32[0][off..end], &mut rgb[off * 3..end * 3]);',
     'gray_f32_to_rgb_f32(&planes_f32[0][off..end], &mut rgb[off * 3..end * 3]); rgb[off * 3] += 0.25;',
     'per-component f32 gray->RGB arm'),
    # `decode_to_ycbcr_f32` of an RGB frame.
    ('decode/parser/output.rs', '(*y, *cb, *cr) = (yy - 128.0, cbb, crr);',
     '(*y, *cb, *cr) = (yy - 127.75, cbb, crr);', 'decode_to_ycbcr_f32 RGB conversion'),
]


# Float and ICC sites, for refactoring those paths: each wrong result must fail
# a test somewhere in FLOAT_ICC_TESTS (a site no test fails is a gap).
FLOAT_ICC_PATTERNS = [
    # Decode: float targets, reconstruction and delivery.
    ('decode/mod.rs', 'crate::color::icc::srgb_to_linear_inplace(&mut pixels);',
     'crate::color::icc::srgb_to_linear_inplace(&mut pixels); pixels[0] += 0.25;', 'one-shot linear transfer'),
    ('decode/parser/output.rs', 'dequantize_block_with_bias(natural_coeffs, quant, biases)',
     'dequantize_block(natural_coeffs, quant)', 'Precise f32 drops its bias'),
    ('decode/config.rs', 'matches!(self, Self::SrgbF32 | Self::LinearF32)', 'false', 'f32 targets clamp the IDCT'),
    ('decode/scanline.rs', '.copy_from_slice(&[r, g, b, 1.0][..channels]);',
     '.copy_from_slice(&[r, g, b, 0.5][..channels]);', 'scanline RGBA f32 alpha'),
    ('decode/scanline/float.rs', '*dst = [rgb[0], rgb[1], rgb[2], 1.0];',
     '*dst = [rgb[0], rgb[1], rgb[2], 0.5];', 'float-row RGBA alpha'),
    ('codec/decode.rs', 'cfg = cfg.output_target(OutputTarget::LinearF32);',
     'cfg = cfg.output_target(OutputTarget::SrgbF32);', 'zencodec one-shot float transfer'),
    ('codec/decode.rs', 'cfg.output_target(crate::decode::OutputTarget::LinearF32)',
     'cfg.output_target(crate::decode::OutputTarget::SrgbF32)', 'zencodec row float transfer'),
    ('codec/decode.rs', 'samples[x * 4 + 3] = 1.0;', 'samples[x * 4 + 3] = 0.5;', 'zencodec one-shot RGBA alpha'),
    ('codec/decode.rs', 'reader.read_rows_gray_linear_f32(f_out)?', 'reader.read_rows_gray_f32(f_out)?',
     'zencodec push gray float transfer'),
    ('codec/streaming.rs', 'reader.read_rows_gray_linear_f32(f_out)?', 'reader.read_rows_gray_f32(f_out)?',
     'zencodec pull gray float transfer'),
    # Encode: linear u16 / f32 input.
    ('encode/linear_lut.rs', 'linear_to_srgb(x) * 255.0', 'linear_to_srgb(x) * 254.0', 'encode scalar linear f32'),
    ('encode/linear_lut.rs', 'mt_f32x8::from_array_t(token, srgb_arr) * mt_f32x8::splat_t(token, 255.0)',
     'mt_f32x8::from_array_t(token, srgb_arr) * mt_f32x8::splat_t(token, 254.0)', 'encode x8 linear f32'),
    ('encode/linear_lut.rs', 'let linear = value as f32 / 65535.0;', 'let linear = value as f32 / 65000.0;',
     'encode scalar linear u16'),
    ('encode/linear_lut.rs', 'v * mt_f32x8::splat_t(token, 1.0 / 65535.0)', 'v * mt_f32x8::splat_t(token, 1.0 / 65000.0)',
     'encode x8 linear u16'),
    ('encode/linear_lut.rs', 'let y = YCBCR_R_TO_Y.mul_add(r, YCBCR_G_TO_Y.mul_add(g, YCBCR_B_TO_Y * b));',
     'let y = 4.0 + YCBCR_R_TO_Y.mul_add(r, YCBCR_G_TO_Y.mul_add(g, YCBCR_B_TO_Y * b));', 'encode scalar linear luma'),
    ('encode/linear_lut.rs', 'if x > 0.0 { x.min(1.0) } else { 0.0 }',
     'if x > 0.0 { if x > 1.0 { x / (1.0 + x) } else { x } } else { 0.0 }', 'encode scalar above-white handling'),
    # ICC: chunk assembly, writing and carrier checks.
    ('container/chunks.rs', 'for data in by_seq[1..=usize::from(count)].iter().flatten() {',
     'for data in by_seq[1..=usize::from(count)].iter().rev().flatten() {', 'ICC chunk order'),
    ('container/chunks.rs', 'return Err(Error::IccDuplicateChunk { sequence: chunk.0 });', '{}',
     'ICC duplicate chunk accepted'),
    ('container/chunks.rs', 'return icc_profile(core::iter::once((1, 1, first.2)), limit);', 'return Ok(None);',
     'legacy ICC chunk 0 of 1'),
    ('encode/serialize.rs', 'output.push((chunk_num + 1) as u8);', 'output.push(chunk_num as u8);',
     'ICC written chunk numbering'),
    ('codec/encode.rs', 'if IccColorSpace::from_icc(icc) != Some(expected) {', 'if false {',
     'encode carrier channel check'),
]
FLOAT_ICC_FEATURES = ('parallel,ultrahdr,zencodec,controlled-decode,inventory,__test-utils,'
                      '__boundary-rd,__expert')
# Fast, focused targets first: cargo stops at the first failing binary.
FLOAT_ICC_TESTS = [
    'float_icc_paths', '--lib', 'decode_into_parity', 'decode_path_dispatch_parity', 'metadata_limits', 'row_planning',
    'profiled_encode', 'source_color_binding', 'encode_carrier_policy', 'pixel_interchange', 'controlled_decode',
    'native_precision', 'zencodec_native_depth', 'grayscale_from_colour', 'strip_padding_hashes',
    'encode_jfif_colour_mode', 'checked_metadata', 'libjpeg_idct_all_paths_parity', 'colorspace_oracles',
    'colorspace_tiers', 'fuzz_regression', 'decode_cancellation', 'strip_padding', 'native_hardening',
    'colorspace_paths', 'bundled']


def test_command(name):
    if name == 'float-icc':
        tests = os.environ.get('MUTATION_TESTS', '').split() or FLOAT_ICC_TESTS
        targets = [a for t in tests for a in (['--lib'] if t == '--lib' else ['--test', t])]
        return ['cargo', 'test', '-p', 'zenjpeg', '--features', FLOAT_ICC_FEATURES] + targets
    return ['cargo', 'test', '--release', '-p', 'zenjpeg', '--features', 'parallel',
            '--test', 'colorspace_paths', '--', '--test-threads', '4']


def sites(src, patterns):
    out = []
    for rel, pat, rep, label in patterns:
        lines = open(os.path.join(src, rel)).read().split('\n')
        end = next((k for k, l in enumerate(lines) if l.startswith('mod tests')), len(lines))
        for k, l in enumerate(lines[:end]):
            s = l.strip()
            if pat not in l or s.startswith('//') or s.startswith('use ') or 'fn ' in l:
                continue
            if not pat.startswith(('linear_srgb', ' ')) and ('::' + pat) in l:
                continue  # a path-qualified call: its own pattern covers it
            if l.count(pat) != 1:
                sys.exit(f'{rel}:{k + 1}: {pat!r} occurs {l.count(pat)} times')
            out.append(dict(label=f'{label} {rel}:{k + 1}', rel=rel, line=k, pat=pat, rep=rep,
                            text=s[:110]))
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tree, out_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    if os.path.isdir(os.path.join(tree, '.jj')) or os.path.isdir(os.path.join(tree, '.git')):
        sys.exit(f'{tree} has .jj/.git: run on a copy of the tree, not a checkout')
    src = os.path.join(tree, 'zenjpeg/src')
    planes = os.path.join(src, 'color/planes.rs')
    set_name = os.environ.get('MUTATION_SET', 'colorspace')
    if set_name not in ('colorspace', 'float-icc'):
        sys.exit(f'MUTATION_SET={set_name!r}: expected colorspace or float-icc')
    all_sites = sites(src, FLOAT_ICC_PATTERNS if set_name == 'float-icc' else PATTERNS)
    if sys.argv[3:4] == ['list']:
        for i, s in enumerate(all_sites):
            print(f'{i:02} {s["label"]}: {s["text"]}')
        return
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(os.path.join(out_dir, 'src')):
        shutil.copytree(src, os.path.join(out_dir, 'src'))
    cmd = shlex.split(os.environ.get('MUTATION_CMD_PREFIX', '')) + test_command(set_name)
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end = int(sys.argv[4]) if len(sys.argv) > 4 else len(all_sites)
    planes_orig = open(planes).read()
    results = []
    try:
        open(planes, 'w').write(planes_orig + (HELPERS if set_name == 'colorspace' else ''))
        for i, s in enumerate(all_sites[start:end], start):
            path = os.path.join(src, s['rel'])
            orig = open(path).read()
            lines = orig.split('\n')
            before = lines[s['line']]
            lines[s['line']] = before.replace(s['pat'], s['rep'], 1)
            with open(os.path.join(out_dir, f'{i:02}.diff'), 'w') as f:
                f.write(f"--- zenjpeg/src/{s['rel']}:{s['line'] + 1}\n-{before}\n+{lines[s['line']]}\n")
            try:
                open(path, 'w').write('\n'.join(lines))
                log = os.path.join(out_dir, f'{i:02}.log')
                with open(log, 'w') as f:
                    rc = subprocess.run(cmd, cwd=tree, stdout=f,
                                        stderr=subprocess.STDOUT).returncode
                text = open(log).read()
                r = dict(i=i, site=s['label'], text=s['text'], rc=rc,
                         compile_error='could not compile' in text,
                         failed=sorted(set(re.findall(r'^test (\S+) \.\.\. FAILED', text, re.M))))
                results.append(r)
                print(json.dumps(r), flush=True)
            finally:
                open(path, 'w').write(orig)
    finally:
        open(planes, 'w').write(planes_orig)
    json.dump(results, open(os.path.join(out_dir, f'results_{start}_{end}.json'), 'w'), indent=1)
    missed = [r['site'] for r in results if r['rc'] == 0]
    broken = [r['site'] for r in results if r['compile_error']]
    print(f'{len(results)} sites, {len(missed)} not caught, {len(broken)} did not compile')
    for m in missed + broken:
        print('  ', m)
    sys.exit(1 if missed or broken else 0)


main()
