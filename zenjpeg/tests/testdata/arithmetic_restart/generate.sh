#!/usr/bin/env bash
# Regenerates the arithmetic restart fixtures used by tests/arithmetic_restart.rs.
# Tools: libjpeg-turbo 3.2.1 cjpeg/jpegtran (built from the 3.2.1 release
# tarball), ImageMagick 7 for the noise sources. The committed .jpg files are
# the artifacts; regenerated noise may differ across ImageMagick versions.
#
#   <name>.arith.jpg  cjpeg -arithmetic -restart <N> [-progressive] [-sample HxV|-grayscale]
#   <name>.huff.jpg   jpegtran -copy none -optimize <name>.arith.jpg
#
# jpegtran copies DCT coefficients losslessly, so the Huffman file is an
# independent (libjpeg-turbo) reading of the arithmetic file's coefficients.
set -euo pipefail
B=${LJT_BIN:?set LJT_BIN to a libjpeg-turbo 3.2.1 bin dir}
out=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for sz in 16x16 37x29 64x48 200x9; do
  magick -size $sz xc:gray50 -seed 7 +noise Random -blur 0x0.6 \
    \( -size $sz xc: -seed 3 +noise Random -scale 12% -scale ${sz}! \) \
    -compose blend -define compose:args=50 -composite -depth 8 "$tmp/src_$sz.ppm"
done
gen() { # name size quality restart mode sampling
  local name=$1 sz=$2 q=$3 rst=$4 mode=$5 samp=$6 args
  args=(-quality "$q" -arithmetic -restart "$rst")
  [ "$samp" = gray ] && args+=(-grayscale) || args+=(-sample "$samp")
  [ "$mode" = prog ] && args+=(-progressive)
  "$B/cjpeg" "${args[@]}" -outfile "$out/$name.arith.jpg" "$tmp/src_$sz.ppm"
  "$B/jpegtran" -copy none -optimize -outfile "$out/$name.huff.jpg" "$out/$name.arith.jpg"
}
gen 37x29_2x2_r1B_seq_q95   37x29 95 1B seq  2x2
gen 37x29_2x2_r3B_prog_q95  37x29 95 3B prog 2x2
gen 37x29_gray_r7B_prog_q50 37x29 50 7B prog gray
gen 37x29_4x1_r1_seq_q95    37x29 95 1  seq  4x1
gen 64x48_1x1_r2B_prog_q95  64x48 95 2B prog 1x1
gen 64x48_1x2_r3B_seq_q50   64x48 50 3B seq  1x2
gen 16x16_2x2_r1B_seq_q95   16x16 95 1B seq  2x2
gen 200x9_2x2_r1_prog_q95   200x9 95 1  prog 2x2
