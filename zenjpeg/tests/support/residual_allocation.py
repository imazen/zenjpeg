#!/usr/bin/env python3
"""Run JPEG reservation witnesses on a Linux x86-64 test binary.

Pass the built residual_streaming executable. For an instrumented binary,
set LLVM_PROFILE_FILE to include %p so each child writes a separate profile.
"""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_executable", type=Path)
    parser.add_argument("--native-parallel", action="store_true",
                        help="also exercise native reservations in a parallel test binary")
    args = parser.parse_args()
    binary = args.test_executable.resolve(strict=True)
    icc = "residual_icc_reservations_are_fallible_before_output"
    restart = "residual_restart_reservation_is_fallible_before_first_row"
    native = "residual_native_decoder_reservations_are_fallible_before_output"
    encoder = "residual_native_encode_workers_report_reservation_and_missing_entropic_symbol"
    cases = (
        # One APP2 chunk: 65,492 payload bytes + 18 framing bytes. The
        # untagged sibling output is 668 bytes with the same encode settings.
        (icc, "icc-markers", 65_510, 1),
        (icc, "icc-output", 66_178, 1),
        # 37 repr-Rust records of 16 bytes on the qualified Linux x86-64 host.
        (restart, "restart-markers", 592, 1),
        (restart, "restart-scratch", 592, 2),
    )
    if args.native_parallel:
        cases += (
            # The fixture encoder has the first eight-row 263-pixel allocation.
            (native, "native-strip", 2_104, 2),
            (native, "native-batch", 2_104, 2),
            # Request-owned scratch has three Vec descriptors in an 80-byte mutex.
            (native, "native-wave-workers", 4_240, 1),
            # The fourth padded luma allocation is the first request-owned worker strip.
            (native, "native-tls", 4_224, 4),
            # Five encoder allocations precede the packed reader’s padded chroma strip.
            ("packed_wave_reserves_scratch_at_construction", "packed-wave-scratch", 4_224, 6),
            # Seventeen tuples of a BitWriter and StreamingEntropyState.
            (encoder, "entropy-workers", 952, 1),
        )
    with TemporaryDirectory(prefix="zenjpeg-reserve-") as scratch:
        interposer = Path(scratch) / "fail_alloc.so"
        source = Path(__file__).with_name("fail_alloc.c")
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-std=c11", "-Wall", "-Wextra", "-Werror",
             str(source), "-o", str(interposer)], check=True,
        )
        for test, locus, size, ordinal in cases:
            command = [str(binary), "--exact", test, "--test-threads=1", "--nocapture"]
            env = os.environ | {
                "LD_PRELOAD": str(interposer),
                "ZENJPEG_RESERVATION_WITNESS": locus,
                "ZENJPEG_FAIL_ALLOC_SIZE": str(size),
                "ZENJPEG_FAIL_ALLOC_ORDINAL": str(ordinal),
            }
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            print(f"{locus} size={size} ordinal={ordinal}", flush=True)
            print(result.stdout, end="", flush=True)
            print(result.stderr, end="", flush=True)
            result.check_returncode()
            if result.stderr.splitlines().count("ZENJPEG_ALLOC_REJECTED") != 1:
                raise RuntimeError(f"{locus} did not produce exactly one injector receipt")


if __name__ == "__main__":
    main()
