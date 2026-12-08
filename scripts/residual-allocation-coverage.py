#!/usr/bin/env python3
"""Run and verify the residual allocator witnesses in the coverage job."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def sha256(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def run(integration_log, receipt):
    matches = re.findall(
        r"^\s*Running tests/residual_streaming\.rs \(([^\n]+)\)$",
        integration_log.read_text(),
        re.MULTILINE,
    )
    if len(matches) != 1:
        raise ValueError("Expected exactly one residual_streaming integration executable")
    binary = Path(matches[0]).resolve(strict=True)
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version=1"], text=True
    ))
    target = Path(os.environ.get(
        "CARGO_LLVM_COV_TARGET_DIR", Path(metadata["target_directory"]) / "llvm-cov-target"
    )).resolve(strict=True)
    if not binary.is_relative_to(target):
        raise ValueError(f"Residual executable is outside the instrumented target: {binary}")

    env = os.environ | {"CARGO_TARGET_DIR": str(target)}
    settings = subprocess.check_output(
        ["cargo", "llvm-cov", "show-env", "--sh", "--branch"], env=env, text=True
    )
    profile_file = None
    for line in settings.splitlines():
        words = shlex.split(line)
        if words and words[0] == "export" and words[1].startswith("LLVM_PROFILE_FILE="):
            profile_file = Path(words[1].partition("=")[2])
    if profile_file is None or profile_file.parent.resolve() != target:
        raise ValueError("Could not determine the workspace coverage profile directory")
    prefix, has_pid, _ = profile_file.name.partition("%p")
    if not has_pid or not prefix.endswith("-"):
        raise ValueError(f"Unexpected coverage profile naming: {profile_file}")
    pattern = f"{prefix}residual-alloc-*"
    if list(target.glob(f"{pattern}.profraw")):
        raise ValueError("Residual allocation profiles already exist in the coverage target")
    env["LLVM_PROFILE_FILE"] = str(target / f"{prefix}residual-alloc-%p-%m.profraw")

    llvm_host = next(
        line.removeprefix("host: ")
        for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
        if line.startswith("host: ")
    )
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    profdata = sysroot / "lib" / "rustlib" / llvm_host / "bin" / "llvm-profdata"
    notes = subprocess.check_output(["readelf", "-n", binary], text=True)
    binary_ids = re.findall(r"Build ID: ([0-9a-f]+)", notes)
    if len(binary_ids) != 1:
        raise ValueError(f"Expected one ELF build ID for {binary}")
    binary_hash = sha256(binary)
    subprocess.run(
        [sys.executable, "zenjpeg/tests/support/residual_allocation.py", binary, "--native-parallel"],
        env=env,
        check=True,
    )
    profiles = sorted(target.glob(f"{pattern}.profraw"))
    if len(profiles) != 9 or sha256(binary) != binary_hash:
        raise ValueError("Expected nine residual profiles and the original integration ELF")
    for profile in profiles:
        details = subprocess.check_output([profdata, "show", "--binary-ids", profile], text=True)
        if details.partition("Binary IDs:")[2].split() != binary_ids:
            raise ValueError(f"Residual profile does not match the integration ELF: {profile}")
    receipt.write_text(json.dumps({
        "binary": str(binary),
        "binary_sha256": binary_hash,
        "build_id": binary_ids[0],
        "profile_list": str(target / f"{prefix}profraw-list"),
        "profiles": {str(profile): sha256(profile) for profile in profiles},
    }, indent=2) + "\n")


def logged_command(log, tool, action):
    commands = []
    for line_number, line in enumerate(log.splitlines()):
        message = line.strip()
        if message.startswith("Running `") and message.endswith("`"):
            args = shlex.split(message[len("Running `"):-1])
            if len(args) >= 2 and Path(args[0]).name == tool and args[1] == action:
                commands.append((line_number, args[2:]))
    if len(commands) != 1:
        raise ValueError(f"Expected exactly one logged {tool} {action} command")
    return commands[0]


def option_path(args, *names):
    values = []
    for index, arg in enumerate(args):
        option, equals, value = arg.partition("=")
        if option.startswith("-") and option.lstrip("-") in names:
            if not equals:
                value = args[index + 1] if index + 1 < len(args) else ""
            if not value or value.startswith("-"):
                raise ValueError(f"Missing path for {option}")
            values.append(value)
    if len(values) != 1:
        raise ValueError(f"Expected exactly one path for {' or '.join(names)}")
    return Path(values[0]).resolve(strict=True)


def verify(receipt, export_log):
    proof = json.loads(receipt.read_text())
    binary = Path(proof["binary"])
    if sha256(binary) != proof["binary_sha256"]:
        raise ValueError(f"The residual integration ELF changed before export: {binary}")
    log = export_log.read_text()
    merge_line, merge_args = logged_command(log, "llvm-profdata", "merge")
    export_line, export_args = logged_command(log, "llvm-cov", "export")
    if merge_line >= export_line:
        raise ValueError("The LLVM coverage export must follow the logged profile merge")
    profile_list = Path(proof["profile_list"]).resolve(strict=True)
    if option_path(merge_args, "f", "input-files") != profile_list:
        raise ValueError("The LLVM profile merge used a different raw profile list")
    if option_path(merge_args, "o", "output") != option_path(export_args, "instr-profile"):
        raise ValueError("The LLVM coverage export used a different merged profile")
    merged = set(profile_list.read_text().splitlines())
    if len(proof["profiles"]) != 9 or any(
        name not in merged or sha256(Path(name)) != digest
        for name, digest in proof["profiles"].items()
    ):
        raise ValueError("The coverage merge omitted or changed a residual allocation profile")
    if not any(
        arg == "-object" and Path(obj).resolve() == binary
        for arg, obj in zip(export_args, export_args[1:])
    ):
        raise ValueError(f"The coverage export omitted the residual integration ELF: {binary}")
    print(f"Verified all nine residual allocation profiles against ELF {proof['build_id']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_args = subcommands.add_parser("run")
    run_args.add_argument("integration_log", type=Path)
    run_args.add_argument("receipt", type=Path)
    verify_args = subcommands.add_parser("verify")
    verify_args.add_argument("receipt", type=Path)
    verify_args.add_argument("export_log", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.integration_log, args.receipt)
    else:
        verify(args.receipt, args.export_log)
