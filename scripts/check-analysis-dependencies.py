#!/usr/bin/env python3
"""Reject deferred analysis crates in zenjpeg's normal/build dependency graph.

`zenpredict`, `zenpicker`, and `zensim` remain excluded under every feature set.
`zenanalyze` and `zenanalyze-api` are allowed only when the opt-in
`smart-restoration` feature is explicitly enabled, and must stay unreachable from
default features and `fast-restoration`.
"""

import json
import subprocess


def reachable_normal_build_deps(feature_args):
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--locked", *feature_args, "--format-version", "1",
    ], text=True))
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    root = next(
        p["id"]
        for p in metadata["packages"]
        if p["name"] == "zenjpeg" and p["id"] in metadata["workspace_members"]
    )
    pending = [root]
    visited = set()
    names = {}
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        names[packages[current]["name"]] = current
        for dep in nodes[current]["deps"]:
            if any(kind["kind"] in (None, "build") for kind in dep["dep_kinds"]):
                pending.append(dep["pkg"])
    return names


# 1. Deferred crates stay excluded even with --all-features.
always_forbidden = {"zenpredict", "zenpicker", "zensim"}
all_deps = reachable_normal_build_deps(["--all-features"])
for name in sorted(always_forbidden):
    if name in all_deps:
        raise SystemExit(f"Deferred release dependency is reachable (--all-features): {all_deps[name]}")

# 2. Default features + fast-restoration + all non-smart features must exclude
#    zenanalyze and zenanalyze-api as well.
non_smart_forbidden = always_forbidden | {"zenanalyze", "zenanalyze-api"}
non_smart_features = (
    "fast-restoration,parallel,ultrahdr,zencodec,controlled-decode,"
    "inventory,extended-metadata,metadata-rewrite,layout,recompress"
)
for label, args in [
    ("default", []),
    ("fast-restoration + all non-smart user features", ["--features", non_smart_features]),
]:
    deps = reachable_normal_build_deps(args)
    for name in sorted(non_smart_forbidden):
        if name in deps:
            raise SystemExit(
                f"Analysis dependency is reachable under {label}: {deps[name]}"
            )

print(
    "zenjpeg dependency graph verified: deferred crates excluded everywhere; "
    "zenanalyze/zenanalyze-api excluded from default and fast-restoration"
)
