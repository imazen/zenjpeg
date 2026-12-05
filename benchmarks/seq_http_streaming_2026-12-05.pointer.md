# Sequential HTTP study artifacts

Verified host: **i270**, 2026-12-05. Canonical local directory:

`/mnt/v/output/zenjpeg/seq-http-stream-2026-12-05`

- `full-matrix.md`: all 432 cells and every requested scalar metric.
- `cells.csv`, `cells.json`: aggregate cell metrics, hashes, min/max/median timing and worker evidence.
- `matrix/*.jsonl`: all 3,024 response-stream records; `*.meta.json` and `*.log`: per-cell binary/RSS/command evidence.
- `matrix-manifest.json`, `runtime-source.json`, `source-provenance.json`, `dependency-ids.json`: input/codec/metric/compiler provenance.
- `artifacts/<sha256>.jpg`: preserved encoded inputs, calibrations and outputs; `djpeg-validation.json`: 23/23 unique JPEG checks.
- `bin/`: preserved measured and qualified executables; `final-smoke.jsonl` and `final-smoke-manifest.json`: 18-case final qualification.
- `heap-native-t{1,6}-final.{zst,txt,stacks,histogram}`, `native-symbols.txt`, `perf-stat.txt`: allocation/symbol profiling and perf permission denial.
- `matrix.before-fair-yield/` and associated manifest/progress: preserved first attempt, excluded from final tables.

Measured executable SHA256:
`1e4bdd913e6b51e0c7f997e6c07c115624b87d927be2d829cc3586729cf0beb3`.
Prepared RGB SHA256s are in the manifest. Metric maps are absent; only scalar
scores and reproducible encoded candidates are stored. These are retained
benchmark results, not an expiring experiment directory. Files are local to
i270; no tower/R2 copy or public image upload is claimed.
