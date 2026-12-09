# Sequential HTTP study artifacts

Study date: 2026-12-05. Summary tables are checked into `benchmarks/seq_http_streaming_2026-12-05.md`; the full raw benchmark archive (`seq-http-stream-2026-12-05`) is retained offline outside this public repository and contains:

- `full-matrix.md`: all 432 cells and every requested scalar metric.
- `cells.csv`, `cells.json`: aggregate cell metrics, hashes, min/max/median timing and worker evidence.
- `matrix/*.jsonl`: all 3,024 response-stream records; `*.meta.json` and `*.log`: per-cell binary/RSS/command evidence.
- `matrix-manifest.json`, `runtime-source.json`, `source-provenance.json`, `dependency-ids.json`: input/codec/metric/compiler provenance.
- `artifacts/<sha256>.jpg`: preserved encoded inputs, calibrations and outputs; `djpeg-validation.json`: 23/23 unique JPEG checks.
- `bin/`: preserved measured and qualified executables; `final-smoke.jsonl` and `final-smoke-manifest.json`: 18-case final qualification.
- `heap-native-t{1,6}-final.{zst,txt,stacks,histogram}`, `native-symbols.txt`, `perf-stat.txt`: allocation/symbol profiling.
- `matrix.before-fair-yield/` and associated manifest/progress: preserved first attempt, excluded from final tables.

Measured executable SHA256:
`1e4bdd913e6b51e0c7f997e6c07c115624b87d927be2d829cc3586729cf0beb3`.
Prepared RGB SHA256s are in the manifest. Metric maps are absent; only scalar
scores and reproducible encoded candidates are stored.
