# Train and evaluate all four experiments in order (E4 starts from E3's checkpoint), then build the comparison.
# Run from the repository root with the venv's python:  .\run_all.ps1
$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"

foreach ($experiment in "E1", "E2", "E3", "E4") {
    # -u = unbuffered, so per-epoch lines reach a log file immediately instead of in large chunks
    & $python -u -m src.train --experiment $experiment
    if ($LASTEXITCODE -ne 0) { throw "training $experiment failed" }
    & $python -u -m src.evaluate --experiment $experiment
    if ($LASTEXITCODE -ne 0) { throw "evaluating $experiment failed" }
}
# Re-time all models back to back so their latencies are comparable (evaluate-time timings are noisier).
& $python -u -m src.benchmark
if ($LASTEXITCODE -ne 0) { throw "benchmark failed" }
& $python -m src.compare
