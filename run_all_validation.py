from __future__ import annotations
import os, sys, subprocess, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
ENV = os.environ.copy()
ENV["MPLBACKEND"] = "Agg"

jobs = [
    ("detector_unit_tests", [sys.executable, "test_fault_diagnostics.py"], ROOT/"diagnostics"),
    ("detector_monte_carlo", [sys.executable, "run_monte_carlo.py"], ROOT/"diagnostics"),
    ("mppt_benchmark", [sys.executable, "run_mppt_benchmark.py"], ROOT),
    ("converter_fault_simulation", [sys.executable, "mppt converter.py"], ROOT/"Converter"),
]
summary = {}
for name, command, cwd in jobs:
    p = subprocess.run(command, cwd=str(cwd), env=ENV, capture_output=True, text=True)
    (RESULTS/f"{name}.stdout.txt").write_text(p.stdout)
    (RESULTS/f"{name}.stderr.txt").write_text(p.stderr)
    summary[name] = {"return_code":p.returncode, "passed":p.returncode==0}
    if p.returncode != 0:
        print(f"FAILED: {name}; inspect results/{name}.stderr.txt")
        print(p.stderr[-2000:])
        raise SystemExit(p.returncode)

# Copy the converter outputs, then generate IoT messages from those exact records.
conv = ROOT/"Converter"/"results"
for f in conv.glob("*"):
    if f.is_file():
        (RESULTS/f"converter_{f.name}").write_bytes(f.read_bytes())

telemetry_job = subprocess.run(
    [sys.executable, "telemetry_export.py",
     "--input", str(conv/"converter_diagnostic_timeseries.csv"),
     "--summary", str(conv/"converter_diagnostic_summary.json"),
     "--output", str(RESULTS/"iot_telemetry")],
    cwd=str(ROOT/"iot"), env=ENV, capture_output=True, text=True
)
(RESULTS/"iot_telemetry_export.stdout.txt").write_text(telemetry_job.stdout)
(RESULTS/"iot_telemetry_export.stderr.txt").write_text(telemetry_job.stderr)
summary["iot_telemetry_export"] = {
    "return_code": telemetry_job.returncode,
    "passed": telemetry_job.returncode == 0,
    "source": "actual converter diagnostic time-series CSV",
}
if telemetry_job.returncode != 0:
    print("FAILED: IoT telemetry export")
    print(telemetry_job.stderr[-2000:])
    raise SystemExit(telemetry_job.returncode)

summary["overall"] = "PASS" if all(
    v.get("passed", False) for v in summary.values() if isinstance(v, dict)
) else "FAIL"
(RESULTS/"validation_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
