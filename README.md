# Revised PV Digital Twin + minimal IoT telemetry project

## What changed

This package preserves the supplied PV/MPPT and converter models and includes:
- `diagnostics/fault_diagnostics_v2.py`: healthy-baseline calibrated residual detector using median/MAD thresholds, two-sided deviations, persistence/clearing logic and simultaneous active fault flags.
- `diagnostics/test_fault_diagnostics.py`: unit tests for healthy operation, individual faults, simultaneous faults and clearing.
- `diagnostics/run_monte_carlo.py`: 300-trial synthetic residual-level software test. **This is not a 300-trial physical converter simulation.**
- `Converter/mppt converter.py`: calibrated fault diagnosis, first post-injection detection timestamps, multi-fault flags and machine-readable CSV/JSON outputs.
- `iot/telemetry_export.py`: a small exporter that reads the actual converter CSV and diagnostic summary, then creates one-second JSON telemetry records and one fault-event record per valid first post-injection detection.
- `run_all_validation.py`: runs detector tests, synthetic detector test, MPPT benchmark, converter simulation and then the converter-driven IoT exporter.

## Minimal IoT design

The IoT layer is read-only and one-way:

`PV/converter simulation -> Digital Twin and local fault diagnosis -> JSON telemetry/event records -> remote monitoring application`

The exporter does not implement MQTT, start a broker, simulate packet loss, model network latency or claim delivery reliability. The JSONL files are message payload examples that could be published by a future MQTT client. The local ACMC, MPPT, fault confirmation and adaptive mitigation do not depend on network availability.

Generated files:
- `results/iot_telemetry/telemetry_messages.jsonl`
- `results/iot_telemetry/fault_event_messages.jsonl`
- `results/iot_telemetry/iot_telemetry_summary.json`

## Run

Install the packages in `requirements-revision.txt`, then from this directory run:

```bash
python run_all_validation.py
```

The runner uses Matplotlib's non-interactive Agg backend for reproducibility.

## Important scope and limitations

1. IoT validation is limited to generation of structured telemetry and fault-event messages from the actual converter simulation output. No live MQTT broker, network stack, packet delivery, latency, radio, TLS or dashboard is implemented.
2. The 300-trial detector test uses synthetic residual distributions and prescribed fault offsets. It validates detector software logic under those assumptions, not physical fault-detection accuracy.
3. Converter diagnostic results are from one deterministic seeded run of the simplified supplied plant model. They are not HIL or hardware results.
4. The MPPT benchmark reports final sampled power divided by the maximum power of the generated P-V curve after 80 iterations. It is not time-integrated energy yield.
5. The PV, converter and fault models omit several real-world effects, including detailed ESR/thermal ageing, sensor drift, correlated measurement noise, parasitics and full HIL timing.

## Reproducibility

- MPPT benchmark: fixed scenario list in `run_mppt_benchmark.py`; the original implementation is imported and called.
- Converter fault simulation: random seed 42, with fault injection times printed and saved in JSON.
- Synthetic detector Monte Carlo: seed 20261207, 300 balanced trials.
- IoT telemetry export: deterministic post-processing of `Converter/results/converter_diagnostic_timeseries.csv` and its matching summary JSON; 1 Hz telemetry interval.
