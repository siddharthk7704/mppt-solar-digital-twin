"""
Minimal IoT telemetry exporter driven by the actual converter simulation output.

This script does not emulate a network or implement MQTT. It converts the
converter's logged measurements and diagnosed fault-state transitions into
compact JSON messages suitable for a future MQTT publisher or dashboard.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Optional
import pandas as pd


FAULT_COLUMNS = {
    "cin": "cin_active",
    "inductor": "inductor_active",
    "cout": "cout_active",
}


def export_telemetry(csv_path: Path, output_dir: Path, telemetry_period_s: float = 1.0, args_summary_path: Optional[Path] = None):
    df = pd.read_csv(csv_path)
    required = {
        "time_ms", "Vpv_V", "IL_A", "Vout_V", "residual_vpv",
        "residual_il", "residual_vout", "Kp_v", "Ki_v", "Kp_i",
        *FAULT_COLUMNS.values(),
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Converter CSV is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Converter diagnostic CSV contains no samples.")

    df = df.sort_values("time_ms").reset_index(drop=True)
    t_s = df["time_ms"].astype(float) / 1000.0

    telemetry = []
    last_t = -telemetry_period_s
    for idx, row in df.iterrows():
        now = float(t_s.iloc[idx])
        if now - last_t + 1e-12 >= telemetry_period_s:
            telemetry.append({
                "timestamp_s": round(now, 6),
                "pv_voltage_V": float(row["Vpv_V"]),
                "inductor_current_A": float(row["IL_A"]),
                "output_voltage_V": float(row["Vout_V"]),
                "fault_status": {
                    "cin": bool(row["cin_active"]),
                    "inductor": bool(row["inductor_active"]),
                    "cout": bool(row["cout_active"]),
                },
            })
            last_t = now

    # Generate one notification per fault, using the converter's recorded
    # first post-injection detection time (not every subsequent flag transition).
    summary_path = Path(args_summary_path) if args_summary_path else csv_path.with_name("converter_diagnostic_summary.json")
    converter_summary = json.loads(summary_path.read_text())
    injection = converter_summary.get("fault_injection_times_s", {})
    detection = converter_summary.get("first_detection_times_s", {})
    events = []
    fault_key_map = {
        "Cin_fault": "cin",
        "L_degradation": "inductor",
        "Cout_fault": "cout",
    }
    for fault_code, fault_name in fault_key_map.items():
        detected_at = detection.get(fault_code)
        injected_at = injection.get(fault_code)
        if detected_at is None or injected_at is None or float(detected_at) < float(injected_at):
            continue
        row_idx = int((t_s - float(detected_at)).abs().argmin())
        row = df.iloc[row_idx]
        events.append({
            "timestamp_s": round(float(detected_at), 6),
            "event": "fault_confirmed",
            "fault": fault_name,
            "fault_injection_time_s": round(float(injected_at), 6),
            "detection_latency_ms": round((float(detected_at) - float(injected_at))*1000, 3),
            "residuals": {
                "vpv": float(row["residual_vpv"]),
                "inductor_current": float(row["residual_il"]),
                "output_voltage": float(row["residual_vout"]),
            },
            "controller_gains": {
                "Kp_v": float(row["Kp_v"]),
                "Ki_v": float(row["Ki_v"]),
                "Kp_i": float(row["Kp_i"]),
            },
        })

    events.sort(key=lambda item: item["timestamp_s"])

    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_dir / "telemetry_messages.jsonl"
    events_path = output_dir / "fault_event_messages.jsonl"
    with telemetry_path.open("w") as f:
        for message in telemetry:
            f.write(json.dumps(message, separators=(",", ":")) + "\n")
    with events_path.open("w") as f:
        for message in events:
            f.write(json.dumps(message, separators=(",", ":")) + "\n")

    summary = {
        "source": str(csv_path.name),
        "method": "post-processing of actual converter simulation output",
        "network_simulated": False,
        "mqtt_broker_used": False,
        "telemetry_period_s": telemetry_period_s,
        "telemetry_messages": len(telemetry),
        "fault_event_messages": len(events),
        "fault_events": events,
        "telemetry_file": telemetry_path.name,
        "event_file": events_path.name,
        "scope": "message generation demonstration only; no network delivery or latency claim",
    }
    (output_dir / "iot_telemetry_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("../Converter/results/converter_diagnostic_timeseries.csv"))
    parser.add_argument("--summary", type=Path, default=None, help="Converter diagnostic summary JSON")
    parser.add_argument("--output", type=Path, default=Path("../results/iot_telemetry"))
    parser.add_argument("--period", type=float, default=1.0)
    args = parser.parse_args()
    result = export_telemetry(args.input, args.output, args.period, args.summary)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
