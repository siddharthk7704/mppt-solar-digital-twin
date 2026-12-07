from __future__ import annotations
import random, json, statistics
from pathlib import Path
from fault_diagnostics_v2 import BaselineCalibratedFaultDetector

def run_monte_carlo(n_trials=300, seed=20261207):
    rng = random.Random(seed)
    fault_types = ["Cin_fault", "L_degradation", "Cout_fault"]
    counts = {f: {"trials":0,"detected":0,"missed":0,"false_alarm_trials":0,
                  "latency_windows":[]} for f in fault_types}
    false_alarm_total = 0
    for trial in range(n_trials):
        healthy = [
            {"vpv":rng.gauss(0.0012,0.000025),
             "il":rng.gauss(0.0320,0.0007),
             "vout":rng.gauss(0.0244,0.00008)}
            for _ in range(500)
        ]
        detector = BaselineCalibratedFaultDetector(persistence_windows=3, clear_windows=5)
        detector.calibrate(healthy)
        # A healthy hold-out segment checks false alarms before injection.
        false_in_trial = False
        for k in range(100):
            row={"vpv":rng.gauss(0.0012,0.000025),
                 "il":rng.gauss(0.0320,0.0007),
                 "vout":rng.gauss(0.0244,0.00008)}
            res=detector.update(row,k*0.001)
            false_in_trial |= bool(res["newly_active"])
        if false_in_trial:
            false_alarm_total += 1
        fault=fault_types[trial % len(fault_types)]
        counts[fault]["trials"] += 1
        # Signature levels are deliberately stated as synthetic residual
        # offsets, not outputs from the converter plant.
        levels={
            "Cin_fault":{"vpv":0.0020,"il":0.0320,"vout":0.0244},
            "L_degradation":{"vpv":0.0012,"il":0.0700,"vout":0.0244},
            "Cout_fault":{"vpv":0.0012,"il":0.0320,"vout":0.0310},
        }[fault]
        detected_at=None
        for k in range(100):
            row={
                "vpv":rng.gauss(levels["vpv"],0.000025),
                "il":rng.gauss(levels["il"],0.0007),
                "vout":rng.gauss(levels["vout"],0.00008),
            }
            res=detector.update(row,0.1+k*0.001)
            if fault in res["newly_active"]:
                detected_at=k+1
                break
        if detected_at is not None:
            counts[fault]["detected"] += 1
            counts[fault]["latency_windows"].append(detected_at)
        else:
            counts[fault]["missed"] += 1
        counts[fault]["false_alarm_trials"] += int(false_in_trial)
    summary={}
    for f,d in counts.items():
        summary[f]={
            "trials":d["trials"],"detected":d["detected"],"missed":d["missed"],
            "detection_rate_percent":100*d["detected"]/max(1,d["trials"]),
            "mean_confirmation_windows":statistics.mean(d["latency_windows"]) if d["latency_windows"] else None,
            "false_alarm_trials":d["false_alarm_trials"]
        }
    return {
        "experiment":"300-trial synthetic residual-detector Monte Carlo (not converter-plant Monte Carlo)",
        "seed":seed,"total_trials":n_trials,"false_alarm_trials":false_alarm_total,
        "per_fault":summary,
        "limitations":"Residual distributions and fault offsets are synthetic test fixtures. These results validate detector logic under the specified separable signatures; they do not establish physical fault-detection accuracy."
    }

if __name__=="__main__":
    print(json.dumps(run_monte_carlo(),indent=2))
