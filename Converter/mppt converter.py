import matplotlib
# Fix 8: Fallback gracefully if TkAgg isn't available
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import sys
import json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'diagnostics'))

# Fix 5: Ensure reproducible randomized faults
np.random.seed(42)

# ============================================================
# DIGITAL TWIN (Physics-Clamped)
# ============================================================
class DigitalTwin:
    def __init__(self, L, Cin, Cout, Vref):
        # Twin assumes nominal parameters
        self.L = L
        self.Cin = Cin
        self.Cout = Cout
        self.Vref = Vref
        self.IL = 0.0
        self.Vpv = 10.0
        self.Vout = Vref

    def step(self, duty, Ipv, Ts, dt_sw, I_load=0.0): # <-- Add I_load here
        n_steps = max(1, int(Ts / dt_sw))
        dt = Ts / n_steps
        
        for _ in range(n_steps):
            self.IL += ((self.Vpv - (1 - duty) * self.Vout) / self.L) * dt
            self.Vpv += ((Ipv - self.IL) / self.Cin) * dt
            
            # The Twin now knows about the external load draw!
            I_bat_twin = (self.Vout - self.Vref) / 0.1 + I_load
            self.Vout += ((self.IL * (1 - duty) - I_bat_twin) / self.Cout) * dt
            
            self.IL = max(0.0, self.IL)
            self.Vpv = max(0.5, min(self.Vpv, self.Vref - 0.5))
            self.Vout = max(self.Vref * 0.5, min(self.Vout, self.Vref * 1.2))
            
        return self.Vpv, self.IL, self.Vout

# ============================================================
# FAULT DETECTOR (True RMS & Hysteresis)
# ============================================================
class FaultDetector:
    """Adapter around the baseline-calibrated, multi-fault residual detector."""
    def __init__(self, hysteresis_limit=3):
        from fault_diagnostics_v2 import BaselineCalibratedFaultDetector
        self._detector_class = BaselineCalibratedFaultDetector
        self.hysteresis_limit = hysteresis_limit
        self._detector = None
        self.current_fault = "None"
        self.last_newly_active = []
        self.active_faults = []

    def calibrate(self, healthy_windows):
        self._detector = self._detector_class(
            persistence_windows=self.hysteresis_limit,
            clear_windows=5,
            sigma_multiplier=6.0
        )
        return self._detector.calibrate(healthy_windows)

    def update(self, rms_v, rms_i, rms_o, enable=True):
        if not enable or self._detector is None:
            self.last_newly_active = []
            return "None", 0.0, [rms_v, rms_i, rms_o]
        result = self._detector.update(
            {"vpv": rms_v, "il": rms_i, "vout": rms_o},
            timestamp_s=0.0
        )
        self.last_newly_active = result["newly_active"]
        self.active_faults = result["active_faults"]
        if self.active_faults:
            self.current_fault = max(
                self.active_faults,
                key=lambda name: result["severity"].get(name, 0.0)
            )
            severity = result["severity"].get(self.current_fault, 0.0)
        else:
            self.current_fault = "None"
            severity = 0.0
        return self.current_fault, severity, [rms_v, rms_i, rms_o]

# ============================================================
# ADAPTIVE CONTROLLER (Motive-Aligned)
# ============================================================
class AdaptiveController:
    def __init__(self, Kp_v, Ki_v, Kp_i):
        self.Kp_v_nom = Kp_v
        self.Ki_v_nom = Ki_v
        self.Kp_i_nom = Kp_i
        self.Kp_v = Kp_v
        self.Ki_v = Ki_v
        self.Kp_i = Kp_i
        self.alpha_vpv = 1.0
        self.vpv_filt = None

    def filter_vpv(self, Vpv):
        if self.vpv_filt is None:
            self.vpv_filt = Vpv
        self.vpv_filt = self.alpha_vpv * Vpv + (1 - self.alpha_vpv) * self.vpv_filt
        return self.vpv_filt

    def update(self, fault, severity, oscillatory):
        # Fix 4: Always step everything toward nominal first to prevent stale gains
        self.Kp_v += 0.005 * (self.Kp_v_nom - self.Kp_v)
        self.Ki_v += 0.005 * (self.Ki_v_nom - self.Ki_v)
        self.Kp_i += 0.005 * (self.Kp_i_nom - self.Kp_i)
        self.alpha_vpv = 1.0 

        # Then apply the active fault penalty
        if fault == "L_degradation":
            self.Kp_i = self.Kp_i_nom * (1 - 0.3 * severity)
        elif fault == "Cin_fault":
            self.Kp_v = self.Kp_v_nom * (1 - 0.7 * severity)
            self.alpha_vpv = 0.01 
        elif fault == "Cout_fault":
            self.Ki_v = self.Ki_v_nom * (1 - 0.1 * severity)

        # Fix 10: Use the named constant here
        if oscillatory and fault != "Cin_fault":
            self.Ki_v *= 0.95

        return self.Kp_v, self.Ki_v, self.Kp_i

# ============================================================
# LOAD DATA & SIMULATION SETUP
# ============================================================
# Fix 1: Use a relative path so it runs on any machine
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir, 'mppt_vref_profile.csv')
if not os.path.exists(file_path):
    file_path = os.path.join(base_dir, '..', 'mppt_vref_profile.csv')

# Load the CSV exactly as you had it originally
raw = np.loadtxt(file_path, delimiter=',', skiprows=1)
if raw.ndim == 1 or raw.shape[1] == 1:
    vpv_profile = raw.flatten()
    ipv_profile = np.ones_like(vpv_profile)*1.0
else:
    vpv_profile = raw[:,0]
    ipv_profile = raw[:,1]

N_STEPS = len(vpv_profile)
MPPT_STEP_MS = 100.0

# ============================================================
# PARAMETERS
# ============================================================
Vref = 65.0
L_nom = 5e-3
Cin_nom = 470e-6
Cout_nom = 220e-6
fs = 50e3
Ts = 1/fs
dt_sw = Ts/20
R_bat = 0.1 

Kp_v = 0.8
Ki_v = 25.0
Kp_i = 0.15
D_min, D_max = 0.05, 0.9
I_max = 8.0

# Fix 10: Extract magic numbers to named constants
LOAD_SPIKE_CURRENT = 15.0
LOAD_SPIKE_DURATION = 0.5
OSCILLATION_THRESHOLD = 0.3

t_end = N_STEPS * MPPT_STEP_MS / 1000
n_cycles = int(round(t_end / Ts))
mppt_times = np.linspace(0, t_end, N_STEPS)
sim_times = np.arange(n_cycles) * Ts
vpvref_exp = np.interp(sim_times, mppt_times, vpv_profile)
ipvref_exp = np.interp(sim_times, mppt_times, ipv_profile)

# Plant initial states
IL = 0.0
Vpv = vpv_profile[0]
Vc_out = Vref
intg_v = 0.0

twin = DigitalTwin(L_nom, Cin_nom, Cout_nom, Vref)
detector = FaultDetector(hysteresis_limit=3)
controller = AdaptiveController(Kp_v, Ki_v, Kp_i)

FAULT_MAP = {"None": 0, "L_degradation": 1, "Cin_fault": 2, "Cout_fault": 3}
ds = 50  # Downsample factor: Logs and detects faults every 1 ms
n_ds = n_cycles // ds

# Fix 9: Prevent silent crashes if the CSV is too short
assert n_ds > 0, "Simulation is too short for the chosen downsample factor (ds)."

t_log = np.zeros(n_ds)
Vpv_log, Vout_log, IL_log = np.zeros(n_ds), np.zeros(n_ds), np.zeros(n_ds)
res_v, res_i, res_o = np.zeros(n_ds), np.zeros(n_ds), np.zeros(n_ds)
fault_log = np.zeros(n_ds)
active_fault_log = np.zeros((n_ds, 3), dtype=int)
kpv_log, kiv_log, kpi_log = np.zeros(n_ds), np.zeros(n_ds), np.zeros(n_ds)

# Blindfold detector during initial 1500ms startup transient
fault_enable_cycle = int(1.5 / Ts)
# ============================================================
# RANDOMIZED SCENARIO GENERATOR
# ============================================================
# Generate random start times safely AFTER the 3.0s baseline print
t_cin_fault = np.random.uniform(3.5, 7.0)
t_l_fault = np.random.uniform(3.5, 7.0)
t_cout_fault = np.random.uniform(3.5, 7.0)
t_load_spike = np.random.uniform(3.5, 6.5)

print("\n" + "="*55)
print(" RANDOMIZED FAULT SCENARIO GENERATED")
print("="*55)
print(f" Cin Degradation (50%)  : {t_cin_fault:.2f} s")
print(f" L Degradation (30%)    : {t_l_fault:.2f} s")
print(f" Cout Degradation (40%) : {t_cout_fault:.2f} s")
print(f" 15A Load Spike         : {t_load_spike:.2f} s to {t_load_spike + 0.5:.2f} s")
print("="*55 + "\n")
# ============================================================
# FAULT LATENCY TRACKERS
# ============================================================
injection_times = {
    "Cin_fault": t_cin_fault,
    "L_degradation": t_l_fault,
    "Cout_fault": t_cout_fault
}

# We will fill these in as the simulation runs
first_detection_times = {
    "Cin_fault": None, 
    "L_degradation": None, 
    "Cout_fault": None
}
# ============================================================
# MAIN SIMULATION LOOP
# ============================================================
sum_sq_v, sum_sq_i, sum_sq_o = 0.0, 0.0, 0.0
healthy_baseline_windows = []
detector_calibrated = False
for k in range(1, n_cycles):
    t_sec = k * Ts
        
    # --- RANDOMIZED FAULT INJECTION ---
    Cin_plant = Cin_nom * 0.5 if t_sec > t_cin_fault else Cin_nom
    L_plant = L_nom * 0.7 if t_sec > t_l_fault else L_nom
    Cout_plant = Cout_nom * 0.6 if t_sec > t_cout_fault else Cout_nom
    I_load = 15.0 if (t_sec > t_load_spike and t_sec < t_load_spike + 0.5) else 0.0

    # --- ACMC CONTROL LOOP ---
    Vpvref = vpvref_exp[k]
    Ipv = ipvref_exp[k]


    Vpv_used = controller.filter_vpv(Vpv)
    err_v = Vpv_used - Vpvref
    
    intg_v = np.clip(intg_v + err_v * Ts, -I_max/controller.Ki_v_nom, I_max/controller.Ki_v_nom)
    IL_target = np.clip(Ipv + controller.Kp_v*err_v + controller.Ki_v*intg_v, 0, I_max)

    err_i = IL_target - IL
    
    # Feed-forward Term (crucial for Vin sag / Shading handling)
    D_ff = np.clip(1.0 - Vpv / max(Vc_out, 1.0), D_min, D_max) 
    d = np.clip(D_ff + controller.Kp_i * err_i, D_min, D_max)

# --- PLANT SIMULATION ---
    t_on, t_off = d*Ts, (1-d)*Ts
    non, nof = max(1, int(t_on/dt_sw)), max(1, int(t_off/dt_sw))
    dto, dtf = t_on/non, t_off/nof
    IL_sum, Vpv_sum, Vcout_sum = 0.0, 0.0, 0.0

    for _ in range(non):
        IL = max(0.0, IL + (Vpv / L_plant) * dto)
        Vpv = Vpv + ((Ipv - IL) / Cin_plant) * dto
        
        # ADD I_load HERE:
        I_bat = (Vc_out - Vref) / R_bat + I_load
        
        Vc_out = Vc_out + (-I_bat / Cout_plant) * dto
        IL_sum += IL; Vpv_sum += Vpv; Vcout_sum += Vc_out

    for _ in range(nof):
        IL = max(0.0, IL + ((Vpv - Vc_out) / L_plant) * dtf)
        Vpv = Vpv + ((Ipv - IL) / Cin_plant) * dtf
        
        # ADD I_load HERE:
        I_bat = (Vc_out - Vref) / R_bat + I_load
        
        Vc_out = Vc_out + ((IL - I_bat) / Cout_plant) * dtf
        IL_sum += IL; Vpv_sum += Vpv; Vcout_sum += Vc_out

    IL_avg = IL_sum / (non + nof)
    Vpv_avg = Vpv_sum / (non + nof)
    Vcout_avg = Vcout_sum / (non + nof)

    Vpv = max(0.5, min(Vpv, Vref - 0.5))
    Vc_out = max(Vref*0.5, min(Vc_out, Vref*1.2))

# --- DIGITAL TWIN ---
    # Pass I_load so the twin's Vout mathematically sags alongside the physical plant
    Vpv_hat, IL_hat, Vout_hat = twin.step(d, Ipv, Ts, dt_sw, I_load)

    # Calculate instantaneous residuals
    r_vpv = Vpv - Vpv_hat
    r_il = IL - IL_hat
    r_vout = Vc_out - Vout_hat

    # Accumulate squared errors for True RMS
    sum_sq_v += r_vpv**2
    sum_sq_i += r_il**2
    sum_sq_o += r_vout**2

    # --- DOWNSAMPLED DETECTION & LOGGING (1 kHz) ---
    if k % ds == 0:
        # Calculate precise True RMS over the last 1ms interval
        # Fix 6: Guard against division by zero
        safe_ds = max(ds, 1)
        rms_v = np.sqrt(sum_sq_v / safe_ds)
        rms_i = np.sqrt(sum_sq_i / safe_ds)
        rms_o = np.sqrt(sum_sq_o / safe_ds)

        # --- NEW: THE CALIBRATION PRINT ---
        # Prints the exact baseline ripple at exactly 3.0 seconds (healthy state)
        if abs(t_sec - 3.0) < 0.001:
            print(f"--- HEALTHY BASELINE @ 3.0s --- \nVpv RMS: {rms_v:.6f} | IL RMS: {rms_i:.6f} | Vout RMS: {rms_o:.6f}\n")

            # Prints the ripple after Cout has degraded by 40%
        if abs(t_sec - 7.5) < 0.001:
            print(f"--- DEGRADED Cout @ 7.5s --- \nVout RMS: {rms_o:.6f}\n")
        
        # Reset accumulators for the next 1ms window
        sum_sq_v, sum_sq_i, sum_sq_o = 0.0, 0.0, 0.0

        # Calibrate using a healthy interval before any randomized fault injection.
        if (2.0 <= t_sec < 3.0) and not detector_calibrated:
            healthy_baseline_windows.append({
                "vpv": rms_v, "il": rms_i, "vout": rms_o
            })
        if (t_sec >= 3.0) and not detector_calibrated:
            thresholds = detector.calibrate(healthy_baseline_windows)
            print("Calibrated residual thresholds (absolute deviation from healthy median):")
            for name, item in thresholds.items():
                print(f"  {name}: baseline={item.baseline_median:.8g}, "
                      f"robust_sigma={item.robust_sigma:.8g}, "
                      f"threshold={item.threshold:.8g}")
            detector_calibrated = True

        fault, severity, rms = detector.update(
            rms_v, rms_i, rms_o, enable=detector_calibrated
        )
        oscillatory = (rms[0] > OSCILLATION_THRESHOLD)
        controller.update(fault, severity, oscillatory)

        # Record each newly confirmed fault only after its injection timestamp.
        for newly_detected in detector.last_newly_active:
            if (newly_detected in first_detection_times and
                    first_detection_times[newly_detected] is None and
                    t_sec >= injection_times[newly_detected]):
                first_detection_times[newly_detected] = t_sec
        idx = k // ds
        if idx < n_ds:
            t_log[idx] = t_sec * 1000
            Vpv_log[idx] = Vpv
            Vout_log[idx] = Vc_out
            IL_log[idx] = IL
            res_v[idx] = r_vpv
            res_i[idx] = r_il
            res_o[idx] = r_vout
            fault_log[idx] = FAULT_MAP.get(fault, 0)
            active_fault_log[idx, 0] = int("Cin_fault" in detector.active_faults)
            active_fault_log[idx, 1] = int("L_degradation" in detector.active_faults)
            active_fault_log[idx, 2] = int("Cout_fault" in detector.active_faults)
            kpv_log[idx] = controller.Kp_v
            kiv_log[idx] = controller.Ki_v
            kpi_log[idx] = controller.Kp_i

# ============================================================
# BENCHMARK REPORT
# ============================================================
print("\n" + "="*55)
print(" ADAPTIVE CONTROLLER BENCHMARK REPORT")
print("="*55)
print(f"{'Parameter':<12} | {'Nominal Value':<13} | {'Final Value':<11} | {'Change (%)':<10}")
print("-" * 55)
def calc_change(nom, fin):
    if nom == 0: return "0.0%"
    return f"{((fin - nom) / nom) * 100:>+8.1f}%"
print(f"{'Kp_v':<12} | {controller.Kp_v_nom:<13.4f} | {controller.Kp_v:<11.4f} | {calc_change(controller.Kp_v_nom, controller.Kp_v):<10}")
print(f"{'Ki_v':<12} | {controller.Ki_v_nom:<13.4f} | {controller.Ki_v:<11.4f} | {calc_change(controller.Ki_v_nom, controller.Ki_v):<10}")
print(f"{'Kp_i':<12} | {controller.Kp_i_nom:<13.4f} | {controller.Kp_i:<11.4f} | {calc_change(controller.Kp_i_nom, controller.Kp_i):<10}")
print("-" * 55)

unique, counts = np.unique(fault_log, return_counts=True)
fault_counts = dict(zip(unique, counts))
total_logged = len(fault_log)
print(f"Fault State Distribution (Logged Steps):")
for fault_name, fault_idx in FAULT_MAP.items():
    count = fault_counts.get(fault_idx, 0)
    percentage = (count / total_logged) * 100
    print(f"  - {fault_name:<15}: {count:<5} steps ({percentage:.1f}%)")
print("=" * 55 + "\n")

# ============================================================
# FAULT DETECTION LATENCY REPORT
# ============================================================
print("\n" + "="*55)
print(" FAULT DETECTION LATENCY REPORT")
print("="*55)
for f_name, t_inj in injection_times.items():
    t_det = first_detection_times.get(f_name)
    
    if t_det is not None:
        latency_ms = (t_det - t_inj) * 1000
        print(f" {f_name:<15}: Detected in {latency_ms:.1f} ms")
    else:
        # If a fault was injected too late to trigger before the simulation ended, 
        # or if it was perfectly masked by the stiff bus.
        print(f" {f_name:<15}: Not detected (or masked)")
print("="*55 + "\n")
# ============================================================
# MACHINE-READABLE VALIDATION OUTPUTS
# ============================================================
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)
np.savetxt(
    os.path.join(results_dir, "converter_diagnostic_timeseries.csv"),
    np.column_stack((t_log, Vpv_log, IL_log, Vout_log, res_v, res_i, res_o,
                     fault_log, active_fault_log, kpv_log, kiv_log, kpi_log)),
    delimiter=",",
    header=("time_ms,Vpv_V,IL_A,Vout_V,residual_vpv,residual_il,residual_vout,"
            "selected_fault_code,cin_active,inductor_active,cout_active,"
            "Kp_v,Ki_v,Kp_i"),
    comments=""
)
summary = {
    "seed": 42,
    "fault_injection_times_s": injection_times,
    "first_detection_times_s": first_detection_times,
    "detection_latency_ms": {
        name: ((first_detection_times[name]-injection_times[name])*1000
               if first_detection_times[name] is not None else None)
        for name in injection_times
    },
    "healthy_calibration_window_s": [2.0, 3.0],
    "healthy_calibration_windows": len(healthy_baseline_windows),
    "persistence_windows": 3,
    "diagnostic_window_ms": 1.0,
    "final_controller_gains": {
        "Kp_v": float(controller.Kp_v),
        "Ki_v": float(controller.Ki_v),
        "Kp_i": float(controller.Kp_i)
    },
    "active_faults_at_end": list(detector.active_faults),
    "scope": "one seeded simplified converter simulation; not field validation"
}
with open(os.path.join(results_dir, "converter_diagnostic_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# ============================================================
# PLOT
# ============================================================
fig = plt.figure(figsize=(14, 12))
gs = gridspec.GridSpec(4, 1, height_ratios=[1.5, 1, 1, 0.8]) 

ax1 = fig.add_subplot(gs[0])
ax1.plot(t_log, Vpv_log, label="Vpv", alpha=0.8)
ax1.plot(t_log, Vout_log, label="Vout", alpha=0.8)
# Fix 3: Dynamically plot actual randomized injection times
colors = {"Cin_fault": "red", "L_degradation": "orange", "Cout_fault": "purple"}
for f_name, t_inj in injection_times.items():
    ax1.axvline(t_inj * 1000, color=colors.get(f_name, 'black'), linestyle=':', alpha=0.7, label=f'{f_name} Inj.')
    
ax1.legend()
ax1.set_title("System Voltages")
ax1.set_ylabel("Voltage (V)")
ax1.grid(True, linestyle='--', alpha=0.6)

ax2 = fig.add_subplot(gs[1], sharex=ax1)
ax2.plot(t_log, res_v, label="r_Vpv")
ax2.plot(t_log, res_i, label="r_IL")
ax2.plot(t_log, res_o, label="r_Vout")
ax2.legend()
ax2.set_title("Digital Twin Residuals (Averaged)")
ax2.set_ylabel("Error")
ax2.grid(True, linestyle='--', alpha=0.6)

ax3 = fig.add_subplot(gs[2], sharex=ax1)
ax3.plot(t_log, kpv_log / controller.Kp_v_nom, label="Normalized Kp_v")
ax3.plot(t_log, kiv_log / controller.Ki_v_nom, label="Normalized Ki_v")
ax3.plot(t_log, kpi_log / controller.Kp_i_nom, label="Normalized Kp_i")
ax3.axhline(1.0, color='gray', linestyle='--', label="Nominal Gain")
ax3.legend()
ax3.set_title("Normalized Adaptive Gains")
ax3.set_ylabel("Gain Scale (1.0 = Nom)")
ax3.grid(True, linestyle='--', alpha=0.6)

ax4 = fig.add_subplot(gs[3], sharex=ax1)
ax4.plot(t_log, fault_log, color='red', drawstyle='steps-post')
ax4.set_yticks([0, 1, 2, 3])
ax4.set_yticklabels(["None", "L_deg", "Cin_fault", "Cout_fault"])
ax4.set_title("Detected Faults")
ax4.set_xlabel("Time (ms)")
ax4.set_ylabel("Fault State")
ax4.grid(True, axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()