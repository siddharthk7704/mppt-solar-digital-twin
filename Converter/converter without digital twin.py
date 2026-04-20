"""
Boost Converter — ACMC with MPPT CSV Profile
=============================================
Controller: Average Current Mode Control (cascaded loops)
  Outer loop: Vpv error → IL_target
  Inner loop: IL error  → duty cycle (with feed-forward)

Source model: panel represented as current source (Ipv) in parallel
with input capacitor Cin. Vpv dynamics: C*dVpv/dt = Ipv - IL

Vbus = 65V stiff DC link (battery or inverter DC bus).

Improvements over original:
  - Ipv derived from PV single-diode model (CSV only has Vpvref)
  - Smooth reference interpolation used in simulation (not orphaned)
  - intg_v clamped to meaningful current limits
  - Full power flow: P_pv, P_out, Iout, efficiency
  - Vbus panel added
  - Settling time, ripple, convergence metrics
  - Fixed outer loop gain sign convention
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
# 1. LOAD MPPT PROFILE
# ============================================================

USE_CONVERTER_TWIN = False # Set to False to disable feed-forward and test blind PI control

raw = np.loadtxt('mppt_vref_profile.csv', delimiter=',', skiprows=1)

# Handle both 1-column (Vpv only) and 2-column (Vpv + Ipv) CSV
if raw.ndim == 1 or (raw.ndim == 2 and raw.shape[1] == 1):
    vpv_profile = raw.flatten()
    has_ipv = False
else:
    vpv_profile = raw[:, 0]
    ipv_csv     = raw[:, 1]
    has_ipv = True

N_STEPS      = len(vpv_profile)
MPPT_STEP_MS = 100.0

print("=" * 56)
print("  BOOST — ACMC WITH MPPT CSV PROFILE")
print("=" * 56)
print(f"  MPPT steps  : {N_STEPS}")
print(f"  Vpv start   : {vpv_profile[0]:.2f}V")
print(f"  Vpv final   : {vpv_profile[-1]:.2f}V")
print(f"  Ipv source  : {'CSV column' if has_ipv else 'derived from PV model'}")

# ============================================================
# 2. PV PANEL MODEL — derive Ipv at each Vpvref
# ============================================================
I_SC_REF  = 1.45
V_OC_REF  = 14.4
N_CELLS   = 36
G_REF     = 1000.0
K_B       = 1.380649e-23
Q_E       = 1.602176e-19
T_K       = 273.15 + 25.0
n_pv      = 1.25
Rs_pv     = 0.25
Rsh_pv    = 350.0
V_BYPASS  = 0.5
Vt_mod    = N_CELLS * n_pv * (K_B * T_K) / Q_E
Io_pv     = (I_SC_REF - V_OC_REF/Rsh_pv) * np.exp(-V_OC_REF/Vt_mod)
G_LIST    = [1000] * 8

# Build I-V lookup table (2 strings parallel, 4 modules series each)
print("Building I-V table...", end=" ", flush=True)
N_PTS   = 500
i_sweep = np.linspace(0, 2.2, N_PTS)

def solve_module_v(I, G):
    I_ph = I_SC_REF * (G / G_REF)
    v = -1.0 if I > I_ph else 12.0
    for _ in range(3):
        et = np.exp((v + I*Rs_pv) / Vt_mod)
        f  = I_ph - Io_pv*(et-1) - (v+I*Rs_pv)/Rsh_pv - I
        df = -(Io_pv/Vt_mod)*et - 1.0/Rsh_pv
        v -= f/df
    return max(v, -V_BYPASS)

def string_v(G_sub):
    return np.array([sum(solve_module_v(I, G) for G in G_sub) - 0.1
                     for I in i_sweep])

v_s1 = string_v(G_LIST[0:4])
v_s2 = string_v(G_LIST[4:8])
v_lut = np.linspace(0, 60, N_PTS)

def interp_i(vc):
    valid = vc > -2
    if valid.sum() < 2: return np.zeros(N_PTS)
    return np.interp(v_lut, vc[valid][::-1], i_sweep[valid][::-1],
                     left=0.0, right=0.0)

i_lut = interp_i(v_s1) + interp_i(v_s2)
p_lut = np.maximum(v_lut * i_lut, 0)

vmpp_idx = np.argmax(p_lut)
Vmpp = float(v_lut[vmpp_idx])
Pmpp = float(p_lut[vmpp_idx])
Impp = float(i_lut[vmpp_idx])
Isc  = I_SC_REF * 2   # two parallel strings

# Ipv at each Vpvref step
if has_ipv:
    ipv_profile = ipv_csv
else:
    ipv_profile = np.array([float(np.interp(v, v_lut, i_lut))
                             for v in vpv_profile])

print(f"done.  Vmpp={Vmpp:.2f}V  Pmpp={Pmpp:.1f}W  Impp={Impp:.3f}A")
print(f"  Ipv @ start : {ipv_profile[0]:.3f}A")
print(f"  Ipv @ Vmpp  : {ipv_profile[-1]:.3f}A")

# ============================================================
# 3. CONVERTER PARAMETERS
# ============================================================
Vref  = 65.0       # stiff DC bus (battery / inverter)
L     = 5e-3
Cin   = 470e-6     # input capacitor — Vpv dynamics
Cout  = 220e-6     # output capacitor — filters Vbus ripple
fs    = 50e3;  Ts = 1/fs;  dt_sw = Ts/20

# ACMC gains
Kp_v = 0.8;   Ki_v = 25.0   # outer voltage loop → IL_target
Kp_i = 0.15                  # inner current loop → duty
D_min = 0.05;  D_max = 0.90
I_max = 8.0

MPPT_INTERVAL = int(round(MPPT_STEP_MS / 1000 / Ts))
t_end         = N_STEPS * MPPT_STEP_MS / 1000
n_cycles      = int(round(t_end / Ts))

# ── Smooth interpolation (used IN simulation, not orphaned) ──
# Instead of a staircase, Vpvref ramps linearly between MPPT steps.
# This is more realistic — converter tracks a smooth reference.
mppt_times = np.linspace(0, t_end, N_STEPS)
sim_times  = np.arange(n_cycles) * Ts
vpvref_exp = np.interp(sim_times, mppt_times, vpv_profile)
ipvref_exp = np.interp(sim_times, mppt_times, ipv_profile)

print(f"  Vref={Vref}V  L={L*1e3:.0f}mH  Cin={Cin*1e6:.0f}µF  Cout={Cout*1e6:.0f}µF")
print(f"  Kp_v={Kp_v}  Ki_v={Ki_v}  Kp_i={Kp_i}")
print(f"  I_max={I_max}A  D=[{D_min},{D_max}]")
print(f"  Smooth ramp: enabled (linear interp between steps)")

# ============================================================
# CONTROL THEORY DIAGNOSTICS
# ============================================================
# Natural Frequency (rad/s)
omega_n = np.sqrt(Ki_v / Cin)
# Damping Ratio
zeta = Kp_v / (2 * np.sqrt(Ki_v * Cin))
# Settling Time (2% criterion approximation)
t_settle = 4 / (zeta * omega_n)

print("-" * 30)
print(" SYSTEM STABILITY ANALYSIS")
print("-" * 30)
print(f" Natural Frequency (wn): {omega_n:.2f} rad/s ({omega_n/(2*np.pi):.2f} Hz)")
print(f" Damping Ratio (zeta)  : {zeta:.4f}")

if zeta > 1:
    print(" Status: OVERDAMPED (Zero oscillation, slower rise)")
elif zeta == 1:
    print(" Status: CRITICALLY DAMPED (Fastest rise without overshoot)")
else:
    print(" Status: UNDERDAMPED (Fast rise but will oscillate/ring)")

print(f" Est. Settling Time    : {t_settle*1000:.2f} ms")
print("-" * 30)

# ============================================================
# 4. SIMULATION
# ============================================================
print(f"Simulating {t_end:.0f}s × {fs/1e3:.0f}kHz = {n_cycles:,} cycles...",
      end=" ", flush=True)

ds   = 50           # log every 50 cycles = 1ms resolution
n_ds = n_cycles // ds

t_log    = np.zeros(n_ds)
Vpv_log  = np.zeros(n_ds)
Vout_log = np.zeros(n_ds)   # Vc_out — output capacitor voltage
IL_log   = np.zeros(n_ds)
Iout_log = np.zeros(n_ds)
Ppv_log  = np.zeros(n_ds)
Pout_log = np.zeros(n_ds)
duty_log = np.zeros(n_ds)
ILtgt_log= np.zeros(n_ds)

# Initial state
IL     = 0.0
Vpv    = float(vpv_profile[0])
Vc_out = Vref    # output capacitor pre-charged to Vbus
intg_v = 0.0     # outer loop integrator

for k in range(1, n_cycles):
    Vpvref = float(vpvref_exp[k])
    Ipv    = float(ipvref_exp[k])

    # --- 1. OUTER VOLTAGE LOOP ---
    err_v  = Vpv - Vpvref
    intg_v = np.clip(intg_v + err_v * Ts, -I_max/Ki_v, I_max/Ki_v)
    IL_target = np.clip(Ipv + Kp_v * err_v + Ki_v * intg_v, 0.0, I_max)

    # --- 2. INNER CURRENT LOOP (THE TOGGLE) ---
    err_i = IL_target - IL
    
    # TOGGLE THIS FLAG AT THE TOP OF YOUR SCRIPT
    if USE_CONVERTER_TWIN:
        # DIGITAL TWIN: Predictive Feed-Forward based on Boost Law
        D_ff = np.clip(1.0 - Vpv / Vc_out, D_min, D_max)
        d = float(np.clip(D_ff + Kp_i * err_i, D_min, D_max))
    else:
        # BLIND PI: No predictive knowledge, strictly reactive
        # NOTE: Without D_ff, you might need higher Kp_i or Ki_i for stability
        d = float(np.clip(Kp_i * err_i, D_min, D_max))

    # --- 3. PHYSICS ENGINE (MUST BE OUTSIDE THE IF/ELSE) ---
    R_bat = 0.1
    t_on = d*Ts;  t_off = (1-d)*Ts
    non  = max(1, int(t_on/dt_sw));  nof = max(1, int(t_off/dt_sw))
    dto  = t_on/non;  dtf = t_off/nof

    for _ in range(non):
        IL  = max(0.0, IL + (Vpv / L) * dto)
        Vpv = Vpv + ((Ipv - IL) / Cin) * dto
        I_bat = (Vc_out - Vref) / R_bat
        Vc_out = Vc_out + (-I_bat / Cout) * dto

    Iout_cycle = 0.0
    n_iout = 0
    for _ in range(nof):
        IL  = max(0.0, IL + ((Vpv - Vc_out) / L) * dtf)
        Vpv = Vpv + ((Ipv - IL) / Cin) * dtf
        I_bat = (Vc_out - Vref) / R_bat
        Vc_out = Vc_out + ((IL - I_bat) / Cout) * dtf
        Iout_cycle += IL
        n_iout += 1

    # Safety Clamps
    Vpv = max(0.5, min(Vpv, Vref - 0.5))
    Vc_out = max(Vref * 0.5, min(Vc_out, Vref * 1.2))
    Iout_avg = (Iout_cycle / n_iout) * (1 - d) if n_iout > 0 else 0.0

    # Logging
    if k % ds == 0:
        idx = k // ds
        if idx < n_ds:
            t_log[idx]    = k * Ts * 1000
            Vpv_log[idx]  = Vpv
            Vout_log[idx] = Vc_out
            IL_log[idx]   = IL
            Iout_log[idx] = Iout_avg
            Ppv_log[idx]  = Vpv * Ipv
            Pout_log[idx] = Vc_out * Iout_avg
            duty_log[idx] = d
            ILtgt_log[idx]= IL_target
print("done.")

# ── Metrics ──────────────────────────────────────────────────
ss = slice(-500, None)
Vpv_f   = float(np.mean(Vpv_log[ss]))
Vout_f  = float(np.mean(Vout_log[ss]))
IL_f    = float(np.mean(IL_log[ss]))
Iout_f  = float(np.mean(Iout_log[ss]))
Ppv_f   = float(np.mean(Ppv_log[ss]))
Pout_f  = float(np.mean(Pout_log[ss]))
eff     = Pout_f / Ppv_f * 100 if Ppv_f > 1 else 0
D_f     = float(np.mean(duty_log[ss]))
D_th    = 1 - Vpv_f / Vout_f if Vout_f > 0 else 0

# Vpv settling
upper_v = Vmpp * 1.05;  lower_v = Vmpp * 0.95
settled_vpv = None
for j in range(len(Vpv_log) - 200):
    if np.all((Vpv_log[j:j+200] >= lower_v) &
              (Vpv_log[j:j+200] <= upper_v)):
        settled_vpv = t_log[j]; break
settled_str = f"{settled_vpv:.0f}ms" if settled_vpv else "not settled"

# Ripple
ss_vpv   = Vpv_log[int(len(Vpv_log)*0.85):]
ss_vout  = Vout_log[int(len(Vout_log)*0.85):]
ripple_in  = float(np.max(ss_vpv)  - np.min(ss_vpv))  if len(ss_vpv)  > 0 else 0
ripple_out = float(np.max(ss_vout) - np.min(ss_vout)) if len(ss_vout) > 0 else 0

print(f"\n  Vpv_final  = {Vpv_f:.2f}V  (Vmpp={Vmpp:.2f}V)  settled={settled_str}")
print(f"  Vout_final = {Vout_f:.3f}V  (Vref={Vref}V)  Vout_ripple={ripple_out*1000:.1f}mV")
print(f"  IL_final   = {IL_f:.3f}A  Iout_final={Iout_f:.3f}A")
print(f"  D_final={D_f:.4f}  D_theory={D_th:.4f}")
print(f"  Ppv={Ppv_f:.1f}W  Pout={Pout_f:.1f}W  η={eff:.1f}%")
print(f"  Vpv_ripple(SS)={ripple_in*1000:.1f}mV  Vout_ripple(SS)={ripple_out*1000:.1f}mV")

# ============================================================
# 5. PLOT — 5 panels
# ============================================================
DARK  = '#0f1117'; PANEL = '#1a1d27'; WHITE = '#e8e8e8'
MUTED = '#8892a4'; GRID  = '#2a2d3a'; WARN  = '#ff6b35'
ACCENT= '#00d4aa'; YEL   = '#facc15'; GRN   = '#34d399'
PURP  = '#a78bfa'; ORG   = '#fbbf24'; BLUE  = '#60a5fa'
PINK  = '#f472b6'

fig = plt.figure(figsize=(14, 14), facecolor=DARK)
fig.suptitle(
    f"ACMC Boost Converter  |  MPPT CSV → Vpvref (smooth ramp)  |  "
    f"L={L*1e3:.0f}mH  Cin={Cin*1e6:.0f}µF  Cout={Cout*1e6:.0f}µF  Vbus={Vref}V\n"
    f"Vmpp={Vmpp:.1f}V  Pmpp={Pmpp:.1f}W  |  "
    f"Outer: Kp={Kp_v} Ki={Ki_v}   Inner: Kp={Kp_i}",
    fontsize=9.5, color=WHITE, fontweight='bold', y=0.99
)

gs = gridspec.GridSpec(5, 1, left=0.08, right=0.97,
                       top=0.94, bottom=0.06, hspace=0.60)
axs = [fig.add_subplot(gs[i]) for i in range(5)]
ax_vpv, ax_il, ax_d, ax_pwr, ax_iout = axs

for ax in axs:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.spines[:].set_color(GRID)
    for sp in ax.spines.values(): sp.set_linewidth(0.5)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.8)

vref_plot = vpvref_exp[::ds][:n_ds]   # downsampled reference
ipv_plot  = ipvref_exp[::ds][:n_ds]
d_theory  = np.clip(1 - vref_plot / Vref, D_min, D_max)

# ── Panel 1: Voltage tracking ──
ax_vpv.plot(t_log, Vpv_log,  color=YEL,  lw=1.0, label='Vpv (actual)')
ax_vpv.plot(t_log, vref_plot, color=GRN,  lw=1.5,
            ls='--', alpha=0.9, label='Vpvref (smooth MPPT ramp)')
ax_vpv.axhline(Vmpp, color='red', ls=':', lw=0.9,
               label=f'Vmpp={Vmpp:.1f}V')
ax_vpv.set_ylim(0, 65)
ax_vpv.set_ylabel('Voltage [V]', color=MUTED, fontsize=8)
ax_vpv.legend(loc='lower right', fontsize=7,
              facecolor=PANEL, edgecolor=GRID, labelcolor=WHITE)
ax_vpv.set_title(
    f"Outer Loop — Vpv tracks Vpvref  |  "
    f"final={Vpv_f:.2f}V  Vmpp={Vmpp:.2f}V  "
    f"settled={settled_str}  ripple={ripple_in*1000:.0f}mV",
    color=WHITE, fontsize=8.5, pad=3
)

# ── Panel 2: Inductor current ──
ax_il.plot(t_log, IL_log,     color=ORG,  lw=0.9,
           label='IL (actual)')
ax_il.plot(t_log, ILtgt_log,  color=PINK, lw=1.0,
           ls='--', alpha=0.8, label='IL_target (outer loop output)')
ax_il.plot(t_log, ipv_plot,   color=BLUE, lw=0.8,
           ls=':', alpha=0.7, label='Ipv (panel supply)')
ax_il.axhline(Impp, color=MUTED, ls=':', lw=0.8,
              label=f'Impp={Impp:.3f}A')
ax_il.axhline(I_max, color=WARN, ls='--', lw=0.8,
              label=f'I_max={I_max}A')
ax_il.set_ylim(bottom=0)
ax_il.set_ylabel('Current [A]', color=MUTED, fontsize=8)
ax_il.legend(loc='upper right', fontsize=6.5,
             facecolor=PANEL, edgecolor=GRID, labelcolor=WHITE)
ax_il.set_title(
    f"Inner Loop — IL tracks IL_target  |  "
    f"IL_final={IL_f:.3f}A  Impp={Impp:.3f}A  "
    f"|  At MPP: IL_target→Ipv→Impp",
    color=WHITE, fontsize=8.5, pad=3
)

# ── Panel 3: Duty cycle ──
ax_d.plot(t_log, duty_log, color=PURP, lw=0.9, label='D(t) actual')
ax_d.plot(t_log, d_theory,  color=PINK, lw=1.0, ls='--',
          alpha=0.8, label='D_ff = 1 - Vpv/Vbus (feed-forward)')
ax_d.axhline(D_th, color=ACCENT, ls=':', lw=0.9,
             label=f'D_theory={D_th:.3f}')
ax_d.set_ylim(0, 1)
ax_d.set_ylabel('Duty D', color=MUTED, fontsize=8)
ax_d.legend(loc='upper right', fontsize=7,
            facecolor=PANEL, edgecolor=GRID, labelcolor=WHITE)
ax_d.set_title(
    f"Duty Cycle  |  D_final={D_f:.4f}  D_theory={D_th:.4f}  "
    f"|  Feed-forward reduces inner loop burden",
    color=WHITE, fontsize=8.5, pad=3
)

# ── Panel 4: Power flow + Vout ──
ax_pwr.plot(t_log, Ppv_log,  color=YEL,   lw=0.9,
            label='P_pv = Vpv × Ipv  (input)')
ax_pwr.plot(t_log, Pout_log, color=ACCENT, lw=0.9,
            label='P_out = Vout × Iout  (output)')
ax_pwr.axhline(Pmpp, color='red', ls=':', lw=0.9,
               label=f'Pmpp={Pmpp:.1f}W')
# Secondary axis for Vout
ax_pwr2 = ax_pwr.twinx()
ax_pwr2.plot(t_log, Vout_log, color=PURP, lw=0.8,
             ls='--', alpha=0.7, label=f'Vout (Cout={Cout*1e6:.0f}µF)')
ax_pwr2.axhline(Vref, color=MUTED, ls=':', lw=0.6)
ax_pwr2.set_ylabel('Vout [V]', color=PURP, fontsize=8)
ax_pwr2.tick_params(colors=PURP, labelsize=7.5)
ax_pwr2.set_ylim(Vref*0.8, Vref*1.2)
# Combined legend
lines1, lab1 = ax_pwr.get_legend_handles_labels()
lines2, lab2 = ax_pwr2.get_legend_handles_labels()
ax_pwr.legend(lines1+lines2, lab1+lab2,
              loc='lower right', fontsize=6.5,
              facecolor=PANEL, edgecolor=GRID, labelcolor=WHITE)
ax_pwr.set_ylim(bottom=0)
ax_pwr.set_ylabel('Power [W]', color=MUTED, fontsize=8)
ax_pwr.set_title(
    f"Power Flow + Vout  |  P_pv={Ppv_f:.1f}W  P_out={Pout_f:.1f}W  "
    f"η={eff:.1f}%  |  "
    f"Vout={Vout_f:.2f}V  ripple={ripple_out*1000:.1f}mV",
    color=WHITE, fontsize=8.5, pad=3
)

# ── Panel 5: Output current into Vbus ──
ax_iout.plot(t_log, Iout_log, color=GRN, lw=0.9,
             label='Iout = IL×(1-D)  (into Vbus)')
ax_iout.axhline(Pmpp/Vref, color=MUTED, ls=':', lw=0.8,
                label=f'Iout@Pmpp={Pmpp/Vref:.3f}A')
ax_iout.set_ylim(bottom=0)
ax_iout.set_ylabel('Iout [A]', color=MUTED, fontsize=8)
ax_iout.set_xlabel('Time [ms]', color=MUTED, fontsize=8)
ax_iout.legend(loc='lower right', fontsize=7,
               facecolor=PANEL, edgecolor=GRID, labelcolor=WHITE)
ax_iout.set_title(
    f"Output Current  |  Iout_final={Iout_f:.3f}A  "
    f"|  Charges Vbus={Vref}V battery/DC-link",
    color=WHITE, fontsize=8.5, pad=3
)

# Info box
ax_info = fig.add_axes([0.08, 0.005, 0.91, 0.048])
ax_info.set_facecolor(PANEL); ax_info.axis('off')
isc_ok = '✓' if IL_f < Isc else '⚠'
ax_info.text(0.01, 0.92,
    f"  Vpv={Vpv_f:.2f}V (Vmpp={Vmpp:.2f}V)  settled={settled_str}  "
    f"Vpv_ripple={ripple_in*1000:.0f}mV\n"
    f"  Vout={Vout_f:.3f}V (Vref={Vref}V)  Vout_ripple={ripple_out*1000:.1f}mV  "
    f"[Cout={Cout*1e6:.0f}µF filters output]\n"
    f"  IL={IL_f:.3f}A {isc_ok}  Iout={Iout_f:.3f}A  "
    f"Ppv={Ppv_f:.1f}W  Pout={Pout_f:.1f}W  η={eff:.1f}%  "
    f"D={D_f:.4f}  D_th={D_th:.4f}",
    color=WHITE, fontsize=7.8, va='top',
    fontfamily='monospace', transform=ax_info.transAxes
)

fig.patch.set_facecolor(DARK)
plt.show()