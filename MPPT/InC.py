import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.signal import find_peaks

# ==========================================
# 1. PHYSICS ENGINE (Unchanged)
# ==========================================
I_SC_REF = 1.485
V_OC_REF = 14.4
N_CELLS = 36
G_REF = 1000.0
T_OP = 25.0
K_B = 1.380649e-23
Q_E = 1.602176e-19
T_K = 273.15 + T_OP
n = 1.25
Rs = 0.15
Rsh = 500.0
V_BYPASS = 0.5
V_BLOCKING = 0.1
Vt_mod = N_CELLS * n * (K_B * T_K) / Q_E
Io = (I_SC_REF - V_OC_REF/Rsh) * np.exp(-V_OC_REF/Vt_mod)

def solve_module_voltage(current, irradiance):
    I_ph = I_SC_REF * (irradiance / G_REF)
    if current > I_ph: v_guess = -1.0
    else: v_guess = 12.0
    for _ in range(20):
        exp_term = np.exp((v_guess + current * Rs) / Vt_mod)
        f_val = I_ph - Io * (exp_term - 1) - (v_guess + current * Rs) / Rsh - current
        df_val = -(Io / Vt_mod) * exp_term - (1.0 / Rsh)
        v_next = v_guess - f_val / df_val
        if abs(v_next - v_guess) < 1e-6:
            break
        v_guess = v_next
    return max(v_guess, -V_BYPASS)

def simulate_string(irradiances, i_sweep):
    v_string = np.zeros_like(i_sweep)
    for idx, I in enumerate(i_sweep):
        v_sum = 0.0
        for G in irradiances:
            v_sum += solve_module_voltage(I, G)
        v_string[idx] = v_sum
    v_string -= V_BLOCKING
    return v_string

def simulate_interactive(G_list):
    i_sweep = np.linspace(0, 2.2, 150) 
    
    irr_str1 = G_list[0:4]
    irr_str2 = G_list[4:8]

    v_str1 = simulate_string(irr_str1, i_sweep)
    v_str2 = simulate_string(irr_str2, i_sweep)

    common_v = np.linspace(0, 60, 150)

    def get_current(v_curve, i_curve, v_axis):
        valid = v_curve > -10
        if np.sum(valid) < 2: return np.zeros_like(v_axis)
        v_sort = v_curve[valid][::-1]
        i_sort = i_curve[valid][::-1]
        return np.interp(v_axis, v_sort, i_sort, left=0, right=0)

    i_total = get_current(v_str1, i_sweep, common_v) + \
              get_current(v_str2, i_sweep, common_v)

    p_array = common_v * i_total
    p_array[p_array < 0] = 0

    return common_v, i_total, p_array

# ==========================================
# 2. INCREMENTAL CONDUCTANCE (FIXED MEMORY LOGIC)
# ==========================================
class InC_Algorithm:
    def __init__(self, step_size=1.0):
        self.step_size = step_size
        self.prev_v = 0.0
        self.prev_i = 0.0

    def decide(self, curr_v, curr_i):
        # 1. Initialize next_v with current position
        next_v = curr_v
        
        # 2. Startup Assist (Forces climb out of 0-10V flat region)
        if curr_v < 10.0:
            next_v = curr_v + self.step_size
            
            # CRITICAL FIX: We store the CURRENT state as previous, 
            # NOT the FUTURE state. This ensures dV is non-zero next time.
            self.prev_v = curr_v
            self.prev_i = curr_i
            return next_v

        # 3. Calculate Deltas
        dv = curr_v - self.prev_v
        di = curr_i - self.prev_i
        
        # 4. InC Math Logic
        if dv == 0:
            if di == 0:
                pass 
            elif di > 0:
                next_v += self.step_size 
            else:
                next_v -= self.step_size 
        else:
            cond = di / dv # Incremental Conductance
            inst_cond = - (curr_i / curr_v) # Instantaneous Conductance

            if abs(cond - inst_cond) < 0.001: 
                pass # At MPP
            elif cond > inst_cond:
                next_v += self.step_size 
            else:
                next_v -= self.step_size 
        
        # 5. Update Memory with MEASURED values (before we move)
        self.prev_v = curr_v
        self.prev_i = curr_i
        
        # 6. Safety Clip
        next_v = np.clip(next_v, 0.0, 58.0)
        
        return next_v

def run_simulation(v_curve, i_curve, p_curve, start_v=5.0, steps=80):
    agent = InC_Algorithm(step_size=1.5)
    
    # Initialize Memory correctly to avoid initial jitter
    agent.prev_v = max(0, start_v - 0.5)
    agent.prev_i = np.interp(agent.prev_v, v_curve, i_curve)
    
    curr_v = start_v
    
    v_log = [curr_v]
    p_log = [np.interp(curr_v, v_curve, p_curve)]
    
    for _ in range(steps):
        # Sensor Readings
        curr_i = np.interp(curr_v, v_curve, i_curve)
        curr_p = np.interp(curr_v, v_curve, p_curve)
        
        # InC Decision
        next_v = agent.decide(curr_v, curr_i)
        
        curr_v = next_v
        
        v_log.append(curr_v)
        p_log.append(curr_p)
        
    return v_log, p_log

# ==========================================
# 3. INTERACTIVE PLOTTING (Unchanged)
# ==========================================
plt.close('all')
init_G = [1000] * 8

fig, (ax_pv, ax_track) = plt.subplots(1, 2, figsize=(9.5, 6))
plt.subplots_adjust(bottom=0.45) 

# --- GRAPH 1: PV CURVE ---
v_axis, i_axis, p_axis = simulate_interactive(init_G)
line_pv, = ax_pv.plot(v_axis, p_axis, color='#999999', lw=2, label='PV Curve')
scat_global = ax_pv.scatter([], [], color='red', s=100, zorder=10, label='Global Peak')
scat_local = ax_pv.scatter([], [], color='green', s=60, zorder=10, label='Local Peak')
scat_agent = ax_pv.scatter([], [], color='purple', s=120, marker='D', zorder=15, label='InC Final Point')

ax_pv.set_title("P-V Characteristic (InC Tracking)")
ax_pv.set_xlabel("Voltage (V)")
ax_pv.set_ylabel("Power (W)")
ax_pv.set_ylim(0, 160)
ax_pv.grid(True, linestyle='--', alpha=0.5)
ax_pv.legend(loc='upper left', fontsize='small')

# --- GRAPH 2: TRACKING ---
v_track, p_track = run_simulation(v_axis, i_axis, p_axis)
steps_axis = np.arange(len(v_track))

line_v_track, = ax_track.plot(steps_axis, v_track, color='navy', lw=2, label='Voltage')
line_p_track, = ax_track.plot(steps_axis, p_track, color='orange', lw=2, ls='--', label='Power')
line_target, = ax_track.plot([], [], color='green', ls=':', label='True Max')

ax_track.set_title("InC Step Response")
ax_track.set_xlabel("Simulation Steps")
ax_track.set_ylim(0, 160)
ax_track.grid(True, linestyle='--', alpha=0.5)
ax_track.legend(loc='center right', fontsize='small')

# Efficiency Text
txt_eff = ax_track.text(0.5, 0.05, "", transform=ax_track.transAxes, 
                        ha='center', fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))

# ==========================================
# 4. SLIDERS
# ==========================================
sliders = []
def make_slider_ax(x, y): return plt.axes([x, y, 0.35, 0.03])

for idx in range(4):
    ax_s = make_slider_ax(0.08, 0.33 - (idx * 0.05))
    s = Slider(ax_s, f'S1-M{idx+1}', 0, 1200, valinit=1000)
    sliders.append(s)

for idx in range(4):
    ax_s = make_slider_ax(0.55, 0.33 - (idx * 0.05))
    s = Slider(ax_s, f'S2-M{idx+1}', 0, 1200, valinit=1000)
    sliders.append(s)

# ==========================================
# 5. UPDATE LOGIC
# ==========================================
def update(val):
    current_G = [s.val for s in sliders]
    v_curve, i_curve, p_curve = simulate_interactive(current_G)
    
    # Find True Peaks
    peak_indices, _ = find_peaks(p_curve, height=5, distance=10)
    
    gmpp_val = 0.0
    if len(peak_indices) > 0:
        peak_v = v_curve[peak_indices]
        peak_p = p_curve[peak_indices]
        g_idx = np.argmax(peak_p)
        gmpp_val = peak_p[g_idx]
        
        scat_global.set_offsets(np.c_[peak_v[g_idx], gmpp_val])
        
        mask = np.arange(len(peak_indices)) != g_idx
        if any(mask): scat_local.set_offsets(np.c_[peak_v[mask], peak_p[mask]])
        else: scat_local.set_offsets(np.c_[[], []])
    else:
        scat_global.set_offsets(np.c_[[], []])
        scat_local.set_offsets(np.c_[[], []])

    # Run InC Simulation
    v_log, p_log = run_simulation(v_curve, i_curve, p_curve)
    
    # Update Plots
    line_pv.set_data(v_curve, p_curve)
    scat_agent.set_offsets(np.c_[v_log[-1], p_log[-1]])
    
    line_v_track.set_ydata(v_log)
    line_p_track.set_ydata(p_log)
    line_target.set_data([0, len(v_log)], [gmpp_val, gmpp_val])
    
    # Update Efficiency
    final_power = p_log[-1]
    if gmpp_val > 0:
        eff = (final_power / gmpp_val) * 100
        txt_eff.set_text(f"InC Efficiency: {eff:.1f}%")
        if eff > 98: txt_eff.set_backgroundcolor('#ccffcc')
        elif eff > 85: txt_eff.set_backgroundcolor('#fffacd')
        else: txt_eff.set_backgroundcolor('#ffcccc')
    else:
        txt_eff.set_text("Power: 0W")

    fig.canvas.draw_idle()

for s in sliders: s.on_changed(update)

# Reset Button
ax_rst = plt.axes([0.45, 0.02, 0.1, 0.04])
btn_rst = Button(ax_rst, 'Reset', color='lightgray')
def reset(event): 
    for s in sliders: s.reset()
btn_rst.on_clicked(reset)

# Initial Draw
update(0)
plt.show()