import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.signal import find_peaks

# ==========================================
# 1. PHYSICS ENGINE (ORIGINAL - NO VECTORIZATION)
# ==========================================
I_SC_REF = 1.45
V_OC_REF = 14.4
N_CELLS = 36
G_REF = 1000.0
T_OP = 25.0
K_B = 1.380649e-23
Q_E = 1.602176e-19
T_K = 273.15 + T_OP
n = 1.25
Rs = 0.25
Rsh = 350.0
V_BYPASS = 0.5
V_BLOCKING = 0.1
Vt_mod = N_CELLS * n * (K_B * T_K) / Q_E
Io = (I_SC_REF - V_OC_REF/Rsh) * np.exp(-V_OC_REF/Vt_mod)

def solve_module_voltage(current, irradiance):
    I_ph = I_SC_REF * (irradiance / G_REF)
    if current > I_ph: v_guess = -1.0
    else: v_guess = 12.0
    
    for _ in range(3): 
        exp_term = np.exp((v_guess + current * Rs) / Vt_mod)
        f_val = I_ph - Io * (exp_term - 1) - (v_guess + current * Rs) / Rsh - current
        df_val = - (Io / Vt_mod) * exp_term - (1.0 / Rsh)
        v_next = v_guess - f_val / df_val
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
    i_sweep = np.linspace(0, 2.2, 500) 
    irr_str1 = G_list[0:4]
    irr_str2 = G_list[4:8]
    v_str1 = simulate_string(irr_str1, i_sweep)
    v_str2 = simulate_string(irr_str2, i_sweep)
    common_v = np.linspace(0, 60, 500)

    def get_current(v_curve, i_curve, v_axis):
        valid = v_curve > -10
        if np.sum(valid) < 2: return np.zeros_like(v_axis)
        v_sort = v_curve[valid][::-1]
        i_sort = i_curve[valid][::-1]
        return np.interp(v_axis, v_sort, i_sort, left=0, right=0)

    i_total = get_current(v_str1, i_sweep, common_v) + get_current(v_str2, i_sweep, common_v)
    p_array = common_v * i_total
    p_array[p_array < 0] = 0
    return common_v, p_array

# --- Digital Twin Physics Simulation ---
TWIN = dict(I_sc=1.485, Rs=0.15, Rsh=500.0, n=1.25)

def simulate_twin(G_list):
    I_sc  = TWIN['I_sc']
    Rs_t  = TWIN['Rs']
    Rsh_t = TWIN['Rsh']
    n_t   = TWIN['n']
    Vt_t  = N_CELLS * n_t * (K_B * T_K) / Q_E
    Io_t  = (I_sc - V_OC_REF/Rsh_t) * np.exp(-V_OC_REF/Vt_t)

    def solve_twin_module(current, irradiance):
        I_ph    = I_sc * (irradiance / G_REF)
        v_guess = -1.0 if current > I_ph else 12.0
        for _ in range(3):
            exp_term = np.exp((v_guess + current * Rs_t) / Vt_t)
            f_val    = I_ph - Io_t*(exp_term-1) - (v_guess + current*Rs_t)/Rsh_t - current
            df_val   = -(Io_t/Vt_t)*exp_term - 1.0/Rsh_t
            v_guess -= f_val / df_val
        return max(v_guess, -V_BYPASS)

    i_sweep  = np.linspace(0, 2.2, 150)
    v_str1, v_str2   = np.zeros(150), np.zeros(150)
    for idx, I in enumerate(i_sweep):
        v_str1[idx] = sum(solve_twin_module(I, G) for G in G_list[0:4])
        v_str2[idx] = sum(solve_twin_module(I, G) for G in G_list[4:8])
    v_str1 -= V_BLOCKING
    v_str2 -= V_BLOCKING

    common_v = np.linspace(0, 60, 150)

    def get_i(vc, ic, vax):
        valid = vc > -10
        if valid.sum() < 2: return np.zeros_like(vax)
        return np.interp(vax, vc[valid][::-1], ic[valid][::-1], left=0, right=0)

    i_tot  = get_i(v_str1, i_sweep, common_v) + get_i(v_str2, i_sweep, common_v)
    return common_v, np.maximum(common_v * i_tot, 0)

# ==========================================
# 2. ISO-POWER GUIDED FUZZY AGENT
# ==========================================
class Guided_Fuzzy_Agent:
    def __init__(self, step_size=1.2):
        self.step_size = step_size
        self.prev_v = 0.0
        self.prev_p = 0.0
        self.direction = 1 
        
        self.v_history = [] 
        self.p_history = []
        self.hist_len = 8
        self.cooldown = 0
        self.ema_power = 0.0
        self.alpha = 0.35 
        
        self.mode = 'PNO' 
        self.target_v = 0.0

    def fuzzify(self, val, low, high):
        if val <= low: return 1.0
        if val >= high: return 0.0
        return (high - val) / (high - low)

    def decide(self, curr_v, curr_p, twin_v, twin_p):
        self.ema_power = (self.alpha * curr_p) + ((1 - self.alpha) * self.ema_power)

        # ---------------------------------------------------------
        # MODE 1: THE BLINDFOLD WALK (GUIDED)
        # ---------------------------------------------------------
        if self.mode == 'GUIDED':
            if abs(curr_v - self.target_v) <= self.step_size * 1.5:
                # We arrived at the new mountain! Remove the blindfold.
                self.mode = 'PNO'
                self.cooldown = 15
                self.v_history = []
                self.prev_v, self.prev_p = curr_v, curr_p
                return curr_v + (self.direction * self.step_size)
            
            self.direction = 1 if self.target_v > curr_v else -1
            next_v = curr_v + (self.direction * self.step_size)
            self.prev_v, self.prev_p = curr_v, curr_p
            return np.clip(next_v, 0.0, 58.0)

        # ---------------------------------------------------------
        # MODE 2: NORMAL P&O (PNO)
        # ---------------------------------------------------------
        self.v_history.append(curr_v)
        self.p_history.append(curr_p)
        if len(self.v_history) > self.hist_len: 
            self.v_history.pop(0)
            self.p_history.pop(0)
            
        dp = curr_p - self.prev_p
        if dp < 0: self.direction *= -1
        next_v = curr_v + (self.direction * self.step_size)

        # ---------------------------------------------------------
        # ISO-POWER CONTOUR TRAP DETECTION
        # "If the system detects multiple voltage points yielding similar power levels over time..."
        # ---------------------------------------------------------
        if len(self.v_history) == self.hist_len and self.cooldown == 0:
            v_var = np.var(self.v_history)
            p_slope = abs(self.p_history[-1] - self.p_history[0])

            is_stable_loc = self.fuzzify(v_var, 0.5, 2.0) 
            is_flat_power = self.fuzzify(p_slope, 0.5, 5.0) 
            stuck_prob = min(is_stable_loc, is_flat_power)

            if stuck_prob > 0.6:
                # "...it suggests the presence of multiple peaks, triggering global exploration via the digital twin."
                
                # Draw a horizontal Iso-Power Contour line 5% above our current stuck power
                iso_power_line = curr_p * 1.05 
                
                # Check where the Twin's predicted curve breaches this horizontal line
                breach_indices = np.where(twin_p > iso_power_line)[0]
                
                # Filter breaches to only include points outside our current trapped hill
                valid_breaches = [idx for idx in breach_indices if abs(twin_v[idx] - curr_v) > 3.0]
                
                if valid_breaches:
                    # Target the FIRST point that crosses the threshold (the exact intersection)
                    candidate_v = twin_v[valid_breaches[0]]
                    
                    self.mode = 'GUIDED'
                    self.target_v = candidate_v
                        
                    # Force the first step towards the new mountain
                    self.direction = 1 if self.target_v > curr_v else -1
                    next_v = curr_v + (self.direction * self.step_size)
                    self.prev_v, self.prev_p = curr_v, curr_p
                    return np.clip(next_v, 0.0, 58.0)

        if self.cooldown > 0: self.cooldown -= 1
        
        next_v = np.clip(next_v, 0.0, 58.0)
        self.prev_v, self.prev_p = curr_v, curr_p
        return next_v

class Standard_PnO:
    def __init__(self):
        self.v, self.p, self.d = 10.0, 0.0, 1.2
    def decide(self, cv, cp, _v, _p):
        if (cp - self.p) < 0: self.d *= -1
        self.v = np.clip(cv + self.d, 0, 58)
        self.p = cp
        return self.v

# ==========================================
# 3. BENCHMARK SUITE
# ==========================================
def run_benchmark_scenario(G_list, label):
    v_curve, p_curve = simulate_interactive(G_list)
    v_tw, p_tw = simulate_twin(G_list)
    true_gmpp = np.max(p_curve)
    
    std = Standard_PnO()
    p_std = []
    curr = 10.0
    for _ in range(80): 
        curr_p = np.interp(curr, v_curve, p_curve)
        p_std.append(curr_p)
        curr = std.decide(curr, curr_p, None, None)
        
    fuzzy = Guided_Fuzzy_Agent()
    p_fuz = []
    curr = 10.0
    for _ in range(80):
        curr_p = np.interp(curr, v_curve, p_curve)
        p_fuz.append(curr_p)
        curr = fuzzy.decide(curr, curr_p, v_tw, p_tw)

    eff_std = (p_std[-1] / true_gmpp) * 100
    eff_fuz = (p_fuz[-1] / true_gmpp) * 100
    conv_time = next((i for i, x in enumerate(p_fuz) if x > 0.98*true_gmpp), 80)
    
    return {"Scenario": label, "Std_Eff": eff_std, "Fuzzy_Eff": eff_fuz, 
            "Improvement": eff_fuz - eff_std, "Steps": conv_time}

def print_benchmark_report(event):
    print("\n" + "="*65)
    print("RUNNING MULTI-SCENARIO BENCHMARK (Console Report)")
    print("="*65)
    scenarios = [
        ([1000]*8, "Uniform (1000W)"),
        ([1000, 1000, 200, 200, 1000, 1000, 1000, 1000], "Partial Shade (Hard)"),
        ([600, 800, 200, 400, 900, 500, 300, 100], "Random Clouds"),
        ([200, 200, 200, 200, 1000, 1000, 1000, 1000], "Split Array")
    ]
    header = f"| {'Scenario':<20} | {'Std Eff':<8} | {'Guided Eff':<10} | {'Gain':<6} | {'Steps':<5} |"
    print("-" * len(header)); print(header); print("-" * len(header))
    for s_G, s_lbl in scenarios:
        res = run_benchmark_scenario(s_G, s_lbl)
        print(f"| {res['Scenario']:<20} | {res['Std_Eff']:>6.1f}%  | {res['Fuzzy_Eff']:>8.1f}%  | {res['Improvement']:>5.1f}% | {res['Steps']:>5} |")
    print("-" * len(header))
    print("\nNote: 'Steps' count is higher now because the agent physically walks\nacross the curve instead of teleporting. This is much safer for hardware.\n")

# ==========================================
# 4. PLOTTING
# ==========================================
plt.close('all')
init_G = [1000]*4 + [300]*4 

# --- UPDATED: 1x3 Subplot Layout ---
fig, (ax_pv, ax_track, ax_duty) = plt.subplots(1, 3, figsize=(16, 6)) 
plt.subplots_adjust(bottom=0.45, wspace=0.25)

v_axis, p_axis = simulate_interactive(init_G)
line_pv, = ax_pv.plot(v_axis, p_axis, color='#999999', lw=2, label='PV Curve')
line_twin, = ax_pv.plot([], [], color='steelblue', lw=1.2, ls='--', alpha=0.5, label='Twin Model')
scat_global = ax_pv.scatter([], [], color='red', s=100, zorder=10, label='Global Peak')
scat_local = ax_pv.scatter([], [], color='green', s=60, zorder=10, label='Local Peak')
scat_agent = ax_pv.scatter([], [], color='blue', s=120, marker='X', zorder=15, label='Guided Agent')
# Add this right after scat_agent = ax_pv.scatter(...)
line_iso, = ax_pv.plot([], [], color='purple', ls='-.', lw=1.5, alpha=0.8, label='Iso-Power Contour')
# --- NEW: Scatter points for the intersections ---
scat_intersect = ax_pv.scatter([], [], color='cyan', marker='D', s=50, edgecolor='black', zorder=20, label='Twin Intersections')

ax_pv.set_title("Guided Logic PV Landscape")
ax_pv.set_xlabel("Voltage (V)"); ax_pv.set_ylabel("Power (W)"); ax_pv.set_ylim(0, 170)
ax_pv.grid(True, linestyle='--', alpha=0.5); ax_pv.legend(loc='upper left', fontsize='small')

line_p_track, = ax_track.plot([], [], color='gray', lw=1.5, alpha=0.5, label='Power Path')
line_target, = ax_track.plot([], [], color='green', ls=':', label='GMPP Target')

# --- NEW: Scatter plots for the two different operational modes ---
scat_pno = ax_track.scatter([], [], color='#fbbf24', s=40, zorder=5, label='P&O Mode (Blind)')
scat_guid = ax_track.scatter([], [], color='#ec4899', s=40, zorder=6, label='Guided Mode (Twin)')

ax_track.set_title("Tracking Performance & Active Mode")
ax_track.set_xlabel("Simulation Steps"); ax_track.set_ylim(0, 170); ax_track.set_xlim(0, 80)
ax_track.grid(True, linestyle='--', alpha=0.5); ax_track.legend(loc='lower right', fontsize='small')

txt_eff = ax_track.text(0.5, 0.05, "", transform=ax_track.transAxes, ha='center', fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))
# --- NEW: Duty Cycle Plot Setup ---
line_duty, = ax_duty.plot([], [], color='#8b5cf6', lw=2, label='Ideal Duty Cycle')
ax_duty.set_title("Required Duty Cycle (Vbus = 65V)")
ax_duty.set_xlabel("Simulation Steps")
ax_duty.set_ylabel("Duty Cycle (D)")
ax_duty.set_ylim(0, 1)
ax_duty.set_xlim(0, 80)
ax_duty.grid(True, linestyle='--', alpha=0.5)
ax_duty.legend(loc='upper right')

sliders = []
def add_slider(x, y, label):
    s = Slider(plt.axes([x, y, 0.35, 0.03]), label, 0, 1200, valinit=1000)
    sliders.append(s)
    return s

for i in range(4): add_slider(0.08, 0.33 - i*0.05, f"S1-M{i+1}")
for i in range(4): add_slider(0.55, 0.33 - i*0.05, f"S2-M{i+1}")

def update(val):
    G = [s.val for s in sliders]
    vx, py = simulate_interactive(G)
    v_tw, p_tw = simulate_twin(G)        
    
    line_pv.set_data(vx, py)          
    line_twin.set_data(v_tw, p_tw)    
    
    peak_idx, _ = find_peaks(py, height=5, distance=10)
    gmpp_val = 0.0
    if len(peak_idx) > 0:
        gmpp_val = py[peak_idx[np.argmax(py[peak_idx])]]
        scat_global.set_offsets(np.c_[vx[peak_idx[np.argmax(py[peak_idx])]], gmpp_val])
        mask = np.arange(len(peak_idx)) != np.argmax(py[peak_idx])
        if any(mask): scat_local.set_offsets(np.c_[vx[peak_idx][mask], py[peak_idx][mask]])
        else: scat_local.set_offsets(np.c_[[], []])
    else:
        scat_global.set_offsets(np.c_[[], []]); scat_local.set_offsets(np.c_[[], []])

    agent = Guided_Fuzzy_Agent(step_size=1.2)
    p_log = []
    v_log = []     # <--- NEW: Track the commanded voltage
    mode_log = [] # Track the mode at every step
    curr = 10.0
    for _ in range(80): 
        cp = np.interp(curr, vx, py)
        v_log.append(curr)  # <--- NEW: Save voltage step
        p_log.append(cp)
        mode_log.append(agent.mode) # Save what mode the agent is currently in
        curr = agent.decide(curr, cp, v_tw, p_tw)
    
    scat_agent.set_offsets(np.c_[curr, p_log[-1]])
    line_p_track.set_data(range(80), p_log)
    line_target.set_data([0, 80], [gmpp_val, gmpp_val])
    
    # --- Split the data based on the mode and update the scatter dots ---
    t_pno = [i for i, m in enumerate(mode_log) if m == 'PNO']
    p_pno = [p_log[i] for i in t_pno]
    
    t_guid = [i for i, m in enumerate(mode_log) if m == 'GUIDED']
    p_guid = [p_log[i] for i in t_guid]
    
    if t_pno: scat_pno.set_offsets(np.c_[t_pno, p_pno])
    else: scat_pno.set_offsets(np.c_[[], []])
        
    if t_guid: scat_guid.set_offsets(np.c_[t_guid, p_guid])
    else: scat_guid.set_offsets(np.c_[[], []])

    # --- NEW: Calculate and plot Duty Cycle ---
    v_bus = 65.0
    duty_log = [max(0.0, 1.0 - (v / v_bus)) for v in v_log]
    line_duty.set_data(range(80), duty_log)
    
# --- UPDATED: Make V and I accessible globally for the export button ---
    global latest_v_log, latest_i_log
    latest_v_log = v_log
    latest_i_log = [p / v if v > 0 else 0 for p, v in zip(p_log, v_log)]
    
# --- UPDATED: MULTI-TRAP ISO-POWER VISUALIZER & INTERSECTIONS ---
    trap_indices = []
    for i in range(1, len(mode_log)):
        if mode_log[i] == 'GUIDED' and mode_log[i-1] == 'PNO':
            trap_indices.append(i - 1)
            
    iso_lines_x = []
    iso_lines_y = []
    intersect_x = []
    intersect_y = []
    
    for trap_idx in trap_indices:
        # 1. Draw the Iso-Power Line
        iso_power_val = p_log[trap_idx] * 1.05 
        iso_lines_x.extend([0, 60, None]) # None breaks the line for multiple traps
        iso_lines_y.extend([iso_power_val, iso_power_val, None])
        
        # 2. Find the Intersections (Roots of Twin - Iso)
        # We look for zero-crossings where the Twin curve passes the Iso line
        diff = p_tw - iso_power_val
        crossings = np.where(np.diff(np.sign(diff)))[0]
        
        for cross in crossings:
            # Linear interpolation for the exact sub-step intersection point
            x1, y1 = v_tw[cross], diff[cross]
            x2, y2 = v_tw[cross+1], diff[cross+1]
            exact_x = x1 - y1 * ((x2 - x1) / (y2 - y1))
            intersect_x.append(exact_x)
            intersect_y.append(iso_power_val)
            
    if trap_indices:
        line_iso.set_data(iso_lines_x, iso_lines_y)
        scat_intersect.set_offsets(np.c_[intersect_x, intersect_y])
    else:
        line_iso.set_data([], [])
        scat_intersect.set_offsets(np.c_[[], []])
        
    if gmpp_val > 0:
        eff = (p_log[-1] / gmpp_val) * 100
        txt_eff.set_text(f"Efficiency: {eff:.1f}%")
        if eff > 98: txt_eff.set_backgroundcolor('#ccffcc') 
        elif eff > 85: txt_eff.set_backgroundcolor('#fffacd') 
        else: txt_eff.set_backgroundcolor('#ffcccc') 
    
    fig.canvas.draw_idle()

for s in sliders: s.on_changed(update)

btn_ax = plt.axes([0.4, 0.02, 0.2, 0.05])
btn_bench = Button(btn_ax, 'Run Benchmark', hovercolor='0.975')
btn_bench.on_clicked(print_benchmark_report)

# --- NEW: Export Data Button ---
btn_export_ax = plt.axes([0.65, 0.02, 0.15, 0.05])
btn_export = Button(btn_export_ax, 'Export V_ref to CSV', hovercolor='0.975')

def export_mppt_data(event):
    # Stack the arrays: Column 1 = Vref, Column 2 = I_ref
    data_matrix = np.column_stack((latest_v_log, latest_i_log))
    np.savetxt('mppt_vref_profile.csv', data_matrix, delimiter=',', 
               header='V_ref,I_ref', comments='')
    print("\nSUCCESS: 'mppt_vref_profile.csv' saved with Decoupled Voltage & Current!")

btn_export.on_clicked(export_mppt_data)

update(0)
plt.show()