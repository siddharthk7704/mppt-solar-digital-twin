import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.signal import find_peaks
import pickle

# ==========================================
# 1. PHYSICS ENGINE & CONSTANTS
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
V_BYPASS = 0.7
V_BLOCKING = 0.7
Vt_mod = N_CELLS * n * (K_B * T_K) / Q_E
Io = (I_SC_REF - V_OC_REF/Rsh) * np.exp(-V_OC_REF/Vt_mod)

def solve_module_voltage(current, irradiance):
    I_ph = I_SC_REF * (irradiance / G_REF)
    if current > I_ph: v_guess = -1.0
    else: v_guess = 12.0
    for _ in range(20):
        exp_term = np.exp((v_guess + current * Rs) / Vt_mod)
        f_val = I_ph - Io * (exp_term - 1) - (v_guess + current * Rs) / Rsh - current
        df_val = - (Io / Vt_mod) * exp_term - (1.0 / Rsh)
        v_next = v_guess - f_val / df_val
        if abs(v_next - v_guess) < 1e-6:
            v_guess = v_next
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
    # Resolution optimized for interactive speed (200 pts)
    i_sweep = np.linspace(0, 2.2, 200) 
    
    irr_str1 = G_list[0:4]
    irr_str2 = G_list[4:8]

    v_str1 = simulate_string(irr_str1, i_sweep)
    v_str2 = simulate_string(irr_str2, i_sweep)

    common_v = np.linspace(0, 60, 200)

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
# 2. INTERACTIVE PLOT SETUP
# ==========================================
plt.close('all') # Clear previous figures
init_G = [1000] * 8 

# Layout: Graphs (Top), Sliders (Middle), Buttons (Bottom)
fig, (ax_iv, ax_pv) = plt.subplots(1, 2, figsize=(9.5, 6))
plt.subplots_adjust(bottom=0.45) 

# Initial Data Calculation
v, i, p = simulate_interactive(init_G)

# Plot Lines
line_iv, = ax_iv.plot(v, i, lw=2, color='#0072BD', label='Current')
line_pv, = ax_pv.plot(v, p, lw=2, color='#D95319', label='Power')

# Scatter Points for Peaks
scat_global = ax_pv.scatter([], [], color='red', s=100, zorder=10, label='Global Peak')
scat_local = ax_pv.scatter([], [], color='green', s=60, zorder=10, label='Local Peak')

# Text Annotations
# Global Peak Text
ann_global = ax_pv.annotate('', xy=(0,0), xytext=(0,10), textcoords='offset points',
                            color='red', fontweight='bold', fontsize=10, ha='center')

# Pool of Local Peak Texts (create 3 slots for potential local peaks)
ann_locals = []
for _ in range(3):
    ann = ax_pv.annotate('', xy=(0,0), xytext=(0,10), textcoords='offset points',
                         color='green', fontsize=9, ha='center', visible=False)
    ann_locals.append(ann)

# Formatting
ax_iv.set_title("I-V Curve")
ax_iv.set_xlabel("Voltage (V)")
ax_iv.set_ylabel("Current (A)")
ax_iv.grid(True, linestyle='--', alpha=0.5)

ax_pv.set_title("P-V Curve")
ax_pv.set_xlabel("Voltage (V)")
ax_pv.set_ylabel("Power (W)")
ax_pv.grid(True, linestyle='--', alpha=0.5)
ax_pv.legend(loc='upper left', fontsize='small')

# ==========================================
# 3. SLIDERS & BUTTONS
# ==========================================
sliders = []
def make_slider_ax(x, y):
    return plt.axes([x, y, 0.35, 0.03])

# Create Sliders (4 Left, 4 Right)
for idx in range(4):
    ax_s = make_slider_ax(0.08, 0.33 - (idx * 0.05))
    s = Slider(ax_s, f'S1-Mod{idx+1}', 0, 1200, valinit=1000, valstep=50)
    sliders.append(s)

for idx in range(4):
    ax_s = make_slider_ax(0.55, 0.33 - (idx * 0.05))
    s = Slider(ax_s, f'S2-Mod{idx+1}', 0, 1200, valinit=1000, valstep=50)
    sliders.append(s)

# Create Buttons (Bottom Area)
ax_reset = plt.axes([0.35, 0.05, 0.12, 0.05])
btn_reset = Button(ax_reset, 'Reset', color='lightgray', hovercolor='0.9')

ax_save = plt.axes([0.53, 0.05, 0.20, 0.05])
btn_save = Button(ax_save, 'Save Snapshot', color='lightblue', hovercolor='skyblue')

# ==========================================
# 4. UPDATE & CALLBACK LOGIC
# ==========================================
def update(val):
    # 1. Simulate
    current_G = [s.val for s in sliders]
    v_new, i_new, p_new = simulate_interactive(current_G)
    
    # 2. Update Lines
    line_iv.set_ydata(i_new)
    line_iv.set_xdata(v_new)
    line_pv.set_ydata(p_new)
    line_pv.set_xdata(v_new)
    
    # 3. Peak Detection
    # Distance=10 corresponds to ~3V separation in 200pt resolution
    peak_indices, _ = find_peaks(p_new, height=5, distance=10)
    
    # Reset all annotations first
    ann_global.set_text("")
    scat_global.set_offsets(np.c_[[], []])
    scat_local.set_offsets(np.c_[[], []])
    for ann in ann_locals: ann.set_visible(False)

    if len(peak_indices) > 0:
        peak_v = v_new[peak_indices]
        peak_p = p_new[peak_indices]
        
        # Identify Global Peak
        g_idx_in_peaks = np.argmax(peak_p)
        g_v, g_p = peak_v[g_idx_in_peaks], peak_p[g_idx_in_peaks]
        
        # Update Global Display
        scat_global.set_offsets(np.c_[g_v, g_p])
        ann_global.set_text(f"GMPP\n{g_p:.0f}W")
        ann_global.xy = (g_v, g_p)
        
        # Identify Local Peaks
        mask = np.arange(len(peak_indices)) != g_idx_in_peaks
        l_v_list = peak_v[mask]
        l_p_list = peak_p[mask]
        
        # Update Local Display
        if len(l_v_list) > 0:
            scat_local.set_offsets(np.c_[l_v_list, l_p_list])
            
            # Update text for up to 3 local peaks
            for i, (lv, lp) in enumerate(zip(l_v_list, l_p_list)):
                if i < len(ann_locals):
                    ann_locals[i].set_text(f"{lp:.0f}W")
                    ann_locals[i].xy = (lv, lp)
                    ann_locals[i].set_visible(True)

    fig.canvas.draw_idle()

# Connect Sliders
for s in sliders:
    s.on_changed(update)

# Reset Callback
def reset_event(event):
    for s in sliders:
        s.reset()
btn_reset.on_clicked(reset_event)

# Save Callback
def save_event(event):
    current_G = [s.val for s in sliders]
    # Get high-res data for saving (optional: call simulate again or use current)
    # Using current displayed data is faster
    v_data = line_pv.get_xdata()
    i_data = line_iv.get_ydata()
    p_data = line_pv.get_ydata()
    
    # Find true peak for labeling
    g_p = np.max(p_data)
    
    snapshot = {
        "irradiance": current_G,
        "voltage": v_data,
        "current": i_data,
        "power": p_data,
        "global_peak_power": g_p
    }
    
    filename = "pv_snapshot.pkl"
    with open(filename, "wb") as f:
        pickle.dump(snapshot, f)
    
    # Visual Feedback (Print to console)
    print(f"✅ Snapshot saved! GMPP: {g_p:.1f}W | Pattern: {current_G}")

btn_save.on_clicked(save_event)

plt.show()