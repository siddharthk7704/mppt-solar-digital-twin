import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.signal import find_peaks
import time

# ==========================================
# 1. PHYSICS ENGINE (unchanged)
# ==========================================
I_SC_REF = 1.485
V_OC_REF = 14.4
N_CELLS  = 36
G_REF    = 1000.0
T_OP     = 25.0
K_B      = 1.380649e-23
Q_E      = 1.602176e-19
T_K      = 273.15 + T_OP
n        = 1.25
Rs       = 0.15
Rsh      = 500.0
V_BYPASS = 0.5
V_BLOCKING = 0.1
Vt_mod   = N_CELLS * n * (K_B * T_K) / Q_E
Io       = (I_SC_REF - V_OC_REF/Rsh) * np.exp(-V_OC_REF/Vt_mod)

def solve_module_voltage(current, irradiance):
    I_ph = I_SC_REF * (irradiance / G_REF)
    v_guess = -1.0 if current > I_ph else 12.0
    for _ in range(3):
        exp_term = np.exp((v_guess + current * Rs) / Vt_mod)
        f_val    = I_ph - Io*(exp_term-1) - (v_guess+current*Rs)/Rsh - current
        df_val   = -(Io/Vt_mod)*exp_term - 1.0/Rsh
        v_guess -= f_val / df_val
    return max(v_guess, -V_BYPASS)

def simulate_string(irradiances, i_sweep):
    v_string = np.zeros_like(i_sweep)
    for idx, I in enumerate(i_sweep):
        v_string[idx] = sum(solve_module_voltage(I, G) for G in irradiances)
    v_string -= V_BLOCKING
    return v_string

def simulate_interactive(G_list):
    i_sweep  = np.linspace(0, 2.2, 150)
    v_str1   = simulate_string(G_list[0:4], i_sweep)
    v_str2   = simulate_string(G_list[4:8], i_sweep)
    common_v = np.linspace(0, 60, 150)

    def get_current(v_curve, i_curve, v_axis):
        valid = v_curve > -10
        if np.sum(valid) < 2: return np.zeros_like(v_axis)
        return np.interp(v_axis, v_curve[valid][::-1],
                         i_curve[valid][::-1], left=0, right=0)

    i_total = get_current(v_str1, i_sweep, common_v) + \
              get_current(v_str2, i_sweep, common_v)
    p_array = common_v * i_total
    p_array[p_array < 0] = 0
    return common_v, p_array

# ==========================================
# 2. NEURAL NETWORK MPPT
# ==========================================
# Architecture: 3 inputs → 16 → 16 → 1 output
# Inputs:  [v_norm, p_norm, dp_norm]   ← current state
# Output:  delta_v                     ← how much to move voltage
#
# The NN is trained BEFORE each run using supervised data
# generated from the P-V curve itself.
# Training cost is measured and reported — this is the key
# computational expense that P&O completely avoids.

import numpy as np
import matplotlib.pyplot as plt
import time

class NeuralMPPT:
    def __init__(self, hidden=10, lr=0.015, epochs=1000):
        self.lr     = lr
        self.epochs = epochs

        # Weights: 2→10→1
        self.W1 = np.random.randn(hidden, 2) * 0.1 
        self.b1 = np.zeros(hidden)
        self.W3 = np.random.randn(1, hidden) * 0.1
        self.b3 = np.zeros(1)

        # State memory
        self.prev_p   = 0.0
        self.v_max    = 58.0
        self.p_max    = 160.0
        self.step_size= 1.5

        # Cost & Graph tracking
        self.train_time_ms  = 0.0
        self.train_samples  = 0
        self.total_flops    = 0
        self.inference_times= []
        
        # --- NEW: History for MATLAB graphs ---
        self.history = {'train_mse': [], 'val_mse': [], 'test_mse': []}
        self.best_val_epoch = 0
        self.best_val_mse = float('inf')
        self.data_splits = {} # To hold predictions for regression plot

    def _relu(self, x):  return np.maximum(0, x)
    def _tanh(self, x):  return np.tanh(x)
    def _drelu(self, x): return (x > 0).astype(float)
    def _dtanh(self, x): return 1 - np.tanh(x)**2

    def _forward(self, x):
        z1  = self.W1 @ x + self.b1
        a1  = self._relu(z1)
        z3  = self.W3 @ a1 + self.b3
        out = self._tanh(z3)
        return out[0], (x, z1, a1, z3)

    def _backward(self, cache, target):
        x, z1, a1, z3 = cache
        out = self._tanh(z3)

        dL_dout = 2 * (out - target)
        dout_dz3= self._dtanh(z3)
        dL_dz3  = dL_dout * dout_dz3

        dL_dW3  = dL_dz3[:, None] * a1[None, :] 
        dL_db3  = dL_dz3
        dL_da1  = self.W3.T @ dL_dz3            
        dL_dz1  = dL_da1 * self._drelu(z1)      
        dL_dW1  = dL_dz1[:, None] * x[None, :]
        dL_db1  = dL_dz1

        self.W3 -= self.lr * dL_dW3
        self.b3 -= self.lr * dL_db3
        self.W1 -= self.lr * dL_dW1
        self.b1 -= self.lr * dL_db1

    def _evaluate_mse(self, X, y):
        """Helper to calculate MSE for a dataset"""
        if len(X) == 0: return 0.0
        mse = 0.0
        for i in range(len(X)):
            out, _ = self._forward(X[i])
            mse += (out - y[i][0])**2
        return mse / len(X)

    def train(self, v_curve, p_curve):
        t_start = time.perf_counter()

        vmpp_idx = np.argmax(p_curve)
        Vmpp     = v_curve[vmpp_idx]
        Pmpp     = p_curve[vmpp_idx]
        if Pmpp < 1e-3: return

        self.p_max = max(Pmpp * 1.1, 1.0)

        n_samples = 400
        v_samples = np.linspace(2, 58, n_samples)
        p_samples = np.interp(v_samples, v_curve, p_curve)

        X_all = []
        y_all = []
        for i in range(1, n_samples - 1):
            x = np.array([v_samples[i] / self.v_max, p_samples[i] / self.p_max])
            direction = np.sign(Vmpp - v_samples[i])
            dist_norm = abs(Vmpp - v_samples[i]) / self.v_max
            target    = direction * min(dist_norm * 2, 1.0)
            X_all.append(x)
            y_all.append(np.array([target]))

        X_all = np.array(X_all)
        y_all = np.array(y_all)
        self.train_samples = len(X_all)

        # --- NEW: Data Splitting (70% Train, 15% Val, 15% Test) ---
        indices = np.arange(self.train_samples)
        np.random.shuffle(indices)
        
        tr_split = int(0.70 * self.train_samples)
        val_split = int(0.85 * self.train_samples)
        
        idx_tr = indices[:tr_split]
        idx_val = indices[tr_split:val_split]
        idx_te = indices[val_split:]
        
        X_tr, y_tr = X_all[idx_tr], y_all[idx_tr]
        X_val, y_val = X_all[idx_val], y_all[idx_val]
        X_te, y_te = X_all[idx_te], y_all[idx_te]

        # Reset history
        self.history = {'train_mse': [], 'val_mse': [], 'test_mse': []}
        self.best_val_mse = float('inf')

        # SGD training loop with MSE tracking
        for epoch in range(self.epochs):
            # 1. Shuffle and train on Training set only
            np.random.shuffle(idx_tr)
            for i in idx_tr:
                out, cache = self._forward(X_all[i])
                self._backward(cache, y_all[i])
            
            # 2. Track MSE for MATLAB plots
            mse_tr = self._evaluate_mse(X_tr, y_tr)
            mse_val = self._evaluate_mse(X_val, y_val)
            mse_te = self._evaluate_mse(X_te, y_te)
            
            self.history['train_mse'].append(mse_tr)
            self.history['val_mse'].append(mse_val)
            self.history['test_mse'].append(mse_te)
            
            if mse_val < self.best_val_mse:
                self.best_val_mse = mse_val
                self.best_val_epoch = epoch

        self.train_time_ms = (time.perf_counter() - t_start) * 1000
        flops_per_pass = 2 * (2*10 + 10*1)
        self.total_flops = flops_per_pass * len(X_tr) * self.epochs

        # Generate final predictions for the regression plots
        self.data_splits = {
            'Train': (y_tr.flatten(), np.array([self._forward(x)[0] for x in X_tr])),
            'Validation': (y_val.flatten(), np.array([self._forward(x)[0] for x in X_val])),
            'Test': (y_te.flatten(), np.array([self._forward(x)[0] for x in X_te])),
            'All': (y_all.flatten(), np.array([self._forward(x)[0] for x in X_all]))
        }

    def decide(self, curr_v, curr_p):
        t0 = time.perf_counter()
        x  = np.array([curr_v / self.v_max, curr_p / self.p_max])
        out, _ = self._forward(x)
        delta_v = out * self.step_size * 2
        next_v  = float(np.clip(curr_v + delta_v, 0.0, 58.0))
        self.prev_p = curr_p
        self.inference_times.append((time.perf_counter() - t0) * 1e6)
        return next_v

    def print_cost_report(self):
        # (Keep your existing print_cost_report logic here)
        pass

    # ==========================================
    # --- NEW: MATLAB STYLE GRAPH GENERATOR ---
    # ==========================================
    def show_matlab_graphs(self):
        """Generates the MATLAB-style Performance and Regression plots"""
        if not self.history['train_mse']:
            print("Model not trained yet!")
            return

        # ---- FIGURE 1: Best Validation Performance ----
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        epochs_arr = np.arange(self.epochs)
        
        ax1.semilogy(epochs_arr, self.history['train_mse'], color='blue', lw=2, label='Train')
        ax1.semilogy(epochs_arr, self.history['val_mse'], color='green', lw=2, label='Validation')
        ax1.semilogy(epochs_arr, self.history['test_mse'], color='red', lw=2, label='Test')
        
        # Best epoch marker
        ax1.axvline(self.best_val_epoch, color='green', ls='--', lw=2, label='Best')
        ax1.axhline(self.best_val_mse, color='green', ls='--', lw=2)
        ax1.plot(self.best_val_epoch, self.best_val_mse, marker='o', color='green', fillstyle='none', markersize=12, markeredgewidth=2)
        
        ax1.set_title(f"Best Validation Performance is {self.best_val_mse:.6f} at epoch {self.best_val_epoch}", fontweight='bold')
        ax1.set_xlabel(f"{self.epochs} Epochs", fontweight='bold')
        ax1.set_ylabel("Mean Squared Error (mse)", fontweight='bold')
        ax1.grid(True, which="both", ls="--", alpha=0.5)
        ax1.legend(loc='upper right', framealpha=1.0, edgecolor='black')

        # ---- FIGURE 2: Regression Plots ----
        fig2, axs = plt.subplots(2, 2, figsize=(10, 9))
        fig2.subplots_adjust(hspace=0.3, wspace=0.3)
        
        titles = ['Train', 'Validation', 'Test', 'All']
        axes_list = [axs[0,0], axs[0,1], axs[1,0], axs[1,1]]
        colors = ['blue', 'green', 'red', 'gray']

        for i, key in enumerate(titles):
            ax = axes_list[i]
            target, output = self.data_splits[key]
            
            # Regression math
            m, c = np.polyfit(target, output, 1)
            R = np.corrcoef(target, output)[0, 1]
            
            # Scatter and lines
            ax.scatter(target, output, facecolors='none', edgecolors='black', label='Data')
            
            line_x = np.array([min(target), max(target)])
            ax.plot(line_x, m*line_x + c, color=colors[i], lw=2, label='Fit')
            ax.plot(line_x, line_x, color='black', ls=':', lw=2, label='Y = T')
            
            # Formatting
            ax.set_title(f"{key}ing: R={R:.5f}" if key != 'All' else f"{key}: R={R:.5f}", fontweight='bold')
            ax.set_xlabel("Target", fontweight='bold')
            
            sign = "+" if c >= 0 else "-"
            ax.set_ylabel(f"Output ~= {m:.2g}*Target {sign} {abs(c):.2g}", fontweight='bold')
            ax.legend(loc='upper left', framealpha=1.0, edgecolor='black')
            ax.grid(False)

        plt.show()
# ==========================================
# 3. STANDARD P&O (for comparison)
# ==========================================
class PnO_Algorithm:
    def __init__(self, step_size=1.5):
        self.step_size = step_size
        self.prev_p    = 0.0
        self.direction = 1
        self.step_times= []

    def decide(self, curr_v, curr_p):
        t0 = time.perf_counter()
        dp = curr_p - self.prev_p
        if dp < 0: self.direction *= -1
        next_v = float(np.clip(curr_v + self.direction*self.step_size,
                                0.0, 58.0))
        self.prev_p = curr_p
        self.step_times.append((time.perf_counter() - t0) * 1e6)
        return next_v

    def print_cost_report(self):
        arr = np.array(self.step_times)
        print()
        print("=" * 54)
        print("  P&O COMPUTATIONAL COST REPORT")
        print("=" * 54)
        print(f"  Training time  : 0 ms")
        print(f"  Training FLOPs : 0")
        if len(arr) > 0:
            print(f"  Step time      : {np.mean(arr):.2f} µs (mean)")
            print(f"  Step time      : {np.max(arr):.2f} µs (max)")
        print(f"  Memory         : ~40 bytes")
        print(f"  Adapts online  : yes — no retraining needed")
        print("=" * 54)

# ==========================================
# 4. SIMULATION RUNNER
# ==========================================
def run_simulation_nn(v_curve, p_curve, start_v=5.0, steps=80):
    """Run NN MPPT. Trains first, then runs inference for each step."""
    agent = NeuralMPPT(hidden=10, lr=0.015, epochs=1000) # Updated instantiation

    # Train on current curve — THIS is the expensive part
    agent.train(v_curve, p_curve)

    v_log = [start_v]
    p_log = [float(np.interp(start_v, v_curve, p_curve))]
    agent.prev_p = p_log[0] - 1.0
    curr_v = start_v

    for _ in range(steps):
        curr_p = float(np.interp(curr_v, v_curve, p_curve))
        next_v = agent.decide(curr_v, curr_p)
        curr_v = next_v
        v_log.append(curr_v)
        p_log.append(curr_p)

    agent.print_cost_report()
    return v_log, p_log, agent

def run_simulation_pno(v_curve, p_curve, start_v=5.0, steps=80):
    """Run standard P&O. Zero training cost."""
    agent = PnO_Algorithm(step_size=1.5)
    agent.prev_p  = float(np.interp(start_v, v_curve, p_curve)) - 1.0

    v_log = [start_v]
    p_log = [float(np.interp(start_v, v_curve, p_curve))]
    curr_v = start_v

    for _ in range(steps):
        curr_p = float(np.interp(curr_v, v_curve, p_curve))
        next_v = agent.decide(curr_v, curr_p)
        curr_v = next_v
        v_log.append(curr_v)
        p_log.append(curr_p)

    agent.print_cost_report()
    return v_log, p_log

# ==========================================
# 5. PLOTTING
# ==========================================
plt.close('all')
init_G = [1000] * 8

fig, axes = plt.subplots(1, 3, figsize=(14, 6))
plt.subplots_adjust(bottom=0.45, wspace=0.35)

ax_pv, ax_nn, ax_pno = axes

# PV curve panel
v_axis, p_axis = simulate_interactive(init_G)
line_pv,    = ax_pv.plot(v_axis, p_axis, color='#999999', lw=2, label='PV Curve')
scat_global = ax_pv.scatter([], [], color='red',    s=100, zorder=10, label='Global Peak')
scat_local  = ax_pv.scatter([], [], color='green',  s=60,  zorder=10, label='Local Peak')
scat_nn     = ax_pv.scatter([], [], color='#a78bfa', s=120, marker='X',
                             zorder=15, label='NN final')
scat_pno    = ax_pv.scatter([], [], color='#fbbf24', s=120, marker='D',
                             zorder=14, label='P&O final')
ax_pv.set_title("P-V Curve")
ax_pv.set_xlabel("Voltage (V)"); ax_pv.set_ylabel("Power (W)")
ax_pv.set_ylim(0, 160)
ax_pv.grid(True, ls='--', alpha=0.5)
ax_pv.legend(loc='upper left', fontsize='small')

# NN tracking panel
line_nn_v, = ax_nn.plot([], [], color='#a78bfa', lw=1.5, label='NN voltage')
line_nn_p, = ax_nn.plot([], [], color='#a78bfa', lw=2, ls='--', alpha=0.7,
                         label='NN power')
line_nn_tgt,= ax_nn.plot([], [], color='red', ls=':', lw=1, label='True max')
ax_nn.set_title("Neural Network MPPT")
ax_nn.set_xlabel("Step"); ax_nn.set_ylabel("V / W")
ax_nn.set_ylim(0, 160); ax_nn.set_xlim(0, 82)
ax_nn.grid(True, ls='--', alpha=0.5)
ax_nn.legend(loc='lower right', fontsize='small')
txt_nn = ax_nn.text(0.5, 0.92, "", transform=ax_nn.transAxes,
                    ha='center', fontsize=8, fontweight='bold',
                    bbox=dict(facecolor='white', alpha=0.85))
txt_nn_cost = ax_nn.text(0.5, 0.07, "", transform=ax_nn.transAxes,
                          ha='center', fontsize=7.5,
                          bbox=dict(facecolor='#fff3cd', alpha=0.9))

# P&O tracking panel
line_pno_v, = ax_pno.plot([], [], color='#fbbf24', lw=1.5, label='P&O voltage')
line_pno_p, = ax_pno.plot([], [], color='#fbbf24', lw=2, ls='--', alpha=0.7,
                           label='P&O power')
line_pno_tgt,= ax_pno.plot([], [], color='red', ls=':', lw=1, label='True max')
ax_pno.set_title("Standard P&O MPPT")
ax_pno.set_xlabel("Step"); ax_pno.set_ylabel("V / W")
ax_pno.set_ylim(0, 160); ax_pno.set_xlim(0, 82)
ax_pno.grid(True, ls='--', alpha=0.5)
ax_pno.legend(loc='lower right', fontsize='small')
txt_pno = ax_pno.text(0.5, 0.92, "", transform=ax_pno.transAxes,
                      ha='center', fontsize=8, fontweight='bold',
                      bbox=dict(facecolor='white', alpha=0.85))
txt_pno_cost = ax_pno.text(0.5, 0.07, "", transform=ax_pno.transAxes,
                            ha='center', fontsize=7.5,
                            bbox=dict(facecolor='#d4edda', alpha=0.9))

# Sliders
sliders = []
def make_slider_ax(x, y):
    return plt.axes([x, y, 0.35, 0.03])

for idx in range(4):
    ax_s = make_slider_ax(0.08, 0.33 - idx*0.05)
    s = Slider(ax_s, f'S1-M{idx+1}', 0, 1200, valinit=1000)
    sliders.append(s)
for idx in range(4):
    ax_s = make_slider_ax(0.55, 0.33 - idx*0.05)
    s = Slider(ax_s, f'S2-M{idx+1}', 0, 1200, valinit=1000)
    sliders.append(s)

# ==========================================
# 6. UPDATE
# ==========================================
def update(val):
    G_list   = [s.val for s in sliders]
    v_curve, p_curve = simulate_interactive(G_list)

    # Find peaks
    peak_idx, _ = find_peaks(p_curve, height=5, distance=10)
    gmpp_val = 0.0
    if len(peak_idx) > 0:
        gi = np.argmax(p_curve[peak_idx])
        gmpp_val = p_curve[peak_idx[gi]]
        scat_global.set_offsets([[v_curve[peak_idx[gi]], gmpp_val]])
        mask = np.arange(len(peak_idx)) != gi
        if any(mask):
            scat_local.set_offsets(
                np.c_[v_curve[peak_idx][mask], p_curve[peak_idx][mask]])
        else:
            scat_local.set_offsets(np.empty((0, 2)))
    else:
        scat_global.set_offsets(np.empty((0, 2)))
        scat_local.set_offsets(np.empty((0, 2)))

    line_pv.set_data(v_curve, p_curve)

    # Run NN MPPT (includes training)
    t_nn_total = time.perf_counter()
    v_nn, p_nn, nn_agent = run_simulation_nn(v_curve, p_curve)
    nn_total_ms = (time.perf_counter() - t_nn_total) * 1000

    # Run P&O
    t_pno_total = time.perf_counter()
    v_pno, p_pno = run_simulation_pno(v_curve, p_curve)
    pno_total_ms = (time.perf_counter() - t_pno_total) * 1000

    # Efficiencies
    eff_nn  = (p_nn[-1]  / gmpp_val * 100) if gmpp_val > 0 else 0
    eff_pno = (p_pno[-1] / gmpp_val * 100) if gmpp_val > 0 else 0

    steps = np.arange(len(v_nn))

    # Update NN panel
    line_nn_v.set_data(steps, v_nn)
    line_nn_p.set_data(steps, p_nn)
    line_nn_tgt.set_data([0, len(v_nn)], [gmpp_val, gmpp_val])
    scat_nn.set_offsets([[v_nn[-1], p_nn[-1]]])

    c_nn = '#ccffcc' if eff_nn > 98 else '#fffacd' if eff_nn > 85 else '#ffcccc'
    txt_nn.set_text(f"NN efficiency: {eff_nn:.1f}%")
    txt_nn.set_backgroundcolor(c_nn)
    txt_nn_cost.set_text(
        f"⚠ Training: {nn_agent.train_time_ms:.0f}ms  "
        f"| Total: {nn_total_ms:.0f}ms  "
        f"| FLOPs: {nn_agent.total_flops:,}"
    )

    # Update P&O panel
    line_pno_v.set_data(steps, v_pno)
    line_pno_p.set_data(steps, p_pno)
    line_pno_tgt.set_data([0, len(v_pno)], [gmpp_val, gmpp_val])
    scat_pno.set_offsets([[v_pno[-1], p_pno[-1]]])

    c_pno = '#ccffcc' if eff_pno > 98 else '#fffacd' if eff_pno > 85 else '#ffcccc'
    txt_pno.set_text(f"P&O efficiency: {eff_pno:.1f}%")
    txt_pno.set_backgroundcolor(c_pno)
    txt_pno_cost.set_text(
        f"✓ Training: 0ms  "
        f"| Total: {pno_total_ms:.1f}ms  "
        f"| FLOPs: 0"
    )

    # Print comparison
    print(f"\n  NN  : {eff_nn:.1f}%  "
          f"train={nn_agent.train_time_ms:.0f}ms  "
          f"total={nn_total_ms:.0f}ms  "
          f"FLOPs={nn_agent.total_flops:,}")
    print(f"  P&O : {eff_pno:.1f}%  "
          f"train=0ms  "
          f"total={pno_total_ms:.1f}ms  "
          f"FLOPs=0")
    print(f"  NN is {nn_total_ms/pno_total_ms:.0f}x slower total  "
          f"| efficiency diff = {eff_nn-eff_pno:+.1f}%")

    fig.canvas.draw_idle()

for s in sliders: s.on_changed(update)

ax_rst = plt.axes([0.45, 0.02, 0.1, 0.04])
btn_rst = Button(ax_rst, 'Reset', color='lightgray')
def reset(event):
    for s in sliders: s.reset()
btn_rst.on_clicked(reset)
# --- NEW: Button to trigger MATLAB graphs ---
ax_matlab = plt.axes([0.65, 0.02, 0.2, 0.04])
btn_matlab = Button(ax_matlab, 'Show MATLAB Graphs', color='lightblue')

def show_graphs(event):
    # Retrieve the last trained Neural Agent from the update loop scope
    # Since update() is called on start, nn_agent will exist in locals/globals 
    # but to be safe, we will re-run the simulation silently to grab the agent
    G_list   = [s.val for s in sliders]
    v_curve, p_curve = simulate_interactive(G_list)
    print("Generating MATLAB plots... (this takes a few seconds to evaluate)")
    _, _, current_nn_agent = run_simulation_nn(v_curve, p_curve)
    current_nn_agent.show_matlab_graphs()

btn_matlab.on_clicked(show_graphs)
# --------------------------------------------

update(0)
plt.show()