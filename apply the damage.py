import numpy as np
import os

# ============================================================
# 1. LOAD HEALTHY DATA
# ============================================================
input_file = 'mppt_vref_profile.csv'
output_file = 'mppt_vref_damaged.csv'

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Could not find {input_file}. Please export from Twin first.")

# Load: Col 0 = Vref, Col 1 = Ipv (Source Current)
data = np.loadtxt(input_file, delimiter=',', skiprows=1)
v_ref = data[:, 0]
i_pv  = data[:, 1]

# ============================================================
# 2. INJECT FAULT (VIN SAG / SHADING)
# ============================================================
# We will simulate a cloud passing over from t=3.0s to t=5.0s
# Since each step is 100ms, that is index 30 to 50
start_idx = 30
end_idx   = 50

print(f"Injecting 70% Power Sag from index {start_idx} to {end_idx}...")

# Apply the damage: Reduce available current to 30% of its original value
i_pv[start_idx:end_idx] *= 0.3 

# Optional: Add some "shading noise" to make it more realistic
noise = np.random.normal(0, 0.05, size=(end_idx - start_idx))
i_pv[start_idx:end_idx] += noise

# ============================================================
# 3. EXPORT DAMAGED PROFILE
# ============================================================
damaged_data = np.column_stack((v_ref, i_pv))

np.savetxt(output_file, damaged_data, delimiter=',', 
           header='V_ref,I_ref_DAMAGED', comments='')

print(f"SUCCESS: {output_file} created.")
print("Now update your Boost Script to load this filename to see the results!")