import subprocess
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

POP_SIZE = 100000
SEEDS = [10, 20, 30]

print(f"Running massive scale simulation: {POP_SIZE} agents across {len(SEEDS)} seeds.")

all_wealths = []

for seed in SEEDS:
    print(f"\n--- Running Seed {seed} ---")
    
    # We use main.py to run the simulation
    # Using python directly to see output stream
    cmd = [os.path.join(".venv", "Scripts", "python"), "main.py", "--pop_size", str(POP_SIZE), "--seed", str(seed)]
    subprocess.run(cmd, check=True)
    
    # Read generated CSV
    csv_file = f"simulation_results_seed_{seed}_agents.csv"
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        if 'wealth' in df.columns:
            wealth = df['wealth'].values
            all_wealths.append(wealth)
            print(f"Loaded {len(wealth)} agents from seed {seed}")
        else:
            print(f"Error: No wealth columns in {csv_file}")
    else:
        print(f"Error: {csv_file} not generated.")

if not all_wealths:
    print("No data collected.")
    exit(1)

# Aggregate all wealths
combined_wealth = np.concatenate(all_wealths)
combined_wealth = np.sort(combined_wealth)
print(f"\nTotal agents in combined dataset: {len(combined_wealth)}")


total_wealth = combined_wealth.sum()
n = len(combined_wealth)

n_55 = int(0.55 * n)
n_88 = int(0.88 * n)
n_99 = int(0.99 * n)

wealth_55 = combined_wealth[:n_55].sum()
wealth_33 = combined_wealth[n_55:n_88].sum()
wealth_11 = combined_wealth[n_88:n_99].sum()
wealth_1 = combined_wealth[n_99:].sum()

share_55 = wealth_55 / total_wealth * 100
share_33 = wealth_33 / total_wealth * 100
share_11 = wealth_11 / total_wealth * 100
share_1 = wealth_1 / total_wealth * 100

print("="*40)
print(f"AGGREGATED SIMULATION DATA (N={len(combined_wealth)})")
print(f"Top 1%: {share_1:.1f}%")
print(f"Next 11%: {share_11:.1f}%")
print(f"Next 33%: {share_33:.1f}%")
print(f"Bottom 55%: {share_55:.1f}%")
print("="*40)

# Plotting 2D Stacked Bars (Clean Version)
# Invert correctly: Bottom to Top (so Blue Elite is at the Peak)
pop_shares_inv = [55, 33, 11, 1]
wealth_shares_inv = [share_55, share_33, share_11, share_1]
labels_inv = ['Bottom 55% Lower Income', 'Next 33% Working Class', 'Next 11% Upper-Middle', 'Top 1% Elite']
colors_inv = ['#c0504d', '#f79646', '#9bbb59', '#4f81bd'] # Red, Orange, Green, Blue

fig, ax = plt.subplots(figsize=(8, 8))

width = 0.6
bottom_pop = 0
bottom_wealth = 0

categories = ['Population Percentage (%)', 'Wealth Share (%)']

for i in range(4):
    # Population Bar
    ax.bar(categories[0], pop_shares_inv[i], width, bottom=bottom_pop, color=colors_inv[i], label=labels_inv[i])
    ax.text(0, bottom_pop + pop_shares_inv[i]/2, f"{pop_shares_inv[i]}%", ha='center', va='center', color='black', fontweight='bold', fontsize=12)
    bottom_pop += pop_shares_inv[i]

    # Wealth Bar
    ax.bar(categories[1], wealth_shares_inv[i], width, bottom=bottom_wealth, color=colors_inv[i])
    # Label for Wealth
    val = wealth_shares_inv[i]
    if val > 2:
        ax.text(1, bottom_wealth + val/2, f"{val:.1f}%", ha='center', va='center', color='black', fontweight='bold', fontsize=12)
    elif val > 0:
        ax.text(1, bottom_wealth + val/2, f"{val:.1f}%", ha='center', va='bottom', color='black', fontweight='bold', fontsize=10)
    bottom_wealth += val

# Aesthetics
ax.set_ylim(0, 100)
ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title(f'Aggregated Macro-Simulation Wealth Distribution (N={len(combined_wealth)})', fontsize=14, pad=20)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=10)

plt.tight_layout()
plt.savefig('mega_simulation_wealth_groups.png', dpi=300)
print("Successfully generated mega_simulation_wealth_groups.png (2D Clean Version)")
