import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob

files = glob.glob('simulation_results_*.csv')
if not files:
    print("CSV not found. Please run main.py first.")
    exit(1)

df = pd.read_csv(files[0])
wealth_cols = [c for c in df.columns if 'wealth' in c]
if not wealth_cols:
    print("No wealth columns found in CSV.")
    print(df.columns)
    exit(1)

wealth_col = wealth_cols[-1]
wealth = df[wealth_col].values
wealth = np.sort(wealth)

total_wealth = wealth.sum()
n = len(wealth)

n_55 = int(0.55 * n)
n_88 = int(0.88 * n)
n_99 = int(0.99 * n)

wealth_55 = wealth[:n_55].sum()
wealth_33 = wealth[n_55:n_88].sum()
wealth_11 = wealth[n_88:n_99].sum()
wealth_1 = wealth[n_99:].sum()

share_55 = wealth_55 / total_wealth * 100
share_33 = wealth_33 / total_wealth * 100
share_11 = wealth_11 / total_wealth * 100
share_1 = wealth_1 / total_wealth * 100

print("="*40)
print("REAL-WORLD DATA (2020)")
print("Top 1%: 46%")
print("Next 11%: 39%")
print("Next 33%: 14%")
print("Bottom 55%: 1%")
print("="*40)
print("SIMULATION DATA")
print(f"Top 1%: {share_1:.1f}%")
print(f"Next 11%: {share_11:.1f}%")
print(f"Next 33%: {share_33:.1f}%")
print(f"Bottom 55%: {share_55:.1f}%")
print("="*40)

categories = ['Percentages of Agents', 'Wealth Share']
pop_shares = [1, 11, 33, 55]
wealth_shares = [share_1, share_11, share_33, share_55]

fig, ax = plt.subplots(figsize=(7, 7))

width = 0.6
bottom_pop = 0
bottom_wealth = 0

colors = ['#4f81bd', '#9bbb59', '#f79646', '#c0504d']
labels = ['Top 1% Elite', 'Next 11% Upper-Middle', 'Next 33% Working Class', 'Bottom 55% Lower Income']

for i in range(4):
    ax.bar(categories[0], pop_shares[i], width, bottom=bottom_pop, color=colors[i], label=labels[i])
    ax.text(0, bottom_pop + pop_shares[i]/2, f"{pop_shares[i]}%", ha='center', va='center', color='black', fontweight='bold')
    bottom_pop += pop_shares[i]

    ax.bar(categories[1], wealth_shares[i], width, bottom=bottom_wealth, color=colors[i])
    if wealth_shares[i] > 2: # Only print label if share > 2% to fit text
        ax.text(1, bottom_wealth + wealth_shares[i]/2, f"{wealth_shares[i]:.0f}%", ha='center', va='center', color='black', fontweight='bold')
    else:
        ax.text(1, bottom_wealth + wealth_shares[i]/2, f"{wealth_shares[i]:.0f}%", ha='center', va='bottom', color='black', fontweight='bold')
    bottom_wealth += wealth_shares[i]

ax.set_ylim(0, 100)
ax.set_ylabel('Percentage (%)')
ax.set_title('Simulation Wealth Distribution (Terminal State vs Population)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)

plt.tight_layout()
plt.savefig('simulation_wealth_groups.png', dpi=300)
print("Successfully generated simulation_wealth_groups.png")
