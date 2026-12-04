import pandas as pd
import numpy as np
import glob

files = [
    "simulation_results_seed_10_agents.csv",
    "simulation_results_seed_20_agents.csv",
    "simulation_results_seed_30_agents.csv"
]

all_agents = []
for f in files:
    df = pd.read_csv(f)
    all_agents.append(df)

df = pd.concat(all_agents)
print("Columns:", df.columns.tolist())

# Total Wealth Distribution
total_wealth = df['wealth'].sum()
sorted_wealth = df['wealth'].sort_values(ascending=False)
n = len(df)

top_1_pct = sorted_wealth.iloc[:int(0.01 * n)].sum()
top_12_pct = sorted_wealth.iloc[:int(0.12 * n)].sum()
top_45_pct = sorted_wealth.iloc[:int(0.45 * n)].sum()

next_11_pct = top_12_pct - top_1_pct
next_33_pct = top_45_pct - top_12_pct
bottom_55_pct = total_wealth - top_45_pct

print(f"Top 1% Wealth Share: {top_1_pct / total_wealth * 100:.2f}%")
print(f"Next 11% Wealth Share: {next_11_pct / total_wealth * 100:.2f}%")
print(f"Next 33% Wealth Share: {next_33_pct / total_wealth * 100:.2f}%")
print(f"Bottom 55% Wealth Share: {bottom_55_pct / total_wealth * 100:.2f}%")

# Archetypes
# iq_talent, adaptability, stamina, luck_profile, wealth
archetypes = {
    "Unlucky Genius": df[(df['talent'] > 130) & (df['luck'] < 0.2)],
    "Fortunate Elite": df[(df['talent'] > 130) & (df['luck'] > 0.8)],
    "Lucky Mediocre": df[(df['talent'].between(95, 105)) & (df['luck'] > 0.9)],
    "Rigid Savant": df[(df['talent'] > 130) & (df['adaptability'] < 20)],
    "Doomed Average": df[(df['talent'].between(90, 110)) & (df['luck'] < 0.2)]
}

print(f"Global Max Wealth: ${df['wealth'].max() / 1e6:.2f}M")

for name in ["Unlucky Genius", "Fortunate Elite", "Lucky Mediocre", "Rigid Savant", "Doomed Average"]:
    group = archetypes[name]
    avg_wealth = group['wealth'].mean() / 1e6
    max_wealth = group['wealth'].max() / 1e6
    count = len(group)
    print(f"{name}: Count={count}, Avg=${avg_wealth:.2f}M, Max=${max_wealth:.2f}M")
