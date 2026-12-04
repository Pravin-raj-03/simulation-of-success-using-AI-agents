import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import networkx as nx
import os

# Helper to find latest agent data
def get_latest_agent_data():
    files = [f for f in os.listdir('.') if f.endswith('_agents.csv')]
    if not files: return None
    return pd.read_csv(files[0])

# Helper to find latest step data
def get_latest_step_data():
    files = [f for f in os.listdir('.') if f.startswith('simulation_results_seed_') and not f.endswith('_agents.csv')]
    if not files: return None
    return pd.read_csv(files[0])

agent_df = get_latest_agent_data()
step_df = get_latest_step_data()

# 1. Trait Distribution vs Wealth Distribution
if agent_df is not None:
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    # Reconstruct the normal distribution we used
    mu_talent, std_talent = agent_df['talent'].mean(), agent_df['talent'].std()
    x = np.linspace(mu_talent - 3*std_talent, mu_talent + 3*std_talent, 100)
    plt.hist(agent_df['talent'], bins=30, density=True, color='blue', alpha=0.3, label='Talent (Simulated)')
    plt.plot(x, stats.norm.pdf(x, mu_talent, std_talent), 'b-', label='Normal Fit')
    plt.title('Initial Normal Trait Distribution')
    plt.xlabel('Talent Score')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    # Actual terminal wealth distribution
    wealth = agent_df['wealth'].values
    wealth = wealth[wealth > 0] # Filter for log plotting
    plt.hist(wealth, bins=np.logspace(np.log10(min(wealth)), np.log10(max(wealth)), 50), color='green', alpha=0.7)
    plt.xscale('log')
    plt.title('Terminal Wealth Distribution (Log-Scale)')
    plt.xlabel('Capital ($)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('trait_distribution.png', dpi=300)
    plt.close()

# 2. Q-Value / Concentration Convergence (using Gini as structural proxy)
if step_df is not None:
    plt.figure(figsize=(8, 5))
    plt.plot(step_df['step'], step_df['wealth_gini'], 'r-', linewidth=2, label='Wealth Gini Coefficient')
    plt.title('Structural Divergence (Inequality Growth) Over Time')
    plt.xlabel('Simulation Steps')
    plt.ylabel('Gini Index')
    plt.axvline(x=20, color='gray', linestyle=':', label='End Education')
    plt.axvline(x=60, color='k', linestyle=':', label='Start Opportunity Phase')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('q_value_convergence.png', dpi=300)
    plt.close()

# 3. Luck vs Wealth Scatter
if agent_df is not None:
    plt.figure(figsize=(8, 6))
    sample = agent_df.sample(min(2000, len(agent_df)))
    # Scatter luck vs wealth, coloring by wealth
    plt.scatter(sample['luck'], np.log10(sample['wealth'].clip(lower=1)), alpha=0.5, s=15, c=sample['luck'], cmap='coolwarm')
    plt.title('Luck Coefficient vs Terminal Log-Wealth')
    plt.xlabel('Luck Profile (Li)')
    plt.ylabel('Log10(Terminal Wealth)')
    plt.axvline(x=0.8, color='k', linestyle='--', label='Elite Entry Threshold')
    plt.colorbar(label='Luck Level')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('luck_vs_wealth_scatter.png', dpi=300)
    plt.close()

# 4. Individual Learning Wealth (Hockey stick)
if os.path.exists("detailed_trajectories.csv"):
    traj_df = pd.read_csv("detailed_trajectories.csv")
    plt.figure(figsize=(8, 5))
    agent_cols = [c for c in traj_df.columns if 'agent_' in c]
    
    # Pick top and bottom agents
    last_wealths = traj_df.iloc[-1][agent_cols]
    winners = last_wealths.nlargest(5).index
    losers = last_wealths.nsmallest(5).index
    
    for c in winners:
        plt.plot(traj_df['step'], traj_df[c].clip(lower=1), 'g-', alpha=0.8, linewidth=1.5)
    for c in losers:
        plt.plot(traj_df['step'], traj_df[c].clip(lower=1), 'r-', alpha=0.4, linewidth=1.0)
        
    plt.yscale('log')
    plt.title('Empirical Wealth Trajectories: The Hockey Stick Divergence')
    plt.xlabel('Simulation Step')
    plt.ylabel('Wealth ($) [Log Scale]')
    plt.grid(True, alpha=0.3)
    plt.savefig('individual_learning_wealth.png', dpi=300)
    plt.close()

# 5. Adaptability vs Luck Interaction
if agent_df is not None:
    plt.figure(figsize=(8, 6))
    plt.hexbin(agent_df['luck'], agent_df['adaptability'], C=agent_df['wealth'], gridsize=30, cmap='plasma', reduce_C_function=np.mean)
    plt.colorbar(label='Average Wealth at Node')
    plt.title('Interaction Surface: Impact of Luck and Adaptability on Wealth')
    plt.xlabel('Luck Profile (Li)')
    plt.ylabel('Adaptability (Ai)')
    plt.savefig('adaptability_vs_luck.png', dpi=300)
    plt.close()

# 6. Markov Diagram (Logic Chart - Keep Static for Conceptual Clarity)
plt.figure(figsize=(6, 6))
G = nx.DiGraph()
G.add_edge('BOOM', 'BOOM', weight=0.6)
G.add_edge('BOOM', 'NORMAL', weight=0.35)
G.add_edge('BOOM', 'RECESSION', weight=0.05)
G.add_edge('NORMAL', 'BOOM', weight=0.10)
G.add_edge('NORMAL', 'NORMAL', weight=0.80)
G.add_edge('NORMAL', 'RECESSION', weight=0.10)
G.add_edge('RECESSION', 'BOOM', weight=0.05)
G.add_edge('RECESSION', 'NORMAL', weight=0.35)
G.add_edge('RECESSION', 'RECESSION', weight=0.60)
pos = {'BOOM': (0, 1), 'NORMAL': (1, 1), 'RECESSION': (0.5, 0)}
nx.draw_networkx_nodes(G, pos, node_size=3000, node_color=['lightgreen', 'lightblue', 'salmon'])
nx.draw_networkx_labels(G, pos, font_weight='bold')
nx.draw_networkx_edges(G, pos, edgelist=G.edges(), edge_color='gray', arrows=True, arrowsize=20, connectionstyle='arc3, rad = 0.1')
edge_labels = {(u, v): f"{d['weight']}" for u, v, d in G.edges(data=True)}
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9, label_pos=0.3)
plt.title("Experimental Environment Markov Transition Matrix")
plt.axis('off')
plt.tight_layout()
plt.savefig('markov_diagram.png', dpi=300)
plt.close()

print("All empirical research figures regenerated successfully!")
