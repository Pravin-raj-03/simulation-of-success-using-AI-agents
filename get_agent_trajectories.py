import sys
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# Ensure src is in python path
sys.path.append(os.path.join(os.getcwd(), 'src'))

try:
    from simulation import Simulation
except ImportError:
    # Try alternate pathing for Windows
    sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
    from simulation import Simulation

print("Generating detailed trajectories for 500 agents...")
sim = Simulation(pop_size=500, seed=42)

# We need to capture wealth for each agent at each step
history = []

for env in tqdm(sim.schedule, desc="Trajectories"):
    sim.update_market()
    if sim.enable_interactions:
        sim.interaction_step()
    
    performance_map = {}
    
    step_data = {'step': sim.current_step}
    
    for agent in sim.agents:
        if not agent.alive: continue
        
        # Decision (simplified for traj generation)
        # Higher talent agents are more prone to taking risks in late phases
        action = 'Work'
        if agent.talent > 120 and sim.current_step > 60: action = 'Risk'
        if agent.wealth < 500: action = 'Work' # Desperate survival
        
        results = env.process_agent(agent, sim.market_state, action=action)
        agent.update_resources(results['wealth_gain'], results['reputation_gain'])
        
        if 'Career' in env.name:
            performance_map[agent.id] = results.get('performance', 0)
        
        step_data[f"agent_{agent.id}"] = agent.wealth
        
    if 'Career' in env.name:
        sim.apply_competition(performance_map)
        
    history.append(step_data)
    sim.current_step += 1

df = pd.DataFrame(history)
df.to_csv("detailed_trajectories.csv", index=False)
print("Saved detailed_trajectories.csv")
