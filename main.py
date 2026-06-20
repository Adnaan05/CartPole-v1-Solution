from agent import QLearningAgent
from simulation import run_training, run_infinite_visual_showcase

def main():
    # 1. Instantiate the AI Agent with your winning (5, 5, 8, 5) configuration
    agent = QLearningAgent(
        num_buckets=(5, 5, 8, 5), 
        num_actions=2,
        alpha=0.05,
        gamma=0.99,
        epsilon_decay=0.998
    )
    
    # 2. Check for existing weights to save time
    weights_filename = "best_q_table.npy"
    weights_loaded = agent.load_brain(weights_filename)
    
    if not weights_loaded:
        # If no brain file exists, train a new one from scratch
        run_training(agent, total_episodes=5000)
        # Immediately save it so you don't have to train it again!
        agent.save_brain(weights_filename)
    else:
        print("Bypassing background training loop since an expert brain was detected.")
    
    # 3. Launch the endless game cycle demonstration with text alerts
    run_infinite_visual_showcase(agent)

if __name__ == "__main__":
    main()