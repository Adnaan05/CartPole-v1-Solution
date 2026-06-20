import numpy as np
import random
import os  

class QLearningAgent:
    def __init__(self, num_buckets=(5, 5, 8, 5), num_actions=2, alpha=0.05, gamma=0.99, epsilon=1.0, epsilon_decay=0.998, min_epsilon=0.01):
        self.num_buckets = num_buckets
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        self.state_bounds = [
            [-2.4, 2.4],      
            [-1.0, 1.0],      
            [-0.209, 0.209],  
            [-1.5, 1.5]       
        ]
        
        self.q_table = np.zeros(self.num_buckets + (self.num_actions,))

    def discretize_state(self, obs):
        bucket_indices = []
        for i in range(len(obs)):
            bin_edges = np.linspace(self.state_bounds[i][0], self.state_bounds[i][1], self.num_buckets[i] + 1)[1:-1]
            bucket_indices.append(int(np.digitize(obs[i], bin_edges)))
        return tuple(bucket_indices)

    def choose_action(self, state, explore=True):
        if explore and random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        else:
            return np.argmax(self.q_table[state])

    def update_q_table(self, state, action, reward, next_state):
        old_value = self.q_table[state + (action,)]
        next_max = np.max(self.q_table[next_state])
        self.q_table[state + (action,)] = old_value + self.alpha * (reward + self.gamma * next_max - old_value)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    # --- NEW: SAVE AND LOAD FUNCTIONALITIES ---
    def save_brain(self, filename="best_q_table.npy"):
        """Saves the high-definition memory matrix to disk."""
        np.save(filename, self.q_table)
        print(f"\n[SYSTEM] Brain weights successfully frozen and saved to '{filename}'!")

    def load_brain(self, filename="best_q_table.npy"):
        """Loads weights from disk. Returns True if successful, False otherwise."""
        if os.path.exists(filename):
            self.q_table = np.load(filename)
            print(f"\n[SYSTEM] Successfully loaded trained weights from '{filename}'!")
            return True
        else:
            print(f"\n[SYSTEM] No file named '{filename}' found. Starting with a blank brain.")
            return False