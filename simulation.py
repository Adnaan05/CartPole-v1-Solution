import gymnasium as gym
import time
import numpy as np
import pygame 

def run_training(agent, total_episodes=5000):
    env = gym.make("CartPole-v1", render_mode=None)
    print("Training agent in background... Please wait.")
    
    for episode in range(total_episodes):
        obs, info = env.reset()
        state = agent.discretize_state(obs)
        total_reward = 0
        terminated, truncated = False, False
        
        while not (terminated or truncated):
            action = agent.choose_action(state, explore=True)
            next_obs, base_reward, terminated, truncated, _ = env.step(action)
            next_state = agent.discretize_state(next_obs)
            
            # --- REWARD ENGINEERING MECHANIC ---
            # Extract raw position and angle values
            cart_pos = next_obs[0]
            pole_angle = next_obs[2]
            
            # Custom Reward: Punish the agent heavily for drifting toward the edges
            custom_reward = 1.0 - (abs(cart_pos) / 2.4) - (abs(pole_angle) / 0.209)
            
            if terminated:
                custom_reward = -20.0  # Massive penalty for a complete crash
                
            agent.update_q_table(state, action, custom_reward, next_state)
            
            total_reward += base_reward
            state = next_state
            
        agent.decay_epsilon()
        
        if episode % 500 == 0:
            print(f"Episode {episode:4d} | Last Match True Survival Frames: {total_reward:3.0f} | Epsilon: {agent.epsilon:.3f}")
            
    env.close()
    print("Background training completed successfully!\n")



def run_infinite_visual_showcase(agent):
    print("\n==================================================")
    print("Opening visual showcase.")
    print("Press CTRL + C to stop.")
    print("==================================================")
    
    env = gym.make("CartPole-v1", render_mode="human")
    match_count = 1
    
    try:
        while True:
            obs, info = env.reset()
            state = agent.discretize_state(obs)
            terminated, truncated = False, False
            score = 0
            
            while not (terminated or truncated):
                action = agent.choose_action(state, explore=False)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                state = agent.discretize_state(next_obs)
                score += reward
                time.sleep(0.02)
            
            # --- THE VISUAL FLASHING OVERLAY ---
            if terminated:
                # 1. Grab the active Pygame surface window that Gymnasium created
                screen = pygame.display.get_surface()
                if screen is not None:
                    # 2. Setup font and render the text string
                    font = pygame.font.SysFont("Arial", 36, bold=True)
                    text_surface = font.render(f"MATCH {match_count} FAILED!", True, (255, 0, 0)) # Red text
                    sub_text = font.render("RESETTING WORLD...", True, (50, 50, 50)) # Gray text
                    
                    # 3. Create a dark translucent backing box so the text stands out
                    overlay = pygame.Surface((350, 110))
                    overlay.set_alpha(220) # Makes it slightly see-through
                    overlay.fill((240, 240, 240)) # Light background block
                    
                    # 4. Position and stamp everything in the dead center of the screen
                    screen_center = screen.get_rect().center
                    overlay_rect = overlay.get_rect(center=(screen_center[0], screen_center[1]))
                    screen.blit(overlay, overlay_rect)
                    
                    screen.blit(text_surface, text_surface.get_rect(center=(screen_center[0], screen_center[1] - 20)))
                    screen.blit(sub_text, sub_text.get_rect(center=(screen_center[0], screen_center[1] + 25)))
                    
                    # 5. Push the pixels to the screen monitor so you can see it
                    pygame.display.flip()
                
                print(f"Match {match_count} Crashed! Score: {score}. Freezing view...")
                time.sleep(1.2)  # Holds the frozen screen with the text for over a second

            elif truncated:
                # If it didn't crash but instead hit the perfect score time limit!
                screen = pygame.display.get_surface()
                if screen is not None:
                    font = pygame.font.SysFont("Arial", 36, bold=True)
                    text_surface = font.render("PERFECT 500 RUN!", True, (0, 150, 0)) # Green text
                    screen.blit(text_surface, text_surface.get_rect(center=screen.get_rect().center))
                    pygame.display.flip()
                
                print(f"Match {match_count} Mastered! Max Score: {score}. Resetting environment...")
                time.sleep(1.0)
                
            match_count += 1
            
    except KeyboardInterrupt:
        print("\nInfinite showcase stopped by user.")
    finally:
        env.close()