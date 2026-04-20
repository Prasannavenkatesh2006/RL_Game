import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create environment
env = gym.make("FrozenLake-v1", is_slippery=False)

state_size = env.observation_space.n
action_size = env.action_space.n

# Q-table
Q = np.zeros((state_size, action_size))

# Parameters
alpha = 0.1
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01
episodes = 1000

rewards = []

# Training
for ep in range(episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        # ε-greedy
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Q-learning update
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

        state = next_state
        total_reward += reward

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards.append(total_reward)

# ------------------------
# 📊 Visualization
# ------------------------

# Reward Graph
plt.plot(rewards)
plt.title("Reward vs Episodes")
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.show()

# Q-table Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(Q, annot=True)
plt.title("Q-table Heatmap")
plt.show()

# ------------------------
# 🎯 Policy Output
# ------------------------
actions = ["Left", "Down", "Right", "Up"]

print("\nLearned Policy:")
for s in range(state_size):
    print(f"State {s} -> {actions[np.argmax(Q[s])]}")
