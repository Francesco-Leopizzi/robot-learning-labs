
import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt
from time import sleep
import random
import seaborn as sns
import pandas as pd

import sys

np.random.seed(123)

env = gym.make('CartPole-v1')

# Whether to perform training or use the stored .npy file
MODE = 'TRAINING' # TRAINING, TEST

episodes = 20000
test_episodes = 100
num_of_actions = 2  # 2 discrete actions for Cartpole

# Reasonable values for Cartpole discretization
discr = 16
x_min, x_max = -2.4, 2.4
v_min, v_max = -3, 3
th_min, th_max = -0.3, 0.3
av_min, av_max = -4, 4

# Parameters
gamma = 0.98
alpha = 0.1
constant_eps = 0.2
b = 2222 

# Create discretization grid
x_grid = np.linspace(x_min, x_max, discr)
v_grid = np.linspace(v_min, v_max, discr)
th_grid = np.linspace(th_min, th_max, discr)
av_grid = np.linspace(av_min, av_max, discr)

# Initialize Q values
#q_grid = np.zeros((discr, discr, discr, discr, num_of_actions))
# Initialize Q values to 50
q_grid = np.full((discr, discr, discr, discr, num_of_actions), 50.0)

if MODE == 'TEST':
    q_grid = np.load('q_values.npy')

def find_nearest(array, value):
    return np.argmin(np.abs(array - value))

def get_cell_index(state):
    """Returns discrete state from continuous state"""
    x = find_nearest(x_grid, state[0])
    v = find_nearest(v_grid, state[1])
    th = find_nearest(th_grid, state[2])
    av = find_nearest(av_grid, state[3])
    return x, v, th, av


def get_action(state, q_values, greedy=False):
    x, v, th, av = get_cell_index(state)

    if greedy: # TEST -> greedy policy
        best_action_estimated = np.argmax(q_values[x,v,th,av,:])  

        return best_action_estimated

    else: # TRAINING -> epsilon-greedy policy
        if np.random.rand() < epsilon:
            # Random action
            action_chosen = np.random.randint(num_of_actions)  
            return action_chosen
        else:
            # Greedy action
            best_action_estimated = np.argmax(q_values[x,v,th,av,:])  

            return best_action_estimated


def update_q_value(old_state, action, new_state, reward, done, q_array):
    old_cell_index = get_cell_index(old_state)
    new_cell_index = get_cell_index(new_state)

    # Target value used for updating our current Q-function estimate at Q(old_state, action)
    if done is True:
        target_value = reward  # HINT: if the episode is finished, there is not next_state. Hence, the target value is simply the current reward.
    else:
        target_value = reward + gamma*np.max(q_array[new_cell_index])

    # Update Q value
    q_grid[old_cell_index[0], old_cell_index[1], old_cell_index[2], old_cell_index[3], action] += alpha *( target_value - q_array[old_cell_index+(action,)])

    return


# Training loop
ep_lengths, epl_avg = [], []
training_returns=[]
for ep in range(episodes+test_episodes):
    test = ep >= episodes

    if MODE == 'TEST':
        test = True

    state, _ = env.reset(seed=321)
    done = False
    steps = 0
    episode_return=0

    #epsilon = constant_eps 
    #epsilon = b/(b+ep)
    epsilon=0.0
    while not done:
        action = get_action(state, q_grid, greedy=test)
        #print(action)
        new_state, reward, terminated, truncated, info = env.step(action)
        episode_return+=reward
        done = terminated or truncated
        if not test:
            update_q_value(state, action, new_state, reward, done, q_grid)
        else:
            env.render()

        state = new_state
        steps += 1

    if not test :
        training_returns.append(episode_return)
    
    ep_lengths.append(steps)
    epl_avg.append(np.mean(ep_lengths[max(0, ep-500):]))
    if ep % 200 == 0:
        print("Episode {}, average timesteps: {:.2f}".format(ep, np.mean(ep_lengths[max(0, ep-200):])))
        print('Epsilon:', epsilon)


if MODE == 'TEST':
    sys.exit()

# Save the Q-value array
np.save("q_values.npy", q_grid)

"""
# Save the Q-table for constant epsilon
np.save("q_values_GLIE.npy", q_grid)

# Save training returns
np.save("returns_GLIE.npy", training_returns)

# Plot the return per episode
plt.figure(figsize=(10, 5))

plt.plot(training_returns, alpha=0.3, label="Episode return")

# Moving average over 200 episodes
moving_average = np.convolve(
    training_returns,
    np.ones(200) / 200,
    mode="valid"
)

plt.plot(
    np.arange(199, len(training_returns)),
    moving_average,
    label="Moving average (200 episodes)",
    linewidth=2
)

plt.xlabel("Training episode")
plt.ylabel("Return")
plt.title("Q-Learning - GLIE")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_GLIE.png")
#plt.savefig("training_constant.png")
plt.show()


# Compare constant epsilon and GLIE

returns_constant = np.load("returns_constant.npy")
returns_glie = np.load("returns_glie.npy")

window = 200

avg_constant = pd.Series(returns_constant).rolling(
    window=window, min_periods=window
).mean()

avg_glie = pd.Series(returns_glie).rolling(
    window=window, min_periods=window
).mean()

plt.figure(figsize=(10, 5))

plt.plot(avg_constant, label="Constant epsilon = 0.2")
plt.plot(avg_glie, label="GLIE epsilon")

plt.xlabel("Training episode")
plt.ylabel("Moving average return (200 episodes)")
plt.title("Q-Learning: Constant Epsilon vs GLIE")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("comparison_task_3_1.png")
plt.show()
"""

# Plot and save results - Task 3.3

initial_q = 50  # Change to 50 for the second experiment

# Save Q-table and training returns
np.save(f"q_values_greedy_{initial_q}.npy", q_grid)
np.save(f"returns_greedy_{initial_q}.npy", training_returns)

# Plot episode returns
plt.figure(figsize=(10, 5))

plt.plot(training_returns, alpha=0.3, label="Episode return")

# Moving average over 200 episodes
moving_average = np.convolve(
    training_returns,
    np.ones(200) / 200,
    mode="valid"
)

plt.plot(
    np.arange(199, len(training_returns)),
    moving_average,
    label="Moving average (200 episodes)",
    linewidth=2
)

plt.xlabel("Training episode")
plt.ylabel("Return")
plt.title(f"Q-Learning - Greedy Policy (Initial Q = {initial_q})")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(f"training_greedy_{initial_q}.png")
plt.show()

