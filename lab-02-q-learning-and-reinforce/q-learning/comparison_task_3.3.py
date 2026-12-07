import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load training returns
returns_zero = np.load("returns_greedy_0.npy")
returns_50 = np.load("returns_greedy_50.npy")

# Moving average over 200 episodes
window = 200

avg_zero = pd.Series(returns_zero).rolling(
    window=window, min_periods=window
).mean()

avg_50 = pd.Series(returns_50).rolling(
    window=window, min_periods=window
).mean()

# Compare training curves
plt.figure(figsize=(10, 5))

plt.plot(avg_zero, label="Greedy - Initial Q = 0")
plt.plot(avg_50, label="Greedy - Initial Q = 50")

plt.xlabel("Training episode")
plt.ylabel("Moving average return (200 episodes)")
plt.title("Q-Learning: Effect of Q-Value Initialization")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("comparison_task_3_3.png", dpi=300)
plt.show()

# Numerical comparison
print("Last 200 episodes - Q = 0:",
      np.mean(returns_zero[-200:]))

print("Last 200 episodes - Q = 50:",
      np.mean(returns_50[-200:]))