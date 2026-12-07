import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load the demonstrations
data = np.load("runs/pointmaze/demos.npz")

# Inspect dataset
for key in data.files:
    print(key, data[key].shape)

# Calculate episode lengths
episode_ids = data["episode_id"]
episode_lengths = np.bincount(episode_ids)

mean_length = episode_lengths.mean()

print("Number of episodes:", len(episode_lengths))
print("Total steps:", episode_lengths.sum())
print("Mean episode length:", mean_length)

# Plot episode lengths
plt.figure(figsize=(10, 4))

plt.bar(
    np.arange(1, len(episode_lengths) + 1),
    episode_lengths,
    color="steelblue",
    label="Episode length"
)

plt.axhline(
    mean_length,
    color="red",
    linestyle="--",
    label=f"Mean: {mean_length:.1f} steps"
)

plt.xlabel("Episode")
plt.ylabel("Number of steps")
plt.title("Scripted Teacher – Episode Length")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Save figure
Path("figures").mkdir(exist_ok=True)

plt.savefig(
    "figures/task2_teacher.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()