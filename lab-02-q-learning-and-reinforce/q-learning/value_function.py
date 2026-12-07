import numpy as np
import matplotlib.pyplot as plt

# Load trained Q-tables
q_constant = np.load("q_values_constant.npy")
q_glie = np.load("q_values_glie.npy")

# Check Q-table dimensions
print("Constant Q-table shape:", q_constant.shape)
print("GLIE Q-table shape:", q_glie.shape)

# Compute value functions assuming a greedy policy
v_constant = np.max(q_constant, axis=4)
v_glie = np.max(q_glie, axis=4)

print("Constant value function shape:", v_constant.shape)
print("GLIE value function shape:", v_glie.shape)

# Average over cart position (x) and pole angle (theta)
v_constant_avg = np.mean(v_constant, axis=(1, 3))
v_glie_avg = np.mean(v_glie, axis=(1, 3))

# Check resulting dimensions
print("Constant averaged V shape:", v_constant_avg.shape)
print("GLIE averaged V shape:", v_glie_avg.shape)

# Common color scale
vmin = min(v_constant_avg.min(), v_glie_avg.min())
vmax = max(v_constant_avg.max(), v_glie_avg.max())

# Create side-by-side heatmaps
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Constant epsilon heatmap
im1 = axes[0].imshow(
    v_constant_avg.T,
    origin="lower",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
    aspect="auto"
)

axes[0].set_title("Value Function - Constant Epsilon")
axes[0].set_xlabel("Cart position (bin index)")
axes[0].set_ylabel("Pole angle (bin index)")

# GLIE heatmap
im2 = axes[1].imshow(
    v_glie_avg.T,
    origin="lower",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
    aspect="auto"
)

axes[1].set_title("Value Function - GLIE")
axes[1].set_xlabel("Cart position (bin index)")
axes[1].set_ylabel("Pole angle (bin index)")

# Shared colorbar
fig.colorbar(
    im2,
    ax=axes,
    label="Estimated State Value",
    shrink=0.85
)

plt.savefig("value_function_comparison.png",
            dpi=300, bbox_inches="tight")

plt.show()