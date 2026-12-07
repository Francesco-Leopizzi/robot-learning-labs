"""Generate all Task 4 report figures from saved experimental results."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

FIGURES = Path(__file__).resolve().parent / "figures"

EXPERIMENTS = {
    "Spatial + proprio (100)": "bc_scripted_100_spatial_proprio",
    "Spatial image only (100)": "bc_scripted_100_spatial_nopro",
    "Average + proprio (100)": "bc_scripted_100_avg_proprio",
    "Spatial + proprio (20)": "bc_scripted_20_spatial_proprio",
    "Spatial + proprio (50)": "bc_scripted_50_spatial_proprio",
}

COLORS = {
    "Spatial + proprio (100)": "tab:blue",
    "Spatial image only (100)": "tab:orange",
    "Average + proprio (100)": "tab:green",
    "Spatial + proprio (20)": "tab:red",
    "Spatial + proprio (50)": "tab:purple",
}

GOAL_RADIUS = 0.45


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_results(name, suffix):
    """Load experimental results from an NPZ file."""

    path = FIGURES / f"{name}_{suffix}.npz"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing experiment results: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save_figure(fig, filename, rect=None):
    """Save a figure and release its memory."""

    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)

    path = FIGURES / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {path}")


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

losses = {
    label: load_results(name, "loss")
    for label, name in EXPERIMENTS.items()
}

evaluations = {
    label: load_results(name, "eval")
    for label, name in EXPERIMENTS.items()
}


# ============================================================
# VALIDATE EXPERIMENTAL CONDITIONS
# ============================================================

for label, data in evaluations.items():

    if int(data["eval_episodes"]) != 100:
        raise ValueError(
            f"{label}: expected 100 evaluation episodes"
        )

    if len(data["success"]) != 100:
        raise ValueError(
            f"{label}: incomplete evaluation results"
        )

    if len(data["final_distances"]) != 100:
        raise ValueError(
            f"{label}: incomplete distance results"
        )

epoch_counts = {
    len(data["epochs"])
    for data in losses.values()
}

if epoch_counts != {30}:
    raise ValueError(
        "All experiments must use 30 training epochs"
    )

seeds = next(iter(evaluations.values()))["seeds"]

if not all(
    np.array_equal(data["seeds"], seeds)
    for data in evaluations.values()
):
    raise ValueError(
        "Evaluation seeds differ across experiments"
    )

print("Experimental consistency checks passed.")


# ============================================================
# FIGURE 4 - LEARNING CURVES
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    sharey=True
)

for label, data in losses.items():

    axes[0].plot(
        data["epochs"],
        data["train_mse"],
        label=label,
        color=COLORS[label],
        linewidth=2
    )

    axes[1].plot(
        data["epochs"],
        data["holdout_mse"],
        label=label,
        color=COLORS[label],
        linewidth=2
    )

axes[0].set_title("Training MSE")
axes[1].set_title("Holdout MSE")

for ax in axes:

    ax.set_xlabel("Epoch")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")

axes[0].set_ylabel("Action MSE (log scale)")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    fontsize=9
)

fig.suptitle(
    "Behavioral Cloning - Learning Curves",
    fontsize=14
)

save_figure(
    fig,
    "task4_learning_curves.png",
    rect=(0, 0.13, 1, 0.95)
)


# ============================================================
# FIGURE 5 - IMAGE-ONLY EVALUATION (QUESTION 3)
# ============================================================

data = evaluations["Spatial image only (100)"]

episodes = np.arange(int(data["eval_episodes"]))

final_distances = data["final_distances"]
min_distances = data["min_distances"]

success_rate = float(data["success_rate"])

fig, ax = plt.subplots(figsize=(12, 5))

ax.scatter(
    episodes,
    final_distances,
    color="tab:blue",
    s=25,
    alpha=0.8,
    label="Final distance"
)

ax.scatter(
    episodes,
    min_distances,
    color="tab:orange",
    s=25,
    alpha=0.8,
    label="Minimum distance"
)

ax.axhline(
    GOAL_RADIUS,
    linestyle="--",
    color="tab:green",
    linewidth=1.5,
    label=f"Goal radius ({GOAL_RADIUS})"
)

ax.set_xlabel("Episode (zero-based index)")
ax.set_ylabel("Distance to goal")

ax.set_title(
    "Image-only Policy - Closed-loop Evaluation\n"
    f"Success rate: {success_rate:.0%}"
)

ax.legend()
ax.grid(alpha=0.25)
ax.set_ylim(bottom=0)

save_figure(
    fig,
    "task4_image_only_eval.png"
)

failed = data["success"] == 0

print(
    "Image-only failures:",
    int(failed.sum())
)

print(
    "Failed but entered goal radius:",
    int(np.sum(failed & (data["ever"] == 1)))
)


# ============================================================
# FIGURE 6 - ARCHITECTURE COMPARISON (QUESTION 4)
# ============================================================

architecture_keys = [
    "Spatial + proprio (100)",
    "Spatial image only (100)",
    "Average + proprio (100)"
]

architecture_labels = [
    "Spatial +\nproprio",
    "Spatial\nimage only",
    "Average +\nproprio"
]

architecture_colors = [
    COLORS[key]
    for key in architecture_keys
]

metrics = [
    ("holdout_mse", "Holdout action MSE", 1, ".5f"),
    ("success_rate", "Success rate (%)", 100, ".0f"),
    ("mean_final_distance", "Mean final distance", 1, ".3f")
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(13, 4.5)
)

for ax, (key, title, scale, fmt) in zip(axes, metrics):

    values = [
        float(evaluations[k][key]) * scale
        for k in architecture_keys
    ]

    bars = ax.bar(
        architecture_labels,
        values,
        color=architecture_colors,
        width=0.65
    )

    ax.bar_label(
        bars,
        labels=[format(v, fmt) for v in values],
        padding=4,
        fontsize=10
    )

    ax.set_title(title)

    if key == "success_rate":

        ax.set_ylim(0, 115)

    else:

        ax.set_ylim(
            0,
            max(max(values) * 1.2, 1e-8)
        )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle(
    "Architecture Comparison - 100 Scripted Demonstrations",
    fontsize=14
)

# Save Figure 6 after completing all three panels.
save_figure(
    fig,
    "task4_architecture_comparison.png",
    rect=(0, 0, 1, 0.93)
)


# ============================================================
# FIGURE 7 - EFFECT OF DEMONSTRATIONS (QUESTION 5)
# ============================================================

demo_counts = np.array([20, 50, 100])

demo_keys = [
    "Spatial + proprio (20)",
    "Spatial + proprio (50)",
    "Spatial + proprio (100)"
]

success_rates = [
    float(evaluations[key]["success_rate"]) * 100
    for key in demo_keys
]

mean_final_distances = [
    float(evaluations[key]["mean_final_distance"])
    for key in demo_keys
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

# Panel 1: success rate

axes[0].plot(
    demo_counts,
    success_rates,
    color="tab:blue",
    marker="o",
    linewidth=2,
    markersize=8
)

axes[0].set(
    xlabel="Number of demonstrations",
    ylabel="Success rate (%)",
    title="Closed-loop success rate",
    xticks=demo_counts,
    ylim=(0, 115)
)

for x, y in zip(demo_counts, success_rates):

    axes[0].annotate(
        f"{y:.0f}%",
        (x, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center"
    )

# Panel 2: mean final distance

axes[1].plot(
    demo_counts,
    mean_final_distances,
    color="tab:orange",
    marker="o",
    linewidth=2,
    markersize=8
)

axes[1].set(
    xlabel="Number of demonstrations",
    ylabel="Mean final distance",
    title="Distance to goal",
    xticks=demo_counts,
    ylim=(0, max(max(mean_final_distances) * 1.25, 1e-8))
)

for x, y in zip(demo_counts, mean_final_distances):

    axes[1].annotate(
        f"{y:.3f}",
        (x, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center"
    )

for ax in axes:

    ax.grid(alpha=0.25)
    ax.margins(x=0.12)

fig.suptitle(
    "Effect of Demonstrations - Spatial Softmax + Proprioception",
    fontsize=14
)

save_figure(
    fig,
    "task4_demonstrations.png",
    rect=(0, 0, 1, 0.93)
)


# ============================================================
# PRINT AND SAVE EXPERIMENTAL RESULTS FOR THE REPORT
# ============================================================

report_lines = []

report_lines.append("=" * 80)
report_lines.append("TASK 4 - EXPERIMENTAL RESULTS")
report_lines.append("=" * 80)

for label, data in evaluations.items():

    failed = data["success"] == 0

    report_lines.extend([
        "",
        f"Configuration: {label}",
        "-" * 60,
        f"Training MSE: {losses[label]['train_mse'][-1]:.6f}",
        f"Holdout MSE: {float(data['holdout_mse']):.6f}",
        f"Success rate: {float(data['success_rate']):.2%}",
        f"Successful episodes: {int(np.sum(data['success']))}",
        f"Failed episodes: {int(failed.sum())}",
        f"Mean final distance: {float(data['mean_final_distance']):.6f}",
        f"Mean minimum distance: {float(data['mean_min_distance']):.6f}",
        f"Mean episode length: {np.mean(data['episode_lengths']):.2f}"
    ])

    if failed.any():

        failed_ever = int(
            np.sum(failed & (data["ever"] == 1))
        )

        failed_final_mean = np.mean(
            data["final_distances"][failed]
        )

        failed_min_mean = np.mean(
            data["min_distances"][failed]
        )

        failed_indices = np.flatnonzero(failed)

        closest_failure = failed_indices[
            np.argmin(data["min_distances"][failed])
        ]

        report_lines.extend([
            f"Failed but entered goal radius: {failed_ever}",
            f"Mean final distance (failures): {failed_final_mean:.6f}",
            f"Mean minimum distance (failures): {failed_min_mean:.6f}",
            f"Closest failed episode: {closest_failure}",
            f"Minimum distance of closest failure: "
            f"{data['min_distances'][closest_failure]:.6f}",
            f"Final distance of closest failure: "
            f"{data['final_distances'][closest_failure]:.6f}"
        ])

report_lines.append("")
report_lines.append("=" * 80)

report_text = "\n".join(report_lines)

print("\n" + report_text)

summary_path = FIGURES / "task4_results_summary.txt"

summary_path.write_text(
    report_text,
    encoding="utf-8"
)

print(f"\nSaved {summary_path}")


# ============================================================
# FINAL OUTPUT CHECK
# ============================================================

expected_figures = [
    "task4_learning_curves.png",
    "task4_image_only_eval.png",
    "task4_architecture_comparison.png",
    "task4_demonstrations.png"
]

for filename in expected_figures:

    path = FIGURES / filename

    if not path.is_file():

        raise FileNotFoundError(
            f"Figure was not generated: {path}"
        )

print("\nAll four Task 4 figures generated successfully.")