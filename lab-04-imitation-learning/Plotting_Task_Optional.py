"""Optional task: compare single-frame and two-frame image-only BC."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"

EXPERIMENTS = {
    "Single frame": "bc_scripted_100_spatial_nopro",
    "Two frames": "bc_scripted_100_spatial_nopro_stack2"
}

COLORS = {
    "Single frame": "tab:blue",
    "Two frames": "tab:orange"
}

GOAL_RADIUS = 0.45


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

def load_npz(path):

    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


losses = {}
evaluations = {}

for label, name in EXPERIMENTS.items():

    losses[label] = load_npz(
        FIGURES / f"{name}_loss.npz"
    )

    evaluations[label] = load_npz(
        FIGURES / f"{name}_eval.npz"
    )


# ============================================================
# EXPERIMENTAL CONSISTENCY CHECKS
# ============================================================

for label, data in evaluations.items():

    if int(data["eval_episodes"]) != 100:
        raise ValueError(
            f"{label}: expected 100 evaluation episodes"
        )

    if int(data["max_episodes"]) != 100:
        raise ValueError(
            f"{label}: expected 100 demonstrations"
        )

    if int(data["use_proprio"]) != 0:
        raise ValueError(
            f"{label}: proprioception must be disabled"
        )

    if str(data["pool"].item()) != "spatial":
        raise ValueError(
            f"{label}: expected spatial softmax pooling"
        )

    expected_stack = 1 if label == "Single frame" else 2

    if int(data["frame_stack"]) != expected_stack:
        raise ValueError(
            f"{label}: incorrect frame stack"
        )

    if len(losses[label]["epochs"]) != 30:
        raise ValueError(
            f"{label}: expected 30 training epochs"
        )


if not np.array_equal(
    evaluations["Single frame"]["seeds"],
    evaluations["Two frames"]["seeds"]
):
    raise ValueError(
        "The evaluation seeds do not match."
    )

print("Experimental consistency checks passed.")


# ============================================================
# FIGURE 12 - LEARNING CURVES
# ============================================================

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

for label, data in losses.items():

    axes[0].plot(
        data["epochs"],
        data["train_mse"],
        color=COLORS[label],
        linewidth=2,
        label=label
    )

    axes[1].plot(
        data["epochs"],
        data["holdout_mse"],
        color=COLORS[label],
        linewidth=2,
        label=label
    )

axes[0].set_title("Training MSE")
axes[1].set_title("Holdout MSE")

for ax in axes:

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Action MSE")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "Learning Curves: Single Frame vs. Two Frames"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "optional_learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# EXTRACT SUMMARY METRICS
# ============================================================

labels = list(EXPERIMENTS.keys())

holdout_mse = [
    float(evaluations[label]["holdout_mse"])
    for label in labels
]

success_rates = [
    float(evaluations[label]["success_rate"]) * 100
    for label in labels
]

final_distances = [
    float(evaluations[label]["mean_final_distance"])
    for label in labels
]

bar_colors = [
    COLORS[label] for label in labels
]


# ============================================================
# FIGURE 13 - POLICY COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1, 3, figsize=(14, 5)
)

metrics = [
    (
        "Holdout Action MSE",
        holdout_mse,
        "MSE",
        "{:.4f}"
    ),
    (
        "Closed-loop Success Rate",
        success_rates,
        "Success rate (%)",
        "{:.0f}%"
    ),
    (
        "Mean Final Distance",
        final_distances,
        "Distance",
        "{:.4f}"
    )
]

for ax, (title, values, ylabel, fmt) in zip(
    axes, metrics
):

    bars = ax.bar(
        labels,
        values,
        color=bar_colors,
        width=0.55
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    ax.bar_label(
        bars,
        labels=[fmt.format(v) for v in values],
        padding=4
    )

    ax.set_ylim(
        0, max(values) * 1.20 + 1e-8
    )

axes[1].set_ylim(0, 110)

fig.suptitle(
    "Image-only Behavioral Cloning: Effect of Temporal Information"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "optional_policy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 14 - PER-EPISODE COMPARISON
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(13, 8),
    sharex=True,
    sharey=True
)

for ax, label in zip(axes, labels):

    data = evaluations[label]

    episodes = np.arange(
        len(data["final_distances"])
    )

    ax.scatter(
        episodes,
        data["final_distances"],
        color=COLORS[label],
        s=24,
        label="Final distance"
    )

    ax.scatter(
        episodes,
        data["min_distances"],
        color="tab:green",
        marker="x",
        s=24,
        label="Minimum distance"
    )

    ax.axhline(
        GOAL_RADIUS,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label="Goal radius"
    )

    rate = float(data["success_rate"]) * 100

    ax.set_title(
        f"{label} — Success rate: {rate:.0f}%"
    )

    ax.set_ylabel("Distance to goal")
    ax.grid(alpha=0.25)
    ax.legend()

axes[-1].set_xlabel(
    "Evaluation episode (zero-based)"
)

fig.suptitle(
    "Closed-loop Episode Analysis"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "optional_episode_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# COMPARE PAIRED EVALUATION EPISODES
# ============================================================

single = evaluations["Single frame"]
double = evaluations["Two frames"]

single_success = np.asarray(
    single["success"], dtype=bool
)

double_success = np.asarray(
    double["success"], dtype=bool
)

both_success = np.sum(
    single_success & double_success
)

both_failed = np.sum(
    ~single_success & ~double_success
)

recovered = np.sum(
    ~single_success & double_success
)

regressed = np.sum(
    single_success & ~double_success
)


# ============================================================
# GENERATE FINAL SUMMARY
# ============================================================

lines = [
    "=" * 80,
    "OPTIONAL TASK - EXPERIMENTAL RESULTS",
    "=" * 80,
    "",
    "Dataset: 100 scripted demonstrations",
    "Proprioception: Disabled",
    "Pooling: Spatial softmax",
    "Training epochs: 30",
    "Evaluation episodes: 100"
]

for label in labels:

    data = evaluations[label]
    loss = losses[label]

    success = np.asarray(
        data["success"], dtype=bool
    )

    ever = np.asarray(
        data["ever"], dtype=bool
    )

    failed = ~success

    lines.extend([
        "",
        "-" * 60,
        label.upper(),
        "-" * 60,
        f"Frame stack: {int(data['frame_stack'])}",
        f"Training MSE: {float(loss['train_mse'][-1]):.6f}",
        f"Holdout MSE: {float(data['holdout_mse']):.6f}",
        f"Success rate: {float(data['success_rate']):.2%}",
        f"Successful episodes: {np.sum(success)}",
        f"Failed episodes: {np.sum(failed)}",
        f"Mean final distance: "
        f"{float(data['mean_final_distance']):.6f}",
        f"Mean minimum distance: "
        f"{float(data['mean_min_distance']):.6f}",
        f"Mean episode length: "
        f"{np.mean(data['episode_lengths']):.2f}",
        f"Failed but entered goal radius: "
        f"{np.sum(failed & ever)}"
    ])

    if np.any(failed):

        lines.extend([
            f"Failed episodes - mean final distance: "
            f"{np.mean(data['final_distances'][failed]):.6f}",
            f"Failed episodes - mean minimum distance: "
            f"{np.mean(data['min_distances'][failed]):.6f}"
        ])


lines.extend([
    "",
    "=" * 80,
    "TWO FRAMES MINUS SINGLE FRAME",
    "=" * 80,
    "",
    f"Success rate difference: "
    f"{success_rates[1] - success_rates[0]:+.2f} pp",
    f"Holdout MSE difference: "
    f"{holdout_mse[1] - holdout_mse[0]:+.6f}",
    f"Mean final distance difference: "
    f"{final_distances[1] - final_distances[0]:+.6f}",
    "",
    "PAIRED EPISODE COMPARISON",
    f"Both policies succeeded: {both_success}",
    f"Both policies failed: {both_failed}",
    f"Recovered episodes with two frames: {recovered}",
    f"Regressed episodes with two frames: {regressed}",
    "",
    "=" * 80,
    "FINAL RESULTS TABLE",
    "=" * 80,
    "",
    "| Policy | Frames | Holdout MSE | Success / 100 | "
    "Mean final distance |",
    "|---|---:|---:|---:|---:|",
    f"| Image-only BC | 1 | {holdout_mse[0]:.6f} | "
    f"{np.sum(single_success)}/100 | "
    f"{final_distances[0]:.6f} |",
    f"| Image-only BC | 2 | {holdout_mse[1]:.6f} | "
    f"{np.sum(double_success)}/100 | "
    f"{final_distances[1]:.6f} |",
    "",
    "=" * 80
])

summary = "\n".join(lines)

summary_path = (
    FIGURES / "optional_results_summary.txt"
)

summary_path.write_text(
    summary,
    encoding="utf-8"
)

print(summary)

print("\nGenerated files:")
print("optional_learning_curves.png")
print("optional_policy_comparison.png")
print("optional_episode_comparison.png")
print("optional_results_summary.txt")

print("\nOptional task completed successfully.")