"""Generate Task 5 report figures from saved experimental results."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RUNS = ROOT / "runs" / "pointmaze"

FIGURES.mkdir(exist_ok=True)

DEMO_COUNTS = [20, 50, 100]

COLORS = {
    20: "tab:red",
    50: "tab:orange",
    100: "tab:blue"
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_npz(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        return {
            key: data[key]
            for key in data.files
        }


def save_figure(fig, filename, rect=None):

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
# LOAD HUMAN DEMONSTRATION METADATA
# ============================================================

human_path = RUNS / "demos_human.npz"

with np.load(human_path, allow_pickle=False) as data:

    episode_ids = data["episode_id"]
    episode_success = data["episode_success"]
    n_success = int(data["n_success"])
    n_attempts = int(data["n_attempts"])

episode_lengths = np.bincount(
    episode_ids,
    minlength=100
)

if not np.array_equal(
    np.unique(episode_ids),
    np.arange(100)
):
    raise ValueError(
        "Expected exactly 100 recorded keyboard episodes"
    )

if len(episode_success) != 100:
    raise ValueError(
        "Expected 100 episode success labels"
    )

if not np.all(np.isin(episode_success, [0, 1])):
    raise ValueError("Invalid episode success labels")

if n_attempts != 100:
    raise ValueError("Expected 100 recorded attempts")

if n_success != int(episode_success.sum()):
    raise ValueError("Inconsistent success metadata")

n_failed = n_attempts - n_success


# ============================================================
# LOAD TRAINING AND EVALUATION RESULTS
# ============================================================

keyboard_losses = {}
keyboard_evaluations = {}
scripted_evaluations = {}

for count in DEMO_COUNTS:

    keyboard_name = (
        f"bc_keyboard_{count}_spatial_proprio"
    )

    scripted_name = (
        f"bc_scripted_{count}_spatial_proprio"
    )

    keyboard_losses[count] = load_npz(
        FIGURES / f"{keyboard_name}_loss.npz"
    )

    keyboard_evaluations[count] = load_npz(
        FIGURES / f"{keyboard_name}_eval.npz"
    )

    scripted_evaluations[count] = load_npz(
        FIGURES / f"{scripted_name}_eval.npz"
    )


# ============================================================
# VALIDATE EXPERIMENTAL CONDITIONS
# ============================================================

reference_seeds = scripted_evaluations[100]["seeds"]

for count in DEMO_COUNTS:

    if len(keyboard_losses[count]["epochs"]) != 30:

        raise ValueError(
            f"Keyboard {count}: expected 30 training epochs"
        )

    for source, evaluations in [
        ("Keyboard", keyboard_evaluations),
        ("Scripted", scripted_evaluations)
    ]:

        data = evaluations[count]

        if int(data["eval_episodes"]) != 100:

            raise ValueError(
                f"{source} {count}: expected 100 evaluations"
            )

        if int(data["max_episodes"]) != count:

            raise ValueError(
                f"{source} {count}: incorrect demo count"
            )

        if not np.array_equal(
            data["seeds"],
            reference_seeds
        ):

            raise ValueError(
                f"{source} {count}: evaluation seeds differ"
            )

print("Experimental consistency checks passed.")


# ============================================================
# FIGURE 8 - KEYBOARD DEMONSTRATION QUALITY
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4.5)
)

# Panel 1: successful and failed demonstrations

bars = axes[0].bar(
    ["Successful", "Failed"],
    [n_success, n_failed],
    color=["tab:green", "tab:red"]
)

axes[0].bar_label(
    bars,
    padding=4
)

axes[0].set(
    title="Recorded demonstrations",
    ylabel="Number of episodes",
    ylim=(0, 115)
)

# Panel 2: success rate in dataset prefixes

prefix_success_rates = [
    np.mean(episode_success[:count]) * 100
    for count in DEMO_COUNTS
]

axes[1].plot(
    DEMO_COUNTS,
    prefix_success_rates,
    marker="o",
    linewidth=2
)

axes[1].set(
    title="Demonstration success rate",
    xlabel="Number of recorded demonstrations",
    ylabel="Success rate (%)",
    xticks=DEMO_COUNTS,
    ylim=(0, 115)
)

for x, y in zip(
    DEMO_COUNTS,
    prefix_success_rates
):

    axes[1].annotate(
        f"{y:.0f}%",
        (x, y),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center"
    )

# Panel 3: episode lengths

colors = np.where(
    episode_success == 1,
    "tab:green",
    "tab:red"
)

axes[2].bar(
    np.arange(1, 101),
    episode_lengths,
    color=colors,
    width=0.85
)

axes[2].set(
    title="Recorded episode lengths",
    xlabel="Episode",
    ylabel="Number of steps"
)

axes[2].scatter(
    [], [],
    color="tab:green",
    label="Successful"
)

axes[2].scatter(
    [], [],
    color="tab:red",
    label="Failed"
)

axes[2].legend()

for ax in axes:

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle(
    "Keyboard Demonstration Dataset",
    fontsize=14
)

save_figure(
    fig,
    "task5_demonstration_quality.png",
    rect=(0, 0, 1, 0.93)
)


# ============================================================
# FIGURE 9 - KEYBOARD LEARNING CURVES
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5.5),
    sharey=True
)

for count in DEMO_COUNTS:

    data = keyboard_losses[count]

    axes[0].plot(
        data["epochs"],
        data["train_mse"],
        color=COLORS[count],
        linewidth=2,
        label=f"{count} demonstrations"
    )

    axes[1].plot(
        data["epochs"],
        data["holdout_mse"],
        color=COLORS[count],
        linewidth=2,
        label=f"{count} demonstrations"
    )

axes[0].set_title("Training MSE")
axes[1].set_title("Holdout MSE")

for ax in axes:

    ax.set_xlabel("Epoch")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")

axes[0].set_ylabel("Action MSE (log scale)")

handles, labels = (
    axes[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3
)

fig.suptitle(
    "Behavioral Cloning - Keyboard Learning Curves",
    fontsize=14
)

save_figure(
    fig,
    "task5_learning_curves.png",
    rect=(0, 0.10, 1, 0.95)
)


# ============================================================
# FIGURE 10 - SCRIPTED VS KEYBOARD PERFORMANCE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

x = np.arange(len(DEMO_COUNTS))
width = 0.35

metrics = [
    (
        "mean_final_distance",
        "Mean final distance",
        "Distance to goal"
    ),
    (
        "episode_lengths",
        "Mean episode length",
        "Number of steps"
    )
]

for ax, (metric, title, ylabel) in zip(
    axes,
    metrics
):

    scripted_values = [
        float(
            np.mean(
                scripted_evaluations[count][metric]
            )
        )
        for count in DEMO_COUNTS
    ]

    keyboard_values = [
        float(
            np.mean(
                keyboard_evaluations[count][metric]
            )
        )
        for count in DEMO_COUNTS
    ]

    bars_scripted = ax.bar(
        x - width / 2,
        scripted_values,
        width,
        label="Scripted teacher",
        color="tab:blue"
    )

    bars_keyboard = ax.bar(
        x + width / 2,
        keyboard_values,
        width,
        label="Keyboard demonstrations",
        color="tab:orange"
    )

    fmt = (
        "%.3f"
        if metric == "mean_final_distance"
        else "%.1f"
    )

    ax.bar_label(
        bars_scripted,
        fmt=fmt,
        padding=3
    )

    ax.bar_label(
        bars_keyboard,
        fmt=fmt,
        padding=3
    )

    ax.set(
        title=title,
        xlabel="Number of demonstrations",
        ylabel=ylabel,
        xticks=x,
        xticklabels=DEMO_COUNTS
    )

    ax.set_ylim(
        0,
        max(
            max(scripted_values),
            max(keyboard_values),
            1e-8
        ) * 1.2
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

handles, labels = (
    axes[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2
)

fig.suptitle(
    "Scripted versus Keyboard Demonstrations",
    fontsize=14
)

save_figure(
    fig,
    "task5_source_comparison.png",
    rect=(0, 0.12, 1, 0.93)
)


# ============================================================
# GENERATE EXPERIMENTAL SUMMARY
# ============================================================

report_lines = [
    "=" * 80,
    "TASK 5 - EXPERIMENTAL RESULTS",
    "=" * 80,
    "",
    "KEYBOARD DEMONSTRATION DATASET",
    "-" * 60,
    f"Recorded episodes: {n_attempts}",
    f"Successful episodes: {n_success}",
    f"Failed episodes: {n_failed}",
    f"Demonstration success rate: {n_success / n_attempts:.2%}",
    f"Total recorded steps: {len(episode_ids)}",
    f"Mean demonstration length: {episode_lengths.mean():.2f}"
]

for count in DEMO_COUNTS:

    prefix_success = int(
        episode_success[:count].sum()
    )

    report_lines.extend([
        "",
        f"First {count} recorded demonstrations:",
        f"Successful: {prefix_success}/{count}",
        f"Failed: {count - prefix_success}/{count}",
        f"Success rate: {prefix_success / count:.2%}",
        f"Total steps: {episode_lengths[:count].sum()}",
        f"Mean episode length: {episode_lengths[:count].mean():.2f}"
    ])


for count in DEMO_COUNTS:

    keyboard = keyboard_evaluations[count]
    scripted = scripted_evaluations[count]

    keyboard_success = float(
        keyboard["success_rate"]
    )

    scripted_success = float(
        scripted["success_rate"]
    )

    report_lines.extend([
        "",
        "=" * 80,
        f"COMPARISON - {count} DEMONSTRATIONS",
        "=" * 80,
        "",
        "Keyboard policy:",
        f"Training MSE: "
        f"{keyboard_losses[count]['train_mse'][-1]:.6f}",
        f"Holdout MSE: {float(keyboard['holdout_mse']):.6f}",
        f"Success rate: {keyboard_success:.2%}",
        f"Successful episodes: {int(keyboard['success'].sum())}",
        f"Failed episodes: {int((keyboard['success'] == 0).sum())}",
        f"Mean final distance: "
        f"{float(keyboard['mean_final_distance']):.6f}",
        f"Mean minimum distance: "
        f"{float(keyboard['mean_min_distance']):.6f}",
        f"Mean episode length: "
        f"{np.mean(keyboard['episode_lengths']):.2f}",
        "",
        "Scripted policy:",
        f"Holdout MSE: {float(scripted['holdout_mse']):.6f}",
        f"Success rate: {scripted_success:.2%}",
        f"Successful episodes: {int(scripted['success'].sum())}",
        f"Mean final distance: "
        f"{float(scripted['mean_final_distance']):.6f}",
        f"Mean episode length: "
        f"{np.mean(scripted['episode_lengths']):.2f}",
        "",
        "Keyboard minus scripted:",
        f"Success rate difference: "
        f"{(keyboard_success - scripted_success) * 100:+.2f} pp",
        f"Mean final distance difference: "
        f"{float(keyboard['mean_final_distance']) - float(scripted['mean_final_distance']):+.6f}"
    ])

report_lines.append("")
report_lines.append("=" * 80)

report_text = "\n".join(report_lines)

print("\n" + report_text)

summary_path = FIGURES / "task5_results_summary.txt"

summary_path.write_text(
    report_text,
    encoding="utf-8"
)

print(f"\nSaved {summary_path}")


# ============================================================
# FINAL OUTPUT CHECK
# ============================================================

expected_figures = [
    "task5_demonstration_quality.png",
    "task5_learning_curves.png",
    "task5_source_comparison.png"
]

for filename in expected_figures:

    if not (FIGURES / filename).is_file():

        raise FileNotFoundError(
            f"Figure was not generated: {filename}"
        )

print("\nAll three Task 5 figures generated successfully.")