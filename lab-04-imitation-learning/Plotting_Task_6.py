"""Generate the Task 6 final comparison figure and results table."""

from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"

FIGURES.mkdir(exist_ok=True)

DEMO_COUNTS = [20, 50, 100]

EXPERIMENTS = [
    (
        "BC, scripted",
        "Image + proprioception",
        "Spatial softmax",
        20,
        "bc_scripted_20_spatial_proprio"
    ),
    (
        "BC, scripted",
        "Image + proprioception",
        "Spatial softmax",
        50,
        "bc_scripted_50_spatial_proprio"
    ),
    (
        "BC, scripted",
        "Image + proprioception",
        "Spatial softmax",
        100,
        "bc_scripted_100_spatial_proprio"
    ),
    (
        "BC, scripted",
        "Image",
        "Spatial softmax",
        100,
        "bc_scripted_100_spatial_nopro"
    ),
    (
        "BC, scripted",
        "Image + proprioception",
        "Average pooling",
        100,
        "bc_scripted_100_avg_proprio"
    ),
    (
        "BC, keyboard",
        "Image + proprioception",
        "Spatial softmax",
        20,
        "bc_keyboard_20_spatial_proprio"
    ),
    (
        "BC, keyboard",
        "Image + proprioception",
        "Spatial softmax",
        50,
        "bc_keyboard_50_spatial_proprio"
    ),
    (
        "BC, keyboard",
        "Image + proprioception",
        "Spatial softmax",
        100,
        "bc_keyboard_100_spatial_proprio"
    )
]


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


# ============================================================
# LOAD PPO EVALUATION RESULTS
# ============================================================

ppo_path = FIGURES / "ppo_eval.txt"

if not ppo_path.is_file():
    raise FileNotFoundError(
        f"Missing PPO evaluation log: {ppo_path}"
    )

# Read PPO evaluation log with encoding detection.
raw_data = ppo_path.read_bytes()

if raw_data.startswith((b"\xff\xfe", b"\xfe\xff")):
    ppo_text = raw_data.decode("utf-16")
elif b"\x00" in raw_data:
    ppo_text = raw_data.decode("utf-16-le")
else:
    ppo_text = raw_data.decode(
        "utf-8-sig",
        errors="replace"
    )

print("\nPPO log - last lines:")
print("\n".join(ppo_text.splitlines()[-5:]))

success_matches = re.findall(
    r"\bsuccess\s*:?\s*(\d+)\s*/\s*(\d+)",
    ppo_text,
    flags=re.IGNORECASE
)

distance_matches = re.findall(
    r"\bmean_final(?:_distance)?\s*[:=]?\s*"
    r"(\d+(?:\.\d+)?)",
    ppo_text,
    flags=re.IGNORECASE
)

if not success_matches or not distance_matches:
    raise ValueError(
        "Could not extract PPO results from ppo_eval.txt. "
        "Check the evaluation summary format."
    )

ppo_successes = int(success_matches[-1][0])
ppo_episodes = int(success_matches[-1][1])
ppo_final_distance = float(distance_matches[-1])

if ppo_episodes != 100:
    raise ValueError(
        "PPO must be evaluated over 100 episodes"
    )

ppo_success_rate = (
    ppo_successes / ppo_episodes
)

print("PPO evaluation loaded successfully.")
print(f"PPO success rate: {ppo_success_rate:.2%}")
print(f"PPO mean final distance: {ppo_final_distance:.6f}")


# ============================================================
# LOAD BEHAVIORAL CLONING RESULTS
# ============================================================

evaluations = {}

for method, observation, pooling, count, name in EXPERIMENTS:

    data = load_npz(
        FIGURES / f"{name}_eval.npz"
    )

    if int(data["eval_episodes"]) != 100:
        raise ValueError(
            f"{name}: expected 100 evaluation episodes"
        )

    if int(data["max_episodes"]) != count:
        raise ValueError(
            f"{name}: incorrect demonstration count"
        )

    if len(data["success"]) != 100:
        raise ValueError(
            f"{name}: incomplete evaluation data"
        )

    evaluations[name] = data


# ============================================================
# VERIFY EVALUATION SEEDS
# ============================================================

reference_seeds = next(
    iter(evaluations.values())
)["seeds"]

for name, data in evaluations.items():

    if not np.array_equal(
        data["seeds"],
        reference_seeds
    ):
        raise ValueError(
            f"{name}: evaluation seeds differ"
        )

print("BC experimental consistency checks passed.")


# ============================================================
# EXTRACT SUCCESS RATES
# ============================================================

scripted_success_rates = [
    float(
        evaluations[
            f"bc_scripted_{count}_spatial_proprio"
        ]["success_rate"]
    ) * 100
    for count in DEMO_COUNTS
]

keyboard_success_rates = [
    float(
        evaluations[
            f"bc_keyboard_{count}_spatial_proprio"
        ]["success_rate"]
    ) * 100
    for count in DEMO_COUNTS
]


# ============================================================
# FIGURE 11 - FINAL SUCCESS RATE COMPARISON
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

# Scripted behavioral cloning

ax.plot(
    DEMO_COUNTS,
    scripted_success_rates,
    color="tab:blue",
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="BC - Scripted demonstrations"
)

# Keyboard behavioral cloning

ax.plot(
    DEMO_COUNTS,
    keyboard_success_rates,
    color="tab:orange",
    marker="s",
    markersize=8,
    linewidth=2.5,
    label="BC - Keyboard demonstrations"
)

# Visual PPO baseline

ax.axhline(
    ppo_success_rate * 100,
    color="gray",
    linestyle="--",
    linewidth=2,
    label=f"Visual PPO ({ppo_success_rate:.0%})"
)

# Scripted success rate annotations

for x, y in zip(
    DEMO_COUNTS,
    scripted_success_rates
):

    ax.annotate(
        f"{y:.0f}%",
        (x, y),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        color="tab:blue"
    )

# Keyboard success rate annotations

for x, y in zip(
    DEMO_COUNTS,
    keyboard_success_rates
):

    ax.annotate(
        f"{y:.0f}%",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color="tab:orange"
    )

ax.set_title(
    "Closed-loop Success vs. Number of Demonstrations",
    fontsize=14
)

ax.set_xlabel("Number of demonstrations")
ax.set_ylabel("Closed-loop success rate (%)")

ax.set_xticks(DEMO_COUNTS)
ax.set_yticks(np.arange(0, 101, 10))

ax.set_ylim(0, 110)
ax.set_xlim(10, 110)

ax.grid(alpha=0.25)
ax.legend(loc="best")

fig.tight_layout()

figure_path = (
    FIGURES / "task6_success_comparison.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved {figure_path}")


# ============================================================
# GENERATE FINAL MARKDOWN TABLE
# ============================================================

table_lines = [
    "| Method | Observation | Pooling | Demonstrations | "
    "Holdout MSE | Success / 100 | Mean final distance |",

    "|---|---|---|---:|---:|---:|---:|"
]

# PPO row: non-applicable cells remain blank.

table_lines.append(
    f"| PPO | Image | | | | "
    f"{ppo_successes}/100 | "
    f"{ppo_final_distance:.6f} |"
)

# Behavioral cloning rows

for method, observation, pooling, count, name in EXPERIMENTS:

    data = evaluations[name]

    holdout_mse = float(
        data["holdout_mse"]
    )

    successes = int(
        np.sum(data["success"])
    )

    mean_final_distance = float(
        data["mean_final_distance"]
    )

    table_lines.append(
        f"| {method} | "
        f"{observation} | "
        f"{pooling} | "
        f"{count} | "
        f"{holdout_mse:.6f} | "
        f"{successes}/100 | "
        f"{mean_final_distance:.6f} |"
    )

table_text = "\n".join(table_lines)

table_path = (
    FIGURES / "task6_results_table.md"
)

table_path.write_text(
    table_text,
    encoding="utf-8"
)

print("\nFINAL RESULTS TABLE\n")
print(table_text)

print(f"\nSaved {table_path}")


# ============================================================
# GENERATE QUESTION 7 SUMMARY
# ============================================================

image_only = evaluations[
    "bc_scripted_100_spatial_nopro"
]

proprio = evaluations[
    "bc_scripted_100_spatial_proprio"
]

keyboard = evaluations[
    "bc_keyboard_100_spatial_proprio"
]

report_lines = [
    "=" * 80,
    "TASK 6 - FINAL EXPERIMENTAL RESULTS",
    "=" * 80,
    "",
    "VISUAL PPO",
    f"Success rate: {ppo_success_rate:.2%}",
    f"Mean final distance: {ppo_final_distance:.6f}"
]

comparisons = [
    ("Scripted BC - Image only (100)", image_only),
    ("Scripted BC - Image + proprioception (100)", proprio),
    ("Keyboard BC - Image + proprioception (100)", keyboard)
]

for label, data in comparisons:

    success_rate = float(
        data["success_rate"]
    )

    mean_final_distance = float(
        data["mean_final_distance"]
    )

    report_lines.extend([
        "",
        label,
        f"Holdout MSE: {float(data['holdout_mse']):.6f}",
        f"Success rate: {success_rate:.2%}",
        f"Mean final distance: {mean_final_distance:.6f}",
        f"Success rate difference vs PPO: "
        f"{(success_rate - ppo_success_rate) * 100:+.2f} pp"
    ])

report_lines.extend([
    "",
    "SUCCESS RATE BY DEMONSTRATION COUNT",
    ""
])

for count, scripted, keyboard_rate in zip(
    DEMO_COUNTS,
    scripted_success_rates,
    keyboard_success_rates
):

    report_lines.append(
        f"{count} demonstrations: "
        f"Scripted = {scripted:.0f}% | "
        f"Keyboard = {keyboard_rate:.0f}%"
    )

report_lines.extend([
    "",
    "COMPLETE RESULTS TABLE",
    "",
    table_text,
    "",
    "=" * 80
])

report_text = "\n".join(report_lines)

summary_path = (
    FIGURES / "task6_results_summary.txt"
)

summary_path.write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)

print(f"\nSaved {summary_path}")

print("\nTask 6 completed successfully.")