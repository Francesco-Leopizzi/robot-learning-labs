import gymnasium as gym
import numpy as np
import argparse
import matplotlib.pyplot as plt
from cp_cont import CartPoleEnv  # noqa: F401  (registers ContinuousCartPole-v0)
import pandas as pd

import time
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.evaluation import evaluate_policy

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy


# ----------------------------------------------------------------------------
# Environment / model helpers
# ----------------------------------------------------------------------------

def make_env(env_name, log_dir, seed=0):
    """Create a (Monitor-wrapped) environment. Monitor writes log_dir/monitor.csv"""
    os.makedirs(log_dir, exist_ok=True)
    kwargs = {}
    if env_name.startswith("LunarLander"):
        kwargs["continuous"] = True  # needs gymnasium[box2d]
    env = gym.make(env_name, **kwargs)
    env = Monitor(env, log_dir)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def create_model(args, env, seed=0, **hparams):
    """
    Create a PPO or SAC model for `env`.
    `hparams` are extra keyword arguments forwarded to the SB3 constructor
    (e.g. n_steps=1024, clip_range=0.1, tau=0.01, ...): they are used by the sweep in Task 2.
    Remember to use args.lr as default learning rate (unless overridden in hparams),
    args.gradient_steps for SAC, and to pass the seed to the model.
    """
    # T1 TODO
    hparams.setdefault("learning_rate", args.lr)

    if args.algo == 'ppo':
        model = PPO(
            "MlpPolicy", env,
            seed=seed,
            verbose=1,
            **hparams
        )

    elif args.algo == 'sac':
        model = SAC(
            "MlpPolicy", env,
            gradient_steps=args.gradient_steps,
            seed=seed,
            verbose=1,
            **hparams
        )

    else:
        raise ValueError(
            f"RL Algo not supported: {args.algo}"
        )

    return model


def load_model(args, env):
    # T1 TODO
    if args.algo == 'ppo':
        model = PPO.load(args.test, env=env)
    elif args.algo == 'sac':
        model = SAC.load(args.test, env=env)
    else:
        raise ValueError(f"RL Algo not supported: {args.algo}")
    return model


# ----------------------------------------------------------------------------
# Logging / plotting helpers (provided)
# ----------------------------------------------------------------------------

def moving_average(values, window):
    """
    Smooth values by doing a moving average
    :param values: (numpy array)
    :param window: (int)
    :return: (numpy array)
    """
    weights = np.repeat(1.0, window) / window
    return np.convolve(values, weights, "valid")


def plot_results(log_folder, title="Learning Curve"):
    """
    plot the results of a single run

    :param log_folder: (str) the save location of the results to plot
    :param title: (str) the title of the task to plot
    """
    x, y = ts2xy(load_results(log_folder), "timesteps")
    y = moving_average(y, window=50)
    # Truncate x
    x = x[len(x) - len(y) :]

    fig = plt.figure(title)
    plt.plot(x, y)
    plt.xlabel("Number of Timesteps")
    plt.ylabel("Rewards")
    plt.title(title + " Smoothed")
    plt.show()


def load_curve(log_folder, total_timesteps, n_points=200, window=20):
    """
    Read the Monitor log of one run and return its learning curve resampled on a
    common timestep grid, so that curves of different seeds can be averaged.

    :return: (grid, rewards), two numpy arrays of length n_points
    """
    x, y = ts2xy(load_results(log_folder), "timesteps")
    window = min(window, len(y))
    y = moving_average(y, window)
    x = x[len(x) - len(y):]
    grid = np.linspace(x[0], total_timesteps, n_points)
    return grid, np.interp(grid, x, y)


# ----------------------------------------------------------------------------
# Task 1 / 2 / 3: experiments
# ----------------------------------------------------------------------------

def train_one(args, algo, seed, log_dir, **hparams):
    """
    Train a single model of type `algo` with the given seed and hyperparameters.

    Must return a dict with at least:
        - 'curve':     the (grid, rewards) learning curve, from load_curve(...)
        - 'wall_time': seconds spent in training
        - 'final_reward': (mean, std) from evaluate_policy on args.test_episodes episodes
    """
    args.algo = algo
    env = make_env(args.env, log_dir, seed)
    # T1 TODO: create the model, time the training with time.time(), call learn(),
    # evaluate it and close the env.
    model = create_model(args, env, seed=seed, **hparams)
    start_time = time.time()
    model.learn(total_timesteps=args.total_timesteps)
    wall_time = time.time() - start_time
    # Save the trained model
    if args.mode == "sweep":
        model_path = os.path.join(log_dir, "model")
    else:
        os.makedirs("./models", exist_ok=True)
        model_path = f"./models/{args.env}_{algo}_seed{seed}"

    model.save(model_path)
    
    # Retrieve the learning curve
    curve = load_curve(log_dir, args.total_timesteps)
    
    # Evaluate the trained policy
    mean_reward, std_reward = evaluate_policy(model,env,n_eval_episodes=args.test_episodes,deterministic=True)

    
    # Close the environment
    env.close()

    # Save individual experimental results for Task 2
    if args.mode == "sweep":
        pd.DataFrame([{
        "Algorithm": algo.upper(),
        "Seed": seed,
        "Nominal Timesteps": args.total_timesteps,
        "Actual Timesteps": model.num_timesteps,
        "Final Reward Mean": mean_reward,
        "Final Reward Std": std_reward,
        "Training Time (s)": wall_time,
        **hparams
    }]).to_csv(
        os.path.join(log_dir, "run_results.csv"),
        index=False
    )
    return {"curve": curve,"wall_time": wall_time,"final_reward": (mean_reward, std_reward)}

def run_comparison(args):
    """
    Task 1: train PPO and SAC with args.n_seeds different seeds each (seeds 0..n_seeds-1)
    and plot mean +- std learning curves, both against timesteps and against wall-clock time.
    Also print a table with final reward and training time (mean +- std over seeds).
    """
    results = {}
    for algo in ["ppo", "sac"]:
        results[algo] = []
        for seed in range(args.n_seeds):
            log_dir = f"./tmp/gym/{args.env}/{algo}/seed_{seed}/"
            # T1 TODO
            results[algo].append(train_one(args, algo, seed, log_dir))

    # T1 TODO: plot mean +- std (plt.fill_between) of the curves for each algorithm
    

    # Final comparison table
    summary = []

    for algo in ["ppo", "sac"]:
        runs = results[algo]

        final_rewards = np.array([
            run["final_reward"][0]
            for run in runs
        ])

        training_times = np.array([
            run["wall_time"]
            for run in runs
        ])

        summary.append({
            "Algorithm": algo.upper(),
            "Final Reward (mean ± std)": (
                f"{np.mean(final_rewards):.2f} ± "
                f"{np.std(final_rewards):.2f}"
            ),
            "Training Time (mean ± std)": (
                f"{np.mean(training_times):.2f} ± "
                f"{np.std(training_times):.2f}"
            )
        })

    df = pd.DataFrame(summary)
    print("\nFinal Comparison:")
    print(df.to_string(index=False))

    # Save comparison results separately for each environment
    if args.env == "LunarLander-v3":
        output_dir = "./results/task3"
    else:
        output_dir = "./results/task1"

    os.makedirs(output_dir, exist_ok=True)

    df.to_csv(
        os.path.join(output_dir, "comparison_table.csv"),
        index=False
    )

    plot_comparison(args)

    print("\nFinal Comparison:")
    print(df.to_string(index=False))
    plot_comparison(args)


def run_sweep(args):
    """
    Task 2: for args.algo, sweep the hyperparameter `args.sweep_param` over `args.sweep_values`
    (e.g. --sweep_param learning_rate --sweep_values 1e-4 3e-4 1e-3), using args.n_seeds seeds
    for each value. Plot the learning curves (one color per value, mean +- std).
    Run it for at least 2 hyperparameters for each algorithm.
    """
    # T2 TODO
    algo = args.algo
    param = args.sweep_param
    values = args.sweep_values

    # Validate experimental configuration
    allowed_params = {
        "ppo": ["learning_rate", "n_steps", "clip_range",
                "ent_coef", "gamma"],
        "sac": ["learning_rate", "tau", "batch_size",
                "buffer_size", "gamma"]
    }

    if algo not in allowed_params:
        raise ValueError(f"Unsupported algorithm: {algo}")

    if param not in allowed_params[algo]:
        raise ValueError(f"Invalid parameter {param} for {algo}")

    if not values or len(values) != len(set(values)):
        raise ValueError("Provide distinct sweep values")

    if args.n_seeds < 1 or args.test_episodes < 1:
        raise ValueError("Invalid number of seeds or episodes")

    # Convert integer hyperparameters
    if param in ["n_steps", "batch_size", "buffer_size"]:
        if any(v <= 0 or not float(v).is_integer()
               for v in values):
            raise ValueError("Positive integer values required")
        values = [int(v) for v in values]

    # Dedicated directory for this sweep
    output_dir = os.path.join(
        "./results", "task2", args.env, algo, param,
        f"steps_{args.total_timesteps}_seeds_{args.n_seeds}"
    )

    os.makedirs(output_dir, exist_ok=True)

    results = {}
    individual_results = []

    # Train each hyperparameter configuration
    for value in values:

        results[value] = []

        for seed in range(args.n_seeds):

            log_dir = os.path.join(
                output_dir,
                f"value_{value}",
                f"seed_{seed}"
            )

            print(
                f"\n{algo.upper()} | "
                f"{param}={value} | Seed={seed}"
            )

            # Avoid overwriting previously trained models
            if os.path.exists(
                os.path.join(log_dir, "model.zip")
            ):
                raise FileExistsError(
                    f"Existing model in {log_dir}"
                )

            run = train_one(
                args, algo, seed, log_dir,
                **{param: value}
            )

            # Read training episodes only
            data = load_results(log_dir)
            tr = data.iloc[:-args.test_episodes]

            if len(tr) == 0:
                raise ValueError(
                    f"No training episodes in {log_dir}"
                )

            # Moving average of 20 episodes
            window = min(20, len(tr))

            rewards = moving_average(
                tr["r"].to_numpy(), window
            )

            steps = np.cumsum(
                tr["l"].to_numpy()
            )[window - 1:]

            results[value].append((steps, rewards))

            individual_results.append({
                "Parameter": param,
                "Value": value,
                "Seed": seed,
                "Final Reward": run["final_reward"][0],
                "Training Time (s)": run["wall_time"]
            })

    # Common timestep interval for all configurations
    all_curves = [
        curve
        for value in values
        for curve in results[value]
    ]

    start = max(c[0][0] for c in all_curves)

    end = min(
        args.total_timesteps,
        min(c[0][-1] for c in all_curves)
    )

    if end <= start:
        raise ValueError("No common timestep interval")

    x = np.linspace(start, end, 200)

    # Plot mean +/- std learning curves
    fig, ax = plt.subplots(figsize=(10, 6))

    for value in values:

        rewards = np.array([
            np.interp(x, c[0], c[1])
            for c in results[value]
        ])

        mean_reward = np.mean(rewards, axis=0)
        std_reward = np.std(rewards, axis=0)

        line, = ax.plot(
            x,
            mean_reward,
            label=f"{param} = {value}"
        )

        ax.fill_between(
            x,
            mean_reward - std_reward,
            mean_reward + std_reward,
            color=line.get_color(),
            alpha=0.2
        )

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title(
        f"{algo.upper()} - Sensitivity to {param}"
    )

    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    fig.savefig(
        os.path.join(output_dir, "learning_curves.png"),
        dpi=200
    )

    # Save individual results
    df = pd.DataFrame(individual_results)

    df.to_csv(
        os.path.join(output_dir, "individual_results.csv"),
        index=False
    )

    # Summary across seeds
    summary = []

    for value in values:

        subset = df[df["Value"] == value]

        rewards = subset["Final Reward"].to_numpy()
        times = subset["Training Time (s)"].to_numpy()

        summary.append({
            "Parameter": param,
            "Value": value,
            "Final Reward (mean ± std)": (
                f"{rewards.mean():.2f} ± "
                f"{rewards.std():.2f}"
            ),
            "Training Time (s, mean ± std)": (
                f"{times.mean():.2f} ± "
                f"{times.std():.2f}"
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        os.path.join(output_dir, "summary.csv"),
        index=False
    )

    print("\nHyperparameter Sweep Results:")
    print(summary_df.to_string(index=False))

    plt.show() #plt.close(fig)

def plot_comparison(args):

    ENV = args.env
    N_SEEDS = args.n_seeds
    TOTAL = args.total_timesteps
    N_EVAL = args.test_episodes
    WIN = 20

    ROOT = f"./tmp/gym/{ENV}"
    os.makedirs("figures", exist_ok=True)

    def load(algo, seed):
        df = pd.read_csv(
            f"{ROOT}/{algo}/seed_{seed}/monitor.csv",
            skiprows=1
        )

        return df.iloc[:-N_EVAL], df.iloc[-N_EVAL:]

    def curve(tr):
        window = min(WIN, len(tr))

        y = moving_average(
            tr["r"].to_numpy(), window
        )

        k = window - 1

        return (
            tr["l"].cumsum().to_numpy()[k:],
            tr["t"].to_numpy()[k:],
            y
        )

    runs = {
        a: [load(a, s) for s in range(N_SEEDS)]
        for a in ["ppo", "sac"]
    }

    curves = {
        a: [curve(tr) for tr, _ in runs[a]]
        for a in runs
    }

    def band(ax, x, ys, label):
        m, s = ys.mean(0), ys.std(0)

        ax.plot(x, m, label=label)
        ax.fill_between(x, m - s, m + s, alpha=0.2)

    # Fig 1: Reward vs Timesteps
    fig1, ax = plt.subplots(figsize=(10, 6))

    all_curves = curves["ppo"] + curves["sac"]

    start = max(c[0][0] for c in all_curves)
    end = min(TOTAL, min(c[0][-1] for c in all_curves))

    if end <= start:
        raise ValueError("No common timestep interval")

    x = np.linspace(start, end, 200)

    for a, cs in curves.items():

        band(
            ax, x,
            np.array([
                np.interp(x, c[0], c[2])
                for c in cs
            ]),
            a.upper()
        )

    ax.set(
        xlabel="Timesteps",
        ylabel="Episode Reward",
        title="PPO vs SAC - Learning Curves"
    )

    ax.legend()
    ax.grid(True)

    fig1.savefig(
        f"figures/{ENV}_reward_vs_timesteps.png",
        dpi=200
    )

    # Fig 2: Reward vs Wall-clock Time
    fig2, ax = plt.subplots(figsize=(10, 6))

    for a, cs in curves.items():

        start = max(c[1][0] for c in cs)
        end = min(c[1][-1] for c in cs)

        if end <= start:
            raise ValueError(f"No common time interval for {a}")

        tg = np.linspace(start, end, 200)

        band(
            ax, tg,
            np.array([
                np.interp(tg, c[1], c[2])
                for c in cs
            ]),
            a.upper()
        )

    ax.set(
        xlabel="Elapsed Time (seconds)",
        ylabel="Episode Reward",
        title="PPO vs SAC - Reward vs Training Time"
    )

    ax.legend()
    ax.grid(True)

    fig2.savefig(
        f"figures/{ENV}_reward_vs_time.png",
        dpi=200
    )

    plt.close(fig1)
    plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train", choices=["train", "compare", "sweep","plot"],
                        help="train: single run; compare: PPO vs SAC over seeds (T1/T3); sweep: hyperparameter sweep (T2)")
    parser.add_argument("--test", "-t", type=str, default=None, help="Model to be tested")
    parser.add_argument("--env", type=str, default="ContinuousCartPole-v0", help="Environment to use")
    parser.add_argument("--total_timesteps", type=int, default=25000, help="The total number of samples to train on")
    parser.add_argument("--render_test", action='store_true', help="Render test")
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    parser.add_argument('--n_seeds', default=3, type=int, help='Number of seeds for compare/sweep modes')
    parser.add_argument('--algo', default='ppo', type=str, help='RL Algo [ppo, sac]')
    parser.add_argument('--lr', default=0.0003, type=float, help='Learning rate')
    parser.add_argument('--gradient_steps', default=-1, type=int, help='Number of gradient steps when policy is updated in sb3 using SAC. -1 means as many as --args.now')
    parser.add_argument('--test_episodes', default=100, type=int, help='# episodes for test evaluations')
    parser.add_argument('--sweep_param', type=str, default=None, help='Name of the SB3 hyperparameter to sweep')
    parser.add_argument('--sweep_values', type=float, nargs='+', default=None, help='Values of the swept hyperparameter')
    args = parser.parse_args()

    if args.mode == "compare":
        run_comparison(args)
        raise SystemExit
    if args.mode == "sweep":
        run_sweep(args)
        raise SystemExit
    if args.mode == "plot":
        plot_comparison(args)
        raise SystemExit

    log_dir = "./tmp/gym/"
    # Logs will be saved in log_dir/monitor.csv
    env = make_env(args.env, log_dir, args.seed)

    # If no model was passed, train a policy from scratch.
    # Otherwise load the model from the file and go directly to testing.
    if args.test is None:
        try:
            model = create_model(args, env, seed=args.seed)
            # Policy training (T1) TODO
            model.learn(total_timesteps=args.total_timesteps)
            # Saving model (T1) TODO
            model.save(f"{args.algo}_cartpole")
            plot_results(log_dir)
        # Handle Ctrl+C - save model and go to tests
        except KeyboardInterrupt:
            print("Interrupted!")
    else:
        print("Testing...")
        model = load_model(args, env)
        # Policy evaluation (T1) TODO
        mean_reward, std_reward = mean_reward, std_reward = evaluate_policy(model,env,n_eval_episodes=args.test_episodes,deterministic=True)

        print(f"Test reward (avg +/- std): ({mean_reward} +/- {std_reward}) - Num episodes: {args.test_episodes}")

    env.close()
