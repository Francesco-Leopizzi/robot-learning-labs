"""PointMaze visual imitation: PD teacher, top-down RGB student.

The teacher applies a PD force toward desired_goal. The student sees a 64x64
top-down image (green ball, red goal) and, optionally, proprioception
[x, y, vx, vy]. A single frame does not contain velocity.

`--mode teleop` records keyboard episodes into the same npz layout as
`--mode collect`, including episodes that miss the goal.

The pieces to write are `policy.py` (the network) and `train_bc.py` (the
behavioral-cloning loop). This file is the environment, the teacher, the
keyboard recorder, and evaluation. `python pointmaze_il.py --help` lists
the modes.

collect keeps successful episodes only. teleop keeps every episode,
including misses. `--max_episodes N` trains and evaluates on episode ids
below N, so 20 and 50 are prefixes of one 100-episode file. The numbers
in the report are 100-episode evaluations. A 20-episode evaluation is
enough while comparing checkpoints.
"""
import matplotlib.pyplot as plt
from pathlib import Path

import argparse
import os
import sys
import time

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn.functional as F

from dataset import load_split, stack_frames, write_demos
from policy import VisuomotorPolicy
from train_bc import action_mse, get_device, train

gym.register_envs(gymnasium_robotics)

ENV_ID = "PointMaze_Open-v3"


def make_env(image_size, max_episode_steps):
    env = gym.make(
        ENV_ID,
        render_mode="rgb_array",
        width=image_size,
        height=image_size,
        max_episode_steps=max_episode_steps,
        continuing_task=False,
    )
    env.unwrapped.point_env.mujoco_renderer.default_cam_config = {
        "distance": 8.8,
        "azimuth": 90.0,
        "elevation": -90.0,
        # x_map_center is the half-width offset, not the world origin.
        # The generated maze is centered at (0, 0).
        "lookat": np.array([0.0, 0.0, 0.0]),
    }
    return env


def render_image(env, size):
    frame = env.render()
    if frame is None:
        raise RuntimeError("env.render() returned None.")
    frame = np.asarray(frame)
    if frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.shape[0] != size or frame.shape[1] != size:
        tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).unsqueeze(0).float()
        tensor = F.interpolate(tensor, size=(size, size), mode="area")
        frame = tensor[0].permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()
    return np.ascontiguousarray(frame, dtype=np.uint8)


def reached(info, obs):
    if info.get("success") is not None:
        return bool(info["success"])
    if "is_success" in info:
        return float(np.asarray(info["is_success"]).reshape(-1)[0]) >= 0.5
    return float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])) <= 0.45


def proprio_of(obs):
    return np.asarray(obs["observation"], dtype=np.float32).reshape(4)


def pd_action(obs, kp, kd):
    state = np.asarray(obs["observation"], dtype=np.float64)
    goal = np.asarray(obs["desired_goal"], dtype=np.float64)
    force = kp * (goal - state[:2]) - kd * state[2:4]
    return np.clip(force, -1.0, 1.0).astype(np.float32)


# Wall-clock rate of the keyboard loop. Each tick is one environment step,
# which is also the rate the cloned policy is executed at. Ten steps a
# second is slow enough to steer; the physics timestep is unchanged.
TELEOP_HZ = 10


def action_from_held(held):
    """Map held direction names to a force in [-1, 1]^2.

    Screen axes match the world axes of this camera: right is +x, up is +y.
    Opposite keys cancel. A diagonal is (1, 1), still inside the action box.
    """
    fx = float("right" in held) - float("left" in held)
    fy = float("up" in held) - float("down" in held)
    return np.array([fx, fy], dtype=np.float32)


def held_from_pygame(keys, pygame):
    held = set()
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        held.add("left")
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        held.add("right")
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        held.add("up")
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        held.add("down")
    return held


def run_teacher_episode(env, seed, kp, kd, image_size, record):
    obs, info = env.reset(seed=seed)
    images, proprios, actions = [], [], []
    min_dist = float("inf")
    steps = 0
    limit = env.spec.max_episode_steps or 300
    while steps < limit:
        action = pd_action(obs, kp, kd)
        dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        min_dist = min(min_dist, dist)
        if record:
            images.append(render_image(env, image_size))
            proprios.append(proprio_of(obs))
            actions.append(action.copy())
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        min_dist = min(min_dist, dist)
        if terminated or truncated:
            break
    return {
        "success": reached(info, obs),
        "min_dist": min_dist,
        "final_dist": float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])),
        "steps": steps,
        "images": images,
        "proprio": proprios,
        "actions": actions,
    }


def evaluate_teacher(args):
    env = make_env(args.image_size, args.max_episode_steps)
    successes = 0
    min_dists = []
    finals = []
    started = time.time()
    for index in range(args.eval_episodes):
        episode = run_teacher_episode(
            env, args.seed + index, args.kp, args.kd, args.image_size, record=False
        )
        successes += int(episode["success"])
        min_dists.append(episode["min_dist"])
        finals.append(episode["final_dist"])
        print(
            f"ep {index:02d} success={int(episode['success'])} "
            f"final={episode['final_dist']:.3f} min={episode['min_dist']:.3f} steps={episode['steps']}"
        )
    env.close()
    n = args.eval_episodes
    print(
        f"teacher success {successes}/{n} = {successes / n:.2f}  "
        f"mean_final {np.mean(finals):.3f}  mean_min {np.mean(min_dists):.3f}  "
        f"kp={args.kp} kd={args.kd}  ({time.time() - started:.1f}s)"
    )


def collect(args):
    """Roll out the teacher and store successful episodes only."""
    os.makedirs(args.out_dir, exist_ok=True)
    env = make_env(args.image_size, args.max_episode_steps)
    kept_images, kept_proprio, kept_actions, episode_ids = [], [], [], []
    successes = 0
    attempts = 0
    started = time.time()
    while successes < args.n_episodes and attempts < args.n_episodes * 5:
        episode = run_teacher_episode(
            env, args.seed + attempts, args.kp, args.kd, args.image_size, record=True
        )
        attempts += 1
        if episode["success"]:
            kept_images.append(np.stack(episode["images"]))
            kept_proprio.append(np.stack(episode["proprio"]))
            kept_actions.append(np.stack(episode["actions"]))
            episode_ids.append(np.full(len(episode["actions"]), successes, dtype=np.int32))
            successes += 1
        print(
            f"attempt {attempts:03d} {'keep' if episode['success'] else 'drop'} "
            f"final={episode['final_dist']:.3f} steps={episode['steps']} kept={successes}/{args.n_episodes}"
        )
    env.close()
    if successes < args.n_episodes:
        raise RuntimeError(f"Only {successes}/{attempts} teacher episodes succeeded.")
    path = args.demos or os.path.join(args.out_dir, "demos.npz")
    write_demos(
        path,
        kept_images,
        kept_proprio,
        kept_actions,
        episode_ids,
        args.image_size,
        attempts,
        successes,
    )
    print(
        f"kept {successes}/{attempts} in {time.time() - started:.1f}s -> {path} "
        f"({os.path.getsize(path) / 1e6:.1f} MB, {int(np.concatenate(episode_ids).size)} steps)"
    )


def _draw_teleop(screen, pygame, frame, font, status):
    view = 480
    swapped = np.transpose(frame, (1, 0, 2))
    surface = pygame.surfarray.make_surface(swapped)
    scaled = pygame.transform.scale(surface, (view, view))
    screen.blit(scaled, (0, 0))
    bar = pygame.Surface((view, 48))
    bar.fill((245, 245, 245))
    bar.blit(font.render(status, True, (20, 20, 20)), (8, 6))
    bar.blit(font.render("Arrows or WASD move. Enter keeps this episode. Q saves and quits.", True, (60, 60, 60)), (8, 26))
    screen.blit(bar, (0, view))
    pygame.display.flip()


def teleop(args):
    """Record keyboard episodes, including misses, in the collect() npz layout.

    Episode i uses the same reset seed as scripted episode i, so a keyboard
    file and a scripted file collected with the same seed start from the
    same states. Misses stay in the file.
    """
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("Keyboard collection needs pygame: python -m pip install pygame") from exc

    os.makedirs(args.out_dir, exist_ok=True)
    path = args.demos or os.path.join(args.out_dir, "demos_human.npz")
    env = make_env(args.image_size, args.max_episode_steps)
    pygame.init()
    pygame.display.set_caption("PointMaze teleop")
    screen = pygame.display.set_mode((480, 528))
    font = pygame.font.Font(None, 20)
    clock = pygame.time.Clock()
    print(
        "Steer the green ball onto the red goal. "
        f"The window steps at {TELEOP_HZ} Hz. Empty keys apply zero force. "
        "Enter ends the episode early and keeps it. Q saves the finished episodes and quits."
    )
    print(f"Recording {args.n_episodes} episodes, misses included, to {path}")

    kept_images, kept_proprio, kept_actions, episode_ids = [], [], [], []
    episode_success = []
    successes = 0
    quit_requested = False
    started = time.time()
    try:
        while len(episode_success) < args.n_episodes and not quit_requested:
            index = len(episode_success)
            obs, info = env.reset(seed=args.seed + index)
            images, proprios, actions = [], [], []
            min_dist = float("inf")
            steps = 0
            keep = False
            limit = env.spec.max_episode_steps or args.max_episode_steps
            while steps < limit:
                decision = None
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        decision = "quit"
                    elif event.type == pygame.KEYDOWN and decision != "quit":
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            decision = "quit"
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and steps >= 1:
                            decision = "keep"
                if decision == "quit":
                    quit_requested = True
                    break
                if decision == "keep":
                    keep = True
                    break
                action = action_from_held(held_from_pygame(pygame.key.get_pressed(), pygame))
                dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
                min_dist = min(min_dist, dist)
                frame = render_image(env, args.image_size)
                images.append(frame)
                proprios.append(proprio_of(obs))
                actions.append(action.copy())
                status = (
                    f"episode {index + 1}/{args.n_episodes}   reached {successes}   "
                    f"step {steps}   force ({action[0]:+.0f}, {action[1]:+.0f})   dist {dist:.2f}"
                )
                _draw_teleop(screen, pygame, frame, font, status)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
                min_dist = min(min_dist, dist)
                if terminated or truncated:
                    keep = True
                    break
                clock.tick(TELEOP_HZ)
            else:
                keep = True
            if not keep or not images:
                break
            success = bool(reached(info, obs))
            successes += int(success)
            kept_images.append(np.stack(images))
            kept_proprio.append(np.stack(proprios))
            kept_actions.append(np.stack(actions))
            episode_ids.append(np.full(len(actions), index, dtype=np.int32))
            episode_success.append(int(success))
            print(
                f"episode {index:02d} {'reach' if success else 'miss'} "
                f"final={float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal'])):.3f} "
                f"min={min_dist:.3f} steps={len(actions)} kept={len(episode_success)}/{args.n_episodes}"
            )
            pygame.event.clear()
    finally:
        pygame.quit()
        env.close()

    if not episode_ids:
        raise SystemExit("No episodes recorded.")
    write_demos(
        path,
        kept_images,
        kept_proprio,
        kept_actions,
        episode_ids,
        args.image_size,
        len(episode_success),
        successes,
        episode_success,
    )
    print(
        f"you reached {successes}/{len(episode_success)}. Misses stay in the file. "
        f"{time.time() - started:.1f}s -> {path} "
        f"({os.path.getsize(path) / 1e6:.1f} MB, {int(np.concatenate(episode_ids).size)} steps)"
    )
    if len(episode_success) < args.n_episodes:
        print(f"Stopped at {len(episode_success)}/{args.n_episodes}. Run teleop again to collect a full set.")


def load_policy(path, device):
    checkpoint = torch.load(path, map_location=device)
    model = VisuomotorPolicy(
        use_proprio=checkpoint["use_proprio"],
        proprio_mean=checkpoint["proprio_mean"],
        proprio_std=checkpoint["proprio_std"],
        image_size=checkpoint["image_size"],
        frame_stack=int(checkpoint.get("frame_stack", 1)),
        pool=checkpoint.get("pool", "spatial"),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_action(model, image, proprio, device):
    image_t = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    proprio_t = torch.from_numpy(np.asarray(proprio, dtype=np.float32)).view(1, -1)
    prediction = model(image_t.to(device), proprio_t.to(device))
    return np.clip(prediction.cpu().numpy()[0], -1.0, 1.0).astype(np.float32)


def evaluate_policy(args):
    device = get_device()
    model = load_policy(args.checkpoint, device)
    env = make_env(model.image_size, args.max_episode_steps)
    successes = 0
    ever = 0
    finals = []
    mins = []
    started = time.time()
    # Additional evaluation history
    success_history = []
    ever_history = []
    steps_history = []
    for index in range(args.eval_episodes):
        obs, info = env.reset(seed=args.seed + 1000 + index)
        min_dist = float("inf")
        steps = 0
        previous = None
        limit = env.spec.max_episode_steps or args.max_episode_steps
        while steps < limit:
            dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
            min_dist = min(min_dist, dist)
            frame = render_image(env, model.image_size)
            image = stack_frames(frame, previous) if model.frame_stack > 1 else frame
            previous = frame
            action = predict_action(model, image, proprio_of(obs), device)
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
            min_dist = min(min_dist, dist)
            if terminated or truncated:
                break
        success = reached(info, obs)
        successes += int(success)
        ever += int(min_dist <= 0.45)
        finals.append(float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])))
        mins.append(min_dist)
        # Record per-episode results
        success_history.append(int(success))
        ever_history.append(int(min_dist <= 0.45))
        steps_history.append(steps)
        print(
            f"ep {index:02d} success={int(success)} ever={int(min_dist <= 0.45)} "
            f"final={finals[-1]:.3f} min={min_dist:.3f} steps={steps}"
        )
    env.close()
    n = args.eval_episodes
    demos_path = args.demos or os.path.join(args.out_dir, "demos.npz")
    holdout_mse = float("nan")
    if os.path.exists(demos_path):
        _, holdout, _ = load_split(
            demos_path, frame_stack=model.frame_stack, max_episodes=args.max_episodes
        )
        holdout_mse = action_mse(model, holdout, device, args.batch_size)
    print(
        f"success {successes}/{n} = {successes / n:.2f}  "
        f"ever {ever}/{n} = {ever / n:.2f}  "
        f"mean_final {np.mean(finals):.3f}  mean_min {np.mean(mins):.3f}  "
        f"holdout_mse {holdout_mse:.5f}  ({time.time() - started:.1f}s)"
    )
    # Create output directory
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    # Extract experiment name from checkpoint
    experiment_name = Path(args.checkpoint).stem

    # Convert evaluation results to NumPy arrays
    episodes = np.arange(1, n + 1)
    final_distances = np.asarray(finals)
    min_distances = np.asarray(mins)
    success_array = np.asarray(success_history)
    ever_array = np.asarray(ever_history)
    episode_lengths = np.asarray(steps_history)

    # Save numerical evaluation results
    np.savez(
        figures_dir / f"{experiment_name}_eval.npz",
        episodes=episodes,
        seeds=args.seed + 1000 + np.arange(n),
        success=success_array,
        ever=ever_array,
        final_distances=final_distances,
        min_distances=min_distances,
        episode_lengths=episode_lengths,
        success_rate=successes / n,
        ever_rate=ever / n,
        mean_final_distance=np.mean(final_distances),
        mean_min_distance=np.mean(min_distances),
        holdout_mse=holdout_mse,
        max_episodes=args.max_episodes,
        eval_episodes=n,
        pool=model.pool,
        use_proprio=model.use_proprio,
        frame_stack=model.frame_stack
    )

    # Save evaluation summary
    summary = (
        f"Experiment: {experiment_name}\n"
        f"Demonstration limit: {args.max_episodes}\n"
        f"Pooling: {model.pool}\n"
        f"Proprioception: {model.use_proprio}\n"
        f"Evaluation episodes: {n}\n"
        f"Successful episodes: {successes}/{n}\n"
        f"Failed episodes: {n - successes}\n"
        f"Success rate: {successes / n:.2%}\n"
        f"Ever reached goal: {ever}/{n}\n"
        f"Mean final distance: {np.mean(final_distances):.6f}\n"
        f"Mean minimum distance: {np.mean(min_distances):.6f}\n"
        f"Holdout MSE: {holdout_mse:.6f}\n"
        f"Mean episode length: {np.mean(episode_lengths):.2f}\n"
        f"Failed but entered goal radius: "
        f"{np.sum((success_array == 0) & (ever_array == 1))}\n"
    )

    summary_path = figures_dir / f"{experiment_name}_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")

    # Plot final and minimum distances
    plt.figure(figsize=(12, 5))

    plt.scatter(
        episodes,
        final_distances,
        color="steelblue",
        s=22,
        label="Final distance"
    )

    plt.scatter(
        episodes,
        min_distances,
        color="darkorange",
        s=22,
        alpha=0.75,
        label="Minimum distance"
    )

    plt.axhline(
        0.45,
        color="green",
        linestyle="--",
        label="Success threshold (0.45)"
    )

    plt.xlabel("Episode")
    plt.ylabel("Distance to goal")

    plt.title(
        f"Behavioral Cloning - Closed-loop Evaluation\n"
        f"Demos: {args.max_episodes} | "
        f"Pooling: {model.pool} | "
        f"Proprioception: {model.use_proprio} | "
        f"Success: {successes / n:.0%}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    figure_path = figures_dir / f"{experiment_name}_eval.png"

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Evaluation plot saved to {figure_path}")
    print(f"Evaluation summary saved to {summary_path}")


def inspect(args):
    env = make_env(args.image_size, args.max_episode_steps)
    obs, _ = env.reset(seed=args.seed)
    frame = render_image(env, args.image_size)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "inspect.png")
    import imageio.v2 as imageio

    imageio.imwrite(path, frame)
    print("observation", np.asarray(obs["observation"]).shape, np.array2string(obs["observation"], precision=3))
    print("desired_goal", np.array2string(obs["desired_goal"], precision=3))
    print("action", env.action_space)
    print("image", frame.shape, frame.dtype)
    print(f"wrote {path}")
    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="PointMaze_Open visual imitation")
    parser.add_argument("--mode", choices=["inspect", "teacher", "collect", "train", "eval", "teleop"], default="teacher",
                        help="inspect: save one frame. teacher: score the PD controller. collect: save its successes. train: behavioral cloning. eval: roll out a checkpoint. teleop: record keyboard episodes.")
    parser.add_argument("--out_dir", default="runs/pointmaze")
    parser.add_argument("--demos", default=None, help="Demonstration npz. collect and teleop write it; train and eval read it.")
    parser.add_argument("--checkpoint", default=None, help="Where train saves the weights, and where eval loads them.")
    parser.add_argument("--n_episodes", type=int, default=100, help="Episodes to collect or record. The lab uses one file of 100.")
    parser.add_argument("--max_episodes", type=int, default=None, help="Keep episode ids below this value. 20 and 50 are prefixes of the same file.")
    parser.add_argument("--eval_episodes", type=int, default=100, help="Closed-loop episodes. The report uses 100. 20 is enough while comparing checkpoints.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--max_episode_steps", type=int, default=150)
    parser.add_argument("--augment", choices=["none", "shift"], default="none", help="shift applies random_shift in train_bc.py. The lab leaves this at none.")
    parser.add_argument("--use_proprio", type=int, choices=[0, 1], default=1, help="1 concatenates [x, y, vx, vy] after the visual readout. 0 is the image alone.")
    parser.add_argument("--frame_stack", type=int, choices=[1, 2], default=1, help="1 is the current frame. 2 channel-stacks the previous frame of the same episode.")
    parser.add_argument("--pool", choices=["spatial", "flatten", "max", "avg"], default="spatial", help="Readout of the last feature map. spatial is SpatialSoftmax.")
    parser.add_argument("--kp", type=float, default=5.0)
    parser.add_argument("--kd", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "inspect":
        inspect(args)
    elif args.mode == "teacher":
        evaluate_teacher(args)
    elif args.mode == "collect":
        collect(args)
    elif args.mode == "train":
        train(args)
    elif args.mode == "eval":
        evaluate_policy(args)
    elif args.mode == "teleop":
        teleop(args)


if __name__ == "__main__":
    main()
