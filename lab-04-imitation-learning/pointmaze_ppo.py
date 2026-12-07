"""Visual PPO baseline on PointMaze_Open-v3.

Students evaluate the checkpoint in runs/pointmaze/ppo_sparse.zip.
`--mode train` is how that checkpoint was produced. The exercise does
not ask for another training run.

The policy sees the same 64x64 top-down RGB as the image-only BC student.
With --use_proprio 1 it also receives [x, y, vx, vy]. The goal coordinates
are not part of the observation. They are used only to compute the reward:

- sparse: +1 when the ball is inside the 0.45 goal radius, otherwise 0
- dense: -distance to desired_goal on every step
"""

import argparse
import os
import time

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from pointmaze_il import make_env, proprio_of, render_image


GOAL_RADIUS = 0.45


class VisualPointMaze(gym.Wrapper):
    """Replace the dict observation with a top-down RGB frame."""

    def __init__(self, env, reward_type, image_size, seed, use_proprio=False):
        super().__init__(env)
        if reward_type not in ("sparse", "dense"):
            raise ValueError(reward_type)
        self.reward_type = reward_type
        self.image_size = int(image_size)
        self.use_proprio = bool(use_proprio)
        self._seed = int(seed)
        image_space = spaces.Box(
            low=0, high=255, shape=(self.image_size, self.image_size, 3), dtype=np.uint8
        )
        if self.use_proprio:
            self.observation_space = spaces.Dict(
                {
                    "image": image_space,
                    "proprio": spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = image_space

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._seed
            self._seed += 1
        obs, info = self.env.reset(seed=seed, options=options)
        info.update(self._task_info(obs))
        return self._observe(obs), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        task = self._task_info(obs)
        info.update(task)
        return self._observe(obs), task["reward"], terminated, truncated, info

    def _observe(self, obs):
        image = render_image(self.env, self.image_size)
        if not self.use_proprio:
            return image
        return {"image": image, "proprio": proprio_of(obs)}

    def _task_info(self, obs):
        distance = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        success = distance <= GOAL_RADIUS
        if self.reward_type == "sparse":
            reward = 1.0 if success else 0.0
        else:
            reward = -distance
        return {"reward": reward, "distance": distance, "is_success": success, "success": success}


class TrainLog(BaseCallback):
    def __init__(self, every=10000):
        super().__init__()
        self.every = every
        self.successes = []
        self.distances = []
        self.returns = []
        self.started = time.time()

    def _on_step(self):
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is None:
                continue
            self.successes.append(float(episode["is_success"]))
            self.distances.append(float(episode["distance"]))
            self.returns.append(float(episode["r"]))
        if self.num_timesteps % self.every == 0:
            n = len(self.successes)
            recent = slice(max(0, n - 20), n)
            print(
                f"steps {self.num_timesteps:6d}  episodes {n:4d}  "
                f"success {np.mean(self.successes) if n else 0:.2f}  "
                f"recent20 {np.mean(self.successes[recent]) if n else 0:.2f}  "
                f"mean_dist {np.mean(self.distances) if n else float('nan'):.3f}  "
                f"mean_return {np.mean(self.returns) if n else float('nan'):.3f}  "
                f"({time.time() - self.started:.0f}s)",
                flush=True,
            )
        return True


def pick_device():
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_env(reward, image_size, max_episode_steps, seed, use_proprio):
    env = make_env(image_size, max_episode_steps)
    env = VisualPointMaze(env, reward, image_size, seed, use_proprio=use_proprio)
    return Monitor(env, info_keywords=("is_success", "distance"))


def evaluate(model, reward, args):
    env = build_env(reward, args.image_size, args.max_episode_steps, 10_000, args.use_proprio)
    successes = 0
    finals = []
    mins = []
    returns = []
    started = time.time()
    for index in range(args.eval_episodes):
        obs, info = env.reset(seed=args.seed + 1000 + index)
        min_dist = float(info["distance"])
        total = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward_value, terminated, truncated, info = env.step(action)
            total += float(reward_value)
            min_dist = min(min_dist, float(info["distance"]))
            steps += 1
            if terminated or truncated:
                break
        success = bool(info["is_success"])
        successes += int(success)
        finals.append(float(info["distance"]))
        mins.append(min_dist)
        returns.append(total)
        print(
            f"ep {index:02d} success={int(success)} final={finals[-1]:.3f} "
            f"min={min_dist:.3f} return={total:.3f} steps={steps}"
        )
    env.close()
    n = args.eval_episodes
    print(
        f"{reward} proprio={args.use_proprio} success {successes}/{n} = {successes / n:.2f}  "
        f"mean_final {np.mean(finals):.3f}  mean_min {np.mean(mins):.3f}  "
        f"mean_return {np.mean(returns):.3f}  ({time.time() - started:.1f}s)",
        flush=True,
    )


def train_one(reward, args, device):
    os.makedirs(args.out_dir, exist_ok=True)
    vec = DummyVecEnv(
        [lambda: build_env(reward, args.image_size, args.max_episode_steps, args.seed, args.use_proprio)]
    )
    policy = "MultiInputPolicy" if args.use_proprio else "CnnPolicy"
    model = PPO(
        policy,
        vec,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        seed=args.seed,
        device=device,
        verbose=0,
    )
    print(
        f"reward={reward} proprio={args.use_proprio} policy={policy} device={device} "
        f"timesteps={args.timesteps} obs={vec.observation_space} action={vec.action_space}",
        flush=True,
    )
    started = time.time()
    model.learn(total_timesteps=args.timesteps, callback=TrainLog(every=10000))
    name = f"ppo_{reward}_proprio" if args.use_proprio else f"ppo_{reward}"
    path = os.path.join(args.out_dir, name)
    model.save(path)
    vec.close()
    print(f"saved {path}.zip  train_time={time.time() - started:.1f}s", flush=True)
    evaluate(model, reward, args)


def parse_args():
    parser = argparse.ArgumentParser(description="Visual PPO on PointMaze_Open")
    parser.add_argument("--mode", choices=["eval", "train"], default="eval")
    parser.add_argument("--checkpoint", default="runs/pointmaze/ppo_sparse.zip")
    parser.add_argument("--reward", choices=["sparse", "dense", "both"], default="sparse")
    parser.add_argument("--use_proprio", type=int, choices=[0, 1], default=0)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--max_episode_steps", type=int, default=150)
    parser.add_argument("--out_dir", default="runs/pointmaze")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    device = pick_device()
    if args.mode == "eval":
        if args.reward == "both":
            raise SystemExit("Evaluation loads one checkpoint. Pass --reward sparse or --reward dense.")
        model = PPO.load(args.checkpoint, device=device)
        print(f"loaded {args.checkpoint}  device={device}", flush=True)
        evaluate(model, args.reward, args)
        return
    rewards = ["sparse", "dense"] if args.reward == "both" else [args.reward]
    for reward in rewards:
        train_one(reward, args, device)


if __name__ == "__main__":
    main()
