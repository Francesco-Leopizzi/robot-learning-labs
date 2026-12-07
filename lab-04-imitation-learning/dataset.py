"""Demonstration files: npz layout, train/holdout split, frame stacking.

Provided. `pointmaze_il.py` writes these files. `train_bc.py` reads them.
"""

import os

import numpy as np
import torch
from torch.utils.data import Dataset


def same_episode_previous(images, episode_id, index):
    """Frame at t-1, or the current frame when t is the first step of an episode.

    Rows in the npz are concatenated across episodes, so index-1 can be the last
    frame of the previous trajectory. That frame is not a valid history.
    """
    current = images[index]
    if index > 0 and episode_id[index - 1] == episode_id[index]:
        return images[index - 1]
    return current


def stack_frames(current, previous):
    """Channel-stack [past, current]. previous is None at an episode start."""
    past = current if previous is None else previous
    return np.concatenate([past, current], axis=-1)


class DemoDataset(Dataset):
    def __init__(self, images, proprio, actions, episode_id, frame_stack=1):
        self.images = images
        self.proprio = np.asarray(proprio, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.float32)
        self.episode_id = np.asarray(episode_id, dtype=np.int32)
        self.frame_stack = int(frame_stack)

    def __len__(self):
        return int(self.actions.shape[0])

    def observation(self, index):
        current = self.images[index]
        if self.frame_stack == 1:
            return current
        previous = same_episode_previous(self.images, self.episode_id, index)
        return stack_frames(current, previous)

    def __getitem__(self, index):
        image = torch.from_numpy(self.observation(index).astype(np.float32) / 255.0).permute(2, 0, 1)
        return image, torch.from_numpy(self.proprio[index]), torch.from_numpy(self.actions[index])


def check_frame_stack(dataset):
    """History stays inside the episode that owns the label at t."""
    if dataset.frame_stack == 1:
        return 0
    repeats = 0
    for index in range(len(dataset)):
        stacked = dataset.observation(index)
        current = dataset.images[index]
        if not np.array_equal(stacked[:, :, 3:], current):
            raise RuntimeError(f"sample {index} current frame is not the frame at t")
        at_boundary = index == 0 or dataset.episode_id[index] != dataset.episode_id[index - 1]
        if at_boundary:
            repeats += 1
            if not np.array_equal(stacked[:, :, :3], current):
                raise RuntimeError(f"sample {index} borrowed a frame from another episode")
        elif not np.array_equal(stacked[:, :, :3], dataset.images[index - 1]):
            raise RuntimeError(f"sample {index} did not use the previous frame of its episode")
    return repeats


def load_split(path, val_fraction=0.1, frame_stack=1, max_episodes=None):
    """Train/holdout split. The last episodes are the holdout.

    max_episodes keeps episode ids below that value before the split, so a
    run on the first 20 or 50 episodes is a prefix of the full file.
    """
    data = np.load(path)
    images = data["images"]
    proprio = data["proprio"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    episode_id = data["episode_id"].astype(np.int32)
    if max_episodes is not None:
        keep = episode_id < int(max_episodes)
        if not np.any(keep):
            raise RuntimeError(f"{path} has no episode below {max_episodes}.")
        images = images[keep]
        proprio = proprio[keep]
        actions = actions[keep]
        episode_id = episode_id[keep]
    n_episodes = int(episode_id.max()) + 1
    n_val = 0 if n_episodes < 5 else min(max(1, int(round(n_episodes * val_fraction))), n_episodes // 5)
    val_ids = set(range(n_episodes - n_val, n_episodes))
    val_mask = np.isin(episode_id, list(val_ids)) if n_val else np.zeros(len(episode_id), dtype=bool)
    train_mask = ~val_mask
    mean = proprio[train_mask].mean(axis=0).astype(np.float32)
    std = np.maximum(proprio[train_mask].std(axis=0), 1e-3).astype(np.float32)
    return (
        DemoDataset(images[train_mask], proprio[train_mask], actions[train_mask], episode_id[train_mask], frame_stack),
        DemoDataset(images[val_mask], proprio[val_mask], actions[val_mask], episode_id[val_mask], frame_stack),
        {"mean": mean, "std": std, "image_size": int(data["image_size"])},
    )


def write_demos(path, images, proprio, actions, episode_ids, image_size, n_attempts, n_success, episode_success=None):
    if not episode_ids:
        raise RuntimeError(f"No episodes to write to {path}.")
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    payload = {
        "images": np.concatenate(images),
        "proprio": np.concatenate(proprio).astype(np.float32),
        "actions": np.concatenate(actions).astype(np.float32),
        "episode_id": np.concatenate(episode_ids),
        "image_size": np.int32(image_size),
        "n_attempts": np.int32(n_attempts),
        "n_success": np.int32(n_success),
    }
    if episode_success is not None:
        payload["episode_success"] = np.asarray(episode_success, dtype=np.int32)
    np.savez_compressed(path, **payload)
