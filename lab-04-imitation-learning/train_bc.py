"""Behavioral cloning loop. Fill in the TODO. The checkpoint save is provided."""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import check_frame_stack, load_split
from policy import VisuomotorPolicy

import matplotlib.pyplot as plt
from pathlib import Path


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def random_shift(images, max_shift=4):
    if max_shift <= 0:
        return images
    batch, _, height, width = images.shape
    padded = F.pad(images, (max_shift, max_shift, max_shift, max_shift), mode="replicate")
    shifted = []
    for index in range(batch):
        top = int(torch.randint(0, 2 * max_shift + 1, ()).item())
        left = int(torch.randint(0, 2 * max_shift + 1, ()).item())
        shifted.append(padded[index, :, top : top + height, left : left + width])
    return torch.stack(shifted, dim=0)


@torch.no_grad()
def action_mse(model, dataset, device, batch_size):
    if len(dataset) == 0:
        return float("nan")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    total = 0.0
    count = 0
    for images, proprio, actions in loader:
        prediction = model(images.to(device), proprio.to(device))
        actions = actions.to(device)
        total += F.mse_loss(prediction, actions, reduction="sum").item()
        count += actions.numel()
    return total / max(count, 1)


def train(args):
    demos_path = args.demos or os.path.join(args.out_dir, "demos.npz")
    os.makedirs(args.out_dir, exist_ok=True)
    train_set, holdout, stats = load_split(
        demos_path, frame_stack=args.frame_stack, max_episodes=args.max_episodes
    )
    if stats["image_size"] != args.image_size:
        raise ValueError(f"Demos are {stats['image_size']}px, --image_size is {args.image_size}.")
    repeats = check_frame_stack(train_set) + check_frame_stack(holdout)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    print(
        f"device={device} train_steps={len(train_set)} holdout_steps={len(holdout)} "
        f"proprio={args.use_proprio} frame_stack={args.frame_stack} pool={args.pool} "
        f"max_episodes={args.max_episodes} boundary_repeats={repeats}"
    )
    model = VisuomotorPolicy(
        use_proprio=bool(args.use_proprio),
        proprio_mean=stats["mean"],
        proprio_std=stats["std"],
        image_size=args.image_size,
        frame_stack=args.frame_stack,
        pool=args.pool,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    # T2 TODO. For each epoch, train on `loader` with action MSE.
    # When args.augment == "shift", pass the image batch through random_shift.
    # After the epoch, print train_mse and holdout_mse. Holdout uses action_mse
    # on `holdout`. Then fall through to the checkpoint save below.

    train_history = []
    holdout_history = []

    for epoch in range(args.epochs):

        # Enable training mode
        model.train()

        total_loss = 0.0
        total_count = 0

        for images, proprio, actions in loader:

            # Move tensors to the selected device
            images = images.to(device)
            proprio = proprio.to(device)
            actions = actions.to(device)

            # Optional data augmentation
            if args.augment == "shift":
                images = random_shift(images)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            prediction = model(images, proprio)

            # Compute action MSE
            loss = F.mse_loss(prediction, actions)

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

            # Accumulate the training error
            total_loss += loss.item() * actions.numel()
            total_count += actions.numel()

        # Compute average training MSE
        train_mse = total_loss / max(total_count, 1)

        # Evaluate on held-out demonstrations
        holdout_mse = action_mse(
            model,
            holdout,
            device,
            args.batch_size
        )
        train_history.append(train_mse)
        holdout_history.append(holdout_mse)
        # Print epoch results
        print(
            f"epoch {epoch + 1:03d}/{args.epochs} "
            f"train_mse={train_mse:.6f} "
            f"holdout_mse={holdout_mse:.6f}"
        )
    
    tag = f"{args.augment}_{'proprio' if args.use_proprio else 'nopro'}"
    if args.frame_stack > 1:
        tag += f"_stack{args.frame_stack}"
    if args.pool != "spatial":
        tag += f"_{args.pool}"
    checkpoint = args.checkpoint or os.path.join(args.out_dir, f"{tag}.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "use_proprio": bool(args.use_proprio),
            "image_size": args.image_size,
            "frame_stack": args.frame_stack,
            "pool": args.pool,
            "proprio_mean": stats["mean"],
            "proprio_std": stats["std"],
        },
        checkpoint,
    )
    print(f"saved {checkpoint}")
        # Create output folder
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    # Extract experiment name
    experiment_name = Path(checkpoint).stem

    # Save training history
    np.savez(
        figures_dir / f"{experiment_name}_loss.npz",
        epochs=np.arange(1, args.epochs + 1),
        train_mse=train_history,
        holdout_mse=holdout_history
    )

    # Plot learning curves
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, args.epochs + 1),
        train_history,
        color="steelblue",
        label="Training MSE"
    )

    plt.plot(
        range(1, args.epochs + 1),
        holdout_history,
        color="darkorange",
        label="Holdout MSE"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Action MSE")
    plt.title(
        f"Behavioral Cloning - Learning Curves\n"
        f"Demonstrations: {args.max_episodes} | "
        f"Pooling: {args.pool} | "
        f"Proprioception: {bool(args.use_proprio)}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    figure_path = figures_dir / f"{experiment_name}_loss.png"

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Training plot saved to {figure_path}")
