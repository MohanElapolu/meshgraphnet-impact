
import csv
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from meshgraphnet_impact.dataset import ImpactDataset
from meshgraphnet_impact.losses import masked_mse_loss
from meshgraphnet_impact.model import MeshGraphNet
from meshgraphnet_impact.sampler import CaseGroupedSampler


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0

    use_amp = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    for batch in loader:
        # Non-blocking GPU transfers.
        nodes = batch["node_features"].to(
            device, non_blocking=True
        )
        edges = batch["edge_features"].to(
            device, non_blocking=True
        )
        edge_index = batch["edge_index"].to(
            device, non_blocking=True
        )
        target = batch["target"].to(
            device, non_blocking=True
        )
        fixed = batch["fixed_mask"].to(
            device, non_blocking=True
        )
        body = batch["body_type"].to(
            device, non_blocking=True
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        # BF16 mixed precision for model computation.
        amp_context = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            )
            if use_amp
            else nullcontext()
        )

        with torch.set_grad_enabled(training):
            with amp_context:
                prediction = model(
                    nodes,
                    edge_index,
                    edges,
                )

            # Hard constraint: stationary rod.
            rod_mask = body.squeeze(-1) == 1
            prediction = prediction.masked_fill(
                rod_mask.unsqueeze(-1), 0.0
            )

            # Calculate loss in FP32 for stability.
            loss = masked_mse_loss(
                prediction.float(),
                target.squeeze(0).float(),
                body,
                fixed,
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def main():
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    seed = config["project"]["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        config["training"]["device"]
    )

    use_amp = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print("Device:", device)
    print("Mixed precision BF16:", use_amp)

    root = Path(config["data"]["root"])
    output = Path(config["output"]["directory"])
    output.mkdir(parents=True, exist_ok=True)

    train_data = ImpactDataset(root, "train")
    val_data = ImpactDataset(root, "val")

    train_sampler = CaseGroupedSampler(
        train_data,
        seed=seed,
    )

    # Keep workers at 0 initially to avoid
    # competing with ongoing FEM simulations.
    num_workers = config["training"].get(
        "num_workers", 0
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_data,
        batch_size=1,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = MeshGraphNet(
        node_input_dim=19,
        edge_input_dim=4,
        hidden_dim=config["model"]["hidden_dim"],
        message_passing_steps=config["model"]["message_passing_steps"],
    ).to(device)

    # Fused Adam reduces optimizer overhead on CUDA.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        fused=(device.type == "cuda"),
    )

    best_path = output / "best_model.pt"
    last_path = output / "last_model.pt"
    history_path = output / "training_history.csv"

    start_epoch = 1
    best_val = float("inf")

    # Resume from latest checkpoint.
    resume_path = (
        last_path if last_path.exists()
        else best_path if best_path.exists()
        else None
    )

    if resume_path is not None:
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_val = checkpoint.get(
            "best_val_loss",
            checkpoint["val_loss"],
        )

        train_sampler.epoch = start_epoch - 1

        print(
            f"Resumed from {resume_path} "
            f"at epoch {checkpoint['epoch']}",
            flush=True,
        )

    # Initialize CSV history.
    if not history_path.exists():
        with history_path.open(
            "w", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "val_loss",
                "time_minutes",
            ])

    total_epochs = config["training"]["epochs"]

    for epoch in range(
        start_epoch,
        total_epochs + 1,
    ):
        start = time.perf_counter()

        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            device,
        )

        elapsed = (
            time.perf_counter() - start
        ) / 60

        print(
            f"Epoch {epoch:03d} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"Time: {elapsed:.1f} min",
            flush=True,
        )

        with history_path.open(
            "a", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_loss,
                val_loss,
                elapsed,
            ])

        # Save best validation model.
        if val_loss < best_val:
            best_val = val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                best_path,
            )

            print(
                f"New best model saved: epoch {epoch}",
                flush=True,
            )

        # Save latest checkpoint atomically.
        temp_path = output / "last_model.tmp"

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": best_val,
            },
            temp_path,
        )

        temp_path.replace(last_path)

    print("Training completed.")


if __name__ == "__main__":
    main()