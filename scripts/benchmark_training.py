
import time
from itertools import islice
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from meshgraphnet_impact.dataset import ImpactDataset
from meshgraphnet_impact.losses import masked_mse_loss
from meshgraphnet_impact.model import MeshGraphNet


def run_batches(
    model,
    loader,
    device,
    max_batches,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_contact_edges = 0
    count = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    for batch in islice(loader, max_batches):
        nodes = batch["node_features"].to(device)
        edges = batch["edge_features"].to(device)
        edge_index = batch["edge_index"].to(device)
        target = batch["target"].squeeze(0).to(device)
        fixed = batch["fixed_mask"].to(device)
        body = batch["body_type"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            prediction = model(nodes, edge_index, edges)

            loss = masked_mse_loss(
                prediction,
                target,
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
        total_contact_edges += batch["num_contact_edges"].item()
        count += 1

        if training and count % 20 == 0:
            print(
                f"Training batch {count}/{max_batches} | "
                f"Loss: {loss.item():.6f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda"
        else 0.0
    )

    return {
        "batches": count,
        "mean_loss": total_loss / max(count, 1),
        "elapsed_seconds": elapsed,
        "seconds_per_batch": elapsed / max(count, 1),
        "peak_gpu_memory_gb": peak_memory,
        "mean_contact_edges": total_contact_edges / max(count, 1),
    }


def main():
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    root = Path(config["data"]["root"])

    train_dataset = ImpactDataset(root, "train")
    val_dataset = ImpactDataset(root, "val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )

    model = MeshGraphNet(
        node_input_dim=19,
        hidden_dim=config["model"]["hidden_dim"],
        message_passing_steps=config["model"]["message_passing_steps"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    print("Device:", device)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    print("\n--- Training benchmark ---")

    train_results = run_batches(
        model,
        train_loader,
        device,
        max_batches=100,
        optimizer=optimizer,
    )

    print("\n--- Validation benchmark ---")

    val_results = run_batches(
        model,
        val_loader,
        device,
        max_batches=20,
    )

    print("\n========== RESULTS ==========")

    for name, results in [
        ("Training", train_results),
        ("Validation", val_results),
    ]:
        print(f"\n{name}")

        for key, value in results.items():
            print(f"{key}: {value:.6f}")

    estimated_epoch_minutes = (
        train_results["seconds_per_batch"]
        * len(train_dataset)
        / 60
    )

    print(
        f"\nEstimated full training epoch: "
        f"{estimated_epoch_minutes:.1f} minutes"
    )


if __name__ == "__main__":
    main()