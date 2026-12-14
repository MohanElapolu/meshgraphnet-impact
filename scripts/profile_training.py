
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from meshgraphnet_impact.dataset import ImpactDataset
from meshgraphnet_impact.losses import masked_mse_loss
from meshgraphnet_impact.model import MeshGraphNet


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = ImpactDataset(
        Path(config["data"]["root"]),
        split="train",
    )

    loader = DataLoader(
        dataset,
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

    timings = {
        "data_loading": [],
        "forward": [],
        "backward": [],
        "optimizer": [],
    }

    warmup = 5
    measured = 50

    iterator = iter(loader)

    for step in range(warmup + measured):
        sync(device)
        start = time.perf_counter()

        batch = next(iterator)

        nodes = batch["node_features"].to(device)
        edges = batch["edge_features"].to(device)
        edge_index = batch["edge_index"].to(device)
        target = batch["target"].squeeze(0).to(device)
        fixed = batch["fixed_mask"].to(device)
        body = batch["body_type"].to(device)

        sync(device)
        t1 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        prediction = model(nodes, edge_index, edges)

        loss = masked_mse_loss(
            prediction,
            target,
            body,
            fixed,
        )

        sync(device)
        t2 = time.perf_counter()

        loss.backward()

        sync(device)
        t3 = time.perf_counter()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        sync(device)
        t4 = time.perf_counter()

        if step >= warmup:
            timings["data_loading"].append(t1 - start)
            timings["forward"].append(t2 - t1)
            timings["backward"].append(t3 - t2)
            timings["optimizer"].append(t4 - t3)

        if (step + 1) % 10 == 0:
            print(
                f"Completed {step + 1}/{warmup + measured}",
                flush=True,
            )

    print("\n========== PROFILING RESULTS ==========")

    total = sum(
        sum(values) for values in timings.values()
    )

    for name, values in timings.items():
        elapsed = sum(values)
        mean_ms = elapsed / len(values) * 1000
        percentage = elapsed / total * 100

        print(
            f"{name:15s}: "
            f"{mean_ms:8.2f} ms/batch "
            f"({percentage:5.1f}%)"
        )

    print(
        f"\nTotal: "
        f"{total / measured * 1000:.2f} ms/batch"
    )


if __name__ == "__main__":
    main()