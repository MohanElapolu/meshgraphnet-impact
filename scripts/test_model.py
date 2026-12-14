
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from meshgraphnet_impact.dataset import ImpactDataset
from meshgraphnet_impact.losses import masked_mse_loss
from meshgraphnet_impact.model import MeshGraphNet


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
    shuffle=False,
    num_workers=0,
)

batch = next(iter(loader))

model = MeshGraphNet(
    hidden_dim=128,
    message_passing_steps=10,
).to(device)

nodes = batch["node_features"].to(device)
edges = batch["edge_features"].to(device)
edge_index = batch["edge_index"].to(device)
target = batch["target"].squeeze(0).to(device)

prediction = model(nodes, edge_index, edges)

loss = masked_mse_loss(
    prediction,
    target,
    batch["body_type"].to(device),
    batch["fixed_mask"].to(device),
)

loss.backward()

print("Device:", device)
print("Prediction shape:", prediction.shape)
print("Target shape:", target.shape)
print("Loss:", loss.item())
print("Backward pass: successful")
print("Node feature count:", batch["node_features"].shape[-1])
print("Dynamic contact edges:", batch["num_contact_edges"].item())



import numpy as np

case_name = dataset.samples[0][0]

indices = [
    i for i, (name, _) in enumerate(dataset.samples)
    if name == case_name
]

print("\nContact edge evolution:", case_name)

for j in np.unique(
    np.linspace(0, len(indices) - 1, 10, dtype=int)
):
    sample = dataset[indices[j]]

    print(
        f"Timestep {dataset.samples[indices[j]][1]:3d}: "
        f"{sample['num_contact_edges'].item()} contact edges"
    )