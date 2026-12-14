
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from meshgraphnet_impact.dataset import ImpactDataset


with Path("configs/train.yaml").open() as f:
    config = yaml.safe_load(f)

root = Path(config["data"]["root"])

train_dataset = ImpactDataset(root, split="train")
val_dataset = ImpactDataset(root, split="val")
test_dataset = ImpactDataset(root, split="test")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))

loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
)

batch = next(iter(loader))

for key, value in batch.items():
    print(f"{key}: {tuple(value.shape)}")


import numpy as np

case_name = train_dataset.samples[0][0]

indices = [
    i for i, (name, _) in enumerate(train_dataset.samples)
    if name == case_name
]

print("\nContact edge evolution:", case_name)

for index in np.linspace(
    0, len(indices) - 1, 10, dtype=int
):
    sample = train_dataset[indices[index]]

    print(
        f"Step {index:3d}: "
        f"{sample['num_contact_edges'].item()} contact edges"
    )