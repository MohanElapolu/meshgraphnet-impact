
import json
import random
from pathlib import Path

import yaml


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    seed = config["project"]["seed"]

    cases = sorted(root.glob("case_*"))

    valid_cases = [
        case.name
        for case in cases
        if (case / "plate_impact_reverse.inp").exists()
        and (case / "plate_impact_reverse.npz").exists()
    ]

    rng = random.Random(seed)
    rng.shuffle(valid_cases)

    n = len(valid_cases)

    n_train = int(n * config["data"]["train_ratio"])
    n_val = int(n * config["data"]["val_ratio"])

    splits = {
        "train": valid_cases[:n_train],
        "val": valid_cases[n_train:n_train + n_val],
        "test": valid_cases[n_train + n_val:],
    }

    output = Path(config["output"]["directory"])
    output.mkdir(parents=True, exist_ok=True)

    path = output / "splits.json"

    with path.open("w") as f:
        json.dump(splits, f, indent=2)

    print("Saved:", path)

    for split, names in splits.items():
        print(f"{split}: {len(names)} cases")


if __name__ == "__main__":
    main()