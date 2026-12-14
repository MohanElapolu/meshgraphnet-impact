
import json
from pathlib import Path

import numpy as np
import yaml

from meshgraphnet_impact.features import build_features


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    output = Path(config["output"]["directory"])
    cache_dir = output / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    with (output / "splits.json").open() as f:
        splits = json.load(f)

    case_names = sorted(set().union(*map(set, splits.values())))

    for i, name in enumerate(case_names, start=1):
        destination = cache_dir / f"{name}.npz"

        if destination.exists():
            continue

        case = root / name
        features = build_features(case, time_index=0)

        # First 3 features are reference coordinates.
        # Remaining static fields are body and boundary flags.
        x = features["node_features"]

        np.savez(
            destination,
            points=x[:, 0:3],
            body_type=features["body_type"],
            fixed_mask=features["fixed_mask"],
            contact_mask=features["contact_mask"],
            edge_index=features["edge_index"],
            edge_features=features["edge_features"],
        )

        print(f"[{i}/{len(case_names)}] Cached {name}")

    print(f"\nCompleted. Cache directory: {cache_dir}")


if __name__ == "__main__":
    main()