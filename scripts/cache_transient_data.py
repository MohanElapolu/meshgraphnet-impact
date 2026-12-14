
import json
from pathlib import Path

import numpy as np
import yaml


def main():
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    cache_dir = Path("outputs/cache")

    with Path("outputs/splits.json").open() as f:
        splits = json.load(f)

    names = sorted(set(
        name
        for split in ("train", "val", "test")
        for name in splits[split]
    ))

    for i, name in enumerate(names, start=1):
        cache_path = cache_dir / f"{name}.npz"
        source_path = root / name / "plate_impact_reverse.npz"

        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        with np.load(cache_path) as data:
            cached = {
                key: data[key].copy()
                for key in data.files
            }

        # Skip cases already converted.
        if all(
            key in cached
            for key in (
                "times",
                "displacement",
                "velocity",
                "condition",
            )
        ):
            continue

        with np.load(source_path) as data:
            cached["times"] = data["times"].copy()
            cached["displacement"] = data["displacement"].copy()
            cached["velocity"] = data["velocity"].copy()

        with (root / name / "parameters.json").open() as f:
            params = json.load(f)

        cached["condition"] = np.array(
            [
                params["hole_x"],
                params["rod_x"],
                params["initial_velocity"],
            ],
            dtype=np.float32,
        )

        # Write safely before replacing the existing cache.
        temp_path = cache_path.with_suffix(".tmp.npz")

        np.savez(temp_path, **cached)
        temp_path.replace(cache_path)

        if i % 50 == 0 or i == len(names):
            print(f"Processed {i}/{len(names)} cases", flush=True)

    print(f"\nCached {len(names)} cases.")
    print("Cache directory:", cache_dir)


if __name__ == "__main__":
    main()