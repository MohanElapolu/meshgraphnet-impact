
import json
from pathlib import Path

import numpy as np
import yaml


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    print(f"Dataset root: {root}")

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    valid = 0
    invalid = 0

    for case in sorted(root.glob("case_*")):
        npz_path = case / "plate_impact_reverse.npz"
        params_path = case / "parameters.json"

        if not npz_path.is_file() or not params_path.is_file():
            continue

        try:
            with params_path.open() as f:
                params = json.load(f)

            with np.load(npz_path) as data:
                points = data["points"]
                cells = data["cells"]
                times = data["times"]
                displacement = data["displacement"]
                velocity = data["velocity"]

                n_times = len(times)
                n_nodes = len(points)

                assert points.shape == (n_nodes, 3)
                assert cells.ndim == 2 and cells.shape[1] == 10
                assert displacement.shape == (n_times, n_nodes, 3)
                assert velocity.shape == (n_times, n_nodes, 3)
                assert np.all(np.diff(times) > 0)
                assert np.isfinite(displacement).all()
                assert np.isfinite(velocity).all()

                valid += 1

                if valid == 1:
                    print("\nExample simulation:")
                    print(f"Case: {case.name}")
                    print(f"Parameters: {params}")
                    print(f"Nodes: {n_nodes}")
                    print(f"Elements: {len(cells)}")
                    print(f"Snapshots: {n_times}")
                    print(f"Time range: {times[0]:.6f} to {times[-1]:.6f} s")

        except (OSError, ValueError, KeyError, AssertionError) as exc:
            invalid += 1
            print(f"INVALID {case.name}: {exc}")

    print("\nDataset summary")
    print(f"Valid cases: {valid}")
    print(f"Invalid cases: {invalid}")


if __name__ == "__main__":
    main()