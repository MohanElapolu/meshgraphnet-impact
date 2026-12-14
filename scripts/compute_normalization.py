
import json
from pathlib import Path

import numpy as np
import yaml


class RunningStats:
    """Accumulate population statistics without concatenating data."""

    def __init__(self, dimensions: int):
        self.count = 0
        self.total = np.zeros(dimensions, dtype=np.float64)
        self.squares = np.zeros(dimensions, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        x = np.asarray(values, dtype=np.float64)
        x = x.reshape(-1, self.total.size)

        self.count += len(x)
        self.total += x.sum(axis=0)
        self.squares += np.square(x).sum(axis=0)

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.total / self.count
        variance = self.squares / self.count - mean**2
        std = np.sqrt(np.maximum(variance, 0.0))
        std = np.maximum(std, 1e-8)

        return mean.astype(np.float32), std.astype(np.float32)


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    output = Path(config["output"]["directory"])

    with (output / "splits.json").open() as f:
        splits = json.load(f)

    position_stats = RunningStats(3)
    displacement_stats = RunningStats(3)
    velocity_stats = RunningStats(3)
    dt_stats = RunningStats(1)
    target_stats = RunningStats(3)
    edge_stats = RunningStats(4)
    condition_stats = RunningStats(3)

    for i, name in enumerate(splits["train"], start=1):
        with np.load(output / "cache" / f"{name}.npz") as cache:
            points = cache["points"]
            edge_features = cache["edge_features"]

        with np.load(root / name / "plate_impact_reverse.npz") as data:
            times = data["times"]
            u = data["displacement"]
            v = data["velocity"]

            steps = len(times) - 1
            if steps < 1:
                raise ValueError(f"No transitions in {name}")

            # Match the sampling distribution of the Dataset:
            # one observation per node per transition.
            for t in range(steps):
                position_stats.update(points)
                displacement_stats.update(u[t])
                velocity_stats.update(v[t])

                dt = times[t + 1] - times[t]
                dt_stats.update(np.array([[dt]]))

                target_stats.update(v[t + 1] - v[t])

            edge_stats.update(edge_features)

        with (root / name / "parameters.json").open() as f:
            params = json.load(f)

        condition = np.array(
            [[
                params["hole_x"],
                params["rod_x"],
                params["initial_velocity"],
            ]],
            dtype=np.float64,
        )

        condition_stats.update(condition)

        if i % 25 == 0:
            print(f"Processed {i}/{len(splits['train'])} cases")

    stats = {}

    for key, accumulator in [
        ("position", position_stats),
        ("displacement", displacement_stats),
        ("velocity", velocity_stats),
        ("dt", dt_stats),
        ("target", target_stats),
        ("edge", edge_stats),
        ("condition", condition_stats),
    ]:
        mean, std = accumulator.result()
        stats[f"{key}_mean"] = mean
        stats[f"{key}_std"] = std

    np.savez(output / "normalization.npz", **stats)

    print("\nSaved:", output / "normalization.npz")
    print("Target mean:", stats["target_mean"])
    print("Target std:", stats["target_std"])


if __name__ == "__main__":
    main()