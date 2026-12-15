
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from meshgraphnet_impact.contact import build_contact_edges


class ImpactDataset(Dataset):
    """Normalized FEM transitions with cached static graphs."""

    def __init__(
        self,
        root: Path,
        split: str,
        splits_path: Path = Path("outputs/splits.json"),
        cache_dir: Path = Path("outputs/cache"),
        contact_cache_dir: Path = Path("outputs/contact_cache"),
        normalization_path: Path = Path("outputs/normalization.npz"),
    ) -> None:
        self.root = Path(root)
        self.cache_dir = Path(cache_dir)
        self.contact_cache_dir = Path(contact_cache_dir)
        self.contact_radius = 2.0
        self.max_contact_neighbors = 8

        with Path(splits_path).open() as f:
            splits = json.load(f)

        if split not in splits:
            raise ValueError(f"Unknown split: {split}")

        with np.load(normalization_path) as data:
            self.stats = {
                key: data[key].copy()
                for key in data.files
            }

        self.samples = []

        for name in splits[split]:
            case = self.root / name
            npz_path = case / "plate_impact_reverse.npz"
            cache_path = self.cache_dir / f"{name}.npz"

            if not npz_path.exists() or not cache_path.exists():
                raise FileNotFoundError(
                    f"Missing NPZ or cache for {name}"
                )

            with np.load(cache_path) as data:
                n_times = len(data["times"])

            for t in range(n_times - 1):
                self.samples.append((name, t))


    @lru_cache(maxsize=2)
    def _load_case(self, name: str) -> dict:
        cache_path = self.cache_dir / f"{name}.npz"

        with np.load(cache_path) as data:
            required = (
                "times",
                "displacement",
                "velocity",
                "condition",
            )

            missing = [
                key for key in required
                if key not in data.files
            ]

            if missing:
                raise ValueError(
                    f"Incomplete cache for {name}: {missing}"
                )

            return {
                key: data[key].copy()
                for key in data.files
            }

    @lru_cache(maxsize=2)
    def _load_contact_case(self, name: str) -> dict:
        cache_path = self.contact_cache_dir / f"{name}.npz"

        with np.load(cache_path) as data:
            return {
                key: data[key].copy()
                for key in data.files
            }


        def _normalize(self, values, key):
            mean = self.stats[f"{key}_mean"]
            std = self.stats[f"{key}_std"]

            return ((values - mean) / std).astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def _normalize(self, values, key):
        mean = self.stats[f"{key}_mean"]
        std = self.stats[f"{key}_std"]

        return ((values - mean) / std).astype(np.float32)


    def __getitem__(self, index: int) -> dict:
        name, t = self.samples[index]
        data = self._load_case(name)

        points = data["points"]
        u = data["displacement"][t]
        v = data["velocity"][t]

        dt = data["times"][t + 1] - data["times"][t]
        n = len(points)

        # Case-level conditioning.
        with (self.root / name / "parameters.json").open() as f:
            params = json.load(f)

        condition = np.array(
            [[
                params["hole_x"],
                params["rod_x"],
                params["initial_velocity"],
            ]],
            dtype=np.float32,
        )

        condition = self._normalize(condition, "condition")
        condition = np.broadcast_to(condition, (n, 3))

        dt_array = np.full((n, 1), dt, dtype=np.float32)

        node_features = np.concatenate(
            [
                self._normalize(points, "position"),
                self._normalize(u, "displacement"),
                self._normalize(v, "velocity"),
                data["body_type"],
                data["fixed_mask"],
                data["contact_mask"],
                self._normalize(dt_array, "dt"),
                condition,
            ],
            axis=1,
        ).astype(np.float32)

        # Static mesh edges from the existing cache.
        mesh_edge_index = data["edge_index"]
        mesh_edge_features = data["edge_features"]

        # Dynamic contact edges at timestep t.
        # Load precomputed contact edges for timestep t.
        contact_cache_path = self.contact_cache_dir / f"{name}.npz"

        contact_data = self._load_contact_case(name)

        offsets = contact_data["contact_edge_offsets"]

        start = offsets[t]
        end = offsets[t + 1]

        contact_edge_index = contact_data[
            "contact_edge_index"
        ][:, start:end]

        contact_edge_features = contact_data[
            "contact_edge_features"
        ][start:end]

        edge_index = np.concatenate(
            [mesh_edge_index, contact_edge_index],
            axis=1,
        )

        edge_features = np.concatenate(
            [
                self._normalize(mesh_edge_features, "edge"),
                self._normalize(contact_edge_features, "edge"),
            ],
            axis=0,
        ).astype(np.float32)

        # Ground-truth velocity increment.
        delta_v = data["velocity"][t + 1] - v
        target = self._normalize(delta_v, "target")

        return {
            "node_features": torch.from_numpy(
                node_features.copy()
            ),
            "edge_index": torch.from_numpy(
                edge_index.copy()
            ).long(),
            "edge_features": torch.from_numpy(
                edge_features.copy()
            ),
            "target": torch.from_numpy(target.copy()),
            "fixed_mask": torch.from_numpy(
                data["fixed_mask"].copy()
            ),
            "body_type": torch.from_numpy(
                data["body_type"].copy()
            ),
            "num_contact_edges": torch.tensor(
                contact_edge_index.shape[1],
                dtype=torch.long,
            ),
        }