
from pathlib import Path
import time

import numpy as np

from meshgraphnet_impact.contact import build_contact_edges


CACHE_DIR = Path("outputs/cache")
CONTACT_DIR = Path("outputs/contact_cache")

CONTACT_RADIUS = 2.0
MAX_CONTACT_NEIGHBORS = 8


def precompute_case(cache_path: Path) -> None:
    output_path = CONTACT_DIR / cache_path.name

    if output_path.exists():
        print(f"Skipping {cache_path.stem}: already exists", flush=True)
        return

    start = time.perf_counter()

    with np.load(cache_path) as data:
        points = data["points"]
        displacement = data["displacement"]
        contact_mask = data["contact_mask"]
        n_times = len(data["times"])

    indices = []
    features = []
    offsets = [0]

    for t in range(n_times - 1):
        edge_index, edge_features = build_contact_edges(
            points=points,
            displacement=displacement[t],
            contact_mask=contact_mask,
            radius=CONTACT_RADIUS,
            max_neighbors=MAX_CONTACT_NEIGHBORS,
        )

        indices.append(edge_index.astype(np.int32))
        features.append(edge_features.astype(np.float32))
        offsets.append(offsets[-1] + edge_index.shape[1])

    if offsets[-1] > 0:
        all_indices = np.concatenate(indices, axis=1)
        all_features = np.concatenate(features, axis=0)
    else:
        all_indices = np.empty((2, 0), dtype=np.int32)
        all_features = np.empty((0, 4), dtype=np.float32)

    temp_path = output_path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp_path,
        contact_edge_index=all_indices,
        contact_edge_features=all_features,
        contact_edge_offsets=np.asarray(offsets, dtype=np.int64),
    )

    temp_path.replace(output_path)

    elapsed = time.perf_counter() - start

    print(
        f"{cache_path.stem}: "
        f"{n_times - 1} transitions, "
        f"{offsets[-1]} contact edges, "
        f"{elapsed:.1f} seconds",
        flush=True,
    )


def main() -> None:
    CONTACT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(CACHE_DIR.glob("case_*.npz"))

    print(f"Found {len(files)} cases", flush=True)

    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}]", end=" ", flush=True)
        precompute_case(path)

    print("Contact preprocessing completed.", flush=True)


if __name__ == "__main__":
    main()