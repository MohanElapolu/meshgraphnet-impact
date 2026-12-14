
import numpy as np
from scipy.spatial import cKDTree


def build_contact_edges(
    points: np.ndarray,
    displacement: np.ndarray,
    contact_mask: np.ndarray,
    radius: float = 2.0,
    max_neighbors: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build bidirectional plate-rod proximity edges."""

    current = points + displacement

    plate_ids = np.flatnonzero(contact_mask[:, 0] > 0.5)
    rod_ids = np.flatnonzero(contact_mask[:, 1] > 0.5)

    if not len(plate_ids) or not len(rod_ids):
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
        )

    tree = cKDTree(current[rod_ids])

    neighbors = tree.query_ball_point(
        current[plate_ids],
        r=radius,
    )

    pairs = []

    for plate_id, local_neighbors in zip(plate_ids, neighbors):
        if not local_neighbors:
            continue

        local_neighbors = sorted(
            local_neighbors,
            key=lambda j: np.linalg.norm(
                current[plate_id] - current[rod_ids[j]]
            ),
        )[:max_neighbors]

        for j in local_neighbors:
            pairs.append((plate_id, rod_ids[j]))

    if not pairs:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
        )

    pairs = np.asarray(pairs, dtype=np.int64)

    # Bidirectional edges.
    edges = np.concatenate(
        [pairs, pairs[:, ::-1]],
        axis=0,
    )

    senders = edges[:, 0]
    receivers = edges[:, 1]

    relative = current[receivers] - current[senders]
    length = np.linalg.norm(
        relative, axis=1, keepdims=True
    )

    edge_features = np.concatenate(
        [relative, length], axis=1
    ).astype(np.float32)

    return edges.T.copy(), edge_features