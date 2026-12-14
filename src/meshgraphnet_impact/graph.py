
import numpy as np


# Local C3D10 node numbering:
# Corners: 0, 1, 2, 3
# Midsides: 4, 5, 6, 7, 8, 9
#
# Assumes standard ordering:
# 4=(0,1), 5=(1,2), 6=(2,0),
# 7=(0,3), 8=(1,3), 9=(2,3).

C3D10_EDGES = np.array(
    [
        [0, 4], [4, 1],
        [1, 5], [5, 2],
        [2, 6], [6, 0],
        [0, 7], [7, 3],
        [1, 8], [8, 3],
        [2, 9], [9, 3],
    ],
    dtype=np.int64,
)


def build_mesh_edges(
    cells: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    """Build bidirectional graph edges from C3D10 elements."""

    if cells.ndim != 2 or cells.shape[1] != 10:
        raise ValueError("Expected cells with shape (E, 10).")

    if np.any(cells < 0) or np.any(cells >= num_nodes):
        raise ValueError(
            "Cell indices must be zero-based and within node range."
        )

    edges = cells[:, C3D10_EDGES].reshape(-1, 2)

    # Add reverse directions for message passing.
    reverse_edges = edges[:, ::-1]
    edges = np.concatenate([edges, reverse_edges], axis=0)

    # Remove duplicate directed edges.
    edges = np.unique(edges, axis=0)

    # PyTorch Geometric convention: (2, number_of_edges)
    return edges.T.copy()