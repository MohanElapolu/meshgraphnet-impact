
from pathlib import Path

import numpy as np
import yaml

from meshgraphnet_impact.graph import build_mesh_edges


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    case = root / "case_0001" / "plate_impact_reverse.npz"

    with np.load(case) as data:
        points = data["points"]
        cells = data["cells"]

        print("Nodes:", len(points))
        print("Elements:", len(cells))
        print("Cell index minimum:", cells.min())
        print("Cell index maximum:", cells.max())

        edge_index = build_mesh_edges(cells, len(points))

    print("Graph nodes:", len(points))
    print("Directed graph edges:", edge_index.shape[1])
    print("Edge index shape:", edge_index.shape)


if __name__ == "__main__":
    main()
