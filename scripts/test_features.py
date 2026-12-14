
from pathlib import Path

import yaml

from meshgraphnet_impact.features import build_features


with Path("configs/train.yaml").open() as f:
    config = yaml.safe_load(f)

root = Path(config["data"]["root"])

case = next(
    c for c in sorted(root.glob("case_*"))
    if (c / "plate_impact_reverse.inp").exists()
    and (c / "plate_impact_reverse.npz").exists()
)

print("Testing:", case.name)

result = build_features(case, time_index=0)

for key, value in result.items():
    if hasattr(value, "shape"):
        print(f"{key}: {value.shape}")
    else:
        print(f"{key}: {value}")


import numpy as np

from meshgraphnet_impact.inp_parser import parse_inp

inp = parse_inp(case / "plate_impact_reverse.inp")

auxiliary = (
    inp["nsets"].get("ROD_REF", set())
    | inp["nsets"].get("ROD_ROT", set())
)

physical_ids = sorted(set(inp["nodes"]) - auxiliary)
id_to_index = {
    nid: i for i, nid in enumerate(physical_ids)
}

element_ids = sorted(
    inp["elsets"]["PLATE"] | inp["elsets"]["ROD"]
)

inp_cells = np.array(
    [
        [id_to_index[nid] for nid in inp["elements"][eid]]
        for eid in element_ids
    ],
    dtype=np.int64,
)

with np.load(case / "plate_impact_reverse.npz") as npz:
    npz_cells = npz["cells"]

print("\nConnectivity validation:")
print("INP cells:", inp_cells.shape)
print("NPZ cells:", npz_cells.shape)
print("Exact connectivity match:", np.array_equal(inp_cells, npz_cells))