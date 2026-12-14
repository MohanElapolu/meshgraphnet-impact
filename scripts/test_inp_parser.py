
from pathlib import Path

import yaml

from meshgraphnet_impact.inp_parser import (
    parse_inp,
    get_body_node_ids,
    get_fixed_dofs,
)


with Path("configs/train.yaml").open() as f:
    config = yaml.safe_load(f)

root = Path(config["data"]["root"])
case = next(
    c for c in sorted(root.glob("case_*"))
    if (c / "plate_impact_reverse.inp").exists()
    and (c / "plate_impact_reverse.npz").exists()
)

print("Testing:", case.name)

path = case / "plate_impact_reverse.inp"

data = parse_inp(path)
plate, rod = get_body_node_ids(data)
fixed = get_fixed_dofs(data)

print("Total nodes:", len(data["nodes"]))
print("Total elements:", len(data["elements"]))
print("Plate nodes:", len(plate))
print("Rod nodes:", len(rod))
print("Overlapping nodes:", len(plate & rod))
print("Constrained nodes:", len(fixed))
print("Node sets:", list(data["nsets"]))
print("Surfaces:", list(data["surfaces"]))



import numpy as np

npz_path = case / "plate_impact_reverse.npz"

with np.load(npz_path) as npz:
    points = npz["points"]
    cells = npz["cells"]

print("\nNPZ nodes:", len(points))
print("NPZ elements:", len(cells))

inp_node_ids = sorted(data["nodes"])
inp_points = np.array([data["nodes"][i] for i in inp_node_ids])

print("INP nodes:", len(inp_points))
print("Node counts match:", len(points) == len(inp_points))

if len(points) == len(inp_points):
    print(
        "Coordinates match in sorted-ID order:",
        np.allclose(points, inp_points, atol=1e-6),
    )


# Identify auxiliary nodes
auxiliary = (
    data["nsets"].get("ROD_REF", set())
    | data["nsets"].get("ROD_ROT", set())
)

print("\nAuxiliary node IDs:", sorted(auxiliary))

# Remove auxiliary nodes from INP coordinates
physical_ids = sorted(set(data["nodes"]) - auxiliary)

physical_points = np.array(
    [data["nodes"][nid] for nid in physical_ids]
)

print("Physical INP nodes:", len(physical_points))
print("NPZ nodes:", len(points))

if len(physical_points) == len(points):
    print(
        "Coordinates match:",
        np.allclose(physical_points, points, atol=1e-6),
    )


print("\nPlate elements:", len(data["elsets"]["PLATE"]))
print("Rod elements:", len(data["elsets"]["ROD"]))

print("Total physical elements:",
      len(data["elsets"]["PLATE"] | data["elsets"]["ROD"]))

print("Unclassified elements:",
      set(data["elements"]) -
      (data["elsets"]["PLATE"] | data["elsets"]["ROD"]))