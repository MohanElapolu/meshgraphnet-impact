
from pathlib import Path

import numpy as np
import yaml

from meshgraphnet_impact.features import (
    build_features,
    get_surface_nodes,
)
from meshgraphnet_impact.inp_parser import (
    get_body_node_ids,
    parse_inp,
)


def validate_case(case: Path) -> dict:
    inp = parse_inp(case / "plate_impact_reverse.inp")

    with np.load(case / "plate_impact_reverse.npz") as npz:
        points = npz["points"]
        cells = npz["cells"]
        times = npz["times"]

        auxiliary = (
            inp["nsets"].get("ROD_REF", set())
            | inp["nsets"].get("ROD_ROT", set())
        )

        physical_ids = sorted(set(inp["nodes"]) - auxiliary)
        id_to_index = {
            nid: i for i, nid in enumerate(physical_ids)
        }

        inp_points = np.array(
            [inp["nodes"][nid] for nid in physical_ids]
        )

        if not np.allclose(points, inp_points, atol=1e-6):
            raise ValueError("Node coordinates/order mismatch")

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

        if not np.array_equal(cells, inp_cells):
            raise ValueError("Element connectivity mismatch")

        plate, rod = get_body_node_ids(inp)

        if plate & rod:
            raise ValueError("Plate/rod nodes overlap")

        if plate | rod != set(physical_ids):
            raise ValueError("Unclassified physical nodes")

        plate_contact = get_surface_nodes(inp, "PLATE_CONTACT")
        rod_contact = get_surface_nodes(inp, "ROD_CONTACT")

        if not plate_contact:
            raise ValueError("Empty plate contact surface")

        if not rod_contact:
            raise ValueError("Empty rod contact surface")

        if not plate_contact <= plate:
            raise ValueError("Plate contact contains non-plate nodes")

        if not rod_contact <= rod:
            raise ValueError("Rod contact contains non-rod nodes")

        if len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("Invalid time increments")

        n_nodes = len(points)
        n_elements = len(cells)
        n_steps = len(times)

    features = build_features(case, time_index=0)

    if features["node_features"].shape != (n_nodes, 16):
        raise ValueError("Unexpected node feature shape")

    if features["edge_features"].shape[1] != 4:
        raise ValueError("Unexpected edge feature shape")

    if not np.isfinite(features["node_features"]).all():
        raise ValueError("Nonfinite node features")

    if not np.isfinite(features["edge_features"]).all():
        raise ValueError("Nonfinite edge features")

    return {
        "nodes": n_nodes,
        "elements": n_elements,
        "timesteps": n_steps,
        "plate_contact_nodes": len(plate_contact),
        "rod_contact_nodes": len(rod_contact),
        "edges": features["edge_index"].shape[1],
    }


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])
    cases = sorted(root.glob("case_*"))

    passed = []
    failed = []
    missing = []

    for case in cases:
        npz_path = case / "plate_impact_reverse.npz"
        inp_path = case / "plate_impact_reverse.inp"

        if not npz_path.exists() or not inp_path.exists():
            missing.append(case.name)
            continue

        try:
            result = validate_case(case)
            passed.append((case.name, result))
            print(f"PASS {case.name}: {result}")

        except Exception as exc:
            failed.append((case.name, str(exc)))
            print(f"FAIL {case.name}: {exc}")

    print("\n========== SUMMARY ==========")
    print("Total cases:", len(cases))
    print("Passed:", len(passed))
    print("Failed:", len(failed))
    print("Missing files:", len(missing))

    if failed:
        print("\nFailed cases:")
        for name, reason in failed:
            print(name, reason)

    if missing:
        print("\nMissing-file cases:", missing)


if __name__ == "__main__":
    main()