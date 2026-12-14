
from pathlib import Path

import numpy as np

from meshgraphnet_impact.graph import build_mesh_edges
from meshgraphnet_impact.inp_parser import (
    get_body_node_ids,
    get_fixed_dofs,
    parse_inp,
)


def get_surface_nodes(data: dict, name: str) -> set[int]:
    """Extract nodes from an element-based CalculiX surface."""

    # Local face numbering for C3D10 elements.
    # Verify against the CalculiX face convention before use.
    face_nodes = {
        "S1": [0, 1, 2, 4, 5, 6],
        "S2": [0, 3, 1, 7, 8, 4],
        "S3": [1, 3, 2, 8, 9, 5],
        "S4": [2, 3, 0, 9, 7, 6],
    }

    result = set()

    for row in data["surfaces"].get(name, []):
        element_ref, face = row[:2]
        face = face.upper()

        if face not in face_nodes:
            raise ValueError(f"Unknown face: {face}")

        if element_ref.isdigit():
            element_ids = [int(element_ref)]
        else:
            element_ids = data["elsets"][element_ref.upper()]

        for eid in element_ids:
            connectivity = data["elements"][eid]

            for local_index in face_nodes[face]:
                result.add(connectivity[local_index])

    return result


def build_features(case_dir: Path, time_index: int = 0) -> dict:
    """Build MeshGraphNet features for one simulation timestep."""

    case_dir = Path(case_dir)

    inp = parse_inp(case_dir / "plate_impact_reverse.inp")

    with np.load(case_dir / "plate_impact_reverse.npz") as npz:
        points = npz["points"].copy()
        cells = npz["cells"].copy()
        times = npz["times"].copy()
        displacement = npz["displacement"][time_index].copy()
        velocity = npz["velocity"][time_index].copy()

    auxiliary = (
        inp["nsets"].get("ROD_REF", set())
        | inp["nsets"].get("ROD_ROT", set())
    )

    physical_ids = sorted(set(inp["nodes"]) - auxiliary)

    inp_points = np.array(
        [inp["nodes"][nid] for nid in physical_ids]
    )

    if inp_points.shape != points.shape:
        raise ValueError("INP and NPZ node counts differ.")

    if not np.allclose(inp_points, points, atol=1e-6):
        raise ValueError("INP and NPZ node ordering differs.")

    id_to_index = {
        nid: index for index, nid in enumerate(physical_ids)
    }

    plate_ids, rod_ids = get_body_node_ids(inp)
    fixed = get_fixed_dofs(inp)

    plate_contact = get_surface_nodes(inp, "PLATE_CONTACT")
    rod_contact = get_surface_nodes(inp, "ROD_CONTACT")

    n = len(points)

    body_type = np.zeros((n, 1), dtype=np.float32)
    fixed_mask = np.zeros((n, 3), dtype=np.float32)
    contact_mask = np.zeros((n, 2), dtype=np.float32)

    for nid in plate_ids:
        body_type[id_to_index[nid], 0] = 0.0

    for nid in rod_ids:
        body_type[id_to_index[nid], 0] = 1.0

    for nid, mask in fixed.items():
        if nid in id_to_index:
            fixed_mask[id_to_index[nid]] = mask

    for nid in plate_contact:
        contact_mask[id_to_index[nid], 0] = 1.0

    for nid in rod_contact:
        contact_mask[id_to_index[nid], 1] = 1.0

    if time_index >= len(times) - 1:
        raise ValueError("time_index must have a next timestep.")

    dt = times[time_index + 1] - times[time_index]
    dt_feature = np.full((n, 1), dt, dtype=np.float32)

    node_features = np.concatenate(
        [
            points.astype(np.float32),
            displacement.astype(np.float32),
            velocity.astype(np.float32),
            body_type,
            fixed_mask,
            contact_mask,
            dt_feature,
        ],
        axis=1,
    )

    edge_index = build_mesh_edges(cells, n)

    senders, receivers = edge_index
    relative = points[receivers] - points[senders]
    length = np.linalg.norm(relative, axis=1, keepdims=True)

    edge_features = np.concatenate(
        [relative, length], axis=1
    ).astype(np.float32)

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "body_type": body_type,
        "fixed_mask": fixed_mask,
        "contact_mask": contact_mask,
        "dt": dt,
    }