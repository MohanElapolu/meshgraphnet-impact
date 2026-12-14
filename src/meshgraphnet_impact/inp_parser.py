
from pathlib import Path

import numpy as np


def parse_inp(path: Path) -> dict:
    nodes = {}
    elements = {}
    nsets = {}
    elsets = {}
    surfaces = {}
    boundaries = []

    section = None
    section_name = None
    generate = False

    with Path(path).open(errors="replace") as f:
        for raw in f:
            line = raw.strip()

            if not line or line.startswith("**"):
                continue

            if line.startswith("*"):
                parts = [p.strip() for p in line[1:].split(",")]
                section = parts[0].upper()
                options = {}

                for part in parts[1:]:
                    if "=" in part:
                        k, v = part.split("=", 1)
                        options[k.strip().upper()] = v.strip().upper()

                section_name = options.get(
                    "NSET" if section == "NSET"
                    else "ELSET" if section == "ELSET"
                    else "NAME"
                )
                generate = any(
                    p.upper() == "GENERATE" for p in parts[1:]
                )
                continue

            values = [v.strip() for v in line.split(",") if v.strip()]

            if section == "NODE":
                nodes[int(values[0])] = [
                    float(v) for v in values[1:4]
                ]

            elif section == "ELEMENT":
                elements[int(values[0])] = [
                    int(v) for v in values[1:]
                ]

            elif section in ("NSET", "ELSET"):
                target = nsets if section == "NSET" else elsets
                target.setdefault(section_name, set())

                if generate:
                    start, end = map(int, values[:2])
                    step = int(values[2]) if len(values) > 2 else 1
                    target[section_name].update(
                        range(start, end + 1, step)
                    )
                else:
                    target[section_name].update(map(int, values))

            elif section == "SURFACE":
                surfaces.setdefault(section_name, [])
                surfaces[section_name].append(values)

            elif section == "BOUNDARY":
                boundaries.append(values)

    return {
        "nodes": nodes,
        "elements": elements,
        "nsets": nsets,
        "elsets": elsets,
        "surfaces": surfaces,
        "boundaries": boundaries,
    }


def get_body_node_ids(data: dict) -> tuple[set, set]:
    elements = data["elements"]

    plate = set()
    rod = set()

    for eid in data["elsets"]["PLATE"]:
        plate.update(elements[eid])

    for eid in data["elsets"]["ROD"]:
        rod.update(elements[eid])

    return plate, rod


def get_fixed_dofs(data: dict) -> dict:
    fixed = {}

    for row in data["boundaries"]:
        target = row[0]
        first = int(row[1])
        last = int(row[2]) if len(row) > 2 else first

        if target.isdigit():
            node_ids = [int(target)]
        else:
            node_ids = data["nsets"].get(target.upper(), set())

        for nid in node_ids:
            mask = fixed.setdefault(nid, np.zeros(3, dtype=np.float32))

            for dof in range(first, last + 1):
                if 1 <= dof <= 3:
                    mask[dof - 1] = 1.0

    return fixed