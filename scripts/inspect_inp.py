
from pathlib import Path

import yaml


with Path("configs/train.yaml").open() as f:
    config = yaml.safe_load(f)

root = Path(config["data"]["root"])
case = root / "case_0000"

for filename in [
    "plate_impact_C3D10.inp",
    "plate_impact_reverse.inp",
]:
    path = case / filename

    print(f"\n--- {filename} ---")

    with path.open(errors="replace") as f:
        for line in f:
            if line.lstrip().startswith("*") and not line.lstrip().startswith("**"):
                print(line.strip())