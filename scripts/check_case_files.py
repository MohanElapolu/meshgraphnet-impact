
from pathlib import Path

import yaml


def main() -> None:
    with Path("configs/train.yaml").open() as f:
        config = yaml.safe_load(f)

    root = Path(config["data"]["root"])

    cases = sorted(root.glob("case_*"))
    inp_count = 0

    for case in cases:
        inp_files = sorted(case.glob("*.inp"))

        if inp_files:
            inp_count += 1

        if case == cases[0]:
            print("Example case:", case.name)
            print("INP files:", [p.name for p in inp_files])
            print("All files:", [p.name for p in case.iterdir()])

    print("Total cases:", len(cases))
    print("Cases with INP:", inp_count)

    valid_cases = []
    missing_npz = []

    for case in cases:
        npz = case / "plate_impact_reverse.npz"

        if npz.exists():
            valid_cases.append(case.name)
        else:
            missing_npz.append(case.name)

    print("Cases with NPZ:", len(valid_cases))
    print("Cases missing NPZ:", len(missing_npz))
    print("First 10 missing:", missing_npz[:10])


if __name__ == "__main__":
    main()