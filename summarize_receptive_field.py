import json
import csv
import statistics
from pathlib import Path

root = Path("results/A_baseline")

folders = [
    "fcn_rf25",
    "fcn_rf49",
    "tcn_rf13",
    "tcn_rf17",
    "tcn_rf29",
    "tcn_rf61"
]

metrics = [
    "test_acc",
    "test_acc__shuffle_time",
    "test_acc__shuffle_channels",
    "test_acc__drop_channels7"
]

rows = []

for name in folders:
    folder = root / name
    files = sorted(
        folder.glob("seed*.json"),
        key=lambda p: int(p.stem.replace("seed", ""))
    )

    data = [json.loads(f.read_text(encoding="utf-8-sig")) for f in files]

    print(f"\n========== {name}: {len(data)}/10 ==========")

    if len(data) != 10:
        print("CANH BAO: Khong du 10 seed")
        continue

    models = set(d["model"] for d in data)
    params = set(d["n_params"] for d in data)

    if len(models) != 1 or len(params) != 1:
        print("CANH BAO: Model hoac parameters khong dong nhat")
        continue

    row = {
        "config": name,
        "model": next(iter(models)),
        "n_params": next(iter(params))
    }

    for metric in metrics:
        values = [d[metric] for d in data if metric in d]

        if len(values) != 10:
            print(f"THIEU {metric}: {len(values)}/10")
            continue

        mean = statistics.mean(values)
        std = statistics.stdev(values)

        row[metric + "_mean"] = mean
        row[metric + "_std"] = std

        print(f"{metric}: {mean*100:.2f}% ± {std*100:.2f}%")

    rows.append(row)

if rows:
    output = root / "receptive_field_summary.csv"

    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDa luu: {output}")
