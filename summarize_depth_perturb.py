import json
import csv
import statistics
from pathlib import Path

root = Path("results_temporal_depth")

metrics = [
    "test_acc",
    "test_acc__shuffle_time",
    "test_acc__shuffle_channels",
    "test_acc__drop_channels7"
]

rows = []

for folder in sorted(root.rglob("*")):
    if not folder.is_dir():
        continue

    files = sorted(
        folder.glob("seed*.json"),
        key=lambda p: int(p.stem.replace("seed", ""))
    )

    if not files:
        continue

    data = [json.loads(f.read_text(encoding="utf-8-sig")) for f in files]

    print(f"\n==== {folder.name}: {len(data)}/10 seeds ====")

    if len(data) != 10:
        print("CANH BAO: Chua du 10 seed!")
        continue

    row = {"model": folder.name}

    for metric in metrics:
        values = [d[metric] for d in data if metric in d]

        if len(values) != 10:
            print(f"THIEU metric: {metric} ({len(values)}/10)")
            continue

        mean = statistics.mean(values)
        std = statistics.stdev(values)

        row[metric + "_mean"] = mean
        row[metric + "_std"] = std

        print(f"{metric}: {mean*100:.2f}% ± {std*100:.2f}%")

    rows.append(row)

if rows:
    output = root / "lstm_depth_perturbation_summary.csv"

    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDa luu: {output}")
else:
    print("\nKHONG TIM THAY DU 10 SEED CHO MO HINH NAO.")
