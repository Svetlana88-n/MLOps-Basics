import json
import os

import pandas as pd


def summarize():
    data = pd.read_csv("data/raw.csv")

    summary = {
        "n_rows": int(len(data)),
        "pressure_min": round(float(data["pressure_hpa"].min()), 4),
        "pressure_max": round(float(data["pressure_hpa"].max()), 4),
        "pressure_mean": round(float(data["pressure_hpa"].mean()), 4),
        "pressure_std": round(float(data["pressure_hpa"].std()), 4),
        "columns": list(data.columns),
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("сводка")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    summarize()