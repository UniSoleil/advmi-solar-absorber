"""Download and validate experimental band gaps, then plot their distribution."""

from pathlib import Path

import matplotlib
import pandas as pd
from matminer.datasets import load_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HIST = ROOT / "figures" / "gap_hist.png"
DATASET = "matbench_expt_gap"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    df = load_dataset(DATASET, data_home=str(RAW))
    print(f"Loaded {len(df):,} rows, columns: {df.columns.tolist()}")
    if len(df) != 4604 or df.columns.tolist() != ["composition", "gap expt"]:
        raise ValueError("Expected 4,604 rows with columns 'composition' and 'gap expt'")

    gaps = df["gap expt"]
    missing = df.isna().sum()
    negative = (gaps < 0).sum()
    print(f"Checked {len(df):,} rows, missing: {missing.to_dict()}, negative gaps: {negative}")
    if missing.any() or negative:
        raise ValueError("Unexpected missing values or negative band gaps")

    csv = RAW / f"{DATASET}.csv"
    df.to_csv(csv, index=False)
    saved = pd.read_csv(csv, keep_default_na=False)
    pd.testing.assert_frame_equal(saved, df)
    print(f"Verified {len(saved):,} matching rows in {csv.relative_to(ROOT)}")

    HIST.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    counts, _, _ = ax.hist(gaps, bins=40, color="#176b80", edgecolor="white")
    ax.set(title="Experimental band gaps", xlabel="Band gap (eV)", ylabel="Number of materials")
    fig.savefig(HIST, dpi=180)
    plt.close(fig)
    if counts.sum() != len(df) or not HIST.stat().st_size:
        raise ValueError("Incomplete histogram")
    print(f"Plotted {int(counts.sum()):,} rows in {HIST.relative_to(ROOT)} ({HIST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
