"""Inspect experimental gaps and aggregate equivalent elemental ratios."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures" / "gap_hist_clean.png"
GAP = "gap expt"
TARGET = (1.1, 1.7)
OPTIMUM = 1.4


def ratio(formula):
    try:
        amounts = Composition(formula, strict=True).get_el_amt_dict()
        # Remove floating-point noise from parsing grouped formulas.
        parts = {k: Fraction(f"{v:.14g}") for k, v in amounts.items()}
        if parts and min(parts.values()) > 0:
            total = sum(parts.values())
            return tuple(sorted((k, v / total) for k, v in parts.items()))
    except (TypeError, ValueError, KeyError):
        pass
    return None


def stats(gaps):
    masks = {
        "zero": gaps.eq(0),
        "1.1-1.7": gaps.between(*TARGET),
        "1.35-1.45": gaps.between(1.35, 1.45),
    }
    return {"rows": len(gaps), **{
        name: {"count": int(mask.sum()), "percent": round(100 * mask.mean(), 2)}
        for name, mask in masks.items()
    }}


def histogram(gaps):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    bins = np.arange(10 * np.ceil(gaps.max()) + 1) / 10
    for ax in axes:
        ax.axvspan(*TARGET, color="#ffe4a3", label="Target 1.1–1.7 eV")
        counts, _, _ = ax.hist(gaps, bins=bins, color="#207685", edgecolor="white", lw=0.5)
        ax.axvline(OPTIMUM, color="#b62b37", ls="--", lw=2, label="Optimal 1.4 eV")
        ax.set(xlabel="Band gap (eV)", ylabel="Compositions per 0.1 eV")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(title="Full distribution", xlim=(0, bins[-1]))
    axes[1].set(title="Target region", xlim=(0.8, 2), ylim=(0, counts[8:20].max() * 1.25))
    axes[0].legend(frameon=False)
    fig.suptitle(f"Experimental band gaps  ·  {len(gaps):,} unique compositions", fontsize=15)
    if counts.sum() != len(gaps):
        raise ValueError("Histogram does not cover all rows")
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=180)
    plt.close(fig)
    print(f"Histogram: {len(gaps)} rows, {int(counts.sum())} binned")


def main():
    raw = pd.read_csv(ROOT / "data/raw/matbench_expt_gap.csv")
    keys = raw.composition.dropna().map(ratio)
    report = {
        "missing": raw.isna().sum().to_dict(),
        "invalid_compositions": int(keys.isna().sum()),
        "duplicate_formula_strings": int(raw.composition.duplicated().sum()),
    }
    print(f"Inspection: {len(raw)} rows, {report}")
    if raw.isna().any().any() or keys.isna().any() or not np.isfinite(raw[GAP]).all() or (raw[GAP] < 0).any():
        raise ValueError("Review missing or invalid inputs before aggregation")

    groups = raw.groupby(keys, sort=False)
    clean = groups.agg({"composition": "first", GAP: "median"}).reset_index(drop=True)
    clean[GAP] = clean[GAP].round(12)
    duplicates = [
        {"measurements": group.to_dict("records"), "median_eV": round(group[GAP].median(), 12)}
        for _, group in raw[keys.duplicated(False)].groupby(keys, sort=False)
    ]
    report.update(original=stats(raw[GAP]), cleaned=stats(clean[GAP]),
                  duplicate_compositions=len(duplicates), duplicate_groups=duplicates,
                  rows_merged=len(raw) - len(clean), intervals="inclusive, eV")
    print(json.dumps(report, indent=2))
    if len(clean) != keys.nunique() or len(clean) == 0:
        raise ValueError("Unexpected group count")
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "matbench_expt_gap_clean.csv"
    clean.to_csv(csv, index=False)
    (OUT / "gap_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.testing.assert_frame_equal(pd.read_csv(csv), clean)
    print(f"Saved {len(clean)} rows, CSV matches aggregated data")
    histogram(clean[GAP])


if __name__ == "__main__":
    main()
