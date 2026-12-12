"""Create two aligned feature tables without fitting or imputing data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matminer
import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementFraction, ElementProperty
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/features"
FIG = ROOT / "figures/representation_comparison.png"


def save_table(name, frame):
    path = OUT / f"{name}.csv"
    frame.to_csv(path, na_rep="NaN")
    restored = pd.read_csv(path, index_col="material_id", float_precision="round_trip")
    pd.testing.assert_frame_equal(restored, frame, check_exact=True)
    print(f"{name}: {len(frame)} rows, exact CSV round trip including IDs")


def generate(name, method, compositions):
    names = method.feature_labels()
    if len(set(names)) != len(names) or "gap expt" in names:
        raise ValueError("Unexpected feature labels")
    values = np.asarray([method.featurize(c) for c in compositions], dtype=float)
    frame = pd.DataFrame(values, columns=names, index=compositions.index)
    constants = frame.columns[frame.nunique(dropna=True) == 1].tolist()
    zeros = int((values == 0).sum())
    stats = {
        "rows": len(frame), "features": len(names),
        "missing": int(np.isnan(values).sum()), "infinite": int(np.isinf(values).sum()),
        "constant_count": len(constants), "constant_features": constants,
        "all_missing_features": frame.columns[frame.isna().all()].tolist(),
        "zeros": zeros, "sparsity_percent": 100 * zeros / values.size,
    }
    if name == "element_fraction":
        sums = values.sum(axis=1)
        np.testing.assert_allclose(sums, 1, rtol=0, atol=1e-12)
        if (values < 0).any():
            raise ValueError("Negative elemental fraction")
        stats["max_sum_error"] = float(np.max(abs(sums - 1)))
    save_table(name, frame)
    (OUT / f"{name}_names.json").write_text(json.dumps(names, indent=2) + "\n")
    print(name, stats)
    return stats


def compare(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for ax, field, title in zip(axes, ["features", "sparsity_percent"],
                                ["Feature count", "Exact zeros (% of all cells)"]):
        values = [row[field] for row in results.values()]
        bars = ax.bar(["Element fractions", "Magpie"], values, width=.58,
                      color=["#147b78", "#465796"])
        fmt = "%d" if field == "features" else "%.2f%%"
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.set(title=title, ylim=(0, 160 if field == "features" else 110))
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"Material representations across {results['magpie']['rows']:,} compositions")
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=180)
    plt.close(fig)
    print(f"Figure: {results['magpie']['rows']} rows per representation, {FIG.stat().st_size} bytes")


def main():
    data = pd.read_csv(ROOT / "data/processed/matbench_expt_gap_clean.csv",
                       keep_default_na=False, float_precision="round_trip")
    if len(data) != 4601 or not data.composition.is_unique:
        raise ValueError("Expected 4,601 distinct cleaned formulas")
    # Use cleaned formula strings as stable IDs independent of row position.
    data.index = data.pop("composition").rename("material_id")
    compositions = pd.Series([Composition(s, strict=True) for s in data.index], index=data.index)
    print(f"Loaded {len(data)} rows with unique formula IDs")
    OUT.mkdir(parents=True, exist_ok=True)
    save_table("labels", data[["gap expt"]])
    methods = {"element_fraction": ElementFraction(),
               "magpie": ElementProperty.from_preset("magpie", impute_nan=False)}
    results = {key: generate(key, method, compositions) for key, method in methods.items()}
    report = {"matminer": matminer.__version__, "impute_nan": False,
              "material_id": "Cleaned formula in source order",
              "sparsity": "Exact zeros divided by all feature cells, as a percentage",
              "constant": "One distinct nonmissing value", "representations": results}
    (OUT / "statistics.json").write_text(json.dumps(report, indent=2) + "\n")
    compare(results)


if __name__ == "__main__":
    main()
