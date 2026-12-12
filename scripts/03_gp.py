"""Freeze a query split before opening any labels, then compare two GPs."""

import csv
import json
import mmap
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning

from gp import GapGP

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/features"
OUT = ROOT / "results/gp"


def split(ids, cfg):
    path = OUT / "split.csv"
    rng = np.random.default_rng(cfg["seeds"]["initial_queries"])
    initial = rng.choice(ids, cfg["initial_size"], replace=False)
    frame = pd.DataFrame({"queried": ids.isin(initial)}, index=ids)
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path, index_col=0), frame)
    else:
        frame.to_csv(path)
    queried, pool = ids[frame.queried], ids[~frame.queried]
    if len(queried) != 10 or len(pool) != 4591 or not ids.is_unique:
        raise ValueError("Unexpected split")
    print(f"Fixed split: {len(queried)} queried, {len(pool)} unqueried, unique IDs")
    return queried, pool


def read_queries(ids, queried):
    # One formula per CSV line. Locate line boundaries without decoding any
    # unqueried records. Verify each selected ID before parsing its gap.
    selected = set(queried)
    labels = {}
    with (DATA / "labels.csv").open("rb") as file, mmap.mmap(
        file.fileno(), 0, access=mmap.ACCESS_READ
    ) as buf:
        if buf.readline().strip() != b"material_id,gap expt":
            raise ValueError("Unexpected label schema")
        start = buf.tell()
        for name in ids:
            end = buf.find(b"\n", start)
            if end == -1:
                end = len(buf)
            if name in selected:
                key, value = next(csv.reader([buf[start:end].decode()]))
                if key != name:
                    raise ValueError("Misaligned label file")
                labels[key] = float(value)
            if len(labels) == len(selected):
                break
            start = end + 1
    if list(labels) != queried.tolist() or not np.isfinite(list(labels.values())).all():
        raise ValueError("Invalid queried labels")
    print(f"Decoded {len(labels)} labels, only queried IDs")
    return pd.Series(labels).rename_axis("material_id")


def run(name, X, gaps, pool, cfg):
    gp = GapGP(cfg["seeds"]["gp"], cfg["refit_interval"])
    train, candidates = X.loc[gaps.index], X.loc[pool]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = perf_counter()
        gp.fit(train, gaps)
        fitted = perf_counter()
        mean, sd = gp.predict(candidates)
        done = perf_counter()
    assert gp.X.index.equals(gaps.index) and gp.scaler.n_samples_seen_ == len(gaps)
    np.testing.assert_allclose(gp.scaler.mean_, train.mean())
    assert (gp.scaler.scale_[gp.scaler.var_ == 0] == 1).all()
    assert mean.shape == sd.shape == (len(pool),)
    assert np.isfinite([mean, sd]).all() and (sd >= 0).all()
    pred = pd.DataFrame({"mean_eV": mean, "std_eV": sd}, index=pool)
    pred.to_csv(OUT / f"{name}_predictions.csv")
    k = gp.model.kernel_
    result = dict(
        queried_ids=gp.X.index.tolist(), constant_training_features=int((gp.scaler.var_ == 0).sum()),
        kernel=str(k), length_scale=float(k.k1.k2.length_scale),
        signal_variance_normalized=k.k1.k1.constant_value, noise_variance_normalized=k.k2.noise_level,
        signal_variance_eV2=k.k1.k1.constant_value * gp.scale**2,
        noise_variance_eV2=k.k2.noise_level * gp.scale**2,
        predictions=pred.describe().to_dict(), fit_seconds=fitted-start, predict_seconds=done-fitted,
        convergence_warnings=[str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
        other_warnings=[str(w.message) for w in caught if not issubclass(w.category, ConvergenceWarning)])
    print(name, len(pred), "finite predictions, nonnegative SD", result)
    return result


def main():
    start = perf_counter()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {key: pd.read_csv(DATA / f"{key}.csv", index_col="material_id")
              for key in ("element_fraction", "magpie")}
    ids = tables["element_fraction"].index
    for name, X in tables.items():
        assert X.index.equals(ids) and "gap expt" not in X and np.isfinite(X.values).all()
        print(name, len(X), "aligned finite feature rows")
    queried, pool = split(ids, cfg)
    gaps = read_queries(ids, queried)
    results = {key: run(key, X, gaps, pool, cfg) for key, X in tables.items()}
    assert results["element_fraction"]["queried_ids"] == results["magpie"]["queried_ids"]
    report = dict(config=cfg, sklearn=sklearn.__version__, models=results,
                  elapsed_seconds=perf_counter()-start)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Identical 10 training IDs, elapsed seconds:", report["elapsed_seconds"])


if __name__ == "__main__":
    main()
