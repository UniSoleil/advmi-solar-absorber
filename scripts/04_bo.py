"""Retrospective search with a fixed, query-only CSV oracle."""

import json
import mmap
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.special import ndtr
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

from gp import GapGP

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/features"
OUT = ROOT / "results/pilot"
FIG = ROOT / "figures/pilot_best.png"
METHODS = ["random", "element_fraction", "magpie"]


def expected_improvement(mean, sd, best):
    """Expected positive improvement over the incumbent, maximization, xi=0."""
    delta, sd = np.broadcast_arrays(np.asarray(mean, float) - best, np.asarray(sd, float))
    if (sd < 0).any() or not np.isfinite([delta, sd]).all():
        raise ValueError("Invalid posterior moments")
    z = np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 0)
    ei = delta * ndtr(z) + sd * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(sd == 0, np.maximum(delta, 0), np.maximum(ei, 0))


class Oracle:
    """Index line boundaries only. Decode a single record after selection."""

    def __init__(self, buf, ids):
        self._buf = buf
        self._locations = {}
        self.history = []
        start = buf.find(b"\n") + 1
        if buf[:start].strip() != b"material_id,gap expt":
            raise ValueError("Invalid label header")
        for key in ids:
            end = buf.find(b"\n", start)
            if end < 0:
                end = len(buf)
            self._locations[key] = (start, end)
            start = end + 1
        if start not in (len(buf), len(buf) + 1):
            raise ValueError("Label row count mismatch")

    def reveal(self, key):
        start, end = self._locations.pop(key)
        name, value = self._buf[start:end].decode().rsplit(",", 1)
        if name != key or not np.isfinite(float(value)):
            raise ValueError("Invalid selected record")
        self.history.append(key)
        return float(value)


def search(seed, method, X, initial, rng, oracle, cfg, *, budget=None):
    records, observed = [], {}
    best = -np.inf
    gp = GapGP(cfg["seeds"]["gp"], cfg["refit_interval"])
    pool = X.index
    for i in range(cfg["pilot_budget"] if budget is None else budget):
        mu = sigma = score = np.nan
        if i < len(initial):
            key = initial[i]
        elif method == "random":
            key = rng.choice(pool.to_numpy())
        else:
            gaps = pd.Series(observed)
            gp.fit(X.loc[gaps.index], gaps)
            assert gp.last_refit == i - (i - len(initial)) % cfg["refit_interval"]
            assert gp.scaler.n_samples_seen_ == gp.last_refit
            if gp.last_refit == i:
                theta = gp.model.kernel_.theta.copy()
                scaler = gp.scaler
            else:
                assert gp.scaler is scaler
                assert gp.model.optimizer is None
                np.testing.assert_allclose(theta, gp.model.kernel_.theta, atol=1e-14, rtol=1e-14)
            means, stds = gp.predict_latent(X.loc[pool])
            scores = expected_improvement(means, stds, best)
            j = int(np.argmax(scores))
            key, mu, sigma, score = pool[j], means[j], stds[j], scores[j]
        pool = pool.drop(key)
        gap = oracle.reveal(key)
        observed[key] = gap
        objective = -abs(gap - 1.4)
        best = max(best, objective)
        records.append(dict(seed=seed, method=method, query=i+1, material_id=key,
                            gap_eV=gap, objective=objective, best=best,
                            mean_eV=mu, latent_sd_eV=sigma, ei_eV=score))
    frame = pd.DataFrame(records)
    assert oracle.history == list(observed) == frame.material_id.tolist()
    assert frame.material_id.is_unique and frame.best.is_monotonic_increasing
    np.testing.assert_array_equal(frame.best, frame.objective.cummax())
    return frame


def campaign(seed, tables, cfg, buf):
    ids = tables["magpie"].index
    rng = np.random.default_rng(seed)
    initial = rng.choice(ids, cfg["initial_size"], replace=False)
    if seed == cfg["seeds"]["initial_queries"]:
        split = pd.read_csv(ROOT / "results/gp/split.csv", index_col=0)
        assert split.index.equals(ids) and set(initial) == set(ids[split.queried])
    frames, report = [], {}
    for method in METHODS:
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame = search(seed, method, tables[method] if method != "random" else tables["magpie"],
                           initial, rng, Oracle(buf, ids), cfg)
        assert frame.material_id.iloc[:len(initial)].tolist() == initial.tolist()
        frames.append(frame)
        report[method] = dict(seconds=perf_counter()-start, best=float(frame.best.iloc[-1]),
                              warnings=[str(w.message) for w in caught])
        print(method, len(frame), "unique queries, best", frame.best.iloc[-1],
              "warnings", len(caught), "seconds", report[method]["seconds"])
    return pd.concat(frames, ignore_index=True), report


def verify_ei(log, n):
    # Independent integration over standard normal deviations for each selection.
    np.testing.assert_equal(expected_improvement([-1, 0, 1], 0, 0), [0, 0, 1])
    for method, frame in log.groupby("method"):
        previous = frame.best.shift()
        for idx, row in frame.iterrows():
            moments = row[["mean_eV", "latent_sd_eV", "ei_eV"]]
            if row.query <= n or method == "random":
                assert moments.isna().all()
                continue
            assert moments.notna().all()
            d, s = row.mean_eV - previous[idx], row.latent_sd_eV
            value = max(d, 0) if s == 0 else quad(
                lambda z: (d + s*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi),
                np.clip(-d/s, -12, 12), 12, epsabs=1e-13)[0]
            np.testing.assert_allclose(row.ei_eV, value, atol=1e-11, rtol=1e-9)
    print(len(log), "rows verified, EI agrees with numerical integration")


def plot(log, n):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.axvspan(1, n, color="#eeeeee")
    for method, label, color, style in zip(METHODS, ["Random", "Element fractions + EI", "Magpie + EI"],
                                           ["#46495b", "#007e79", "#c25219"], ["-", "--", ":"]):
        frame = log[log.method == method]
        ax.step(frame["query"], frame.best, where="post", label=label, color=color, ls=style, lw=2.6)
    ax.set(xlim=(1, log["query"].max()), xlabel="Total queries", ylabel="Best objective (eV)",
           title=f"Pilot search for a 1.4 eV band gap  ·  seed {log.seed.iloc[0]}")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["right", "top"]].set_visible(False)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=180)
    plt.close(fig)


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    seed = cfg["seeds"]["initial_queries"]
    tables = {m: pd.read_csv(DATA / f"{m}.csv", index_col=0) for m in METHODS[1:]}
    ids = tables["magpie"].index
    assert ids.is_unique and ids.equals(tables["element_fraction"].index) and len(ids) == 4601
    print(len(ids), "aligned candidates")
    with (DATA / "labels.csv").open("rb") as f, mmap.mmap(
        f.fileno(), 0, access=mmap.ACCESS_READ
    ) as buf, threadpool_limits(limits=1):
        log, report = campaign(seed, tables, cfg, buf)
        replay, _ = campaign(seed, tables, cfg, buf)
    pd.testing.assert_frame_equal(log, replay, check_exact=True)
    verify_ei(log, cfg["initial_size"])
    OUT.mkdir(parents=True, exist_ok=True)
    log.to_csv(OUT / "queries.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(dict(config=cfg, methods=report,
        exact_replay=True, ei_quadrature=True), indent=2) + "\n")
    plot(log, cfg["initial_size"])
    print(len(log), "rows reproduced exactly, figure bytes", FIG.stat().st_size)


if __name__ == "__main__":
    main()
