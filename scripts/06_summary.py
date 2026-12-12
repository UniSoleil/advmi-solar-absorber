"""Validate checkpoints and summarize restricted time to first hit."""
import hashlib
import importlib
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

runner = importlib.import_module("05_campaign")
OUT, CHECK, CFG, bo = runner.OUT, runner.CHECK, runner.CFG, runner.bo
FIG = bo.ROOT / "figures/campaign"
N = CFG["campaign_budget"]
METHODS = bo.METHODS
LABELS = ["Random", "Element fractions + EI", "Magpie + EI"]
COLORS = ["#47556d", "#00847c", "#c55116"]


def validate():
    ids = pd.read_csv(bo.DATA / "magpie.csv", usecols=["material_id"]).material_id
    logs, rows, warnings = [], [], Counter()
    assert CFG["seeds"]["campaign"] == list(range(20)) and N == 150
    for seed in range(20):
        initial = np.random.default_rng(seed).choice(ids, 10, replace=False)
        for method in METHODS:
            path = CHECK / f"{seed:02d}_{method}.csv"
            info = json.loads(path.with_suffix(".json").read_text())
            assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert info["config"] == CFG
            warnings.update((w["category"], w["message"]) for w in info["warnings"])
            d = pd.read_csv(path, float_precision="round_trip")
            assert d.seed.eq(seed).all() and d.method.eq(method).all()
            assert d["query"].tolist() == list(range(1, N+1))
            assert d.material_id.is_unique and d.material_id.isin(ids).all()
            np.testing.assert_array_equal(d.material_id[:10], initial)
            assert np.isfinite(d.gap_eV).all()
            np.testing.assert_array_equal(d.objective, -(d.gap_eV-1.4).abs())
            np.testing.assert_array_equal(d.best, d.objective.cummax())
            p = d[["mean_eV", "latent_sd_eV", "ei_eV"]]
            offset = N if method == "random" else 10
            assert p.iloc[:offset].isna().all().all()
            if offset < N:
                pred = p.iloc[offset:]
                assert np.isfinite(pred.values).all() and (pred.iloc[:, 1:] >= 0).all().all()
                delta = pred.mean_eV.values - d.best.shift().iloc[offset:].values
                sd = pred.latent_sd_eV.values
                z = np.divide(delta, sd, out=np.zeros_like(delta), where=sd>0)
                ei = np.where(sd>0, delta*norm.cdf(z)+sd*norm.pdf(z), np.maximum(delta, 0))
                np.testing.assert_allclose(pred.ei_eV, ei, atol=1e-12)
            hit = d.gap_eV.between(1.35, 1.45)
            first = int(d.loc[hit, "query"].iloc[0]) if hit.any() else None
            best = d.loc[d.objective.idxmax()]
            rows.append(dict(seed=seed, method=method, best_gap_eV=best.gap_eV,
                             best_id=best.material_id, best_query=best["query"],
                             final_error_eV=-best.objective, first_hit=first,
                             censored=first is None, observed_queries=first or N,
                             seconds=info["seconds"], warnings=len(info["warnings"])))
            d["success"] = hit.cummax()
            logs.append(d)
    log = pd.concat(logs, ignore_index=True)
    assert len(log) == 9000 and log.groupby("material_id").gap_eV.nunique().max() == 1
    print(len(log), "verified records, identical labels for repeated IDs", warnings)
    return log, pd.DataFrame(rows)


def figures(curves, runs):
    FIG.mkdir(parents=True, exist_ok=True)
    for key, title, ylabel in [
        ("best", "Best objective after each query", "Mean best objective (eV)"),
        ("success", "Reached 1.35–1.45 eV at least once", "Cumulative success (%)"),
        ("time", "First query within 1.35–1.45 eV", "Campaigns"),
        ("error", "Distance from 1.4 eV after 150 queries", "Best absolute error (eV)")]:
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for i, (m, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
            c = curves[curves.method == m]
            r = runs[runs.method == m]
            if key in ("best", "success"):
                y = c.mean_best if key == "best" else c.success_pct
                ax.step(c["query"], y, where="post", label=label, color=color, lw=2)
                ax.set(xlim=(1, N), xlabel="Queries including 10 initial samples")
                if key == "success":
                    ax.set_ylim(0, 105)
            elif key == "time":
                counts = np.histogram(r.first_hit.dropna(), bins=np.arange(0,151,25)+0.5)[0]
                ax.bar(np.arange(7)+(i-1)*.26, [*counts, r.censored.sum()], width=.25,
                       label=label, color=color)
                ax.set_xticks(range(7), [f"{j+1}–{j+25}" for j in range(0,150,25)]+["Censored\nat 150"])
            else:
                vals = np.sort(r.final_error_eV)
                ax.scatter(i+np.linspace(-.18,.18,len(vals)), vals, color=color, s=28, alpha=.85)
                ax.hlines(vals.mean(), i-.25, i+.25, color="black", label="Mean" if i==0 else None)
                ax.set_xticks(range(3), LABELS)
        ax.set(title=title, ylabel=ylabel)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
        fig.savefig(FIG / f"{key}.png", dpi=180)
        plt.close(fig)


def main():
    log, runs = validate()
    curves = log.groupby(["method","query"], sort=False).agg(
        mean_best=("best","mean"), sd_best=("best","std"), success_pct=("success","mean")).reset_index()
    curves.success_pct *= 100
    summary = runs.groupby("method", sort=False).agg(
        campaigns=("seed","size"), failures=("censored","sum"),
        mean_error=("final_error_eV","mean"), sd_error=("final_error_eV","std"),
        restricted_mean=("observed_queries","mean"), warnings=("warnings","sum"),
        seconds=("seconds","sum"))
    summary["success_pct"] = 100*(summary.campaigns-summary.failures)/summary.campaigns
    summary["AF"] = summary.loc["random","restricted_mean"]/summary.restricted_mean
    summary["mean_best"] = -summary.mean_error
    summary["sd_best"] = summary.sd_error
    runs.first_hit = runs.first_hit.astype("Int64")
    for name, frame in [("queries",log),("campaigns",runs),("curves",curves),("summary",summary.reset_index())]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(summary.to_string())
    print(runs.groupby("method").final_error_eV.min())
    figures(curves, runs)
    print(len(runs), "campaigns, four plots generated")


if __name__ == "__main__":
    main()
