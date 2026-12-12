"""Read-only campaign analysis. No models, oracle, or optimization imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/campaign"
OUT = ROOT / "results/analysis"
FIG = ROOT / "figures/analysis"
M = ["random", "element_fraction", "magpie"]
LABEL = ["Random", "Element fractions + EI", "Magpie + EI"]
C = ["#526079", "#00796C", "#BE480C"]
BUDGETS = [10, 30, 50, 100, 150]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(df, name):
    df.to_csv(OUT / (name+".csv"), index=False)
    print(name, len(df), "rows, saved", flush=True)


def load():
    d = read(SRC / "queries.csv")
    assert len(d) == 9000 and set(d.method) == set(M)
    assert d.groupby("material_id").gap_eV.nunique().max() == 1
    for seed in range(20):
        first = None
        for m in M:
            p = SRC / "checkpoints" / f"{seed:02d}_{m}.csv"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == json.loads(p.with_suffix(".json").read_text())["sha256"]
            g = d[(d.seed == seed) & (d.method == m)].reset_index(drop=True)
            pd.testing.assert_frame_equal(g.drop(columns="success"), read(p), check_exact=True)
            assert g.material_id.is_unique and list(g["query"]) == list(range(1,151))
            if first is None:
                first = g.material_id[:10]
            assert first.equals(g.material_id[:10])
            np.testing.assert_array_equal(g.best, (-(g.gap_eV-1.4).abs()).cummax())
            assert g.success.equals(g.gap_eV.between(1.35,1.45).cummax())
    print(len(d), "records matched 60 checksummed checkpoints and shared starts")
    return d.assign(error=d.best.abs(), zero=d.gap_eV.eq(0), target=d.gap_eV.between(1.35,1.45))


def analyze(d):
    curves = d.groupby(["method","query"], sort=False).agg(
        mean_best=("best","mean"), sd_best=("best","std"), mean_error=("error","mean"),
        sd_error=("error","std"), hits=("success","sum"), success=("success","mean")).reset_index()
    assert len(curves)==450
    save(curves,"curves")
    save(curves[curves["query"].isin(BUDGETS)],"budgets")
    r = read(SRC/"campaigns.csv").set_index(["method","seed"]).sort_index()
    times = d[d.target].groupby(["method","seed"])["query"].min().reindex(r.index)
    np.testing.assert_array_equal(times.fillna(150), r.observed_queries)
    assert times.isna().equals(r.censored)
    np.testing.assert_array_equal(d[d["query"]==150].set_index(["method","seed"]).sort_index().error,r.final_error_eV)
    summary = r.groupby(level=0).agg(mean_queries=("observed_queries","mean"),
        sd_queries=("observed_queries","std"), failures=("censored","sum"),
        mean_error=("final_error_eV","mean"), sd_error=("final_error_eV","std"),
        exact=("final_error_eV",lambda x: (x==0).sum())).loc[M]
    summary["success"] = 1-summary.failures/20
    summary["AF"] = summary.loc["random","mean_queries"]/summary.mean_queries
    np.testing.assert_allclose(summary.AF,read(SRC/"summary.csv").set_index("method").loc[M,"AF"])
    save(summary.reset_index(),"summary")
    pairs = r[["observed_queries","final_error_eV"]].unstack("method")
    pairs.columns = ["_".join(x) for x in pairs.columns]
    for k in ["observed_queries","final_error_eV"]:
        pairs[k+"_element_minus_magpie"] = (pairs[k+"_element_fraction"]-pairs[k+"_magpie"]).round(12)
    save(pairs.reset_index(),"paired")
    windows = []
    for lo,hi in [(1,150),(11,150),(11,30),(31,50),(51,100),(101,150)]:
        w = d[d["query"].between(lo,hi)]
        t = w.groupby(["method","seed"]).agg(n=("gap_eV","size"),zero=("zero","mean"),
            target=("target","mean"), zeros=("zero","sum"),targets=("target","sum"))
        windows.append(t.assign(window=f"{lo}-{hi}").reset_index())
    windows = pd.concat(windows)
    save(windows,"exploration_by_seed")
    x = windows.groupby(["window","method"],sort=False).agg(n=("n","sum"),zeros=("zeros","sum"),
        targets=("targets","sum"),zero=("zero","mean"),zero_sd=("zero","std"),
        target=("target","mean"),target_sd=("target","std")).reset_index()
    assert np.allclose(x.zero,x.zeros/x.n) and np.allclose(x.target,x.targets/x.n)
    save(x,"exploration")
    dist = d.groupby(["method","gap_eV"]).size().rename("count").reset_index()
    dist["fraction"] = dist["count"]/3000
    assert dist["count"].sum()==9000
    save(dist,"gap_distribution")
    save(d.groupby("method").gap_eV.describe(percentiles=[.25,.5,.75,.9,.95]).reset_index(),"gap_quantiles")
    # Latest first hit among successful GP runs, chosen descriptively.
    m,seed = times.drop(index="random",level=0).idxmax()
    case = d[(d.method==m)&(d.seed==seed)].copy()
    case["gain"] = case.best.diff().clip(lower=0)
    case["max_possible_gain"] = -case.best.shift()
    case["ei_above_ceiling"] = case.ei_eV > case.max_possible_gain
    assert (m,seed)==("element_fraction",9) and len(case)==150
    save(case,"case")
    stats = []
    for lo,hi in [(11,50),(41,50),(51,60),(51,100),(101,144),(145,150)]:
        g = case[case["query"].between(lo,hi)]
        stats.append(dict(start=lo,end=hi,n=len(g),zeros=g.zero.sum(),target=g.target.sum(),
            mean=g.mean_eV.mean(),sd=g.latent_sd_eV.mean(),ei=g.ei_eV.mean(),
            above_ceiling=g.ei_above_ceiling.sum(),gain=g.gain.sum(),actual=g.objective.mean()))
    save(pd.DataFrame(stats),"case_windows")
    return curves,summary,windows,case


plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":12,
    "pdf.fonttype":42,"axes.axisbelow":True,"axes.edgecolor":"#84919B",
    "text.color":"#172F40","axes.labelcolor":"#172F40","legend.frameon":False})


def finish(fig,name):
    for ax in fig.axes:
        ax.grid(axis="y",color="#dfe5e9",lw=.65)
        ax.tick_params(length=3)
    for ext in ["pdf","png"]:
        fig.savefig(FIG/f"{name}.{ext}",dpi=320,bbox_inches="tight")
    plt.close(fig)


def plots(d, curves, summary, windows, case):
    for success in (False,True):
        fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
        if not success:
            zoom=ax.inset_axes([.32,.32,.64,.39])
            zoom.set(xlim=(30,150),ylim=(-.18,.04),xticks=[30,60,90,120,150])
            zoom.set_title("Queries 30–150, expanded scale", fontsize=9, pad=3)
            zoom.tick_params(labelsize=8)
            zoom.grid(axis="y",alpha=.2)
        for i,m in enumerate(M):
            g=curves[curves.method==m]
            q=g["query"].values
            y=g.success.values if success else g.mean_best.values
            if not success:
                zoom.plot(q,y,color=C[i],lw=1.6,ls=["-","--","-."][i])
                zoom.fill_between(q,y-g.sd_best.values,y+g.sd_best.values,color=C[i],alpha=.12,lw=0)
                ax.fill_between(q,y-g.sd_best.values,y+g.sd_best.values,color=C[i],alpha=.14,lw=0)
            ax.plot(q,y,color=C[i],lw=2,label=LABEL[i],ls=["-","--","-."][i],
                    drawstyle="steps-post" if success else "default")
        ax.legend(loc="lower right")
        ax.set(xlim=(1,150),xticks=[1,10,30,50,75,100,125,150],xlabel="Query number",
               ylabel="Campaigns with a hit" if success else "Best objective (eV)",
               title="First hit in 1.35–1.45 eV  ·  20 seeds" if success else "Best objective  ·  mean ± 1 SD across 20 seeds")
        if success:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        finish(fig,"success" if success else "best")
    fig,ax=plt.subplots(figsize=(7.6,3.2),layout="constrained")
    bars=ax.barh(LABEL,summary.AF,color=C,height=.52)
    ax.bar_label(bars,fmt="%.2f×",padding=6)
    ax.axvline(1,color="#263748",ls=":",lw=1.3)
    ax.invert_yaxis()
    ax.set(xlim=(0,3.4),title="Acceleration relative to random search",
           xlabel="Ratio of restricted mean queries through query 150")
    finish(fig,"acceleration")
    for zero in (False,True):
        fig,ax=plt.subplots(figsize=(7.6,4.2),layout="constrained")
        for i,m in enumerate(M):
            vals=(windows[(windows.method==m)&(windows.window=="1-150")].zero if zero else
                  d[(d.method==m)&(d["query"]==150)].error).round(10)
            if zero:
                ax.scatter(i+np.linspace(-.21,.21,20),vals,s=40,color=C[i],edgecolor="white",lw=.6)
            for v,n in ([] if zero else vals.value_counts().items()):
                ax.scatter(i+(np.arange(n)-(n-1)/2)*.046,[v]*n,s=40,color=C[i],edgecolor="white",lw=.6)
            ax.hlines(vals.mean(),i-.37,i+.37,color="#152230",lw=1.6)
        ax.set(xticks=range(3),xticklabels=LABEL,xlim=(-.5,2.5),
               ylabel="Fraction of 150 queries" if zero else "Absolute error (eV)",
               title=("Zero-gap selections" if zero else "Final distance from 1.40 eV")+"  ·  one dot per seed, bars show means")
        if zero:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        finish(fig,"zero" if zero else "error")
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,limit in zip(axes,[3,12]):
        for i,m in enumerate(M):
            xs=np.sort(d.loc[d.method==m,"gap_eV"])
            ax.step(xs,np.arange(1,len(xs)+1)/len(xs),where="post",label=LABEL[i],color=C[i],lw=1.7)
        ax.axvspan(1.35,1.45,color="#daa525",alpha=.25)
        ax.set(xlim=(-.05,limit),ylim=(0,1.03),xlabel="Observed gap (eV)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(ylabel="Queries at or below gap",title="Near the target")
    axes[1].set_title("Full distribution")
    axes[1].legend(loc="lower right")
    finish(fig,"distribution")
    fig,axes=plt.subplots(4,1,figsize=(9,8),sharex=True,layout="constrained")
    q=case["query"]
    axes[0].set_title("Element fractions, seed 9  ·  shaded interval covers queries 51–100")
    axes[0].step(q,case.error,where="post",color=C[1],lw=2)
    axes[0].axhline(.05,ls=":",color=C[0])
    axes[0].annotate("First hit: query 145",(145,.02),(105,.038),arrowprops=dict(arrowstyle="->"))
    axes[0].set(ylabel="Best error (eV)",ylim=(0,.115))
    axes[1].scatter(q,case.objective,s=12,color="#8194ab",label="Observed")
    axes[1].plot(q,case.mean_eV,color=C[1],label="Predicted mean")
    axes[1].set_ylabel("Objective (eV)")
    axes[1].legend(ncol=2,loc="lower right")
    axes[2].plot(q,case.latent_sd_eV,color=C[1])
    axes[2].set_ylabel("Latent SD (eV)")
    axes[3].plot(q,case.ei_eV,color=C[2],label="Expected improvement")
    axes[3].step(q,case.max_possible_gain,color=C[0],ls="--",label="Maximum possible gain")
    axes[3].legend(loc="upper right")
    axes[3].set(ylabel="Improvement (eV)",xlabel="Query number",xlim=(1,150),
                xticks=[1,10,30,50,75,100,125,150])
    for ax in axes:
        ax.axvspan(50.5,100.5,color="#f4dcad",alpha=.45,zorder=-2)
    finish(fig,"case")
    print("7 figures from 9000 verified records")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    data=load()
    plots(data,*analyze(data))
