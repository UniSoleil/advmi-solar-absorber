"""Run the fixed full experiment, checkpointing each seed and method."""
import hashlib
import importlib
import json
import mmap
import warnings
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

bo = importlib.import_module("04_bo")
OUT = bo.ROOT / "results/campaign"
CHECK = OUT / "checkpoints"
CFG = yaml.safe_load((bo.ROOT / "config.yaml").read_text())
# The protocol section documents fixed constants outside the original checkpoint schema.
PROTOCOL = CFG.pop("protocol")


def run(pair):
    seed, method = pair
    path = CHECK / f"{seed:02d}_{method}.csv"
    meta = path.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["config"] != CFG or info["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Checkpoint mismatch: {path}")
        return f"{path.stem} verified checkpoint"
    start = perf_counter()
    name = "magpie" if method == "random" else method
    X = pd.read_csv(bo.DATA / f"{name}.csv", index_col=0)
    rng = np.random.default_rng(seed)
    initial = rng.choice(X.index, CFG["initial_size"], replace=False)
    assert X.index.is_unique and len(X) == 4601
    with (bo.DATA / "labels.csv").open("rb") as f, mmap.mmap(
        f.fileno(), 0, access=mmap.ACCESS_READ
    ) as buf, threadpool_limits(limits=PROTOCOL["search"]["threads_per_worker"]), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        log = bo.search(seed, method, X, initial, rng, bo.Oracle(buf, X.index), CFG,
                        budget=CFG["campaign_budget"])
    assert len(log) == 150 and log.material_id.iloc[:10].tolist() == list(initial)
    log.to_csv(path, index=False)
    info = dict(config=CFG, seconds=perf_counter()-start,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2)+"\n")
    tmp.replace(meta)
    return f"{path.stem}: {len(log)} unique queries, {len(caught)} warnings"


if __name__ == "__main__":
    CHECK.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    ids = [pd.read_csv(bo.DATA / f"{m}.csv", usecols=["material_id"]).material_id for m in bo.METHODS[1:]]
    assert ids[0].equals(ids[1]) and ids[0].is_unique and len(ids[0]) == 4601
    print("4601 aligned IDs, freezing initial samples by seed", flush=True)
    pairs = [(s, m) for s in CFG["seeds"]["campaign"] for m in bo.METHODS]
    with ProcessPoolExecutor(max_workers=PROTOCOL["search"]["campaign_workers"]) as workers:
        for status in workers.map(run, pairs):
            print(status, flush=True)
    elapsed = perf_counter()-start
    print("Elapsed seconds", elapsed)
    with (OUT / "runtime.jsonl").open("a") as f:
        print(json.dumps(dict(seconds=elapsed, workers=PROTOCOL["search"]["campaign_workers"])), file=f)
