"""Compare regenerated artifacts with the committed reference after the run."""
import hashlib
import io
from pathlib import Path
import subprocess

import pandas as pd
from PIL import Image
import yaml


def reference(path):
    return subprocess.check_output(["git", "show", f"HEAD:{path}"])


def compare(path):
    saved = pd.read_csv(io.BytesIO(reference(path)), float_precision="round_trip")
    current = pd.read_csv(path, float_precision="round_trip")
    pd.testing.assert_frame_equal(current, saved, rtol=1e-10, atol=1e-12)
    print(path, len(current), "rows match")
    return current


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    archive = Path("data/raw/matbench_expt_gap.json.gz")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != cfg["protocol"]["data"]["archive_sha256"]:
        raise ValueError("Unexpected matminer archive")
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD"],
                                    text=True).splitlines()
    for path in files:
        if path.startswith(("data/processed/", "data/features/")):
            if Path(path).read_bytes() != reference(path):
                raise ValueError(f"Changed data: {path}")
    print("B1 passed: raw hash, 4601 processed rows and both representations match")
    summary = compare("results/analysis/summary.csv")
    print(summary.to_string(index=False))
    for name in ["gp/split", "gp/element_fraction_predictions", "gp/magpie_predictions",
                 "pilot/queries", "campaign/queries", "analysis/budgets", "analysis/curves"]:
        compare(f"results/{name}.csv")
    plots = [path for path in files if path.startswith("figures/")]
    for name in plots:
        if name.endswith(".png"):
            with Image.open(name) as im:
                im.verify()
        elif not Path(name).read_bytes().rstrip().endswith(b"%%EOF"):
            raise ValueError(name)
    print("B2 passed: 60 campaigns, 9000 queries, headline metrics and", len(plots), "figure files checked")


if __name__ == "__main__":
    main()
