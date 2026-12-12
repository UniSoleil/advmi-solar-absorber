# Searching experimental compositions for a 1.40 eV band gap

**Research question.** Under the same query budget and starting materials, how quickly do elemental fractions and Magpie descriptors guide Gaussian process search into the inclusive 1.35–1.45 eV interval compared with random sampling?

## Experiment and findings

Matminer downloads [Matbench experimental gaps](https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz) automatically. Combining equivalent elemental ratios by median gap reduces 4,604 measurements to 4,601 candidates. Zero gaps remain eligible. Each of 20 seeds defines the same ten initial materials across three searches. Two searches maximize expected improvement using a Matérn GP fitted on queried samples. All searches continue to query 150.

| Search | Restricted queries, mean ± SD | Acceleration | Hits | Final mean absolute error (eV) |
|---|---:|---:|---:|---:|
| Random | 69.8 ± 45.99 | 1.00× | 17/20 | 0.0200 |
| Element fractions | 43.7 ± 32.49 | 1.60× | 20/20 | 0.0055 |
| Magpie | 24.3 ± 16.37 | 2.87× | 20/20 | 0.0060 |

Magpie found the interval fastest on average. The final error difference between GP searches was 0.0005 eV. This experiment does not establish significance. Three censored random runs contribute 150 queries each. See [decisions](DECISIONS.md) and [analysis](results/analysis/README.md).

![Cumulative success across seeds](figures/analysis/success.png)

## Install

Use Bash, Git and Conda on Linux. Run from the repository root. The environment file pins Python and the installed Python dependencies used by the project. Creating the environment and downloading Matbench require internet access. No credentials or GPU are required.

```bash
conda env create -f environment.yml
conda run -n advmi python -m pip check
```

If the matching advmi environment already exists, skip creation.

## Reproduce from scratch

```bash
bash scripts/reproduce.sh
```

This command prints a new temporary clone path and the commit under test. It checks out committed code and configuration only, asserts that data, results and figures are absent, and runs all stages in advmi. It leaves the new directory available for inspection. The source checkout is untouched. The final comparison reads reference artifacts from Git only after recomputation. Runtime, warning text and rendering metadata can vary.

For individual stages in the reproduction directory, use the commands below. The campaign stage resumes existing checkpoints if present. Use the wrapper above for a guaranteed fresh run.

```bash
export MPLBACKEND=Agg
conda run -n advmi python scripts/00_load.py
conda run -n advmi python scripts/01_preprocess.py
conda run -n advmi python scripts/02_featurize.py
conda run -n advmi python scripts/03_gp.py
conda run -n advmi python scripts/04_bo.py
conda run -n advmi python scripts/05_campaign.py
conda run -n advmi python scripts/06_summary.py
conda run -n advmi python scripts/07_analysis.py
conda run -n advmi python scripts/08_verify.py
```

### Verification labels used here

- **B1** checks the downloaded archive SHA-256 and byte equality of cleaned data, feature matrices, labels, names and statistics.
- **B2** checks the split, GP predictions, pilot, all 9,000 full campaign records, budget comparisons, curves and headline metrics. Numerical tolerances are 1e−10 relative and 1e−12 absolute. Figure checks verify PNG integrity and PDF termination. The wrapper guarantees a checkpoint-free start.

## Directory guide

| Path | Contents |
|---|---|
| config.yaml | Seeds, budgets, refit cadence and fixed study protocol |
| environment.yml | Versioned project dependencies |
| scripts/ | Pipeline, shared GP, reproduction and comparison tools |
| data/raw/ | Automatically downloaded archive and exported CSV, ignored by Git |
| data/processed/ | Deduplicated data and quality checks |
| data/features/ | Ordered features and separate oracle labels |
| results/gp/ and results/pilot/ | Initial split, predictions and pilot verification |
| results/campaign/ | Per-run checkpoints, logs and summaries |
| results/analysis/ | Tables, failure diagnosis and interpretation |
| figures/ | Data diagnostics, campaign plots and final PNG/PDF figures |

## Codex disclosure

OpenAI Codex assisted with implementation, debugging, verification, quantitative analysis, figure generation and documentation. The analysis uses recorded experimental labels and retrospective search histories. Conclusions are limited to this study.
