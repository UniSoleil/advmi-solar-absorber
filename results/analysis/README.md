# Steps 7–8 | Discovery performance and stagnation

Run `conda run -n advmi python scripts/07_analysis.py` to regenerate the CSV files and seven PDF/PNG pairs in figures/analysis. The script reads only results/campaign. It verifies each checkpoint checksum and all 9,000 rows, shared initial IDs, best objectives and cumulative hits before aggregation.

## Discovery and final accuracy

A hit is a gap in [1.35, 1.45] eV. T is the first hit including initialization. Let R = min(T, 150), with R = 150 for a campaign without a hit. A hit on query 150 counts as success. All 20 seeds contribute to the mean and sample SD of R. AF is mean R for random search divided by mean R for the method, a ratio of restricted means. It says nothing about waiting time beyond 150. Error is the minimum observed |Eg − 1.4| in eV. SD uses 19 degrees of freedom.

| Method | R, mean ± SD | AF | Hits | Censored | Final error, mean ± SD (eV) |
|---|---:|---:|---:|---:|---:|
| Random | 69.8 ± 45.99 | 1.00 | 17/20 | 3 | 0.0200 ± 0.0321 |
| Element fractions | 43.7 ± 32.49 | 1.60 | 20/20 | 0 | 0.0055 ± 0.0089 |
| Magpie | 24.3 ± 16.37 | 2.87 | 20/20 | 0 | 0.0060 ± 0.0110 |

Random seeds 1, 10 and 18 were censored. The two GP searches both succeeded by 150. Each cell below shows cumulative success and mean best error in eV.

| Query | Random | Element fractions | Magpie |
|---|---:|---:|---:|
| 10 | 5% / 0.3825 | 5% / 0.3825 | 5% / 0.3825 |
| 30 | 20% / 0.1575 | 40% / 0.0780 | 85% / 0.0355 |
| 50 | 45% / 0.0715 | 60% / 0.0525 | 95% / 0.0230 |
| 100 | 75% / 0.0300 | 95% / 0.0165 | 100% / 0.0070 |
| 150 | 85% / 0.0200 | 100% / 0.0055 | 100% / 0.0060 |

## What the searches selected

All-query fractions count 3,000 selections per method, including repeated IDs across seeds and queries after first success. Random, element fractions and Magpie selected 1,629, 1,032 and 859 zero gaps (54.30%, 34.40%, 28.63%) and 47, 135 and 194 target gaps (1.57%, 4.50%, 6.47%). Median gaps were 0, 1.02 and 1.20 eV. Corresponding 95th percentiles were 3.65, 2.65 and 2.75 eV.

Magpie hit earlier on 14 paired seeds, later on four and tied twice. During queries 11–30 it selected 33/400 target gaps versus 17/400 for element fractions, despite also selecting more zeros (108 versus 93). Early target enrichment aligns with faster discovery. Avoidance of zeros alone cannot explain it. These observations do not isolate a particular descriptor or a causal mechanism.

From queries 100 to 150 mean error fell by 0.0110 eV for element fractions and 0.0010 for Magpie. Final paired errors tied 11 times. Element fractions won four pairs by a total 0.10 eV and Magpie won five by 0.09 eV. Two 0.03 eV Magpie misses on seeds 6 and 13 against exact matches contribute substantially. Magpie had 15 exact hits versus 14. The 0.0005 eV mean difference reflects the sizes of the residual misses and does not establish a robust accuracy advantage.

## Failure diagnosis

The slowest successful GP run was element fractions, seed 9. Magpie hit at 24 on this seed. The elemental model started with 1.50 eV and remained 0.10 eV away through query 100 to measurement precision. At query 48, CsF gave 10.0 eV (objective −8.6), versus a predicted −0.741 and latent SD 0.426 eV. Across the scheduled refit at 50, mean selected latent SD rose from 0.330 (41–50) to 1.883 eV (51–60). Mean EI rose from 0.030 to 0.399 eV.

During queries 51–100 the selected predictions averaged −1.106 eV, latent SD 1.527 eV and EI 0.241 eV. The observed mean was −1.289 eV. There were 37 zeros and no gain. Because the objective cannot exceed zero, the incumbent of −0.10 allowed at most 0.10 eV of improvement. Recorded EI exceeded that physical ceiling on 49 of 50 selections. AgP15 reduced the error to 0.07 at 101. GaTc (1.42 eV) gave the first hit at 145.

A Gaussian posterior assigns probability above the known objective ceiling. Large uncertainty can therefore inflate EI even with poor predicted means. The logs support this explanation for unproductive exploration. They cannot show that CsF caused the shift or that another acquisition rule would have done better. The case was chosen retrospectively for its delay.

## Scope and outputs

Only 20 paired seeds, one finite experimental dataset, a fixed target and one GP configuration were examined. Query records within a search are dependent. Selected predictions alone cannot assess whole-pool calibration or alternative rankings. GP bound warnings in the source runs add uncertainty. The results concern retrospective discovery, with no experimental confirmation or formal significance claim. Shading shows descriptive SD and can extend outside feasible objective values.

summary, curves and budgets contain aggregate performance. paired contains per-seed outcomes. exploration and exploration_by_seed cover inclusive query windows. gap_distribution and gap_quantiles describe query-weighted gaps. case and case_windows retain the selected trajectory and overlapping diagnostic windows. Fractions in CSV files are on a 0–1 scale. The sd column in case_windows averages predicted latent SDs.
