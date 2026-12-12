# Research decisions and limitations

## Candidate pool and representations

The objective is discovery within a finite composition-only pool. Strict pymatgen parsing and normalized elemental ratios identify three duplicate pairs. Use the first formula as ID and the median measured gap as its label. Preserve all zeros during aggregation. The label file is separate from both matrices. Matminer ElementFraction gives 118 interpretable stoichiometric coordinates. ElementProperty with the Magpie preset gives 132 elemental-property summaries that can express similarity across different elements. No imputation or constant-column removal was performed.

## Information boundary and sampling

Before fitting, draw ten IDs without replacement using NumPy default_rng, with seed 42 for the GP check and pilot, and paired seeds 0–19 for the main experiment. Each method receives the same ordered initialization for a seed. Random search continues that generator on the remaining pool. Each oracle decodes only selected records and prevents repeated selections. All methods run through 30 pilot or 150 full queries, including initialization. A common budget permits comparisons after first success. This is retrospective discovery with a queried/unqueried partition. There is no held-out prediction accuracy claim.

## Surrogate

Maximize f = −|Eg − 1.40| in eV. Fit StandardScaler and center and scale the objective on observed rows only. Constant dimensions use scale one. Both representations use the same GaussianProcessRegressor with an isotropic Matérn kernel (ν = 2.5), a learned signal variance multiplier, additive WhiteKernel and numerical jitter. A single length scale limits the number of parameters with ten examples. Use L-BFGS-B with two restarts and fixed GP seed 42. See config.yaml for initial values and bounds.

Refit scales and optimize kernel parameters after 10, 20, …, 140 observations for the next selection. Between refits, recompute the posterior on all observed samples with scales and parameters frozen to control cost. No further prediction is necessary at the final query. The standalone GP diagnostic reports predictive SD including observation noise.

## Expected improvement

For search, subtract the fitted white-noise variance in normalized units and clamp roundoff below zero before taking the square root. Convert latent SD and mean to objective units. For d = mean − best observed objective and z = d / SD, maximize EI = d Φ(z) + SD φ(z), using standard normal CDF and density and zero offset. At zero SD use max(d, 0). Select the first maximum in remaining source order. Record the prediction before revealing the gap.

## Evaluation

A hit is any measured gap in [1.35, 1.45] eV. Time T starts at query one. Runs still unsuccessful after 150 queries are right-censored with a missing first-hit field. A first hit at 150 is successful. Compute mean and sample SD of min(T, 150) across all seeds. AF divides the restricted random mean by the corresponding method mean. It measures acceleration within this budget. Best-so-far is the running maximum objective. Its negative is the smallest absolute error achieved. Repeated selections across seeds count as distinct query events in exploration summaries.

## Reproducibility and scope

Top-level seeds and budgets control the runner. The protocol section records fixed implementation choices for audit, including the execution settings read by the full runner. It is excluded from the original checkpoint metadata schema to preserve compatibility. Changing recorded constants alone does not implement a new experiment. Use a fresh output directory after any code or protocol change.

The 20 paired seeds cover one dataset, target and GP configuration. Formula-only descriptions omit structure and measurement conditions. Median aggregation can mask experimental differences. Some kernel fits reached lower bounds. An unbounded Gaussian posterior can overstate improvement near the objective ceiling. The selected-candidate logs cannot identify alternative acquisition rankings. The slowest GP case was chosen retrospectively. No experimental validation, causal attribution or statistical significance is claimed.

OpenAI Codex contributed to implementation, debugging, verification, analysis and preparation of these submission materials.
