# STEP 6 retrospective campaign

Run scripts/05_campaign.py then scripts/06_summary.py from the advmi environment.
The runner resumes completed CSV and JSON checkpoint pairs after checking the configuration and CSV checksum. Use a fresh output directory for a different experiment. Each JSON includes worker elapsed seconds and individual warnings. Parallel worker seconds overlap. The runtime log records completed runner invocations only.

Seeds 0 through 19 each define one shared ordered ten-material initialization. The fixed GP optimizer seed is 42. All methods continue through query 150. GP scaling and hyperparameters are refitted after queries 10, 20, ..., 140 for the next selection. Initial and random selections have blank prediction fields. The oracle decodes only selected labels. No separate test evaluation is performed.

- queries.csv includes every record and a cumulative success flag.
- campaigns.csv gives the earliest best material in a tie and the first query in the inclusive 1.35–1.45 eV interval. A blank first_hit with censored=True means no hit by 150. A hit on query 150 is a success.
- curves.csv reports the mean and sample standard deviation (ddof=1) of the running maximum of −|Eg − 1.4|, in eV, and cumulative success percentages across all 20 seeds per method.
- summary.csv gives final statistics. The restricted mean is the average of min(T, 150) over all 20 seeds, where T is the first hit time including initialization. This is the restricted mean time to success through query 150 under common administrative censoring. Failures contribute all 150 observed queries without being counted as hits. AF divides the random restricted mean by the method restricted mean. Values above one indicate fewer queries on average within this budget. This ratio of means does not estimate unrestricted time beyond 150.
- figures/campaign under the project root contains four preliminary plots. In error.png every point represents one campaign, spread horizontally in rank order for visibility.
