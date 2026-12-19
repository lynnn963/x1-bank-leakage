# Model A (with duration) vs model B (without)

| | Model A (16 features, with duration) | Model B (15 features, without duration) |
|---|---|---|
| registered as | v9 @leaky | v10 @champion |
| test ROC AUC [95% CI] | 0.9334 [0.9265, 0.9394] | 0.8041 [0.7879, 0.8198] |
| test average precision | 0.6367 | 0.4629 |
| train ROC AUC | 0.9659 | 0.8692 |

Permutation importance on the test set (drop in ROC AUC, mean ± std over 20 repeats), top 10:

| rank | A feature | A importance | B feature | B importance |
|---|---|---|---|---|
| 1 | duration | 0.2319 ± 0.0050 | month | 0.0871 ± 0.0054 |
| 2 | month | 0.0861 ± 0.0033 | contact | 0.0642 ± 0.0034 |
| 3 | contact | 0.0369 ± 0.0022 | day_of_week | 0.0285 ± 0.0029 |
| 4 | day_of_week | 0.0197 ± 0.0011 | poutcome | 0.0219 ± 0.0021 |
| 5 | poutcome | 0.0124 ± 0.0009 | age | 0.0101 ± 0.0025 |
| 6 | housing | 0.0066 ± 0.0005 | balance | 0.0082 ± 0.0026 |
| 7 | pdays | 0.0038 ± 0.0004 | housing | 0.0071 ± 0.0016 |
| 8 | age | 0.0032 ± 0.0005 | campaign | 0.0066 ± 0.0021 |
| 9 | campaign | 0.0028 ± 0.0004 | marital | 0.0042 ± 0.0015 |
| 10 | balance | 0.0014 ± 0.0006 | pdays | 0.0034 ± 0.0014 |
