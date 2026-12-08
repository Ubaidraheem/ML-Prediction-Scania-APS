# Development comparison

The 20% reporting split also selected each threshold. Costs are challenge penalty units.

Seed: 42. Rows: fit 42000, early stopping 6000, threshold/report 12000.

Class balance: {'neg': 59000, 'pos': 1000}. Missing cells: 850015. All-missing fit columns: [].

| model | threshold | tp | fp | fn | tn | cost | flagged_pct | average_precision | cost_at_0_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.3270 | 186 | 423 | 14 | 11377 | 11230 | 5.0750 | 0.7153 | 12530 |
| gradient_boosted_trees | 0.3321 | 190 | 271 | 10 | 11529 | 7710 | 3.8417 | 0.8428 | 10540 |
| keras_mlp | 0.0746 | 182 | 459 | 18 | 11341 | 13590 | 5.3417 | 0.7533 | 17100 |
| flag_every_record | n/a | 200 | 11800 | 0 | 0 | 118000 | 100.0000 | n/a | n/a |
| flag_no_records | n/a | 0 | 0 | 200 | 11800 | 100000 | 0.0000 | n/a | n/a |

Thresholds minimize cost, then missed faults, then use the lowest threshold.

Intended demo model: **gradient_boosted_trees**.
