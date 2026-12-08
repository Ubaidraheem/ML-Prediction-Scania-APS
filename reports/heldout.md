# Official held-out comparison

Frozen Milestone 1 models and thresholds; no retraining or threshold selection on test data.

Rows: 16000; APS positives: 375. Model selected on development: **gradient_boosted_trees**.

Development split seed: 42; rows: {'fit': 42000, 'early_stop': 6000, 'threshold_report': 12000}.

| model | threshold | tp | fp | fn | tn | cost | flagged_pct | average_precision | cost_at_0_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.3270 | 344 | 497 | 31 | 15128 | 20470 | 5.2562 | 0.7859 | 22030 |
| gradient_boosted_trees | 0.3321 | 353 | 311 | 22 | 15314 | 14110 | 4.1500 | 0.9041 | 15750 |
| keras_mlp | 0.0746 | 344 | 598 | 31 | 15027 | 21480 | 5.8875 | 0.8257 | 28350 |
| flag_every_record | n/a | 375 | 15625 | 0 | 0 | 156250 | 100.0000 | n/a | n/a |
| flag_no_records | n/a | 0 | 0 | 375 | 15625 | 187500 | 0.0000 | n/a | n/a |

## Historical inspection-budget simulation

Each model ranks the same held-out records. The top K are inspected; ties keep input order. Costs are challenge penalty units.

| budget | model | tp | fp | fn | tn | cost |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | gradient_boosted_trees | 20 | 0 | 355 | 15625 | 177500 |
| 20 | keras_mlp | 19 | 1 | 356 | 15624 | 178010 |
| 100 | gradient_boosted_trees | 100 | 0 | 275 | 15625 | 137500 |
| 100 | keras_mlp | 97 | 3 | 278 | 15622 | 139030 |
| 500 | gradient_boosted_trees | 340 | 160 | 35 | 15465 | 19100 |
| 500 | keras_mlp | 321 | 179 | 54 | 15446 | 28790 |
| 1000 | gradient_boosted_trees | 365 | 635 | 10 | 14990 | 11350 |
| 1000 | keras_mlp | 344 | 656 | 31 | 14969 | 22060 |

## Error analysis

The development-selected model missed 22 APS-associated failures at its frozen threshold. Three of its highest-scoring false alarms are listed below. The sensor names are anonymized, so these records do not identify a physical cause.

| test_record_number | model_score |
| --- | --- |
| 11621 | 0.9939 |
| 4718 | 0.9928 |
| 971 | 0.9906 |
