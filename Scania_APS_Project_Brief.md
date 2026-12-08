# Scania APS Fault Triage

Portfolio project specification for classical machine learning and a feed-forward artificial neural network. The task, labels, and scoring come from the original industrial challenge. The model comparison and application requirements below define this portfolio build.

## Problem statement

A maintenance team receives batches of anonymized truck sensor records and needs to decide which records warrant an inspection of the air-pressure system (APS). Missing an APS fault carries a much higher penalty than an unnecessary APS inspection. Build a system that ranks the records by model score and flags those above a threshold chosen to minimize the challenge cost.

The input is a sensor record. The output is the model score and an APS inspection recommendation. In the dataset, `pos` means the recorded failure was associated with the APS. `neg` means the recorded failure was associated with another component. Use labels like **Recommend APS inspection** and **No APS inspection flag** in the demo. This benchmark measures fault classification from supplied records, so report results in those terms. It provides no basis for claiming a truck is roadworthy or a model predicts a breakdown days in advance.

## Data and scoring

Extract the UCI archive and put the two original CSV files in `data/`.

| File | Use |
|---|---|
| `aps_failure_training_set.csv` | Development, model fitting, validation, and threshold selection |
| `aps_failure_test_set.csv` | Final evaluation after model and threshold decisions are frozen |
| `aps_failure_description.txt` | Original dataset and challenge notes |

The source lists 60,000 training records with 1,000 positives and 16,000 test records. `class` is the target. The remaining columns are anonymized numeric sensor features. Treat the `na` marker as missing. Keep the original files out of Git and link to the source in the repository README.

**Official score**

```text
total_cost = 10 * false_positives + 500 * false_negatives
```

A false positive is an unnecessary APS inspection. A false negative is an APS fault the system failed to flag. The numbers are challenge penalty units. Lower cost is better. Ten false positives and two missed faults must produce a cost of 1,100.

## Milestone 1 · Train, compare, and choose thresholds

1. **Load the official training CSV.** Locate the header beginning with `class` so any file preamble is skipped. Read numeric features, map `neg` to `0` and `pos` to `1`, and validate the row count, labels, feature names, and missing values. Record class balance and missingness. A column with no observed values in the fit split needs an explicit handling rule.
2. **Create fixed splits.** Use three stratified subsets of the official training file with a recorded seed. Use 70% for fitting, 10% for early stopping, and 20% for threshold selection and development reporting. Train comparable models on the same fit rows. Fit preprocessing on the fit rows only. Keep the official test file unopened during this milestone.
3. **Train three models.** Use logistic regression as the baseline, gradient-boosted trees as the tabular benchmark, and a Keras MLP with two small ReLU hidden layers and a sigmoid output as the ANN. Start with median imputation, with scaling for logistic regression and the ANN. Use validation loss and restore the best weights for ANN early stopping. Record any class weighting in the model configuration.
4. **Choose a threshold per model.** On the threshold-selection split, sweep score cutoffs using `score >= threshold`. Include policies that flag every record and no records. Minimize official cost and use fewer missed APS faults as the first tie-breaker. Fix ties deterministically and save the threshold with the model and preprocessing.
5. **Report development results.** For each model and the two constant policies, list true positives, false positives, false negatives, true negatives, total cost, and percentage flagged. For each trained model, also report average precision and the cost at a default threshold of `0.5`. Mark the table as development results because that same split helped choose the thresholds. Use lowest development cost to select the intended demo model.

**Milestone 1 is complete** when one documented command regenerates the development comparison and the model artifacts. Verify the example cost above, check that all three models use the same reporting rows, and confirm that the saved pipelines reproduce scores after reload. CPU execution should be supported.

## Milestone 2 · Final evaluation

Freeze the trained pipelines, thresholds, and intended demo model. Evaluate all three models and the constant policies on the official test file with those settings and reproduce the comparison table there. Record the exact data split and seed in the report. Identify the model selected on development data and keep that choice clear even if another model scores better on the final test. Give a short error analysis with the number of missed faults and a few examples of high-scoring false alarms. The anonymized feature names do not support explanations about which physical part caused a fault.

**Milestone 2 is complete** when the README includes the held-out results and another person can reproduce them with the archived model artifacts or a documented training run.

## Milestone 3 · Portfolio demo

Build a single-page local web app, such as Streamlit. A user uploads an unlabeled CSV with the original sensor columns. Validate required column names, handle columns arriving in a different order, and show clear errors for missing columns or malformed values. Align the columns to the saved schema before scoring. If a CSV includes `class`, ignore it for inference. Preserve an input row number as a traceable record identifier.

Show the ranked records, each model score, the inspection flag, and a downloadable results CSV. Display the count and share of rows flagged. Refer to the output as a **model score** unless you separately validate probability calibration. Use benchmark sample rows for the demo and identify the app as a portfolio prototype.

**Milestone 3 is complete** when a valid CSV produces one result per input row, an invalid CSV produces a useful error, and a README walkthrough shows how to reproduce the demo and interpret its output.

## Suggested repository layout

| Path | Purpose |
|---|---|
| `data/` | Local UCI CSVs, ignored by Git |
| `src/` | Data loading, preprocessing, training, evaluation, and batch scoring |
| `artifacts/` | Model files, fitted preprocessors, column schema, and thresholds |
| `reports/` | Development and held-out comparison tables and error analysis |
| `app.py` | Local CSV upload demo |
| `README.md` | Setup, commands, results, limitations, and data attribution |

## First prompt for Codex

```text
Read Scania_APS_Project_Brief.md and inspect the files available in this workspace. Implement Milestone 1 only using data/aps_failure_training_set.csv. Keep the official test file unopened. Run the training pipeline if the required data and dependencies are available. Show me the actual development cost comparison, the command to reproduce it, and the files you changed. If the CSV is missing, tell me its expected local path and do not invent results.
```

## Source

[Scania CV AB, APS Failure at Scania Trucks, UCI Machine Learning Repository](https://doi.org/10.24432/C51S51). The repository entry records the original IDA 2016 Industrial Challenge task and cost matrix.

## Addendum · Inspection-budget simulator for the final demo

Keep the original three milestones and their scoring rules. For the Streamlit first release, add a workshop capacity control. Rank each uploaded batch by the saved model score, break equal-score ties by input order, and place exactly the top K records in an inspection queue. Show the rank, scores, saved-threshold flag, and budget-queue flag separately, with a downloadable CSV.

For labeled historical records, compare the ANN and gradient-boosted trees at the same K. Report APS faults caught, APS faults missed, unnecessary inspections, and `10 × false positives + 500 × false negatives`. Label these numbers **historical simulation**. Unlabeled uploads have no observed outcomes, so show rankings, scores, and flags without fault or cost claims.

Freeze the Milestone 1 model choice, thresholds, and artifacts before reading the official test file. Keep the held-out evaluation in the README near the demo screenshot. Include a runnable sample, PowerShell quickstart, and automated checks for cost and CSV scoring. The sample is for demonstration; report full held-out results from the untouched evaluation set separately.
