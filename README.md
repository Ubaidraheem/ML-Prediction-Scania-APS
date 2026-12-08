<div align="center">

# 🚚 Scania APS

### Decision Intelligence Suite

**Train the models. Freeze the evidence. Turn scores into inspection decisions.**

An interactive, eight-module Streamlit app for exploring APS fault classification, workshop capacity, model tradeoffs, and historical inspection cost.

[Explore the app](#explore-the-app) · [See real results](#verified-held-out-results) · [Run locally](#run-it-locally) · [Reproduce the ML work](#reproduce-the-ml-work)

</div>

---

| **8** interactive modules | **3** frozen models | **16,000** held-out records | **170** sensor features |
| :---: | :---: | :---: | :---: |

![Scania APS Control Center](screenshots/ControlCenter.png)

## The decision this app makes tangible

> **“We can inspect only 20 trucks today. Which 20 should we pick, and how many actual APS faults would that have caught?”**

The app ranks records by a saved model score, builds an exact **top-K inspection queue**, and lets a reviewer change capacity instantly. On labeled history it shows faults caught, faults missed, unnecessary checks, and the challenge cost. On unlabeled uploads it shows scores, ranks, and flags without pretending outcomes are known.

On the **full 16,000-record held-out set**, the top 20 boosted-tree records contained **20 APS faults**. The ANN's top 20 contained **19 APS faults and one other record**. This is a historical simulation; those 20 inspections still leave most of the 375 recorded APS faults outside the queue.

## Verified held-out results

The model choice and thresholds were fixed using the training file **before** the official test file was opened. The challenge cost is `10 × false positives + 500 × false negatives` in penalty units; **lower is better**.

| Frozen policy | Faults caught | Unnecessary checks | Faults missed | Official cost |
| --- | ---: | ---: | ---: | ---: |
| **Boosted trees — selected on development** | **353** | **311** | **22** | **14,110** |
| Logistic regression | 344 | 497 | 31 | 20,470 |
| Keras ANN | 344 | 598 | 31 | 21,480 |
| Flag every record | 375 | 15,625 | 0 | 156,250 |
| Flag no records | 0 | 0 | 375 | 187,500 |

The [held-out report](reports/heldout.md) includes average precision, frozen thresholds, costs at threshold 0.5, budget comparisons, and error analysis. The [development report](reports/development.md) is separate because its rows were used to select thresholds. The [freeze manifest](artifacts/frozen_manifest.json) records hashes of the selected models, preprocessing, schema, and split indices.

## Explore the app

<table>
<tr>
<td width="50%"><strong>01 · Inspection Planner</strong><br>Choose a model and capacity; inspect and export the exact top-K queue.<br><a href="screenshots/InspectionPlanner.png"><img src="screenshots/InspectionPlanner.png" alt="Inspection Planner" width="100%"></a></td>
<td width="50%"><strong>02 · Budget &amp; Cost Lab</strong><br>Sweep capacity and compare official or exploratory penalty scenarios.<br><a href="screenshots/BudgetandCostLab_1.png"><img src="screenshots/BudgetandCostLab_1.png" alt="Budget and Cost Lab" width="100%"></a></td>
</tr>
<tr>
<td><strong>03 · Model Arena</strong><br>Compare three models with precision–recall curves, score distributions, and threshold outcomes.<br><a href="screenshots/ModelArena.png"><img src="screenshots/ModelArena.png" alt="Model Arena" width="100%"></a></td>
<td><strong>04 · Error Explorer</strong><br>Find missed faults and false alarms by score, rank, and decision policy.<br><a href="screenshots/ErrorExplorer_1.png"><img src="screenshots/ErrorExplorer_1.png" alt="Error Explorer" width="100%"></a></td>
</tr>
<tr>
<td><strong>05 · Data Observatory</strong><br>Explore class balance, missingness across 170 features, and sensor distributions.<br><a href="screenshots/DataObservatory_1.png"><img src="screenshots/DataObservatory_1.png" alt="Data Observatory" width="100%"></a></td>
<td><strong>06 · Batch Scoring Studio</strong><br>Validate a CSV, compare scores, set a budget, and download ranked results.<br><a href="screenshots/BatchScoringStudio_1.png"><img src="screenshots/BatchScoringStudio_1.png" alt="Batch Scoring Studio" width="100%"></a></td>
</tr>
<tr>
<td><strong>07 · Model Registry</strong><br>Review the frozen release, training splits, model settings, and artifact hashes.<br><a href="screenshots/ModelRegistry_1.png"><img src="screenshots/ModelRegistry_1.png" alt="Model Registry" width="100%"></a></td>
<td><strong>08 · Control Center</strong><br>See the benchmark, policy leaderboard, and live inspection-cost frontier.<br><a href="screenshots/ControlCenter.png"><img src="screenshots/ControlCenter.png" alt="Control Center" width="100%"></a></td>
</tr>
</table>

<details>
<summary><strong>Open deeper views: cost curves, error records, sensor lens, batch queue, and registry details</strong></summary>

| Budget frontier | Error records |
| --- | --- |
| [![Budget frontier](screenshots/BudgetandCostLab_2.png)](screenshots/BudgetandCostLab_2.png) | [![Error records](screenshots/ErrorExplorer_2.png)](screenshots/ErrorExplorer_2.png) |

| Sensor lens | Batch queue | Registry details |
| --- | --- | --- |
| [![Sensor lens](screenshots/DataObservatory_2.png)](screenshots/DataObservatory_2.png) | [![Batch queue](screenshots/BatchScoringStudio_2.png)](screenshots/BatchScoringStudio_2.png) | [![Registry details](screenshots/ModelRegistry_2.png)](screenshots/ModelRegistry_2.png) |

</details>

### Screenshot filenames

The GitHub gallery uses these exact files in [`screenshots/`](screenshots/):

```text
ControlCenter.png             InspectionPlanner.png
BudgetandCostLab_1.png        BudgetandCostLab_2.png
ModelArena.png                ErrorExplorer_1.png
ErrorExplorer_2.png           DataObservatory_1.png
DataObservatory_2.png         BatchScoringStudio_1.png
BatchScoringStudio_2.png      ModelRegistry_1.png
ModelRegistry_2.png
```

## Run it locally

Use **Python 3.10**. From the project folder in **Git Bash**, run one line at a time with forward slashes:

```bash
python --version  # confirm Python 3.10.x
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m streamlit run app.py
```

Open **http://localhost:8501**. If `.venv` is already installed, run only the last command. The app starts with a labeled, deterministic [1,000-row historical sample](samples/historical_sample.csv), so reviewers can explore it without downloading the original 56 MB dataset.

<details>
<summary><strong>PowerShell commands</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

</details>

## Reproduce the ML work

**Dataset:** [APS Failure at Scania Trucks — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks). Creator: **Scania CV AB**. The original source includes the training CSV, official test CSV, and dataset description; raw CSVs stay out of Git.

```mermaid
flowchart LR
    A[60,000 training records] --> B[70% fit · 10% early stop · 20% threshold/report]
    B --> C[Logistic regression · Boosted trees · Keras ANN]
    C --> D[Freeze model choice, thresholds and artifacts]
    D --> E[16,000 official test records]
    E --> F[Held-out report and score snapshot]
    F --> G[Eight-module Streamlit dashboard]
```

The repository includes the frozen model artifacts, [held-out score snapshot](reports/heldout_predictions.parquet), reports, screenshots, and demo sample. The original UCI training and test CSVs are excluded by [.gitignore](.gitignore).

Run automated checks:

```bash
./.venv/Scripts/python.exe -m unittest discover -s tests -v
```

With the original training CSV at `data/aps_failure_training_set.csv`, verify the published development results without refitting:

```bash
./.venv/Scripts/python.exe -m src.verify_development
```

To repeat training in a **fresh checkout without a freeze manifest**, download the original CSVs from [Scania CV AB's APS Failure at Scania Trucks dataset](https://doi.org/10.24432/C51S51), place both under `data/`, and run `python -m src.train`, `python -m src.freeze`, then `python -m src.evaluate` using the virtual-environment interpreter above. The freeze step runs before held-out evaluation. Training is blocked in a directory containing an existing freeze manifest.

## Interpretation and scope

- `pos` means the recorded failure was associated with the APS; `neg` means it was associated with another component.
- Scores are **model outputs**, not calibrated failure probabilities. The saved-threshold flag and a capacity-based top-K queue answer different questions.
- Views using known labels are marked as **historical simulations**. Custom penalty weights and changed cutoffs are exploratory and do not overwrite the frozen release.
- An unlabeled CSV produces scores, ranks, and flags only. Anonymized sensor names do not identify a physical cause, establish roadworthiness, or predict when a truck will break down.

---

<div align="center"><strong>Built to make an ML score useful for a workshop decision — and make every result inspectable.</strong></div>
