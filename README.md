# ⛏️ Data Mining Studio

An interactive web app covering the data mining process: cleaning, exploration, preprocessing,
classification, clustering, association rules and reporting.

## Airline Passenger Satisfaction study
Place the course dataset files at `data/raw/train.csv` and `data/raw/test.csv`. The raw data is excluded from
GitHub; obtain it from the course-provided source and do not commit passenger records.

- **Report:** open `reports/report.html`
- **In the app:** page *Airline results*
- **Reproduce:** `python run_analysis.py` (a few minutes)
- **Explore live:** *Data* → Load airline data → *Cleaning* → Apply → *Classification*

The study contains 103,904 training and 25,976 test passengers. `satisfaction` is the binary target; passenger
IDs are dropped and 0-valued service ratings are retained as a meaningful "not applicable" level. Missing values
are imputed inside the model pipeline.

### Evaluation protocol
- The full analysis selects models and parameters using stratified cross-validation on `train.csv`; the supplied
  `test.csv` is reserved for final reporting.
- In the interactive classifier, a stratified test partition is held back first. Model comparison, threshold
  exploration, and feature importance use a separate validation partition. The final test button fits the selected
  model on training plus validation data and evaluates the test partition once.
- The default final decision threshold is 0.5. If a binary probability model's threshold is changed, that
  validation-selected threshold is carried into the single final evaluation.
- Results describe associations in passenger survey data; they do not establish causal effects.

## Run it
Windows: double-click `run.bat`. The first start installs the libraries and takes a few minutes.

Or in PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

Linux/macOS: use `python3` and `source .venv/bin/activate`. Tests: `python -m pytest`

## Structure
    app.py            navigation
    run_analysis.py   full study of the airline data
    make_report.py    builds reports/report.html
    reports/          report, figures and tables
    views/            one file per page
    src/dm/           data mining logic
    tests/            automated tests
    data/raw/         course datasets (ignored by Git)

## Where each course topic is
| Topic | Page / module |
|---|---|
| Data cleaning, derived features (TP 1) | Cleaning / `cleaning.py` |
| Statistics and plots, groupby | Exploration |
| Encoding, scaling, imputation, pipelines | Preprocessing / `preprocessing.py` |
| k-NN, Naive Bayes, tree, SVM, logistic, SGD, ensembles, XGBoost | Classification |
| Confusion matrix, ROC, PR, threshold, cross-validation, grid search | Classification tabs |
| Overfitting, imbalance, data leakage | Learning curve, balancing, pipelines |
| k-means, k-medoids, AGNES, DIANA, DBSCAN, OPTICS, internal and external metrics | Clustering |
| Apriori, FP-Growth, support, confidence, lift, benchmark | Association rules |

## Choices and limits
- The data is split before any statistic is learned. SMOTE and undersampling act on training data only.
- k-medoids, DIANA and the Dunn index are written in the project (`clustering.py`).
- Both Gaussian and Categorical Naive Bayes (Laplace correction) are included.
- In the app, large data is sampled; SVM is trained on at most 8,000 rows and k-NN on 30,000.
- Distances for k-NN are tuned through grid search (Euclidean, Manhattan, cosine).
- Clustering uses at most 3000 sampled rows.
- The demo antibiogram is **synthetic**. Do not draw medical conclusions from it.
- Regression is not included.

## Quality assurance

- Automated pytest coverage for core cleaning, preprocessing, classification, clustering and association rules.
- Streamlit page-render tests for the complete application navigation.
- GitHub Actions runs compilation and tests on every push and pull request.
- Fixed random seeds and stratified sampling make experiments reproducible.
- Majority-class baseline provides a minimum-complexity comparison for supervised learning.
- Held-out bootstrap confidence intervals quantify final test uncertainty.
- The full train/test and leakage-prevention protocol is documented in `docs/METHODOLOGY.md`.
- Variable meanings and engineered features are documented in `docs/DATA_DICTIONARY.md`.

Run the automated checks from the project directory:

    python -m pytest -q

## Academic limitations

The airline study is observational survey data. Strong predictive variables can correlate with, but do not prove, causality. The antibiogram demo is synthetic and must not be used for medical decisions. Association rules and clustering require domain interpretation and external validation.

## Written with AI assistance
This project used AI-assisted development. The team should review, understand and declare this assistance according to course rules.
