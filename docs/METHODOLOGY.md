# Methodology and Reproducibility

## Research objective

Predict airline passenger satisfaction from passenger, travel, service-rating and flight-delay variables. The public Airline Passenger Satisfaction dataset is evaluated for classification, clustering and association-rule mining. The main outcome is whether machine-learning models can accurately distinguish satisfied from dissatisfied or neutral passengers.

## Data split and leakage prevention

- `train.csv` is used for model development.
- `test.csv` is reserved for final, unseen evaluation.
- Cleaning rules that depend only on a row (identifier removal, category harmonisation and derived-row features) may be applied independently to both files.
- Dataset statistics used for imputation and scaling are learned only inside scikit-learn pipelines fitted on training folds.
- SMOTE and undersampling are fitted inside each training fold or training split, not on validation or test data.
- Cross-validation and grid-search results guide model selection.
- The test file is not used for hyperparameter choice or threshold selection.
- Identifiers and target-derived fields are excluded from model features.

## Preprocessing

Numeric variables are median-imputed and optionally scaled. Categorical variables are median or most-frequent-imputed as appropriate and one-hot encoded. The application exposes median, mean and most-frequent numeric imputation, as well as Standard, Min-Max, Robust and no scaling.

## Classification protocol

A stratified train/test split or stratified cross-validation is used for class balance. Models include distance-based, probabilistic, linear, tree-based, ensemble and boosting approaches. The main comparison metrics are accuracy, balanced accuracy, precision, recall, F1 and ROC AUC. For binary targets, average precision is also reported.

The final study compares several class-imbalance strategies, performs cross-validation, tunes promising hyperparameters, creates learning curves, calculates permutation importance and reports 95% bootstrap confidence intervals for final held-out metrics.

## Clustering protocol

k-Means, k-Medoids, AGNES, DIANA, DBSCAN and OPTICS are evaluated where applicable. Standard internal metrics include silhouette, Davies-Bouldin, Calinski-Harabasz and the Dunn index. External metrics are Rand, adjusted Rand, mutual information, adjusted mutual information and Fowlkes-Mallows, when ground-truth labels are available for comparison. Noise points are excluded from internal density-clustering metrics.

## Association-rule protocol

Transactions are built from categorical variables and discretised service ratings. Apriori and FP-Growth are compared for frequent-itemset agreement and benchmark runtime. Rules are interpreted using support, confidence and lift.

## Evaluation interpretation

Association and correlation do not imply causality. Clustering is exploratory and sensitive to scaling and sampling. Confidence intervals describe uncertainty in held-out performance but do not replace cross-validation or external validation. Recommendations should be tested before operational use.

## Reproducibility

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Run all tests: `python -m pytest -q`
3. Rebuild the complete study: `python run_analysis.py`
4. Start the application: `python -m streamlit run app.py`

All stochastic procedures use fixed random seeds. Report artifacts are written to `reports/` and include machine-readable CSV/JSON outputs plus a self-contained HTML report.
