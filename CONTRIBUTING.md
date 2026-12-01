# Contributing

## Workflow

1. Start a feature branch from `main`.
2. Make a focused change with tests or a reproducibility check.
3. Run `python -m pytest -q` and `python -m compileall -q app.py src views`.
4. Commit with a clear message describing the change.
5. Open a pull request and request a review.

## Review checklist

- Training data only is used to fit learned preprocessing statistics.
- SMOTE and undersampling remain inside training folds or training splits.
- Test data is not used for model selection or threshold tuning.
- Random operations use `random_state=42` unless an experiment explicitly varies seeds.
- New public functions include a docstring and focused tests.
- UI changes render on both demo datasets and without a loaded dataset.
- Reports do not imply causality where only association or correlation is shown.
