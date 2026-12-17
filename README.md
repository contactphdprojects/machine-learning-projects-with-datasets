# Two machine learning projects with bundled datasets

Use Python 3.11 or newer in a fresh virtual environment. Run these commands from this folder.

    python -m pip install -r requirements.txt
    python compare.py

The datasets come with scikit-learn. No separate download or API key is needed. See the dataset descriptions and original credits in Python with print(load_wine().DESCR) or print(load_digits().DESCR) after importing the loaders from sklearn.datasets.

1. **Wine classification** — Predict the cultivar from chemical measurements. Can a shallow decision tree compete with scaled logistic regression? Inspect off-diagonal entries to find which classes get confused.
2. **Handwritten digit recognition** — Classify small digit images. Find the most common wrong prediction and inspect those images. Would a person make the same mistake?

Rows of each matrix represent true labels and columns represent predictions. Macro F1 gives each class equal weight. The first result is a majority-class baseline. The last result, labelled Pipeline, fits the scaler on training rows only.

For an extension, compare tree depths 3, 5 and 10 with cross-validation on the training portion. Reserve a fresh holdout before tuning if you have already used the test results to make decisions. Record package versions and the split seed with your report.

Curated by [PhDProject.in](https://www.phdproject.in/).
