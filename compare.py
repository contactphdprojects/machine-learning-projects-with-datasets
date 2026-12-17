"""Compare two classifiers with a baseline on two bundled datasets."""
from sklearn.datasets import load_digits, load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

for load in (load_wine, load_digits):
    X, y = load(return_X_y=True)
    train, test, labels, truth = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    print(load.__name__, 'test rows', len(test))
    for model in (DummyClassifier(strategy='most_frequent'),
                  DecisionTreeClassifier(max_depth=5, random_state=42),
                  make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))):
        predicted = model.fit(train, labels).predict(test)
        matrix = confusion_matrix(truth, predicted)
        assert matrix.sum() == len(test)
        print(type(model).__name__, 'macro F1', round(f1_score(
            truth, predicted, average='macro'), 3))
        print(matrix)
