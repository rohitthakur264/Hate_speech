"""
Baseline model: TF-IDF + Logistic Regression for hate speech classification.

Used for comparison against the multi-task XLM-RoBERTa model.
"""
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import DATA_DIR


def run_baseline():
    """Train and evaluate a TF-IDF + Logistic Regression baseline."""
    print("\n" + "=" * 60)
    print("  BASELINE: TF-IDF + Logistic Regression")
    print("=" * 60)

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                  sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    y_train = train_df["hate_label"].values
    y_test = test_df["hate_label"].values

    # Logistic Regression
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"\n  Accuracy:  {accuracy:.4f}")
    print(f"  Macro F1:  {macro_f1:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["not_hateful", "hateful"],
                                 zero_division=0))

    return {"baseline_accuracy": accuracy, "baseline_f1_macro": macro_f1}


if __name__ == "__main__":
    run_baseline()
