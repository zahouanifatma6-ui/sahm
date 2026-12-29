"""TF-IDF + Logistic Regression / linear SVM, with a class-weight ablation."""
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import MODELS, REPORTS, SEED
from src.data_io import load
from src.evaluation.metrics import scores
from src.preprocessing.text import preprocess_classic


def pipeline(clf):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", features), ("clf", clf)])


def main():
    (X, y), (Xv, yv) = load("train"), load("val")
    X, Xv = [preprocess_classic(t) for t in X], [preprocess_classic(t) for t in Xv]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "logreg": (LogisticRegression(max_iter=3000, random_state=SEED), "clf__C", "clf__class_weight"),
        "svm": (CalibratedClassifierCV(LinearSVC(random_state=SEED), cv=3),
                "clf__estimator__C", "clf__estimator__class_weight"),
    }
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    rows = []
    for name, (clf, c_key, w_key) in models.items():
        best_of_two = []
        for weight in (None, "balanced"):
            search = GridSearchCV(pipeline(clf), {c_key: [0.1, 1, 10], w_key: [weight]},
                                  scoring="f1_macro", cv=cv, n_jobs=-1).fit(X, y)
            tag = "weighted" if weight else "unweighted"
            rows.append({"model": f"{name}_{tag}", "cv_macro_f1": search.best_score_,
                         "best_C": search.best_params_[c_key],
                         **scores(yv, search.predict(Xv))})
            best_of_two.append(search)
        # Choose weighted or not by cross-validation, never by test results
        best = max(best_of_two, key=lambda s: s.best_score_)
        joblib.dump(best.best_estimator_, MODELS / f"baseline_{name}.joblib")
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "results_val_baseline.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
