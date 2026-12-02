import argparse
import gc
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split

from data_utils import clean_reviews, load_reviews
from modeling import build_rating_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/Reviews.csv")
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cleaned-out")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_dir / data_path
    frame = clean_reviews(load_reviews(data_path))
    size = min(args.sample_size, len(frame))
    sample, remaining = train_test_split(
        frame,
        train_size=size,
        stratify=frame["Score"],
        random_state=args.seed,
    )
    if args.cleaned_out:
        cleaned_path = Path(args.cleaned_out)
        if not cleaned_path.is_absolute():
            cleaned_path = project_dir / cleaned_path
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cleaned_path, index=False)
    del remaining, frame
    gc.collect()
    train_text, test_text, train_rating, test_rating = train_test_split(
        sample["ReviewText"],
        sample["Score"],
        test_size=0.25,
        stratify=sample["Score"],
        random_state=args.seed,
    )

    search = GridSearchCV(
        build_rating_pipeline(),
        {"classifier__C": [0.5, 1.0, 2.0]},
        cv=3,
        scoring="f1_macro",
        n_jobs=1,
        refit=True,
    )
    search.fit(train_text, train_rating)
    predicted = search.predict(test_text)
    metrics = {
        "training_rows": int(len(train_text)),
        "test_rows": int(len(test_text)),
        "best_c": float(search.best_params_["classifier__C"]),
        "cv_macro_f1": float(search.best_score_),
        "accuracy": float(accuracy_score(test_rating, predicted)),
        "precision_macro": float(
            precision_score(test_rating, predicted, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(test_rating, predicted, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(test_rating, predicted, average="macro", zero_division=0)
        ),
    }
    joblib.dump(search.best_estimator_, project_dir / "rating_model.joblib", compress=3)
    (project_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
