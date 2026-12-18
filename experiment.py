"""Compare a regularized regression with a mean predictor."""
import json

from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def run():
    data = load_diabetes()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42
    )
    baseline = DummyRegressor(strategy="mean").fit(x_train, y_train)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x_train, y_train)
    predictions = model.predict(x_test)
    cross_val_scores = cross_val_score(
        model,
        data.data,
        data.target,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="r2",
    )
    return {
        "samples": len(data.target),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "baseline_mae": float(mean_absolute_error(y_test, baseline.predict(x_test))),
        "model_mae": float(mean_absolute_error(y_test, predictions)),
        "model_r2": float(r2_score(y_test, predictions)),
        "cross_val_folds": len(cross_val_scores),
        "cross_val_r2_mean": float(cross_val_scores.mean()),
        "cross_val_r2_std": float(cross_val_scores.std()),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
