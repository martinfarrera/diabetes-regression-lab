"""Compare out-of-fold residuals across observed progression bands."""
import json

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _summarize(errors):
    return {
        "mae": float(np.abs(errors).mean()),
        "mean_error": float(errors.mean()),
    }


def run():
    """Return JSON-ready diagnostics from one held-out prediction per sample."""
    features, observed = load_diabetes(return_X_y=True, scaled=False)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "baseline": DummyRegressor(strategy="mean"),
    }
    errors = {
        name: cross_val_predict(model, features, observed, cv=cv) - observed
        for name, model in models.items()
    }
    # Bands are post-hoc diagnostics, never inputs to fitting or prediction.
    thresholds = np.quantile(observed, [0.25, 0.5, 0.75])
    band_ids = np.searchsorted(thresholds, observed, side="left")
    bands = []
    for index in range(len(thresholds) + 1):
        mask = band_ids == index
        bands.append({
            "band": f"Q{index + 1}",
            "samples": int(mask.sum()),
            **{name: _summarize(values[mask]) for name, values in errors.items()},
        })
    return {
        "folds": cv.get_n_splits(),
        "samples": len(observed),
        "band_thresholds": thresholds.tolist(),
        "overall": {name: _summarize(values) for name, values in errors.items()},
        "bands": bands,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
