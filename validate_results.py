"""Check saved predictions against the source rows, folds and chosen thresholds."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    clean = pd.read_csv("pilot_results/clean_data.csv")
    folds = pd.read_csv("pilot_results/folds.csv").fold.to_numpy()
    checked = 0
    for folder in ["pilot_results", "full_width_results"]:
        for path in Path(folder).glob("*_seed*_fold*.json"):
            stats = json.loads(path.read_text())
            data = pd.read_csv(path.with_suffix(".csv"))
            rows = data.row.to_numpy()
            assert not data.row.duplicated().any()
            np.testing.assert_array_equal(rows, np.flatnonzero(folds == stats["fold"]))
            np.testing.assert_array_equal(data.label.values, clean.iloc[rows].label.values)
            np.testing.assert_array_equal(data.guide.values, clean.iloc[rows]["Target sgRNA"].values)
            assert np.isfinite(data.probability.values).all()
            assert data.probability.between(0, 1).all()
            np.testing.assert_array_equal(data.pred_default.values, data.probability.values >= .5)
            np.testing.assert_array_equal(data.pred_tuned.values,
                                          data.probability.values >= stats["threshold"])
            assert stats["validation_ap"][stats["best_epoch"] - 1] == max(stats["validation_ap"])
            checked += 1
    result = dict(checked_prediction_files=checked, source_rows=len(clean), passed=True,
                  checks=["row identity", "held-out fold identity", "labels and guides", "finite scores",
                          "default and validation thresholds", "validation-selected epoch"])
    Path("integrity_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
