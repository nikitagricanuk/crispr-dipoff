"""Secondary uncertainty interval for the paper's pooled trapezoidal PR-AUC."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve


def pr_auc(y, p):
    precision, recall, _ = precision_recall_curve(y, p)
    return auc(recall, precision)


def main():
    root = Path("full_width_results")
    baseline = pd.concat([pd.read_csv(root / f"baseline_seed12345_fold{fold}.csv")
                          for fold in range(5)]).sort_values("row")
    candidate = pd.concat([pd.read_csv(root / f"selected_seed12345_fold{fold}.csv")
                           for fold in range(5)]).sort_values("row")
    assert np.array_equal(baseline.row.values, candidate.row.values)
    assert np.array_equal(baseline.label.values, candidate.label.values)
    y = baseline.label.to_numpy()
    p, q = baseline.probability.to_numpy(), candidate.probability.to_numpy()
    groups = baseline.guide.to_numpy()
    guide_indices = [np.flatnonzero(groups == guide) for guide in np.unique(groups)]
    rng = np.random.default_rng(20261205)
    differences = []
    for _ in range(2000):
        sample = rng.integers(len(guide_indices), size=len(guide_indices))
        idx = np.concatenate([guide_indices[i] for i in sample])
        differences.append(pr_auc(y[idx], q[idx]) - pr_auc(y[idx], p[idx]))
    base, selected = pr_auc(y, p), pr_auc(y, q)
    result = dict(metric="pooled trapezoidal PR-AUC", baseline=float(base),
                  selected=float(selected), delta=float(selected - base),
                  ci95=np.quantile(differences, [.025, .975]).tolist(),
                  cluster_resamples=2000, units="29 guide clusters; resample the same guides for both models",
                  note="Secondary unadjusted interval; conditions on fitted models, folds and one full-width seed. No model refitting in the bootstrap. Overlapping training folds remain a limitation.")
    (root / "pooled_pr_auc_interval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
