"""Paired bundle analysis, expanded Holm correction and secondary ensemble intervals."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, auc, roc_auc_score,
                             f1_score, precision_score, recall_score, accuracy_score)
from analyze import main as analyze_saved


def ranking_metrics(y, probability):
    precision, recall, _ = precision_recall_curve(y, probability)
    return np.array([-np.sum(np.diff(recall) * precision[:-1]), auc(recall, precision)])


def combine_existing(root):
    folder = root / "bundle_results"
    summary = json.loads((folder / "summary.json").read_text())
    overview_path = root / "results-overview.json"
    historical = folder / "historical_results-overview.json"
    if not historical.exists():
        historical.write_text(overview_path.read_text())
    overview = json.loads(overview_path.read_text())
    comparisons = [copy.deepcopy(c) for c in overview["comparisons"]
                   if c["stage"] != "bundle_comparison"]
    for c in summary["comparisons"]:
        comparisons.append(dict(copy.deepcopy(c), stage="bundle_comparison"))
    previous = 0.
    for rank, idx in enumerate(sorted(range(len(comparisons)), key=lambda i: comparisons[i]["p_two_sided"])):
        c = comparisons[idx]
        previous = max(previous, min(1., (len(comparisons) - rank) * c["p_two_sided"]))
        c["p_holm_global"] = previous
        c["global_guide_test_significant_improvement"] = bool(previous < .05 and c["delta"] > 0)
    overview.update(comparisons=comparisons, family_size=len(comparisons), bundle=summary,
                    note="Expanded global Holm family: seven historical tests plus one matched full-bundle AP test. Exploratory reused dataset; fold dependence remains a limitation.")
    overview_path.write_text(json.dumps(overview, indent=2))
    (folder / "global_comparisons.json").write_text(json.dumps(comparisons, indent=2))
    return overview


def main():
    root = Path(__file__).resolve().parent
    folder = root / "bundle_results"
    analyze_saved(str(folder), ["baseline", "bundle"], threshold_test=False)
    config = json.loads((folder / "config.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    clean = pd.read_csv(root / "pilot_results/clean_data.csv")
    folds = pd.read_csv(folder / "folds.csv").fold.to_numpy()
    tables, frames, cached = [], {}, 0
    for variant in ["baseline", "bundle"]:
        frames[variant] = []
        for seed in config["seeds"]:
            parts = []
            for fold in range(5):
                name = f"{variant}_seed{seed}_fold{fold}"
                data = pd.read_csv(folder / (name + ".csv"))
                stats = json.loads((folder / (name + ".json")).read_text())
                cached += int("reused_from" in stats)
                rows = data.row.to_numpy()
                np.testing.assert_array_equal(rows, np.flatnonzero(folds == fold))
                np.testing.assert_array_equal(data.label, clean.iloc[rows].label)
                np.testing.assert_array_equal(data.guide, clean.iloc[rows]["Target sgRNA"])
                assert data.probability.between(0, 1).all()
                np.testing.assert_array_equal(data.pred_default, data.probability >= .5)
                np.testing.assert_array_equal(data.pred_tuned, data.probability >= stats["threshold"])
                assert stats["validation_ap"][stats["best_epoch"] - 1] == max(stats["validation_ap"])
                other = json.loads((folder / f"baseline_seed{seed}_fold{fold}.json").read_text())
                assert stats["examples_total"] == other["examples_total"]
                assert stats["updates_per_epoch"] == other["updates_per_epoch"]
                if variant == "bundle":
                    assert stats["sampled_positive"] + stats["sampled_negative"] == other["examples_total"]
                parts.append(data)
            data = pd.concat(parts).sort_values("row")
            np.testing.assert_array_equal(data.row, np.arange(len(clean)))
            frames[variant].append(data)
            y, p = data.label.to_numpy(), data.probability.to_numpy()
            ap, pr_auc = ranking_metrics(y, p)
            np.testing.assert_allclose(ap, average_precision_score(y, p), atol=1e-12)
            tables.append(dict(variant=variant, seed=seed, ap=ap, pr_auc=pr_auc,
                roc_auc=roc_auc_score(y, p), f1_default=f1_score(y, data.pred_default),
                f1_tuned=f1_score(y, data.pred_tuned), precision=precision_score(y, data.pred_tuned, zero_division=0),
                recall=recall_score(y, data.pred_tuned, zero_division=0), accuracy=accuracy_score(y, data.pred_tuned)))
    pd.DataFrame(tables).to_csv(folder / "per_seed_metrics.csv", index=False)
    summary["pooled_scores"] = pd.DataFrame(tables).groupby("variant").mean(numeric_only=True).drop(columns="seed").to_dict("index")
    summary.update(reused_baselines=cached, new_training_fits=30-cached,
        timing_note="Five identical baseline fits are reused with zero new seconds; other durations include their validation. No fit in this bundle study was paused.")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    ensembles = {v: np.mean([d.probability.to_numpy() for d in frames[v]], axis=0)
                 for v in ["baseline", "bundle"]}
    y = frames["baseline"][0].label.to_numpy()
    groups = frames["baseline"][0].guide.to_numpy()
    indices = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(20261205)
    bootstrap = []
    for _ in range(2000):
        sampled = rng.integers(len(indices), size=len(indices))
        idx = np.concatenate([indices[i] for i in sampled])
        bootstrap.append(ranking_metrics(y[idx], ensembles["bundle"][idx]) -
                         ranking_metrics(y[idx], ensembles["baseline"][idx]))
    base, candidate = ranking_metrics(y, ensembles["baseline"]), ranking_metrics(y, ensembles["bundle"])
    lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
    intervals = [dict(metric=name, baseline=float(base[i]), bundle=float(candidate[i]),
                      delta=float(candidate[i]-base[i]), ci95=[float(lower[i]), float(upper[i])])
                 for i, name in enumerate(["pooled AP", "pooled trapezoidal PR-AUC"])]
    (folder / "ensemble_intervals.json").write_text(json.dumps(dict(comparisons=intervals,
        cluster_resamples=2000, note="Secondary, unadjusted guide-cluster intervals on matched three-seed ensembles; not primary tests and no model refitting."), indent=2))
    (folder / "integrity_check.json").write_text(json.dumps(dict(passed=True, prediction_files=30,
        unique_rows_per_seed=len(clean), matched_samples_and_updates=True, reused_baselines=cached), indent=2))
    overview = combine_existing(root)
    effect = next(c for c in overview["comparisons"] if c["stage"] == "bundle_comparison")
    print("\nGLOBAL BUNDLE RESULT", json.dumps(effect, indent=2))
    print("SECONDARY ENSEMBLES", json.dumps(intervals, indent=2))


if __name__ == "__main__":
    main()
