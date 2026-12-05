"""Paired, guide-level pilot statistics; never count seeds or duplicate rows as replicates."""
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, auc


def main(folder="pilot_results", variants=None, threshold_test=True):
    root = Path(folder)
    config = json.loads((root / "config.json").read_text())
    records, pooled, fit_records = [], [], []
    if variants is None:
        variants = ["baseline", "final_state", "ordered_encoding"]
    for variant in variants:
        for seed in config["seeds"]:
            paths = [root / f"{variant}_seed{seed}_fold{fold}.csv" for fold in range(5)]
            if not all(p.exists() for p in paths):
                raise ValueError(f"Incomplete results: {variant}, seed {seed}")
            d = pd.concat([pd.read_csv(p) for p in paths])
            assert not d.row.duplicated().any()
            for guide, g in d.groupby("guide"):
                records.append(dict(variant=variant, seed=seed, guide=guide,
                    rows=len(g), positives=int(g.label.sum()),
                    ap=average_precision_score(g.label, g.probability),
                    f1_default=f1_score(g.label, g.pred_default, zero_division=0),
                    f1_tuned=f1_score(g.label, g.pred_tuned, zero_division=0)))
            precision, recall, _ = precision_recall_curve(d.label, d.probability)
            pooled.append(dict(variant=variant, seed=seed,
                ap=average_precision_score(d.label, d.probability),
                pr_auc=auc(recall, precision),
                f1_default=f1_score(d.label, d.pred_default),
                f1_tuned=f1_score(d.label, d.pred_tuned)))
            fit_records.extend(json.loads((root / f"{variant}_seed{seed}_fold{fold}.json").read_text())
                               for fold in range(5))
    scores = pd.DataFrame(records)
    scores.to_csv(root / "guide_scores.csv", index=False)
    pd.DataFrame(pooled).to_csv(root / "pooled_scores.csv", index=False)
    # Average each guide's score over seeds before inference: n=29, not n=87.
    means = scores.groupby(["variant", "guide"])[["ap", "f1_default", "f1_tuned"]].mean()
    baseline = means.loc["baseline"]
    folds = pd.read_csv(root / "folds.csv").groupby("guide").fold.first()
    rng = np.random.default_rng(20261205)
    comparisons = []
    tests = [(variant, "ap", "ap") for variant in variants if variant != "baseline"]
    if threshold_test:
        tests.append(("baseline", "f1_tuned", "f1_default"))
    for variant, metric, base_metric in tests:
        candidate = means.loc[variant].reindex(baseline.index)
        delta = (candidate[metric] - baseline[base_metric]).to_numpy()
        boot = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(1)
        perm = (rng.choice([-1, 1], size=(100000, len(delta))) * delta).mean(1)
        p = (1 + np.sum(np.abs(perm) >= abs(delta.mean()))) / (1 + len(perm))
        # Sensitivity check: flip whole test-fold blocks, preserving within-fold dependence.
        # Five blocks permit only 32 assignments, so this cannot establish p < .05.
        blocks = pd.Series(delta, index=baseline.index).groupby(folds).sum().values
        block_null = np.array([np.dot(signs, blocks) / len(delta)
                               for signs in itertools.product([-1, 1], repeat=len(blocks))])
        block_p = float(np.mean(np.abs(block_null) >= abs(delta.mean()) - 1e-12))
        comparisons.append(dict(variant=variant, metric=metric, baseline_metric=base_metric,
            baseline_mean=float(baseline[base_metric].mean()),
            candidate_mean=float(candidate[metric].mean()), delta=float(delta.mean()),
            ci95=np.quantile(boot, [.025, .975]).tolist(), p_two_sided=float(p),
            p_fold_block_sensitivity=block_p,
            guides_improved=int((delta > 0).sum()), guides_worse=int((delta < 0).sum()),
            guides=len(delta)))
    order = np.argsort([r["p_two_sided"] for r in comparisons])
    previous = 0.
    for rank, idx in enumerate(order):
        previous = max(previous, min(1., (len(order) - rank) * comparisons[idx]["p_two_sided"]))
        comparisons[idx]["p_holm"] = previous
        comparisons[idx]["guide_test_significant_improvement"] = bool(previous < .05 and comparisons[idx]["delta"] > 0)
    result = dict(config=config, variants=variants, comparisons=comparisons,
                  macro_scores=means.groupby("variant").mean().to_dict("index"),
                  pooled_scores=pd.DataFrame(pooled).groupby("variant").mean(numeric_only=True).drop(
                      columns="seed").to_dict("index"),
                  timed_fit_seconds=sum(r["seconds"] for r in fit_records
                      if not r.get("timing_includes_pause_for_full_width_run")),
                  timed_fits=sum(not r.get("timing_includes_pause_for_full_width_run", False)
                      for r in fit_records),
                  timing_note="One fit was paused for the full-width benchmark; exclude its duration from timing totals. Predictions and metrics remain usable.",
                  fits=len(fit_records),
                  inference="Exploratory paired guide-level bootstrap and sign-flip test, conditional on these folds and seeds; overlapping training sets are not independent. No independent-dataset confirmation.")
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="pilot_results")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--no-threshold-test", action="store_true")
    args = parser.parse_args()
    main(args.folder, args.variants, not args.no_threshold_test)
