"""Full-width check of a validation-selection procedure, with held-out outer guides."""
import json
import time
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score, f1_score
from experiment import train_fit, threshold_f1
from model import encode, predict


VARIANTS = ["baseline", "final_state", "ordered_encoding", "mismatch_feature", "attention", "focal_loss"]


def main():
    source, output = Path("pilot_results"), Path("full_width_results")
    output.mkdir(exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    seeds = config["seeds"]
    config.update(hidden_size=512, epochs=12, seeds=[12345], output=str(output))
    (output / "config.json").write_text(json.dumps(config, indent=2))
    data = pd.read_csv(source / "clean_data.csv")
    folds = pd.read_csv(source / "folds.csv")
    folds.to_csv(output / "folds.csv", index=False)
    y = data.label.to_numpy(dtype=np.int64, copy=True)
    groups, fold_id = data["Target sgRNA"].values, folds.fold.to_numpy()
    torch.set_num_threads(6)
    plan = {}
    # Select separately inside each outer fold; never rank variants on test scores.
    for fold in range(5):
        scores = {}
        for variant in VARIANTS:
            histories = [json.loads((source / f"{variant}_seed{seed}_fold{fold}.json").read_text())
                         for seed in seeds]
            scores[variant] = float(np.mean([max(h["validation_ap"]) for h in histories]))
        winner = max(scores, key=scores.get)
        plan[str(fold)] = dict(winner=winner, compact_validation_scores=scores)
    plan_path = output / "selection_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Validation choices changed; use a fresh full_width_results directory")
    (output / "selection_plan.json").write_text(json.dumps(plan, indent=2))
    print("Frozen fold-specific validation choices:", {k: v["winner"] for k, v in plan.items()}, flush=True)
    args = Namespace(**config)
    for fold in range(5):
        winner = plan[str(fold)]["winner"]
        test = np.flatnonzero(fold_id == fold)
        val = np.flatnonzero(fold_id == (fold + 1) % 5)
        train = np.flatnonzero((fold_id != fold) & (fold_id != (fold + 1) % 5))
        assert not set(groups[test]) & (set(groups[train]) | set(groups[val]))
        for label, variant in [("baseline", "baseline"), ("selected", winner)]:
            name = f"{label}_seed12345_fold{fold}"
            if (output / (name + ".json")).exists():
                continue
            if label == "selected" and variant == "baseline":
                import shutil
                for suffix in [".csv", ".pth"]:
                    shutil.copyfile(output / (f"baseline_seed12345_fold{fold}" + suffix),
                                    output / (name + suffix))
                stats = json.loads((output / f"baseline_seed12345_fold{fold}.json").read_text())
                stats.update(variant="selected", selected_variant="baseline", seconds=0., reused_baseline=True)
                (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
                continue
            features = encode(data["Target sgRNA"].tolist(), data["Off Target sgRNA"].tolist(),
                              ordered=variant == "ordered_encoding", mismatch=variant == "mismatch_feature")
            x = torch.from_numpy(features).to("mps")
            summary = "final" if variant == "final_state" else "attention" if variant == "attention" else "last"
            args.loss = "focal" if variant == "focal_loss" else "cross_entropy"
            start = time.perf_counter()
            model, epoch, history = train_fit(x, y, train, val, args, summary, 12345)
            threshold = threshold_f1(y[val], predict(model, x[val]))
            p = predict(model, x[test])
            pd.DataFrame({"row": test, "guide": groups[test], "label": y[test],
                "probability": p, "pred_default": p >= .5, "pred_tuned": p >= threshold}).to_csv(
                    output / (name + ".csv"), index=False)
            precision, recall, _ = precision_recall_curve(y[test], p)
            stats = dict(variant=label, selected_variant=variant, seed=12345, fold=fold,
                best_epoch=epoch, validation_ap=history, threshold=threshold,
                test_ap=float(average_precision_score(y[test], p)), test_pr_auc=float(auc(recall, precision)),
                test_roc_auc=float(roc_auc_score(y[test], p)),
                test_f1_default=float(f1_score(y[test], p >= .5)),
                test_f1_tuned=float(f1_score(y[test], p >= threshold)), seconds=time.perf_counter() - start,
                train_rows=len(train), validation_rows=len(val), test_rows=len(test))
            torch.save(dict(state_dict=model.state_dict(), config=dict(emb_size=x.shape[-1],
                hidden_size=512, summary=summary), threshold=threshold), output / (name + ".pth"))
            (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
            print(name, variant, "AP", round(stats["test_ap"], 4), "best epoch", epoch,
                  "seconds", round(stats["seconds"], 1), flush=True)
            del model, x


if __name__ == "__main__":
    main()
