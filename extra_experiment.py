"""Three independently implemented ideas from the additional notebooks."""
import json
import time
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score, f1_score
from experiment import train_fit, threshold_f1
from model import encode, get_device, predict


def main():
    output = Path("pilot_results")
    config = json.loads((output / "config.json").read_text())
    args = Namespace(**config)
    plan = dict(variants=["mismatch_feature", "attention", "focal_loss"],
                changes="One at a time; same folds, seeds, epochs, sampling, optimizer and learning rate",
                focal_gamma=2, attention="single linear score and softmax over sequence positions",
                note="Added after reviewing the extra notebooks; results are exploratory, not fresh confirmatory tests.")
    (output / "extra_plan.json").write_text(json.dumps(plan, indent=2))
    data = pd.read_csv(output / "clean_data.csv")
    fold_id = pd.read_csv(output / "folds.csv").fold.to_numpy()
    y = data.label.to_numpy(dtype=np.int64, copy=True)
    groups = data["Target sgRNA"].values
    torch.set_num_threads(6)
    device = get_device("mps")
    start = time.perf_counter()
    for variant in plan["variants"]:
        args.loss = "focal" if variant == "focal_loss" else "cross_entropy"
        summary = "attention" if variant == "attention" else "last"
        features = encode(data["Target sgRNA"].tolist(), data["Off Target sgRNA"].tolist(),
                          mismatch=variant == "mismatch_feature")
        x = torch.from_numpy(features).to(device)
        for seed in args.seeds:
            for fold in range(5):
                name = f"{variant}_seed{seed}_fold{fold}"
                if (output / (name + ".json")).exists():
                    continue
                test = np.flatnonzero(fold_id == fold)
                val = np.flatnonzero(fold_id == (fold + 1) % 5)
                train = np.flatnonzero((fold_id != fold) & (fold_id != (fold + 1) % 5))
                assert not set(groups[train]) & set(groups[test])
                assert not set(groups[val]) & set(groups[test])
                assert not set(groups[train]) & set(groups[val])
                fit_start = time.perf_counter()
                model, epoch, history = train_fit(x, y, train, val, args, summary, seed)
                threshold = threshold_f1(y[val], predict(model, x[val]))
                p = predict(model, x[test])
                pd.DataFrame({"row": test, "guide": groups[test], "label": y[test],
                    "probability": p, "pred_default": p >= .5, "pred_tuned": p >= threshold}).to_csv(
                        output / (name + ".csv"), index=False)
                precision, recall, _ = precision_recall_curve(y[test], p)
                stats = dict(variant=variant, seed=seed, fold=fold, best_epoch=epoch,
                    validation_ap=history, threshold=threshold,
                    test_ap=float(average_precision_score(y[test], p)),
                    test_pr_auc=float(auc(recall, precision)),
                    test_roc_auc=float(roc_auc_score(y[test], p)),
                    test_f1_default=float(f1_score(y[test], p >= .5)),
                    test_f1_tuned=float(f1_score(y[test], p >= threshold)),
                    seconds=time.perf_counter() - fit_start,
                    train_rows=len(train), validation_rows=len(val), test_rows=len(test),
                    loss=args.loss, added_after_initial_pilot=True)
                torch.save(dict(state_dict=model.state_dict(), config=dict(emb_size=x.shape[-1],
                    hidden_size=args.hidden_size, summary=summary), threshold=threshold),
                    output / (name + ".pth"))
                (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
                print(name, "AP", round(stats["test_ap"], 4), "epoch", epoch,
                    "seconds", round(stats["seconds"], 1), "elapsed",
                    round(time.perf_counter() - start, 1), flush=True)
                del model


if __name__ == "__main__":
    main()
