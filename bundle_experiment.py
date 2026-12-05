"""Matched five-fold, three-seed test of the complete bundle versus a 512-unit baseline."""
import json
import shutil
import time
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, precision_recall_curve, auc,
                             roc_auc_score, f1_score, precision_score, recall_score, accuracy_score)
from bundle import AttentionFocalBundle, bundle_features, focal_loss, predict_scores
from model import encode
from experiment import train_fit, threshold_f1


def train_bundle(x, y, train, val, seed, epochs=12):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AttentionFocalBundle().to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, min_lr=.00001)
    labels = torch.as_tensor(y, dtype=torch.float32, device=x.device)
    positive, negative = train[y[train] == 1], train[y[train] == 0]
    best_ap, best_epoch, best_state = -1., 0, None
    history, learning_rates, losses = [], [], []
    sampled_positive = sampled_negative = 0
    for epoch in range(epochs):
        model.train()
        learning_rates.append(optimizer.param_groups[0]["lr"])
        loss_sum = torch.zeros((), device=x.device)
        steps = 0
        # Exactly the baseline's batch sizes and number of updates, including its tail batch.
        for start in range(0, len(negative), 128):
            size = min(128, len(negative) - start) + min(128, len(positive))
            n_positive = max(1, round(size / 6))  # target five negatives per positive
            n_negative = size - n_positive
            pos = rng.choice(positive, n_positive, replace=False)
            neg = rng.choice(negative, n_negative, replace=False)
            idx = torch.as_tensor(np.concatenate((pos, neg)), device=x.device)
            optimizer.zero_grad(set_to_none=True)
            loss = focal_loss(model(x[idx]), labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += loss.detach()
            sampled_positive += n_positive
            sampled_negative += n_negative
            steps += 1
        p = predict_scores(model, x[val])
        score = float(average_precision_score(y[val], p))
        history.append(score)
        losses.append(float((loss_sum / steps).cpu()))
        scheduler.step(score)
        if score > best_ap:
            best_ap, best_epoch = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    details = dict(learning_rates=learning_rates, training_loss=losses,
                   sampled_positive=sampled_positive, sampled_negative=sampled_negative)
    return model, best_epoch, history, details


def main():
    root = Path(__file__).resolve().parent
    output = root / "bundle_results"
    output.mkdir(exist_ok=True)
    config = dict(epochs=12, batch_size=256, seeds=[12345, 23456, 34567], folds=5,
        device="mps", torch=str(torch.__version__), baseline_hidden_size=512,
        baseline=dict(optimizer="Adam", lr=.0001, ratio=1, loss="cross_entropy"),
        bundle=dict(cnn_channels=32, lstm_hidden_size=64, dropout=.2, optimizer="AdamW",
            lr=.001, weight_decay=.0001, target_negative_ratio=5, focal_gamma=2, focal_alpha=.75,
            gradient_clip=5, scheduler="ReduceLROnPlateau on validation AP, factor .5, patience 3"),
        matching="Same cleaned rows, outer/validation folds, seeds, epochs, updates and batch sizes; class ratio is part of the bundle intervention.",
        selection="Both use maximum pooled validation AP; thresholds maximize pooled validation F1.",
        differences_from_archive="No tiny 1024-row epochs or early stopping; common 12-epoch exposure and AP checkpoint/scheduler objective replace the archived F1-driven loop. Independent reimplementation, not an exact rerun of its archived split.")
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Configuration differs: use a new bundle_results directory")
    config_path.write_text(json.dumps(config, indent=2))
    data = pd.read_csv(root / "pilot_results/clean_data.csv")
    folds = pd.read_csv(root / "pilot_results/folds.csv")
    folds.to_csv(output / "folds.csv", index=False)
    y = data.label.to_numpy(dtype=np.int64, copy=True)
    groups, fold_id = data["Target sgRNA"].values, folds.fold.to_numpy()
    torch.set_num_threads(6)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required; no CPU fallback for training")
    x = torch.from_numpy(encode(data["Target sgRNA"].tolist(), data["Off Target sgRNA"].tolist())).to("mps")
    xb = torch.from_numpy(bundle_features(data["Target sgRNA"].tolist(), data["Off Target sgRNA"].tolist())).to("mps")
    args = Namespace(hidden_size=512, epochs=12, batch_size=256, lr=.0001)
    start = time.perf_counter()
    for seed in config["seeds"]:
        for fold in range(5):
            test = np.flatnonzero(fold_id == fold)
            val = np.flatnonzero(fold_id == (fold + 1) % 5)
            train = np.flatnonzero((fold_id != fold) & (fold_id != (fold + 1) % 5))
            assert not set(groups[test]) & (set(groups[train]) | set(groups[val]))
            assert not set(groups[train]) & set(groups[val])
            n_negative, n_positive = int((y[train] == 0).sum()), int((y[train] == 1).sum())
            steps = (n_negative + 127) // 128
            examples = n_negative + steps * min(128, n_positive)
            for variant in ["baseline", "bundle"]:
                name = f"{variant}_seed{seed}_fold{fold}"
                if (output / (name + ".json")).exists():
                    continue
                # Existing full-width baseline is identical for the first seed: reuse it honestly.
                old = root / "full_width_results" / (name + ".json")
                if variant == "baseline" and old.exists():
                    old_config = json.loads((root / "full_width_results/config.json").read_text())
                    assert all(old_config[k] == v for k, v in dict(hidden_size=512, epochs=12, batch_size=256, lr=.0001).items())
                    for suffix in [".csv", ".pth"]:
                        shutil.copy2(old.with_suffix(suffix), output / (name + suffix))
                    stats = json.loads(old.read_text())
                    stats.update(reused_from=str(old.relative_to(root)), original_seconds=stats["seconds"],
                        seconds=0., updates_per_epoch=steps, examples_per_epoch=examples,
                        examples_total=examples * 12)
                    (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
                    print(name, "reused identical full-width baseline", flush=True)
                    continue
                fit_start = time.perf_counter()
                if variant == "bundle":
                    model, epoch, history, details = train_bundle(xb, y, train, val, seed)
                    features = xb
                else:
                    model, epoch, history = train_fit(x, y, train, val, args, "last", seed)
                    features, details = x, {}
                pval = predict_scores(model, features[val])
                threshold = threshold_f1(y[val], pval)
                p = predict_scores(model, features[test])
                pd.DataFrame(dict(row=test, guide=groups[test], label=y[test], probability=p,
                    pred_default=p >= .5, pred_tuned=p >= threshold)).to_csv(output / (name + ".csv"), index=False)
                precision, recall, _ = precision_recall_curve(y[test], p)
                stats = dict(variant=variant, seed=seed, fold=fold, best_epoch=epoch,
                    validation_ap=history, threshold=threshold, test_ap=float(average_precision_score(y[test], p)),
                    test_pr_auc=float(auc(recall, precision)), test_roc_auc=float(roc_auc_score(y[test], p)),
                    test_f1_default=float(f1_score(y[test], p >= .5)), test_f1_tuned=float(f1_score(y[test], p >= threshold)),
                    test_precision=float(precision_score(y[test], p >= threshold, zero_division=0)),
                    test_recall=float(recall_score(y[test], p >= threshold, zero_division=0)),
                    test_accuracy=float(accuracy_score(y[test], p >= threshold)),
                    seconds=time.perf_counter() - fit_start, train_rows=len(train), validation_rows=len(val),
                    test_rows=len(test), updates_per_epoch=steps, examples_per_epoch=examples,
                    examples_total=examples * 12, **details)
                if variant == "bundle":
                    assert details["sampled_positive"] + details["sampled_negative"] == stats["examples_total"]
                torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    architecture=variant, threshold=threshold, config=config), output / (name + ".pth"))
                (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
                print(name, "AP", round(stats["test_ap"], 4), "epoch", epoch,
                      "seconds", round(stats["seconds"], 1), "elapsed", round(time.perf_counter() - start, 1), flush=True)
                del model


if __name__ == "__main__":
    main()
