"""Guide-held-out ablations. Run from this directory; completed fits are reused."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             auc, roc_auc_score, f1_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from model import RNN_Model_Generic, encode, get_device, predict


def load_data(path, output):
    raw = pd.read_csv(path)
    pair = ["Target sgRNA", "Off Target sgRNA"]
    conflicts = raw.groupby(pair).label.nunique()
    bad = conflicts[conflicts > 1].index
    clean = raw[~pd.MultiIndex.from_frame(raw[pair]).isin(bad)].drop_duplicates(pair)
    clean = clean.sort_values(pair).reset_index(drop=True)
    clean.to_csv(output / "clean_data.csv", index=False)
    # Quantify leakage in the repository's random 80/20 row split.
    tr, te = train_test_split(np.arange(len(raw)), test_size=.2,
                             stratify=raw.label, random_state=5)
    train_pairs = set(map(tuple, raw.iloc[tr][pair].values))
    overlap = np.array([tuple(x) in train_pairs for x in raw.iloc[te][pair].values])
    audit = dict(raw_rows=len(raw), unique_pairs=len(conflicts),
                 duplicate_extra_rows=len(raw) - len(conflicts),
                 conflicting_pairs=len(bad), excluded_conflicting_rows=int(
                     pd.MultiIndex.from_frame(raw[pair]).isin(bad).sum()),
                 clean_rows=len(clean), clean_positives=int(clean.label.sum()),
                 guides=int(clean[pair[0]].nunique()),
                 random_split_test_rows=len(te), random_split_overlap=int(overlap.sum()),
                 random_split_overlap_fraction=float(overlap.mean()),
                 random_split_positive_overlap=int(overlap[raw.iloc[te].label.values == 1].sum()),
                 raw_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    (output / "audit.json").write_text(json.dumps(audit, indent=2))
    return clean


def threshold_f1(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def train_fit(x, y, train, val, args, summary, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RNN_Model_Generic(x.shape[-1], args.hidden_size, summary).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    positive, negative = train[y[train] == 1], train[y[train] == 0]
    labels = torch.as_tensor(y, dtype=torch.long, device=x.device)
    best_score, best_state, best_epoch = -1., None, 0
    history = []
    half = args.batch_size // 2
    for epoch in range(args.epochs):
        model.train()
        negatives = rng.permutation(negative)
        for start in range(0, len(negatives), half):
            neg = negatives[start:start + half]
            # Balanced bootstrap like the paper, without rebuilding a loader each step.
            pos = rng.choice(positive, size=min(half, len(positive)), replace=False)
            idx = torch.as_tensor(np.concatenate((pos, neg)), device=x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            if getattr(args, "loss", "cross_entropy") == "focal":
                loss = torch.nn.functional.cross_entropy(logits, labels[idx], reduction="none")
                loss = (1 - torch.exp(-loss)).square() * loss
                loss = loss.mean()
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels[idx])
            loss.backward()
            optimizer.step()
        probabilities = predict(model, x[val])
        score = average_precision_score(y[val], probabilities)
        history.append(float(score))
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_epoch, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="RNN Experiments/Data/Sequence/all_off_target.csv")
    parser.add_argument("--output", default="pilot_results")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--seeds", type=int, nargs="+", default=[12345, 23456, 34567])
    args = parser.parse_args()
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("batch size must be positive and even")
    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(6)
    device = get_device(args.device)
    config = dict(vars(args), torch=torch.__version__, numpy=np.__version__,
                  platform=platform.platform(), device=str(device))
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Use a new output folder for a different experiment configuration")
    config_path.write_text(json.dumps(config, indent=2))
    data = load_data(args.data, output)
    y = data.label.to_numpy(dtype=np.int64, copy=True)
    groups = data["Target sgRNA"].values
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261205)
    fold_id = np.empty(len(y), dtype=np.int64)
    for fold, (_, idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        fold_id[idx] = fold
    pd.DataFrame({"row": np.arange(len(y)), "fold": fold_id, "guide": groups,
                  "label": y}).to_csv(output / "folds.csv", index=False)
    start = time.perf_counter()
    # Each representation/summary change is compared separately with baseline.
    for variant in ["baseline", "final_state", "ordered_encoding"]:
        features = encode(data["Target sgRNA"].tolist(), data["Off Target sgRNA"].tolist(),
                          ordered=variant == "ordered_encoding")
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
                assert not set(groups[train]) & set(groups[val])
                assert not set(groups[val]) & set(groups[test])
                for idx in [train, val, test]:
                    assert len(np.unique(y[idx])) == 2
                fit_start = time.perf_counter()
                model, epoch, history = train_fit(x, y, train, val, args,
                    "final" if variant == "final_state" else "last", seed)
                pval = predict(model, x[val])
                threshold = threshold_f1(y[val], pval)
                p = predict(model, x[test])
                pd.DataFrame({"row": test, "guide": groups[test], "label": y[test],
                              "probability": p, "pred_default": p >= .5,
                              "pred_tuned": p >= threshold}).to_csv(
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
                             train_rows=len(train), validation_rows=len(val), test_rows=len(test))
                torch.save(dict(state_dict=model.state_dict(), config=dict(
                    emb_size=x.shape[-1], hidden_size=args.hidden_size,
                    summary="final" if variant == "final_state" else "last"),
                    threshold=threshold), output / (name + ".pth"))
                (output / (name + ".json")).write_text(json.dumps(stats, indent=2))
                print(name, "AP", round(stats["test_ap"], 4), "epoch", epoch,
                      "seconds", round(stats["seconds"], 1), "elapsed",
                      round(time.perf_counter() - start, 1), flush=True)
                del model


if __name__ == "__main__":
    main()
