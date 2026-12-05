"""One full-width, 50-epoch MPS run. This is a capacity/timing check, not an ablation."""
import json
import time
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, auc
from experiment import train_fit, threshold_f1
from model import encode, predict


def main():
    torch.set_num_threads(6)
    root = Path("full_width_check")
    root.mkdir(exist_ok=True)
    data = pd.read_csv("pilot_results/clean_data.csv")
    fold = pd.read_csv("pilot_results/folds.csv").fold.values
    y = data.label.to_numpy(dtype=np.int64, copy=True)
    x = torch.from_numpy(encode(data["Target sgRNA"].tolist(),
                               data["Off Target sgRNA"].tolist())).to("mps")
    train = np.flatnonzero((fold != 0) & (fold != 1))
    val, test = np.flatnonzero(fold == 1), np.flatnonzero(fold == 0)
    args = Namespace(hidden_size=512, lr=.0001, batch_size=256, epochs=50)
    start = time.perf_counter()
    model, epoch, history = train_fit(x, y, train, val, args, "last", 12345)
    p, pval = predict(model, x[test]), predict(model, x[val])
    threshold = threshold_f1(y[val], pval)
    precision, recall, _ = precision_recall_curve(y[test], p)
    result = dict(hidden_size=512, epochs=50, batch_size=256, lr=.0001, seed=12345,
        test_fold=0, validation_fold=1, train_rows=len(train), validation_rows=len(val),
        test_rows=len(test), best_epoch=epoch, validation_ap=history,
        test_ap=float(average_precision_score(y[test], p)), test_pr_auc=float(auc(recall, precision)),
        test_f1=float(f1_score(y[test], p >= .5)),
        test_f1_tuned=float(f1_score(y[test], p >= threshold)), threshold=threshold,
        seconds=time.perf_counter() - start, device="mps", torch=torch.__version__)
    pd.DataFrame({"row": test, "label": y[test], "probability": p}).to_csv(
        root / "predictions.csv", index=False)
    torch.save(dict(state_dict=model.state_dict(), config=dict(emb_size=4, hidden_size=512,
        summary="last"), threshold=threshold), root / "baseline.pth")
    (root / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
