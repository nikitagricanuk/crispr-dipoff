"""MPS inference for the released checkpoint or an experiment checkpoint."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from model import RNN_Model_Generic, encode, get_device, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="CSV containing sgRNA and targetDNA columns")
    parser.add_argument("output")
    parser.add_argument("--weights", default=str(Path(__file__).resolve().parent /
                                               "Trained Models/best_lstm_model.pth"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        config = checkpoint["config"]
        weights = checkpoint["state_dict"]
        threshold = checkpoint["threshold"]
    else:
        config = dict(emb_size=4, hidden_size=512, summary="last")
        weights, threshold = checkpoint, .5
    if args.threshold is not None:
        threshold = args.threshold
    device = get_device(args.device)
    model = RNN_Model_Generic(**config).to(device)
    model.load_state_dict(weights)
    x = encode(data.sgRNA.tolist(), data.targetDNA.tolist(), ordered=config["emb_size"] == 8,
               mismatch=config["emb_size"] == 5)
    data["probabilities"] = predict(model, torch.from_numpy(x).to(device))
    data["predictions"] = (data.probabilities >= threshold).astype(int)
    data.to_csv(args.output, index=False)
    print(f"Saved {len(data)} predictions using {device}")


if __name__ == "__main__":
    main()
