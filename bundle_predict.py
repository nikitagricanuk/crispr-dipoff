"""MPS inference for checkpoints from the matched bundle study."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from bundle import AttentionFocalBundle, bundle_features, predict_scores
from model import RNN_Model_Generic, encode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    is_bundle = checkpoint.get("architecture") == "bundle"
    model = AttentionFocalBundle() if is_bundle else RNN_Model_Generic(hidden_size=512)
    model.load_state_dict(checkpoint["state_dict"])
    model.to("mps")
    data = pd.read_csv(args.input)
    encoder = bundle_features if is_bundle else encode
    x = torch.from_numpy(encoder(data.sgRNA.tolist(), data.targetDNA.tolist())).to("mps")
    data["probabilities"] = predict_scores(model, x)
    data["predictions"] = (data.probabilities >= checkpoint["threshold"]).astype(int)
    data.to_csv(args.output, index=False)
    print(f"Saved {len(data)} predictions with {'bundle' if is_bundle else 'baseline'} on MPS")


if __name__ == "__main__":
    main()
