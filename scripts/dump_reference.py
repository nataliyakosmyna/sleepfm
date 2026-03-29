#!/usr/bin/env python3
"""Dump reference outputs from PyTorch SleepFM model for Rust validation.

Usage:
    python3 scripts/dump_reference.py \
        --checkpoint path/to/best.pt \
        --output data/reference_outputs.json

Generates deterministic random input and runs through the model,
saving input tensors (as lists) and output tensors for cross-validation with Rust.
"""

import argparse
import json
import sys
import os

import torch
import numpy as np

# Add sleepfm to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../sleepfm-clinical/sleepfm"))
from models.models import SetTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="data/reference_outputs.json")
    args = parser.parse_args()

    # Default config
    embed_dim = 128
    num_heads = 8
    num_layers = 6
    pooling_head = 8
    patch_size = 640
    dropout = 0.0  # inference mode

    # Load model
    model = SetTransformer(
        in_channels=1,
        patch_size=patch_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        pooling_head=pooling_head,
        dropout=dropout,
        max_seq_length=128,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Strip module. prefix
    clean_sd = {}
    for k, v in state_dict.items():
        clean_sd[k.replace("module.", "", 1)] = v
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    # Generate deterministic inputs — use manual_seed once before all
    torch.manual_seed(42)
    np.random.seed(42)

    results = {}

    for n_channels, name in [(10, "BAS"), (7, "RESP"), (2, "EKG"), (4, "EMG")]:
        # 5 min @ 128 Hz = 38400 samples
        x = torch.randn(1, n_channels, 38400)
        mask = torch.zeros(1, n_channels, dtype=torch.bool)

        with torch.no_grad():
            pooled, embeddings = model(x, mask)

        results[name] = {
            "n_channels": n_channels,
            "input_flat": x.flatten().tolist(),
            "pooled": pooled.squeeze().tolist(),
            "embeddings_first_patch": embeddings[0, 0, :].tolist(),
        }
        print(f"{name}: pooled first 5 = {pooled[0, :5].tolist()}")

    with open(args.output, "w") as f:
        json.dump(results, f)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
