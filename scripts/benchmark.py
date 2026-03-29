#!/usr/bin/env python3
"""Benchmark PyTorch SleepFM inference for comparison with Rust."""

import time
import sys
import os
import json
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../sleepfm-clinical/sleepfm"))
from models.models import SetTransformer


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/Users/Shared/sleepfm-clinical/sleepfm/checkpoints/model_base/best.pt"
    output_path = "data/benchmark_pytorch.json"

    model = SetTransformer(
        in_channels=1, patch_size=640, embed_dim=128,
        num_heads=8, num_layers=6, pooling_head=8,
        dropout=0.0, max_seq_length=128,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = checkpoint.get("state_dict", checkpoint)
    clean_sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    warmup = 3
    runs = 10
    results = {}

    for n_channels, name in [(2, "EKG"), (4, "EMG"), (7, "RESP"), (10, "BAS")]:
        torch.manual_seed(42)
        x = torch.randn(1, n_channels, 38400)
        mask = torch.zeros(1, n_channels, dtype=torch.bool)

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                model(x, mask)

        # Timed runs
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                model(x, mask)
            times.append((time.perf_counter() - t0) * 1000)

        avg = np.mean(times)
        std = np.std(times)
        results[name] = {"n_channels": n_channels, "mean_ms": avg, "std_ms": std, "times_ms": times}
        print(f"{name:>4} ({n_channels:>2}ch): {avg:.1f} ± {std:.1f} ms")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
