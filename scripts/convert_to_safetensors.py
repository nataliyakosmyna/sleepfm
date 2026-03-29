#!/usr/bin/env python3
"""Convert a SleepFM PyTorch checkpoint (.pt) to safetensors format.

NOTE: The pretrained SleepFM weights are licensed under CC BY-NC 4.0
(Creative Commons Attribution-NonCommercial 4.0 International).
Copyright (c) 2025 Rahul Thapa. Non-commercial use only.
See: https://creativecommons.org/licenses/by-nc/4.0/

Usage:
    python3 scripts/convert_to_safetensors.py \
        --input sleepfm/checkpoints/model_base/best.pt \
        --output data/model_base.safetensors

The script:
1. Loads the PyTorch checkpoint
2. Strips the `module.` prefix (from DataParallel)
3. Skips non-tensor entries (like num_batches_tracked)
4. Saves as safetensors with f32 tensors
"""

import argparse
import torch
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description="Convert SleepFM .pt to .safetensors")
    parser.add_argument("--input", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--output", required=True, help="Path to output .safetensors")
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")

    # Strip `module.` prefix and convert to f32
    tensors = {}
    for key, value in state_dict.items():
        clean_key = key.replace("module.", "", 1)
        if isinstance(value, torch.Tensor):
            tensors[clean_key] = value.float()
        else:
            print(f"  Skipping non-tensor: {clean_key} ({type(value).__name__})")

    print(f"Saving {len(tensors)} tensors to {args.output}...")
    save_file(tensors, args.output)
    print("Done!")

    # Print summary
    total_params = sum(v.numel() for v in tensors.values())
    total_bytes = sum(v.numel() * 4 for v in tensors.values())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Total size: {total_bytes / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
