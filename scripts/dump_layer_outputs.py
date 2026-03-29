#!/usr/bin/env python3
"""Dump per-layer intermediate outputs for debugging parity with Rust.

Runs a small input (2 channels, 1 patch = 640 samples) through the model
and saves every intermediate tensor.
"""

import json
import sys
import os
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../sleepfm-clinical/sleepfm"))
from models.models import SetTransformer, Tokenizer, AttentionPooling, PositionalEncoding
from einops import rearrange


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/Users/Shared/sleepfm-clinical/sleepfm/checkpoints/model_base/best.pt"
    output_path = "data/layer_outputs.json"

    embed_dim = 128
    num_heads = 8
    num_layers = 6
    pooling_head = 8
    patch_size = 640

    model = SetTransformer(
        in_channels=1, patch_size=patch_size, embed_dim=embed_dim,
        num_heads=num_heads, num_layers=num_layers, pooling_head=pooling_head,
        dropout=0.0, max_seq_length=128,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = checkpoint.get("state_dict", checkpoint)
    clean_sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    # Small deterministic input: 2 channels, 1 patch (640 samples)
    torch.manual_seed(123)
    n_channels = 2
    n_samples = 640  # 1 patch
    x = torch.randn(1, n_channels, n_samples)
    mask = torch.zeros(1, n_channels, dtype=torch.bool)

    results = {
        "input": x.flatten().tolist(),
        "n_channels": n_channels,
        "n_samples": n_samples,
    }

    with torch.no_grad():
        # Step 1: Tokenizer
        tokens = model.patch_embedding(x)
        results["after_tokenizer"] = tokens.flatten().tolist()
        results["after_tokenizer_shape"] = list(tokens.shape)
        B, C, S, E = tokens.shape

        # Step 2: Rearrange for spatial pooling
        tokens_re = rearrange(tokens, 'b c s e -> (b s) c e')
        mask_expanded = mask.unsqueeze(1).expand(-1, S, -1)
        mask_expanded = rearrange(mask_expanded, 'b t c -> (b t) c')
        mask_expanded = mask_expanded.to(dtype=torch.bool)

        # Step 3: Spatial pooling
        spatial = model.spatial_pooling(tokens_re, mask_expanded)
        spatial = spatial.view(B, S, E)
        results["after_spatial_pooling"] = spatial.flatten().tolist()
        results["after_spatial_pooling_shape"] = list(spatial.shape)

        # Step 4: Positional encoding + layer norm
        spatial_pe = model.positional_encoding(spatial)
        spatial_ln = model.layer_norm(spatial_pe)
        results["after_pos_enc_ln"] = spatial_ln.flatten().tolist()
        results["after_pos_enc_ln_shape"] = list(spatial_ln.shape)

        # Step 5: Transformer encoder
        te_out = model.transformer_encoder(spatial_ln)
        results["after_transformer_encoder"] = te_out.flatten().tolist()
        results["after_transformer_encoder_shape"] = list(te_out.shape)

        # Step 6: Temporal pooling
        pooled = model.temporal_pooling(te_out)
        results["pooled"] = pooled.flatten().tolist()
        results["pooled_shape"] = list(pooled.shape)

        # Also run the full forward for sanity check
        pooled_full, emb = model(x, mask)
        results["pooled_full"] = pooled_full.flatten().tolist()

    with open(output_path, "w") as f:
        json.dump(results, f)
    print(f"Saved to {output_path}")
    print(f"Tokenizer output shape: {results['after_tokenizer_shape']}")
    print(f"Spatial pooling output shape: {results['after_spatial_pooling_shape']}")
    print(f"After pos_enc+ln shape: {results['after_pos_enc_ln_shape']}")
    print(f"Transformer encoder output shape: {results['after_transformer_encoder_shape']}")
    print(f"Pooled shape: {results['pooled_shape']}")
    print(f"Pooled first 5: {results['pooled'][:5]}")
    print(f"Full forward first 5: {results['pooled_full'][:5]}")
    assert results['pooled'] == results['pooled_full'], "Mismatch between manual and full forward!"
    print("Manual vs full forward: MATCH")


if __name__ == "__main__":
    main()
