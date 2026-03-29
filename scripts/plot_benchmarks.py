#!/usr/bin/env python3
"""Generate benchmark charts from JSON results."""

import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    os.makedirs("figures", exist_ok=True)

    rust = load("data/benchmark_rust.json")
    rust_accel = load("data/benchmark_rust_accelerate.json")
    pytorch = load("data/benchmark_pytorch.json")
    has_metal = os.path.exists("data/benchmark_rust_metal.json")
    if has_metal:
        metal = load("data/benchmark_rust_metal.json")

    modalities = ["EKG", "EMG", "RESP", "BAS"]
    channels = [rust[m]["n_channels"] for m in modalities]
    labels = [f"{m}\n({c}ch)" for m, c in zip(modalities, channels)]

    rust_means = [rust[m]["mean_ms"] for m in modalities]
    rust_stds = [rust[m]["std_ms"] for m in modalities]
    accel_means = [rust_accel[m]["mean_ms"] for m in modalities]
    accel_stds = [rust_accel[m]["std_ms"] for m in modalities]
    pytorch_means = [pytorch[m]["mean_ms"] for m in modalities]
    pytorch_stds = [pytorch[m]["std_ms"] for m in modalities]
    if has_metal:
        metal_means = [metal[m]["mean_ms"] for m in modalities]
        metal_stds = [metal[m]["std_ms"] for m in modalities]

    n_backends = 4 if has_metal else 3

    # ── Figure 1: Bar chart comparison ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(modalities))
    width = 0.8 / n_backends

    bars = []
    offset = -(n_backends - 1) / 2 * width
    bars.append(ax.bar(x + offset, pytorch_means, width, yerr=pytorch_stds,
                       label='PyTorch (CPU)', color='#4285F4', capsize=4, alpha=0.9))
    offset += width
    bars.append(ax.bar(x + offset, accel_means, width, yerr=accel_stds,
                       label='Rust + Accelerate', color='#EA4335', capsize=4, alpha=0.9))
    offset += width
    bars.append(ax.bar(x + offset, rust_means, width, yerr=rust_stds,
                       label='Rust (NdArray)', color='#FBBC04', capsize=4, alpha=0.9))
    if has_metal:
        offset += width
        bars.append(ax.bar(x + offset, metal_means, width, yerr=metal_stds,
                           label='Rust + Metal GPU', color='#34A853', capsize=4, alpha=0.9))

    ax.set_xlabel('Modality', fontsize=13)
    ax.set_ylabel('Inference time (ms)', fontsize=13)
    ax.set_title('SleepFM Inference: Rust vs PyTorch\n(1 batch, 5 min @ 128 Hz)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    for bar_group in bars:
        for bar in bar_group:
            h = bar.get_height()
            ax.annotate(f'{h:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('figures/benchmark_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved figures/benchmark_comparison.png")

    # ── Figure 2: Scaling with channels ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(channels, pytorch_means, yerr=pytorch_stds, marker='o', linewidth=2,
                capsize=4, label='PyTorch (CPU)', color='#4285F4', markersize=8)
    ax.errorbar(channels, accel_means, yerr=accel_stds, marker='s', linewidth=2,
                capsize=4, label='Rust + Accelerate', color='#EA4335', markersize=8)
    ax.errorbar(channels, rust_means, yerr=rust_stds, marker='^', linewidth=2,
                capsize=4, label='Rust (NdArray)', color='#FBBC04', markersize=8)
    if has_metal:
        ax.errorbar(channels, metal_means, yerr=metal_stds, marker='D', linewidth=2,
                    capsize=4, label='Rust + Metal GPU', color='#34A853', markersize=8)

    ax.set_xlabel('Number of channels', fontsize=13)
    ax.set_ylabel('Inference time (ms)', fontsize=13)
    ax.set_title('Inference Time vs Channel Count\n(1 batch, 5 min @ 128 Hz)', fontsize=14)
    ax.set_xticks(channels)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/scaling_channels.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved figures/scaling_channels.png")

    # ── Figure 3: Parity visualization ────────────────────────────────────────
    ref_path = "data/reference_outputs.json"
    if os.path.exists(ref_path):
        ref = load(ref_path)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        for ax, (name, color) in zip(axes.flat, [
            ("BAS", "#4285F4"), ("RESP", "#EA4335"),
            ("EKG", "#FBBC04"), ("EMG", "#34A853")
        ]):
            pooled = ref[name]["pooled"]
            ax.bar(range(len(pooled)), pooled, color=color, alpha=0.7, width=1.0)
            ax.set_title(f'{name} ({ref[name]["n_channels"]}ch)', fontsize=12)
            ax.set_xlabel('Embedding dimension', fontsize=10)
            ax.set_ylabel('Value', fontsize=10)
            ax.set_xlim(-1, 128)
            ax.grid(axis='y', alpha=0.3)

        fig.suptitle('SleepFM Pooled Embeddings (128-dim) per Modality', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig('figures/embeddings_visualization.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved figures/embeddings_visualization.png")

    # ── Figure 4: Speedup ratio vs PyTorch ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5.5))

    speedup_accel = [p / r for p, r in zip(pytorch_means, accel_means)]
    speedup_ndarray = [p / r for p, r in zip(pytorch_means, rust_means)]

    x = np.arange(len(modalities))
    n_bars = 3 if has_metal else 2
    width = 0.8 / n_bars

    offset = -(n_bars - 1) / 2 * width
    b1 = ax.bar(x + offset, speedup_accel, width, label='Rust + Accelerate',
                color='#EA4335', alpha=0.9)
    offset += width
    b2 = ax.bar(x + offset, speedup_ndarray, width, label='Rust NdArray',
                color='#FBBC04', alpha=0.9)
    bar_groups = [b1, b2]
    if has_metal:
        speedup_metal = [p / r for p, r in zip(pytorch_means, metal_means)]
        offset += width
        b3 = ax.bar(x + offset, speedup_metal, width, label='Rust + Metal GPU',
                     color='#34A853', alpha=0.9)
        bar_groups.append(b3)

    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='PyTorch CPU (1.0×)')
    ax.set_xlabel('Modality', fontsize=13)
    ax.set_ylabel('Speedup vs PyTorch CPU', fontsize=13)
    ax.set_title('Speedup Ratio: Rust vs PyTorch CPU\n(>1.0× = faster than PyTorch)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    for bar_group in bar_groups:
        for bar in bar_group:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}×',
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('figures/speedup_ratio.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved figures/speedup_ratio.png")


if __name__ == "__main__":
    main()
