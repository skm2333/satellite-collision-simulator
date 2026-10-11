from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def delivery_plot(data: list[dict], summary: pd.DataFrame, cfg: dict, labels: list[str], output_dir: str | Path) -> None:
    """MATLAB `delivery_plot.m`: write the same four core figures and sweep plot."""
    output = Path(output_dir)
    groups = [("02_force_signed", "contact", ["NormalForceSigned_N", "Tangent1ForceSigned_N"]), ("03_displacement", "contact", ["NormalDeformation_mm", "Tangent1Displacement_mm"]), ("04_relative_velocity", "contact", ["NormalRelativeVelocity_mps", "Tangent1Velocity_mps"])]
    for filename, table_name, columns in groups:
        fig, axes = plt.subplots(len(columns), 1, figsize=(9, 3 * len(columns)), sharex=True)
        for axis, column in zip(axes, columns):
            for frame, label in zip(data, labels):
                table = frame[table_name]
                axis.plot(table["TimePlot_s"], table[column], label=label)
            axis.set_ylabel(column)
            axis.grid(alpha=.3)
        axes[-1].set_xlabel("Time / s")
        if len(data) > 1:
            axes[0].legend()
        fig.tight_layout(); fig.savefig(output / f"{filename}.png", dpi=200); plt.close(fig)
    if len(data) > 1:
        metrics = ["PeakImpactNormal_N", "PeakImpactTangent_N", "MaxCompression_mm"]
        fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 8), sharex=True)
        for axis, metric in zip(axes, metrics):
            axis.plot(summary["Case"], summary[metric], "-o")
            axis.set_ylabel(metric); axis.grid(alpha=.3)
        axes[-1].set_xlabel("Case")
        fig.tight_layout(); fig.savefig(output / "09_summary_comparison.png", dpi=200); plt.close(fig)
