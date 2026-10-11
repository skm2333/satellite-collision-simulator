"""Structured, reproducible CSV and figure export."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from matplotlib.figure import Figure
import pandas as pd

from .simulation import SimulationResult


def export_run(results: list[SimulationResult], output_root: Path) -> Path:
    """Export a run to a timestamped folder with CSV histories and PNG figures."""
    output = output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    input_rows, summary_rows = [], []
    histories = []
    for index, result in enumerate(results, start=1):
        case_dir = output / f"case_{index:02d}"
        case_dir.mkdir()
        contact, attitude, wheel = result.history()
        contact.to_csv(case_dir / "contact_history.csv", index=False)
        attitude.to_csv(case_dir / "attitude_history.csv", index=False)
        wheel.to_csv(case_dir / "wheel_history.csv", index=False)
        input_rows.append({"Case": index, **_serializable_config(result)})
        summary_rows.append({"Case": index, **result.summary().to_dict()})
        histories.append((contact, attitude, wheel))
    pd.DataFrame(input_rows).to_csv(output / "inputs.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output / "summary.csv", index=False)
    _plot(results, histories, output)
    return output


def _serializable_config(result: SimulationResult) -> dict[str, object]:
    row = asdict(result.config)
    for key, value in row.items():
        if hasattr(value, "tolist"):
            row[key] = value.tolist()
    return row


def result_figures(histories: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]):
    """The same four Python result figures for both file export and the web UI."""
    series = [
        ("02_force_signed", 0, ["NormalForceSigned_N", "Tangent1ForceSigned_N"], ["Normal force / N", "Tangent force / N"]),
        ("03_displacement", 0, ["NormalDeformation_mm", "TangentDisplacement_mm"], ["Normal deformation / mm", "Tangent displacement / mm"]),
        ("04_relative_velocity", 0, ["NormalRelativeVelocity_mps", "Tangent1Velocity_mps"], ["Normal relative velocity / m/s", "Tangent relative velocity / m/s"]),
        ("05_target_attitude", 1, ["Roll_deg", "Pitch_deg", "Yaw_deg"], ["Roll / deg", "Pitch / deg", "Yaw / deg"]),
    ]
    for filename, table_index, fields, labels in series:
        fig = Figure(figsize=(9, 2.8 * len(fields)))
        axes = fig.subplots(len(fields), 1, sharex=True)
        axes = [axes] if len(fields) == 1 else axes
        for axis, field, label in zip(axes, fields, labels):
            for index, history in enumerate(histories, start=1):
                frame = history[table_index]
                axis.plot(frame["TimeGlobal_s"], frame[field], label=f"Case {index}")
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Global time / s")
        if len(histories) > 1:
            axes[0].legend()
        fig.tight_layout()
        yield filename, fig


def _plot(results: list[SimulationResult], histories: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]], output: Path) -> None:
    for filename, fig in result_figures(histories):
        fig.savefig(output / f"{filename}.png", dpi=180)
        fig.clear()
