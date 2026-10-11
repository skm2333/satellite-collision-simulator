from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .delivery_extract import delivery_extract
from .delivery_parameter_label import delivery_parameter_label
from .delivery_parameters import delivery_parameters
from .delivery_plot import delivery_plot
from .simulate_controlled_rigid_attachment_case import simulate_controlled_rigid_attachment_case


def delivery_run(cfg: dict, root_dir: str | Path) -> Path:
    """MATLAB `delivery_run.m`: single case or one-parameter sweep with exports."""
    root = Path(root_dir)
    mode = cfg.get("runMode", "single")
    if mode not in {"single", "sweep"}:
        raise ValueError("runMode must be 'single' or 'sweep'.")
    cases, labels = [dict(cfg)], ["基准工况"]
    if mode == "sweep":
        key, values = cfg["sweepParameter"], np.asarray(cfg["sweepValues"])
        name, unit, vector = delivery_parameter_label(key)
        values = values if vector else values.reshape(-1)
        cases, labels = [], []
        for value in values:
            case = dict(cfg); case[key] = value
            cases.append(case)
            labels.append(f"{name} = {np.asarray(value)} {unit}")
    output = root / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    data, rows = [], []
    for index, (case, label) in enumerate(zip(cases, labels), start=1):
        parameters, control = delivery_parameters(case)
        result = simulate_controlled_rigid_attachment_case(parameters, control)
        extracted, row = delivery_extract(result, case, index, label)
        case_dir = output / f"case_{index:02d}"; case_dir.mkdir()
        extracted["contact"].to_csv(case_dir / "contact_history.csv", index=False)
        extracted["attitude"].to_csv(case_dir / "attitude_history.csv", index=False)
        extracted["wheel"].to_csv(case_dir / "wheel_history.csv", index=False)
        data.append(extracted); rows.append(row)
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(cases).to_csv(output / "inputs.csv", index=False)
    delivery_plot(data, summary, cfg, labels, output)
    return output
