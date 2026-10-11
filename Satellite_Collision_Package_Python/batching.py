"""Validated one-variable sweeps with per-case progress and durable manifests."""
import json
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluation import INPUTS, clean, profile_id, save_run, write_json

SWEEP_OPTIONS = {key: label for key, (_, label) in list(INPUTS.items())[:6]}
for _key in ("target_point_m", "robot_point_m"):
    for _axis in "xyz":
        SWEEP_OPTIONS[f"{_key}.{_axis}"] = INPUTS[_key][1].replace("（m）", f" {_axis}（m）")


def parse_values(text):
    tokens = [s for s in re.split(r"[\s,，;；、]+", text.strip()) if s]
    if not 2 <= len(tokens) <= 30:
        raise ValueError("每批请输入 2～30 个数值，用逗号、分号、空格或换行分隔。")
    try:
        values = [float(token) for token in tokens]
    except ValueError as error:
        raise ValueError("多组数值中含非数字内容；请只填写数字，不带单位。") from error
    if not np.isfinite(values).all():
        raise ValueError("批量输入不能包含 NaN 或无穷大。")
    if len(set(values)) != len(values):
        raise ValueError("批量输入含重复值，请删除重复值后再运行。")
    return values


def configurations(base, parameter, values):
    if parameter not in SWEEP_OPTIONS:
        raise ValueError("不支持的批量变量")
    configs = []
    for value in values:
        if not np.isfinite(value):
            raise ValueError("输入必须是有限数值")
        if "." in parameter:
            key, axis = parameter.split(".")
            point = list(getattr(base, key))
            point["xyz".index(axis)] = value
            config = replace(base, **{key: tuple(point)})
        else:
            config = replace(base, **{parameter: value})
        config.validate()
        for key in INPUTS:
            if not np.isfinite(getattr(config, key)).all():
                raise ValueError("全部输入必须是有限数值")
        if config.device_stiffness_npm < 0 or config.device_damping_nspm < 0:
            raise ValueError("机构刚度、阻尼不能为负值")
        configs.append(config)
    return configs


def run_batch(base, parameter, values, root, profile, simulator, on_progress=None):
    if not 2 <= len(values) <= 30 or len(set(values)) != len(values):
        raise ValueError("每批需要 2～30 个不重复的数值")
    configs = configurations(base, parameter, values)  # Validate the entire batch first.
    root = Path(root)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    manifest = root / "batches" / f"{batch_id}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    batch = {"id": batch_id, "parameter": parameter, "label": SWEEP_OPTIONS[parameter],
             "values": values, "profile_id": profile_id(profile), "saved_profile": clean(profile),
             "entries": [{"value": value, "status": "pending"} for value in values], "status": "running"}
    write_json(manifest, batch)
    records = []
    for index, (value, config) in enumerate(zip(values, configs)):
        if on_progress:
            on_progress(index, len(values), value)
        entry = batch["entries"][index]
        try:
            result = simulator(config)
            metadata = {"id": batch_id, "parameter": parameter, "label": batch["label"], "value": value}
            record = save_run(result, root, profile, sweep=metadata)
            records.append(record)
            entry.update(status="complete", record_id=record["id"])
        except Exception as error:
            entry.update(status="failed", error=str(error))
        write_json(manifest, batch)
    batch["status"] = "complete" if all(entry["status"] == "complete" for entry in batch["entries"]) else "partial_failure"
    write_json(manifest, batch)
    if on_progress:
        on_progress(len(values), len(values), values[-1])
    return batch, records


def load_batches(root):
    batches, errors = [], []
    for path in sorted((Path(root) / "batches").glob("*.json"), reverse=True):
        try:
            batch = json.loads(path.read_text(encoding="utf-8"))
            if not all(key in batch for key in ("id", "parameter", "label", "entries")):
                raise ValueError("批量记录格式不完整")
            if not batch["entries"] or any(not np.isfinite(entry["value"]) for entry in batch["entries"]):
                raise ValueError("批量自变量缺失或无效")
            batches.append(batch)
        except (ValueError, OSError, TypeError, KeyError) as error:
            errors.append(f"{path.name}：{error}")
    return batches, errors
