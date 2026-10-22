"""Common metric extraction, scoring and disk-backed run history for the UI."""
from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from bo_objective_example import objective_outputs
from satellite_collision.simulation import ENGINE_VERSION


# key, label, output unit, scoring unit, default percentage
METRICS = (
    ("normal", "碰撞阶段峰值法向力", "N", "N", 30.0),
    ("compression", "最大压缩量", "mm", "mm", 15.0),
    ("slip", "接触期间最大切向错位", "mm", "mm", 15.0),
    ("attitude", "最大姿态偏离", "°", "°", 10.0),
    ("rate", "末端角速度模长", "°/s", "°/s", 10.0),
    ("speed", "飞轮峰值转速", "rpm", "限值占比 %", 5.0),
    ("current", "飞轮峰值电流", "A", "限值占比 %", 10.0),
    ("delay", "首次接触至捕获耗时", "s", "s", 5.0),
    ("tangent", "碰撞阶段峰值切向力（辅助）", "N", "N", 0.0),
)
INPUTS = {
    "relative_speed_mps": ("relativeSpeed_mps", "两星质心相对速度（m/s）"),
    "angle_deg": ("angle_deg", "接触法线倾角（°）"),
    "device_stiffness_npm": ("deviceStiffness_Npm", "机构刚度（N/m）"),
    "device_damping_nspm": ("deviceDamping_Nspm", "机构阻尼（N·s/m）"),
    "target_mass_kg": ("targetMass_kg", "目标星质量（kg）"),
    "robot_mass_kg": ("robotMass_kg", "机器人质量（kg）"),
    "target_point_m": ("targetPoint_m", "目标星接触点（m）"),
    "robot_point_m": ("robotPoint_m", "机器人接触点（m）"),
}
ALIASES = {key: value[0] for key, value in INPUTS.items()}
ALIASES.update({"contact_end_s": "contactEnd_s", "total_end_s": "totalEnd_s",
                "device_stroke_m": "deviceStroke_m", "wheel_max_current_a": "wheelMaxCurrent_A",
                "wheel_max_speed_rpm": "wheelMaxSpeed_rpm"})


def number(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return number(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def default_profile():
    return {"contact_end_s": 12.0, "total_end_s": 60.0,
            "rules": {k: {"weight": w, "a": None, "b": None, "limit": None}
                      for k, _, _, _, w in METRICS}}


def validate_profile(profile):
    problems = []
    weights = []
    for key, label, _, _, _ in METRICS:
        rule = profile["rules"][key]
        weight = number(rule.get("weight"))
        if weight is None or not 0 <= weight <= 100:
            problems.append(f"{label}：权重必须在 0～100 之间。")
        weights.append(weight or 0)
        a, b, limit = (number(rule.get(k)) for k in ("a", "b", "limit"))
        if (a is not None and a < 0) or (b is not None and b < 0):
            problems.append(f"{label}：评分边界不能为负数。")
        if a is not None and b is not None and b <= a:
            problems.append(f"{label}：零分边界 b 必须大于满分目标 a。")
        if limit is not None and limit <= 0:
            problems.append(f"{label}：允许上限必须大于 0。")
    if not np.isclose(sum(weights), 100, atol=1e-6, rtol=0):
        problems.append(f"权重合计必须为 100%，当前为 {sum(weights):g}%。")
    contact, total = number(profile.get("contact_end_s")), number(profile.get("total_end_s"))
    if contact is None or total is None or not 0 < contact < total:
        problems.append("观察时长应满足：0 < 指定合并时刻 < 总时长。")
    return problems


def profile_id(profile):
    return hashlib.sha256(json.dumps(clean(profile), sort_keys=True).encode()).hexdigest()[:10]


def load_profile(path):
    if not Path(path).exists():
        return default_profile()
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if validate_profile(value):
        raise ValueError("保存的评分设置无效，请重新保存。")
    return value


def normalize_inputs(raw):
    result = dict(raw)
    for key, alias in ALIASES.items():
        value = raw.get(key, raw.get(alias))
        if isinstance(value, str) and value.lstrip().startswith(("[", "(")):
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = None
        result[key] = value
    return clean(result)


def _bool_column(frame, key):
    if key not in frame:
        raise ValueError(f"缺少 {key}")
    text = frame[key].astype(str).str.lower()
    if not text.isin(["true", "false", "1", "0", "1.0", "0.0"]).all():
        raise ValueError(f"{key} 含无效状态")
    return text.isin(["true", "1", "1.0"]).to_numpy()


def extract_record(inputs, summary, contact, attitude, wheel, run_id):
    config = normalize_inputs(inputs)
    issues = []
    metrics = {key: None for key, *_ in METRICS}
    captured_raw = str(summary.get("Captured", "")).lower()
    captured = captured_raw in {"true", "1", "1.0"}
    if captured_raw not in {"true", "false", "1", "0", "1.0", "0.0"}:
        issues.append("捕获状态缺失")

    def matrix(frame, fields):
        values = frame[fields].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("空数据或非有限数值")
        return values

    def attempt(label, callback):
        try:
            return callback()
        except (ValueError, KeyError, TypeError, IndexError) as error:
            issues.append(f"{label}：{error}")
            return None

    def end_time(frame):
        time = matrix(frame, ["TimeGlobal_s"])[:, 0]
        if len(time) < 2 or abs(time[0]) > 1e-7 or not np.all(np.diff(time) > 0):
            raise ValueError("时间序列未从零开始或不严格递增")
        return float(time[-1])

    ends = [attempt(label, lambda frame=frame: end_time(frame))
            for label, frame in zip(("接触时程", "姿态时程", "飞轮时程"), (contact, attitude, wheel))]
    contact_end, total_end = number(config.get("contact_end_s")), number(config.get("total_end_s"))
    # Read-only compatibility for previously saved conditional-locking runs.
    # The current simulator supports only the original scheduled merge.
    settled = config.get("rigidization_mode") == "settled"
    rigid = number(summary.get("RigidizationGlobal_s"))
    expected = ([rigid if rigid is not None else total_end, total_end, total_end] if settled
                else [contact_end, total_end if captured else contact_end, total_end if captured else contact_end])
    if any(a is None or b is None or not np.isclose(a, b, rtol=1e-7, atol=1e-7) for a, b in zip(ends, expected)):
        issues.append("仿真未达到配置时长，或缺少时长信息")

    def contact_metrics():
        active, attached = _bool_column(contact, "ContactActive"), _bool_column(contact, "Attached")
        impact = active & ~attached
        fields = ["NormalForceMagnitude_N", "TangentForceMagnitude_N", "NormalDeformation_mm"]
        values = matrix(contact, fields)
        if impact.any():
            metrics["normal"] = float(values[impact, 0].max())
            metrics["tangent"] = float(values[impact, 1].max())
        if active.any():
            metrics["compression"] = float(np.maximum(values[active, 2], 0).max())
            # A single tangent projection cannot represent a 3D displacement norm.
            slip = matrix(contact, ["TangentDisplacementMagnitude_mm"])
            metrics["slip"] = float(np.abs(slip[active]).max())
    attempt("接触指标", contact_metrics)

    def orientation():
        q = matrix(attitude, ["Qw", "Qx", "Qy", "Qz"])
        norms = np.linalg.norm(q, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("零四元数")
        q = q / norms[:, None]
        return float(np.rad2deg(2 * np.arccos(np.clip(np.abs(q @ q[0]), 0, 1))).max())
    metrics["attitude"] = attempt("相对初始姿态偏离", orientation)
    metrics["rate"] = attempt("末端角速度", lambda: float(np.linalg.norm(matrix(attitude, [f"BodyRate{axis}_degps" for axis in "XYZ"])[-1])))
    for key, prefix, unit in (("speed", "WheelSpeed", "rpm"), ("current", "MotorCurrent", "A")):
        metrics[key] = attempt(key, lambda prefix=prefix, unit=unit: float(np.abs(matrix(wheel, [f"{prefix}{axis}_{unit}" for axis in "XYZ"])).max()))
    first, capture, rigid = (number(summary.get(k)) for k in ("FirstContactGlobal_s", "CaptureGlobal_s", "RigidizationGlobal_s"))
    if captured:
        valid_capture = first is not None and capture is not None and 0 <= first <= capture <= (ends[0] or 0)
        valid_merge = ((rigid is None or (capture is not None and contact_end is not None and rigid >= max(capture, contact_end) - 1e-7)) if settled
                       else (rigid is not None and capture is not None and contact_end is not None and capture <= rigid and np.isclose(rigid, contact_end)))
        if not valid_capture or not valid_merge:
            issues.append("捕获事件或刚性化时刻无效")
        else:
            metrics["delay"] = capture - first
    limits = {"compression": number(config.get("device_stroke_m")),
              "speed": number(config.get("wheel_max_speed_rpm")), "current": number(config.get("wheel_max_current_a"))}
    if limits["compression"] is not None:
        limits["compression"] *= 1000
    if any(v is None or v <= 0 for v in limits.values()):
        issues.append("行程或执行器额定限值缺失/无效")
    # Match BO's tangent projection and Euler yaw, not the UI's 3D norms.
    bo_summary = dict(summary)
    bo_summary.setdefault("PeakImpactNormal_N", metrics["normal"] if metrics["normal"] is not None else np.nan)
    if "MaxAbsTangentDisplacement_mm" not in bo_summary:
        try:
            active = _bool_column(contact, "ContactActive")
            bo_summary["MaxAbsTangentDisplacement_mm"] = contact.loc[active, "TangentDisplacement_mm"].abs().max()
        except (KeyError, ValueError, TypeError):
            bo_summary["MaxAbsTangentDisplacement_mm"] = np.nan
    if "MaxAbsYaw_deg" not in bo_summary:
        bo_summary["MaxAbsYaw_deg"] = attitude["Yaw_deg"].abs().max() if "Yaw_deg" in attitude else np.nan
    return clean({"id": run_id, "inputs": config, "captured": captured, "rigidized": rigid is not None, "metrics": metrics,
                  "objective_outputs": objective_outputs(bo_summary, captured),
                  "limits": limits, "issues": issues, "contact_end_s": contact_end if settled else ends[0],
                  "contact_data_end_s": ends[0], "total_end_s": ends[1],
                  "rigidization_s": rigid, "first_contact_s": first, "capture_s": capture})


def score_value(value, a, b):
    return float(np.clip(100 * (b - value) / (b - a), 0, 100))


def evaluate(record, profile):
    values = record["metrics"].copy()
    for key in ("speed", "current"):
        limit = record["limits"].get(key)
        values[key] = values[key] / limit * 100 if values.get(key) is not None and limit and limit > 0 else None
    output = {"status": "待标定", "score": None, "reasons": [], "values": values, "subscores": {}, "contributions": {}}
    def stop(status, reasons):
        output.update(status=status, reasons=reasons)
        return output
    # Uncaptured, complete runs have no capture delay; they are infeasible, not rewarded.
    if record["issues"]:
        return stop("评价无效", record["issues"])
    if not record["captured"]:
        return stop("不可行", ["捕获失败，不参加成功工况排名。"])
    if record.get("rigidized") is False:
        return stop("未完成锁定", ["已捕获，但未完成刚体合并；保留柔性阶段结果，不参加完整三阶段任务排名。"])
    missing = [label for k, label, *_ in METRICS if number(values.get(k)) is None]
    if record["issues"] or missing:
        return stop("评价无效", record["issues"] + (["缺少指标：" + "、".join(missing)] if missing else []))
    violations = []
    for key, label, *_ in METRICS:
        if key in record["limits"]:
            limit = record["limits"][key]
            # Small relative tolerance handles floating point integration at saturation.
            if record["metrics"][key] > limit + max(1e-8, abs(limit) * 1e-5):
                violations.append(f"{label}超过本工况行程/执行器上限")
        limit = number(profile["rules"][key].get("limit"))
        if limit is not None and values[key] > limit + max(1e-8, abs(limit) * 1e-5):
            violations.append(f"{label}超过设置的允许上限")
    if violations:
        return stop("不可行", violations)
    errors = validate_profile(profile)
    if errors:
        return stop("设置无效", errors)
    if any(record.get(k) is None or not np.isclose(record[k], profile[k], atol=1e-7, rtol=1e-7) for k in ("contact_end_s", "total_end_s")):
        return stop("观察时长不一致", ["本记录不符合当前统一观察时长，不参与当前评分和排名。"])
    pending = []
    for key, label, *_ in METRICS:
        rule = profile["rules"][key]
        if rule["weight"] == 0:
            output["contributions"][key] = 0.0
            continue
        a, b = number(rule.get("a")), number(rule.get("b"))
        if a is None or b is None:
            pending.append(label)
            continue
        output["subscores"][key] = score_value(values[key], a, b)
        output["contributions"][key] = output["subscores"][key] * rule["weight"] / 100
    if pending:
        return stop("待标定", ["请在评分设置中填写满分目标 a 和零分边界 b：" + "、".join(pending)])
    output.update(status="可行（已配置约束）", score=sum(output["contributions"].values()))
    return output


def save_run(result, root, profile, *, sweep=None):
    """Keep original histories and a scoring snapshot; a marker is written last."""
    folder = Path(root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    case = folder / "case_01"
    case.mkdir(parents=True, exist_ok=False)
    contact, attitude, wheel = result.history()
    summary = {"Case": 1, **result.summary().to_dict()}
    inputs = clean(asdict(result.config))
    record = extract_record(inputs, summary, contact, attitude, wheel, f"{folder.name}/case_01")
    for frame, name in zip((contact, attitude, wheel), ("contact", "attitude", "wheel")):
        frame.to_csv(case / f"{name}_history.csv", index=False)
    from visualization import motion_history
    np.savez_compressed(case / "motion_history.npz", **motion_history(result))
    pd.DataFrame([inputs]).to_csv(folder / "inputs.csv", index=False)
    pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)
    record["saved_profile"] = clean(profile)
    record["simulation_version"] = ENGINE_VERSION
    record["summary"] = clean(summary)
    record["saved_evaluation"] = evaluate(record, profile)
    if sweep is not None:
        record["sweep"] = clean(sweep)
    write_json(case / "evaluation.json", record)
    record["_case_dir"] = str(case.resolve())
    return record


def load_history(root):
    records, errors = [], []
    for folder in sorted(Path(root).glob("*"), reverse=True):
        if not folder.is_dir() or not (folder / "summary.csv").exists():
            continue
        try:
            summaries = pd.read_csv(folder / "summary.csv")
            inputs = pd.read_csv(folder / "inputs.csv")
            for index, row in summaries.iterrows():
                case_num = int(row.get("Case", index + 1))
                case = folder / f"case_{case_num:02d}"
                try:
                    if (case / "evaluation.json").exists():
                        record = json.loads((case / "evaluation.json").read_text(encoding="utf-8"))
                        required = {"id", "inputs", "captured", "metrics", "limits", "issues", "contact_end_s", "total_end_s"}
                        if not isinstance(record, dict) or not required.issubset(record):
                            raise ValueError("评分快照格式不完整")
                        if not all(key in record["metrics"] for key, *_ in METRICS):
                            raise ValueError("评分快照缺少关键指标")
                    else:
                        input_row = inputs.loc[inputs["Case"] == case_num].iloc[0] if "Case" in inputs else inputs.iloc[index]
                        frames = [pd.read_csv(case / f"{name}_history.csv") for name in ("contact", "attitude", "wheel")]
                        record = extract_record(input_row.to_dict(), row.to_dict(), *frames, f"{folder.name}/{case.name}")
                    if "objective_outputs" not in record:
                        frames = [pd.read_csv(case / f"{name}_history.csv") for name in ("contact", "attitude", "wheel")]
                        enriched = extract_record(record["inputs"], row.to_dict(), *frames, record["id"])
                        record["objective_outputs"] = enriched["objective_outputs"]
                    record["summary"] = clean(row.to_dict())
                    record["id"] = f"{folder.name}/{case.name}"
                    record["_case_dir"] = str(case.resolve())
                    record.setdefault("first_contact_s", number(row.get("FirstContactGlobal_s")))
                    record.setdefault("capture_s", number(row.get("CaptureGlobal_s")))
                    records.append(record)
                except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                    errors.append(f"{folder.name}/{case.name}：历史数据读取失败（{error}）")
        except (OSError, ValueError, KeyError, IndexError) as error:
            errors.append(f"{folder.name}：历史索引读取失败（{error}）")
    return records, errors
