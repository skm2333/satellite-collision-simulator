"""Expanding four-dimensional sampling and an eight-column Excel library."""
from dataclasses import asdict, replace
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from bo_objective_example import KEY_INPUTS, KEY_OUTPUTS
from evaluation import clean, load_history, save_run, write_json

DEFAULT_RADII = (0.02, 2.0, 8.0, 7.0)
LIBRARY_NAME = "输入输出库.xlsx"
COLUMNS = [*KEY_INPUTS, *KEY_OUTPUTS]


def expanding_candidates(base, radii=DEFAULT_RADII, rounds=3, per_round=4, growth=2.0, seed=42):
    """Center first; then reproducible combinations from successive box shells.

    Each dimension has its own physical radius. No feasible bounds are inferred
    or clipped: invalid candidates are handled individually by the runner.
    """
    center = np.array([getattr(base, key) for key in KEY_INPUTS.values()], dtype=float)
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (4,) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("四个初始半径必须是有限正数。")
    if not np.isfinite(center).all():
        raise ValueError("样例中心必须是有限数值。")
    if not isinstance(rounds, int) or not isinstance(per_round, int) or not 1 <= rounds <= 20 or not 1 <= per_round <= 100:
        raise ValueError("扩展轮数应为 1～20，每轮组数应为 1～100。")
    if not np.isfinite(growth) or growth <= 1:
        raise ValueError("半径扩大倍数必须大于 1。")
    with np.errstate(over="ignore"):
        outer = radii * growth ** (rounds - 1)
    if not np.isfinite(outer).all() or not np.isfinite(np.abs(center) + outer).all():
        raise ValueError("扩大后的半径超出有限数值范围。")
    rng = np.random.default_rng(seed)
    candidates = [{"round": 0, "values": center.tolist()}]
    seen = {tuple(center)}
    for level in range(rounds):
        radius = radii * growth ** level
        inner = 0.0 if level == 0 else 1.0 / growth
        for _ in range(per_round):
            for attempt in range(10000):
                # Choose a shell radius directly, avoiding rejection when growth ≈ 1.
                direction = rng.uniform(-1.0, 1.0, 4)
                norm = np.max(np.abs(direction))
                if norm == 0:
                    continue
                shell_radius = rng.uniform(inner ** 4, 1.0) ** 0.25
                values = center + radius * direction / norm * shell_radius
                if tuple(values) not in seen:
                    break
            else:
                raise ValueError("半径过小，无法生成不同的浮点输入。")
            seen.add(tuple(values))
            candidates.append({"round": level + 1, "values": values.tolist()})
    return candidates


def library_table(records):
    rows = []
    for record in records:
        if "objective_outputs" not in record:
            continue
        rows.append({**{name: record["inputs"].get(key) for name, key in KEY_INPUTS.items()},
                     **{key: record["objective_outputs"].get(key) for key in KEY_OUTPUTS}})
    return pd.DataFrame(rows, columns=COLUMNS)


def excel_bytes(records):
    """Only four inputs and four outputs; metadata lives outside the workbook."""
    stream = BytesIO()
    frame = library_table(records)
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="输入输出库", index=False)
        sheet = writer.sheets["输入输出库"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        notes = ["相对速度（m/s）", "接触法线倾角（°）", "机构刚度（N/m）", "机构阻尼（N·s/m）",
                 "峰值法向碰撞力目标值（N）；未捕获时按 evaluate 定义为 1e6。",
                 "最大切向位移（mm）；沿用 evaluate 的切向投影定义，无接触时为空。",
                 "最大偏航角（°）；沿用 evaluate 的欧拉偏航角定义。", "是否成功捕获：1 是，0 否。"]
        for index, note in enumerate(notes, 1):
            cell = sheet.cell(1, index)
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="234E70" if index <= 4 else "26736B")
            cell.comment = Comment(note, "Satellite Collision")
            sheet.column_dimensions[get_column_letter(index)].width = max(16, len(COLUMNS[index - 1]) + 2)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.number_format = "0.##########"
        sheet.row_dimensions[1].height = 26
    return stream.getvalue()


def save_library(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.xlsx")
    temporary.write_bytes(excel_bytes(records))
    temporary.replace(path)
    return path


def refresh_library(root):
    records, errors = load_history(root)
    path = save_library(records, Path(root) / LIBRARY_NAME)
    return path, errors


def run_expanding(base, root, profile, simulator, *, radii=DEFAULT_RADII, rounds=3,
                  per_round=4, growth=2.0, seed=42, on_progress=None):
    candidates = expanding_candidates(base, radii, rounds, per_round, growth, seed)
    root = Path(root)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = root / "sampling" / batch_id
    directory.mkdir(parents=True, exist_ok=False)
    manifest = directory / "sampling.json"
    batch = {"id": batch_id, "status": "running", "base": clean(asdict(base)),
             "radii": list(radii), "rounds": rounds, "per_round": per_round,
             "growth": growth, "seed": seed,
             "entries": [{**candidate, "status": "pending"} for candidate in candidates]}
    write_json(manifest, batch)
    records = []
    for index, entry in enumerate(batch["entries"]):
        if on_progress:
            on_progress(index, len(candidates), entry)
        try:
            config = replace(base, **dict(zip(KEY_INPUTS.values(), entry["values"])))
            config.validate()
            if config.device_stiffness_npm < 0 or config.device_damping_nspm < 0:
                raise ValueError("机构刚度、阻尼不能为负值")
            result = simulator(config)
            record = save_run(result, root, profile)
            records.append(record)
            entry.update(status="complete", record_id=record["id"])
        except Exception as error:
            entry.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest, batch)
        # Persist every completed result, even if a later trial is interrupted.
        save_library(records, directory / LIBRARY_NAME)
    batch["status"] = "complete" if len(records) == len(candidates) else "partial_failure"
    batch["excel_path"] = str((directory / LIBRARY_NAME).resolve())
    refresh_library(root)
    write_json(manifest, batch)
    if on_progress:
        on_progress(len(candidates), len(candidates), batch["entries"][-1])
    return batch, records


if __name__ == "__main__":
    import argparse
    from satellite_collision import CollisionConfig, run_case
    from evaluation import default_profile

    parser = argparse.ArgumentParser(description="围绕 evaluate 样例逐轮扩大半径，保存成功计算的四输入/四输出 Excel。")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--per-round", type=int, default=4)
    parser.add_argument("--growth", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--radii", type=float, nargs=4, default=DEFAULT_RADII)
    parser.add_argument("--center", type=float, nargs=4, default=(0.10, 0.0, 40.0, 35.0))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    base = CollisionConfig(**dict(zip(KEY_INPUTS.values(), args.center)))
    batch, records = run_expanding(base, args.root, default_profile(), run_case,
                                   radii=args.radii, rounds=args.rounds, per_round=args.per_round,
                                   growth=args.growth, seed=args.seed,
                                   on_progress=lambda done, total, entry: print(f"已完成 {done}/{total}，轮次 {entry['round']}", flush=True))
    print(f"保留 {len(records)} 组；Excel：{batch['excel_path']}", flush=True)
