"""Local background jobs. Publish a case only after its data is durable."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import Thread
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy

from satellite_collision.reference import ReferenceConfig, ReferenceResult, run_reference
from satellite_collision.reference_config import MODEL_REVISION
from satellite_collision.integration import Event
from satellite_collision.dynamics import Model, R
from results import Case, summary, revision

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "experiment_data"
DEFAULT_WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


def signature():
    files = sorted((BASE / "satellite_collision").glob("*.py"))
    files += [
        BASE / "results.py",
        BASE / "requirements.txt",
        BASE / "experiments" / "metrics.py",
        BASE / "experiments" / "runner.py",
    ]
    env = str((sys.version, np.__version__, scipy.__version__, pd.__version__)).encode()
    return hashlib.sha256(env + b"".join(f.read_bytes() for f in files)).hexdigest()


def read(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf8"))


def publish(path, obj):
    temp = path.with_suffix("." + uuid4().hex)
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for i in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.05)


def create(name, cases, workers, full, root=None):
    if not cases or not 1 <= workers <= 32:
        raise ValueError("请检查工况与并行数")
    job = (root or ROOT) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    job.mkdir(parents=True)
    (job.parent / "cache").mkdir(exist_ok=True)
    sig = signature()
    rows = []
    for label, params, c in cases:
        config = asdict(c)
        for field, value in config.items():
            if type(value) is int:
                config[field] = float(value)
        key = hashlib.sha256(
            (sig + MODEL_REVISION + json.dumps(config, sort_keys=True)).encode()
        ).hexdigest()
        rows.append(dict(label=label, params=params, config=config, key=key))
    publish(
        job / "plan.json",
        dict(
            name=name,
            workers=workers,
            full=full,
            rows=rows,
            signature=sig,
            revision=MODEL_REVISION,
            commit=revision(),
        ),
    )
    return job


def acquire(job):
    handle = (job / "lock").open("a+b")
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        return None


def active(job):
    lock = acquire(job)
    if lock is None:
        return True
    lock.close()
    return False


def start(job):
    if active(job):
        return
    if read(job / "plan.json")["signature"] != signature():
        raise ValueError("代码版本已变化，请以新版本新建实验")
    publish(job / "control.json", "run")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (job / "log.txt").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "experiments.runner", str(job)],
            cwd=BASE,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    Thread(target=process.wait, daemon=True).start()


def calculate(cache, key, config, full):
    result = run_reference(ReferenceConfig(**config))
    h = result.history
    metrics = summary([Case("", {}, result)]).drop(columns="工况").iloc[0].to_dict()
    events = []
    for e in result.events:
        record = asdict(e)
        if e.name == "normal_zero":
            p = h.iloc[np.abs(h.time_s - e.time).argmin()]
            record.update(gap_m=p.gap_m, tangent_speed_mps=p.tangent_speed_mps)
        events.append(record)
    if full:
        temp = cache / (uuid4().hex + ".tmp")
        h.to_csv(temp, index=False, compression="gzip")
        temp.replace(cache / (key + ".csv.gz"))
    data = dict(
        metrics={k: None if pd.isna(v) else v for k, v in metrics.items()},
        events=events,
        status=result.status,
        initial_position=Model(result.config).initial()[R].tolist(),
    )
    publish(cache / (key + ".json"), data)


def restore(job, row):
    cache = job.parent / "cache"
    data = read(cache / (row["key"] + ".json"))
    h = pd.read_csv(cache / (row["key"] + ".csv.gz"), float_precision="round_trip")
    events = tuple(Event(e["name"], e["time"]) for e in data["events"])
    return Case(
        row["label"],
        row["params"],
        ReferenceResult(ReferenceConfig(**row["config"]), h, events, data["status"]),
    )


def coordinate(job):
    lock = acquire(job)
    if lock is None:
        return
    with lock:
        plan = read(job / "plan.json")
        if plan["signature"] != signature():
            raise ValueError("实验代码与当前版本不一致")
        cache = job.parent / "cache"
        state = read(job / "state.json", dict(done={}, errors={}, elapsed=0))
        state["errors"] = {}
        began = time.time()
        elapsed = state["elapsed"]

        def save(status):
            state.update(status=status, elapsed=elapsed + time.time() - began, updated=time.time())
            publish(job / "state.json", state)

        save("运行中")
        pending = {r["key"]: r["config"] for r in plan["rows"] if r["key"] not in state["done"]}
        running = {}
        with ProcessPoolExecutor(max_workers=plan["workers"]) as pool:
            while pending or running:
                cmd = read(job / "control.json", "run")
                while cmd == "run" and pending and len(running) < plan["workers"]:
                    key = next(iter(pending))
                    config = pending.pop(key)
                    if (cache / (key + ".json")).exists() and (
                        not plan["full"] or (cache / (key + ".csv.gz")).exists()
                    ):
                        state["done"][key] = "复用"
                    else:
                        running[pool.submit(calculate, cache, key, config, plan["full"])] = key
                if not running:
                    if pending:
                        save("已暂停" if cmd == "pause" else "已停止")
                        return
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    key = running.pop(future)
                    try:
                        future.result()
                        state["done"][key] = "计算"
                    except Exception as exc:
                        state["errors"][key] = str(exc) or type(exc).__name__
                save("运行中")
        save("有失败" if state["errors"] else "已完成")


def report(job, plan, state):
    rows = []
    cache = job.parent / "cache"
    for i, r in enumerate(plan["rows"]):
        key = r["key"]
        data = read(cache / (key + ".json")) if key in state["done"] else None
        row = dict(序号=i + 1, 工况=r["label"], **r["params"])
        if data:
            row.update(data["metrics"], 来源=state["done"][key])
            row.update(
                zip(["实际质心 X m", "实际质心 Y m", "实际质心 Z m"], data["initial_position"])
            )
        else:
            error = state["errors"].get(key)
            row.update(状态="计算失败" if error else "待完成", 错误=error)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    coordinate(Path(sys.argv[1]))
