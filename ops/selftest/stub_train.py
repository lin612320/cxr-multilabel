#!/usr/bin/env python3
"""stub_train.py — 桩训练脚本，**只用于自检 ops 流水线**，绝不参与真实训练。

它存在的意义：让 gate / run_batch / audit / report 四个脚本可以在没有数据、
没有 GPU、甚至没有 torch 的机器上端到端跑通。真实训练由 src/train.py 承担。

遵守 src/train.py 契约：
    参数：--config <yaml>  --out <dir>  --run-id <id>  --data-split <path>
    产出：<out>/train.log      每个 epoch 一行 "[epoch N/M] ..."
          <out>/metrics.json   含 REQUIRED_METRIC_FIELDS 全部字段
          <out>/best.pth       最优权重（这里用占位字节）
    退出码 0 = 成功

配置里可用 simulate 字段注入故障：
    simulate: ok | nan | oom | crash | timeout
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_simple_yaml(path: Path) -> dict:
    """只认 'key: value' 的极简解析，避免依赖 PyYAML。"""
    out: dict = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def git_head() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else "0" * 40
    except Exception:
        return "0" * 40


def md5_file(p: Path) -> str:
    import hashlib
    h = hashlib.md5()
    h.update(p.read_bytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data-split", required=True)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = parse_simple_yaml(cfg_path)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    epochs = int(cfg.get("epochs", 3))
    macro_auc = float(cfg.get("macro_auc", 0.85))
    simulate = cfg.get("simulate", "ok")
    per_class = {str(i): round(macro_auc - 0.01 * (i - 1), 4) for i in range(1, 11)}

    t0 = time.time()
    with open(out / "train.log", "w", encoding="utf-8") as lf:
        lf.write(f"[stub] run_id={args.run_id} epochs={epochs} simulate={simulate}\n")
        lf.flush()

        if simulate == "crash":
            lf.write("Traceback (most recent call last):\n")
            lf.write("RuntimeError: simulated crash\n")
            return 1

        if simulate == "timeout":
            lf.write("[stub] 假装卡住…\n")
            lf.flush()
            time.sleep(3600)
            return 1

        for e in range(1, epochs + 1):
            loss = 0.5 / e

            if simulate == "nan" and e == 2:
                lf.write(f"[epoch {e}/{epochs}] train_loss=nan val_macro_auc=nan\n")
                lf.write("RuntimeError: loss is NaN, 中止训练\n")
                lf.flush()
                return 1

            lf.write(f"[epoch {e}/{epochs}] train_loss={loss:.4f} "
                     f"val_macro_auc={macro_auc - 0.01 * (epochs - e):.4f}\n")
            lf.flush()

            if simulate == "oom" and e == 1:
                lf.write("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
                return 1

            time.sleep(0.05)

    metrics = {
        "run_id": args.run_id,
        "git_commit": git_head(),
        "config_md5": md5_file(cfg_path),
        "data_split_md5": md5_file(Path(args.data_split)),
        "macro_auc": macro_auc,
        "macro_f1": round(macro_auc - 0.05, 4),
        "per_class_auc": per_class,
        "epochs": epochs,
        "minutes": round((time.time() - t0) / 60, 3),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 占位权重，> 1MB 以通过审计
    (out / "best.pth").write_bytes(b"\x00" * (1200 * 1024))

    print(f"[stub] done run_id={args.run_id} macro_auc={macro_auc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
