#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地自测：不依赖 GPU / 真实权重，验证 cost.py 与 compare_round4.py 的逻辑。

造一套假的 predict.py（确定性输出）+ 假图片 + 对应的 submission.csv，
然后跑：
  1) cost.py --no-cuda            → 检查计时分段、3 轮聚合、结论行
  2) compare_round4.py base base  → 必须 PASS（自己跟自己比）
  3) compare_round4.py base bad   → 必须 FAIL（人为扰动 2e-3）

用法： python compliance/selftest.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WORK = HERE / "_selftest"
STUB = WORK / "stub"
D100 = WORK / "d100"
D5 = WORK / "d5"

STUB_CODE = '''\
"""自测用假 predict.py：确定性输出，便于验证 cost.py 的比对逻辑。"""
import numpy as np


def build_models():
    return {"stub": True}


def _probs_from_image(img):
    arr = np.asarray(img, dtype=np.uint64)
    seed = int(arr.sum()) % (2 ** 31 - 1)
    rng = np.random.default_rng(seed)
    return rng.random(10)


def predict_study(models, image_paths, preloaded=None):
    acc = np.zeros(10)
    for i, _p in enumerate(image_paths):
        if preloaded is not None:
            img = preloaded[i]
        else:
            from PIL import Image
            with Image.open(_p) as im:
                img = np.asarray(im.convert("RGB"))
        acc += _probs_from_image(img)
    acc /= max(1, len(image_paths))
    return {c + 1: float(v) for c, v in enumerate(acc)}
'''


def build_fixture() -> Path:
    if WORK.exists():
        shutil.rmtree(WORK)
    STUB.mkdir(parents=True)
    D100.mkdir(parents=True)
    D5.mkdir(parents=True)
    (STUB / "predict.py").write_text(STUB_CODE, encoding="utf-8")

    rng = np.random.default_rng(20261106)
    rows = []
    for split, root, n_study in (("d100", D100, 100), ("d5", D5, 5)):
        for s in range(n_study):
            sid = f"study_{90000 + s}"
            subj = f"subject_{7000 + s // 3}"
            d = root / sid
            d.mkdir()
            n_img = int(rng.integers(1, 4))  # 1~3 张图/study
            acc = np.zeros(10)
            for j in range(n_img):
                arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"img{j}.png")
                seed = int(arr.astype(np.uint64).sum()) % (2**31 - 1)
                acc += np.random.default_rng(seed).random(10)
            acc /= n_img
            if split == "d100":
                for c in range(10):
                    rows.append([subj, sid, c + 1, f"{acc[c]:.6f}"])

    # 直接调 stub 复算一遍，确保与 submission 完全一致（不靠运气）
    sys.path.insert(0, str(STUB))
    import importlib

    stub = importlib.import_module("predict")
    rows = []
    for s in range(100):
        sid = f"study_{90000 + s}"
        subj = f"subject_{7000 + s // 3}"
        paths = sorted((D100 / sid).glob("*.png"))
        probs = stub.predict_study(None, paths)
        for c in range(10):
            rows.append([subj, sid, c + 1, f"{probs[c + 1]:.6f}"])

    base = WORK / "submission_base.csv"
    with open(base, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        w.writerows(rows)

    # 人为扰动版：第一个 study 的 c1 概率 +2e-3（应触发概率不一致）
    bad = WORK / "submission_bad.csv"
    bad_rows = [list(r) for r in rows]
    for r in bad_rows:
        if r[1] == "study_90000" and int(r[2]) == 1:
            r[3] = f"{float(r[3]) + 2e-3:.6f}"
            break
    with open(bad, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        w.writerows(bad_rows)

    print(f"[FIXTURE] 100 study / 5 预热 study；base={base.name} bad={bad.name}")
    return base


def run(cmd: list[str], env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(STUB) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    print("\n>>>", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    print(p.stdout.rstrip())
    if p.stderr.strip():
        print("--- stderr ---")
        print(p.stderr.rstrip())
    return p


def main() -> int:
    base = build_fixture()
    py = sys.executable
    ok = True

    # 1) cost.py
    r1 = run(
        [
            py,
            str(HERE / "cost.py"),
            "--submission",
            str(base),
            "--pictures_100",
            str(D100),
            "--pictures_5",
            str(D5),
            "--no-cuda",
            "--json",
            str(WORK / "cost.json"),
        ]
    )
    concl = [ln for ln in r1.stdout.splitlines() if ln.startswith("[CONCLUSION]")]
    if not concl:
        print("[SELFTEST-FAIL] cost.py 没打印结论行")
        ok = False
    else:
        print(f"\n[SELFTEST] 结论行 = {concl[0][:200]}…")
    if r1.returncode not in (0,):
        print(f"[SELFTEST-WARN] cost.py 退出码 {r1.returncode}（自测里 stub 无浮点误差，应 0）")

    # 2) 自己跟自己比 → PASS
    r2 = run([py, str(HERE / "compare_round4.py"), str(base), str(base), "--json", str(WORK / "cmp_same.json")])
    if r2.returncode != 0:
        print("[SELFTEST-FAIL] base vs base 应 PASS")
        ok = False

    # 3) 扰动版 → FAIL
    r3 = run([py, str(HERE / "compare_round4.py"), str(base), str(WORK / "submission_bad.csv")])
    if r3.returncode != 1:
        print(f"[SELFTEST-FAIL] base vs bad 应 FAIL（退出码 {r3.returncode}）")
        ok = False

    print()
    print("=" * 60)
    print("[SELFTEST] 全部通过 ✅" if ok else "[SELFTEST] 有失败项 ❌")
    print("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
