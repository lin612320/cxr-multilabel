#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compare_round4.py —— 按官方 4 位小数口径比对两份 submission

官方口径（2026-11-04 答疑）：
  - submission.csv 与 cost.py 输出的概率**统一保留到小数点后 4 位**再比较；
  - 概率波动 / 二值判定（Gate，默认 0.5）/ 排序 三者任一不满足即判不一致；
  - 浮点差异统一按保留 4 位后的值判定；不一致 study 数必须为 0。

用法：
  python compare_round4.py base.csv new.csv
  python compare_round4.py base.csv new.csv --ndigits 4 --gate 0.5 --json r.json

退出码：0 = 完全一致；1 = 有不一致；2 = 结构不一致（study 集合/类别数不同）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

COLS = ("Subject_id", "Study_id", "Predict_class", "Probability")
StudyKey = Tuple[str, str]


def load(path: Path) -> Dict[StudyKey, Dict[int, float]]:
    out: Dict[StudyKey, Dict[int, float]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        missing = set(COLS) - set(r.fieldnames or [])
        if missing:
            raise SystemExit(f"[FAIL] {path.name} 缺列 {missing}；实际 {r.fieldnames}")
        for row in r:
            key = (row["Subject_id"], row["Study_id"])
            out.setdefault(key, {})[int(row["Predict_class"])] = float(row["Probability"])
    return out


def rank_key(values: np.ndarray, cls, ids, i: int) -> tuple:
    """稳定的降序键：(4 位概率降序, study 标识升序)。两侧同口径，避免并列歧义。"""
    return (-float(values[i]), ids[i])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--ndigits", type=int, default=4)
    ap.add_argument("--gate", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    nd: int = args.ndigits
    gate: float = args.gate
    tol: float = args.tol

    A = load(Path(args.base))
    B = load(Path(args.new))

    # ---------- 结构校验 ----------
    ka, kb = set(A), set(B)
    if ka != kb:
        print(f"[FAIL] study 集合不一致：base {len(ka)} / new {len(kb)}")
        print(f"  仅 base 有：{sorted(ka - kb)[:5]}")
        print(f"  仅 new  有：{sorted(kb - ka)[:5]}")
        return 2

    bad_rows = [k for k in ka if len(A[k]) != len(B[k])]
    if bad_rows:
        print(f"[FAIL] {len(bad_rows)} 个 study 的类别数不一致，例：{bad_rows[:5]}")
        return 2

    cls_global = sorted({c for v in A.values() for c in v})

    # ---------- 逐 study 比对 ----------
    max_d_list: list[float] = []
    per_class_maxd: dict[int, float] = defaultdict(float)
    n_prob_bad = n_bin_bad = n_ord_bad = 0
    studies_bad: list[dict] = []

    for k in sorted(ka):
        a, b = A[k], B[k]
        cls = sorted(a)
        va = np.round(np.array([a[c] for c in cls], dtype=float), nd)
        vb = np.round(np.array([b[c] for c in cls], dtype=float), nd)
        d = np.abs(va - vb)

        max_d_list.append(float(d.max()))
        for c, dd in zip(cls, d):
            if dd > per_class_maxd[c]:
                per_class_maxd[c] = float(dd)

        prob_ok = float(d.max()) <= tol
        bin_ok = bool(np.array_equal(va >= gate, vb >= gate))

        # study 内排序：同一套稳定键，保证并列时可比
        ord_a = sorted(range(len(cls)), key=lambda i: (-va[i], cls[i]))
        ord_b = sorted(range(len(cls)), key=lambda i: (-vb[i], cls[i]))
        ord_ok = ord_a == ord_b

        if not prob_ok:
            n_prob_bad += 1
        if not bin_ok:
            n_bin_bad += 1
        if not ord_ok:
            n_ord_bad += 1
        if not (prob_ok and bin_ok and ord_ok):
            studies_bad.append(
                {
                    "subject": k[0],
                    "study": k[1],
                    "max_dp": float(d.max()),
                    "prob_ok": prob_ok,
                    "bin_ok": bin_ok,
                    "ord_ok": ord_ok,
                }
            )

    # ---------- 跨 study·逐类排序一致性 ----------
    order_mismatch: dict[int, int] = {}
    for c in cls_global:
        ids = [k for k in sorted(ka) if c in A[k]]
        va = np.round(np.array([A[k][c] for k in ids], dtype=float), nd)
        vb = np.round(np.array([B[k][c] for k in ids], dtype=float), nd)
        ord_a = sorted(range(len(ids)), key=lambda i: (-va[i], ids[i][1]))
        ord_b = sorted(range(len(ids)), key=lambda i: (-vb[i], ids[i][1]))
        order_mismatch[c] = sum(1 for x, y in zip(ord_a, ord_b) if x != y)

    # ---------- 报告 ----------
    d_all = np.array(max_d_list) if max_d_list else np.zeros(1)
    print("=" * 78)
    print(f"基座={Path(args.base).name}   对照={Path(args.new).name}")
    print(f"ndigits={nd}  gate={gate}  tol={tol}")
    print("=" * 78)
    print(f"study 数 = {len(ka)}   每 study 类别数一致 = 是   总格数 = {len(ka) * len(cls_global)}")
    print(
        f"舍入后 |Δp|：max={d_all.max():.6g}  p50={np.percentile(d_all, 50):.6g}  "
        f"p90={np.percentile(d_all, 90):.6g}  p99={np.percentile(d_all, 99):.6g}"
    )
    print(f"舍入后 |Δp| > {tol:g} 的 study 数 = {int((d_all > tol).sum())}")
    print()
    print(f"概率不一致 study      = {n_prob_bad}")
    print(f"二值判定不一致 study  = {n_bin_bad}")
    print(f"study 内排序不一致    = {n_ord_bad}")
    print(f"**合计不一致 study    = {len(studies_bad)} / {len(ka)}**")
    print()
    print("逐类 |Δp| 最大：" + "  ".join(f"c{c}={per_class_maxd[c]:.3g}" for c in cls_global))
    print("逐类跨 study 排序错位数：" + "  ".join(f"c{c}={order_mismatch[c]}" for c in cls_global))

    if studies_bad:
        print()
        print("不一致清单（前 20）：")
        for s in studies_bad[:20]:
            print(
                f"  {s['subject']}/{s['study']}  maxΔ={s['max_dp']:.3g}  "
                f"prob_ok={s['prob_ok']} bin_ok={s['bin_ok']} ord_ok={s['ord_ok']}"
            )
        if len(studies_bad) > 20:
            print(f"  ……其余 {len(studies_bad) - 20} 个见 --json")

    ok = not studies_bad
    print()
    print(
        "[PASS] 一致性判定：不一致 0 个 study ✅"
        if ok
        else f"[FAIL] 一致性判定：不一致 {len(studies_bad)} 个 study ❌"
    )

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "ndigits": nd,
                    "gate": gate,
                    "tol": tol,
                    "n_studies": len(ka),
                    "max_abs_dp": float(d_all.max()),
                    "quantiles": {
                        "p50": float(np.percentile(d_all, 50)),
                        "p90": float(np.percentile(d_all, 90)),
                        "p99": float(np.percentile(d_all, 99)),
                    },
                    "n_prob_bad": n_prob_bad,
                    "n_bin_bad": n_bin_bad,
                    "n_ord_bad": n_ord_bad,
                    "n_mismatch": len(studies_bad),
                    "mismatches": studies_bad,
                    "per_class_maxd": {str(k): v for k, v in per_class_maxd.items()},
                    "cross_study_order_mismatch": {str(k): v for k, v in order_mismatch.items()},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[INFO] 明细已写 {args.json}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
