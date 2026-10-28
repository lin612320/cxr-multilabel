#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_prob_csv.py —— 从成员概率 npz + 逐类成员表，生成标准格式的概率 CSV

为什么要有这个脚本（CCG 5 要素）
------------------------------------------------------------------
[场景] 想在任何一套方案上做「后处理实验」（例如按 subject 平滑、换算子、改权重）
       都需要先把方案落成一张概率表。而 fuse_search.py 只在内部算 valid AUC，
       写完只吐 test CSV，没法拿到 valid 侧的概率表 → 后处理实验做不了。
       本机又没有真实官方 valid 标签和全量 npz，所以实验必须在服务器做，
       而服务器需要一件能复现的工具，而不是一段临时粘的命令。
[结论] 输入 (若干 npz, 逐类成员表) → 输出 (Subject_id, Study_id, Predict_class,
       Probability) 的 CSV，逐类对该类成员做等权平均，6 位小数。
       这正是现方案 77.71 的口径（逐类子集等权平均），可直接与官方提交对照。
[边界] 只做「读 npz + 按逐类表平均 + 写 CSV」。不做搜索、不做选成员、不算 AUC。
       subject 映射可选；不给就用 study_id 充当（test 侧本来就只有 study 级评估）。
[验证] tmp/test_gen_prob_csv.py：与独立重算逐值对拍、缺成员/空类/形状错全走 rc=4、
       产物能被 subject_smooth.py 以 alpha=1 逐字节读回。
[不做] 不猜测缺失成员的补位；缺成员就报错（--allow-missing 时显式降级并记录）。

用法
------------------------------------------------------------------
  python ops/gen_prob_csv.py --npz valid_plain.npz --per-class-json pick_report.json \
      --out valid_prob.csv --subject-map data/cxr_first/valid.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

NUM_CLASSES = 10
HEADER = ["Subject_id", "Study_id", "Predict_class", "Probability"]


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


def load_per_class(path: Path) -> dict[int, list[str]]:
    """吃两种格式：扁平 {"c1": [...]} 和 pick_report 的 perclass.per_class_members。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(d, dict) and "perclass" in d:
        d = d["perclass"]
    if isinstance(d, dict) and "per_class_members" in d:
        d = d["per_class_members"]
    out: dict[int, list[str]] = {}
    for k, v in d.items():
        ks = str(k).strip()
        if ks.lower().startswith("c"):
            ks = ks[1:]
        if not ks.isdigit():
            continue
        c = int(ks)
        if 1 <= c <= NUM_CLASSES:
            out[c] = [str(m) for m in v]
    return out


def load_npz(paths: list[Path]):
    import numpy as np

    probs: dict[str, "object"] = {}
    study_ids = None
    for p in paths:
        if not p.exists():
            die(f"找不到 {p}")
        d = np.load(p, allow_pickle=True)
        files = set(d.files)
        if "study_ids" in files:
            sid = [str(x) for x in d["study_ids"]]
            if study_ids is None:
                study_ids = sid
            elif study_ids != sid:
                die(f"{p.name} 的 study_ids 与前面文件不一致（顺序或集合不同）")
        for k in files:
            if not k.endswith("__probs"):
                continue
            rid = k[: -len("__probs")]
            if rid in probs:
                continue
            arr = d[k]
            if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
                die(f"{rid} 的概率形状 {arr.shape} 不是 (n, {NUM_CLASSES})")
            probs[rid] = arr
    if study_ids is None:
        die("所有 npz 里都没有 study_ids")
    if not probs:
        die("所有 npz 里都没有 *__probs")
    for rid, a in probs.items():
        if a.shape[0] != len(study_ids):
            die(f"{rid} 行数 {a.shape[0]} 与 study_ids {len(study_ids)} 不符")
    return probs, study_ids


def load_subject_map(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        head = [h.strip().lower() for h in next(r)]
        if "study_id" not in head or "subject_id" not in head:
            die(f"{path.name} 表头要含 Study_id/Subject_id，实际 {head}")
        i_s, i_j = head.index("study_id"), head.index("subject_id")
        m: dict[str, str] = {}
        for row in r:
            if len(row) <= max(i_s, i_j):
                continue
            m.setdefault(row[i_s].strip(), row[i_j].strip())
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subject-map", default=None,
                    help="含 Study_id/Subject_id 的 CSV（官方 valid.csv）；不给则用 study_id 充数")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    import numpy as np

    per_class = load_per_class(Path(args.per_class_json))
    lack = [c for c in range(1, NUM_CLASSES + 1) if c not in per_class or not per_class[c]]
    if lack:
        return fail(f"逐类表里这些类没有成员：{lack}")

    probs, study_ids = load_npz([Path(x) for x in args.npz])
    print("=" * 78)
    print(f"池 {len(probs)} 成员 / {len(study_ids):,} study")

    need = {m for ms in per_class.values() for m in ms}
    miss = sorted(need - set(probs))
    if miss:
        if not args.allow_missing:
            return fail(f"逐类表引用的成员在 npz 里没有：{miss}")
        print(f"  [WARN] 缺 {len(miss)} 个成员，按现有成员平均（口径会变）：{miss}")

    P = np.zeros((len(study_ids), NUM_CLASSES), dtype=np.float64)
    used: dict[int, list[str]] = {}
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in probs]
        if not ms:
            return fail(f"c{c} 的成员一个都不在 npz 里")
        P[:, c - 1] = np.mean([np.asarray(probs[m], dtype=np.float64)[:, c - 1]
                               for m in ms], axis=0)
        used[c] = ms

    union = sorted({m for ms in per_class.values() for m in ms})
    print(f"  并集 {len(union)} 成员：" + ", ".join(m.split('_')[0] for m in union))
    for c in range(1, NUM_CLASSES + 1):
        print(f"    c{c:<2d} {len(used[c])} 个：" + ", ".join(m.split('_')[0] for m in used[c]))

    smap = load_subject_map(Path(args.subject_map)) if args.subject_map else {}
    if smap:
        n_miss = sum(1 for s in study_ids if s not in smap)
        print(f"  subject 映射 {len(smap):,} 条；study 里缺映射 {n_miss}")
        if n_miss:
            print("    [WARN] 缺映射的 study 用自身 study_id 充当 subject（不参与平滑）")

    if not (0.0 <= P.min() and P.max() <= 1.0):
        print(f"  [WARN] 概率越界 [{P.min():.4f}, {P.max():.4f}]，写出时按 [0,1] 截断")
    P = np.clip(P, 0.0, 1.0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i, s in enumerate(study_ids):
            subj = smap.get(s, s)
            for c in range(1, NUM_CLASSES + 1):
                w.writerow([subj, s, c, f"{P[i, c-1]:.6f}"])

    raw = out.read_bytes()
    print("")
    print(f"  {out}  {len(raw)} B  {len(study_ids)*NUM_CLASSES:,} 行  "
          f"sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                               # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
