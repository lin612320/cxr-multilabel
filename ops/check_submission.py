#!/usr/bin/env python3
"""ops/check_submission.py —— 提交件自测器。只用标准库，不 import numpy / torch。

为什么只用标准库：自测器自己不能因为环境缺包而崩掉。npz 校验在 numpy 可用时才做，不可用就明说跳过。

三个模式
--------
    # 1) 结构校验：行数 / 每 study 10 行 / 类别 1..10 / 递增 / 数值范围 / 双 sha
    python ops/check_submission.py csv <submission.csv> [--expect-studies 1414]

    # 2) 两份 csv 逐格比对（4 位小数口径 + 原始差值都报）
    python ops/check_submission.py compare <A.csv> <B.csv> [--tol 1e-6]

    # 3) 跑作业前的预检：入口/表/npz 是否存在、emit 是否埋着 alpha<1.0 的坑
    python ops/check_submission.py preflight --emit <emit.py> --table <per_class.json> \
        [--npz <probs.npz>] [--members m1 m2 ...]

退出码：0 = 通过；2 = 不通过；3 = 自测器自身异常（此时结论无效，不许当通过）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

CLASSES = list(range(1, 11))
HEADER = ["Subject_id", "Study_id", "Predict_class", "Probability"]


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digests(path: Path) -> dict:
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {"bytes": len(raw), "raw": _sha256(raw), "lf": _sha256(lf), "crlf": _sha256(crlf),
            "has_crlf": b"\r\n" in raw, "n_crlf": raw.count(b"\r\n")}


def _rows(path: Path) -> tuple[list[str], list[dict]]:
    text = path.read_bytes().decode("utf-8-sig")
    rd = csv.DictReader(text.splitlines())
    return list(rd.fieldnames or []), list(rd)


def check_csv(path: Path, expect_studies: int = 1414) -> int:
    fails: list[str] = []
    try:
        hdr, rows = _rows(path)
    except Exception as exc:
        print(f"[FAIL] 读不了 {path}: {type(exc).__name__}: {exc}")
        return 2
    d = _digests(path)

    if hdr != HEADER:
        fails.append(f"表头不对：{hdr} != {HEADER}")

    if not rows:
        print("[FAIL] 零数据行")
        return 2

    # 每个 study 恰好 10 行、类别 1..10 齐全且不重复
    per_study: dict[str, list[int]] = {}
    bad_num = 0
    out_of_range = 0
    nan = 0
    for i, r in enumerate(rows, start=2):
        sid = (r.get("Study_id") or "").strip()
        sub = (r.get("Subject_id") or "").strip()
        if not sid or not sub:
            fails.append(f"第 {i} 行 Study_id/Subject_id 为空")
        try:
            c = int(r["Predict_class"])
            p = float(r["Probability"])
        except Exception:
            bad_num += 1
            continue
        if p != p or p in (float("inf"), float("-inf")):
            nan += 1
        if not (0.0 <= p <= 1.0):
            out_of_range += 1
        per_study.setdefault(sid, []).append(c)

    if bad_num:
        fails.append(f"{bad_num} 行 Predict_class/Probability 解析失败")
    if nan:
        fails.append(f"{nan} 个 Probability 是 NaN/Inf")
    if out_of_range:
        fails.append(f"{out_of_range} 个 Probability 越界 [0,1]")

    n_study = len(per_study)
    for sid, cs in per_study.items():
        if sorted(cs) != CLASSES:
            fails.append(f"study {sid} 的类别不是 1..10：{sorted(cs)}")
            break

    if expect_studies and n_study != expect_studies:
        fails.append(f"study 数 {n_study} != 期望 {expect_studies}")

    order = list(per_study)          # 首次出现顺序（dict 保序）
    if order != sorted(order):
        fails.append("Study_id 不是严格升序（顺序必须 = sorted(Study_id)）")

    sizes = [len(v) for v in per_study.values()]
    print(f"文件      {path}")
    print(f"字节      {d['bytes']:,}   换行 {'CRLF' if d['has_crlf'] else 'LF'}（CRLF 数 {d['n_crlf']:,}）")
    print(f"sha raw   {d['raw']}")
    print(f"sha LF    {d['lf']}")
    print(f"sha CRLF  {d['crlf']}")
    print(f"行数      {len(rows):,}（含表头 {len(rows)+1:,}）   study {n_study:,}")
    print(f"每 study  最少 {min(sizes)} 行 / 最多 {max(sizes)} 行（必须都是 10）")
    if fails:
        print("")
        for f in fails:
            print(f"[FAIL] {f}")
        return 2
    print("[OK] 结构校验通过")
    return 0


def compare(a: Path, b: Path, tol: float = 1e-6) -> int:
    fa, ra = _rows(a)
    fb, rb = _rows(b)
    if fa != fb:
        print(f"[FAIL] 表头不同：{fa} != {fb}")
        return 2
    if len(ra) != len(rb):
        print(f"[FAIL] 行数不同：{len(ra):,} != {len(rb):,}")
        return 2
    by_class: dict[int, int] = {}
    worst = 0.0
    worst_at = None
    n_bad_tol = 0
    n_bad_4dp = 0
    for i, (x, y) in enumerate(zip(ra, rb)):
        if x["Study_id"] != y["Study_id"] or x["Predict_class"] != y["Predict_class"]:
            print(f"[FAIL] 第 {i+2} 行坐标不一致：{x['Study_id']}/{x['Predict_class']} vs {y['Study_id']}/{y['Predict_class']}")
            return 2
        px, py = float(x["Probability"]), float(y["Probability"])
        delta = abs(px - py)
        if delta > 0:
            c = int(x["Predict_class"])
            by_class[c] = by_class.get(c, 0) + 1
            if delta > tol:
                n_bad_tol += 1
            if round(px, 4) != round(py, 4):
                n_bad_4dp += 1
            if delta > worst:
                worst, worst_at = delta, (x["Study_id"], c)
    print(f"比对      {len(ra):,} 行")
    print(f"变化格数  {sum(by_class.values()):,}   按类 {dict(sorted(by_class.items()))}")
    print(f"max|Δp|   {worst:.6f}   at {worst_at}")
    print(f"超 tol({tol:g}) 格数  {n_bad_tol:,}")
    print(f"4 位小数不一致格数    {n_bad_4dp:,}   ← 官方口径看这个，必须 0")
    if n_bad_4dp:
        print("[FAIL] 4 位小数口径不一致")
        return 2
    print("[OK] 两份逐格一致（4 位小数口径）")
    return 0


def preflight(emit: Path | None, table: Path | None, npz: Path | None,
              members: list[str] | None) -> int:
    fails: list[str] = []
    warns: list[str] = []

    if emit is not None:
        if not emit.exists() or emit.stat().st_size == 0:
            fails.append(f"emit 入口不存在或空：{emit}")
        else:
            src = emit.read_text(encoding="utf-8", errors="replace")
            print(f"emit      {emit}（{emit.stat().st_size:,} B）")
            # 上次挂上去秒崩的根因：emit 对 alpha<1.0 显式 NotImplementedError
            hit = "NotImplementedError" in src
            print(f"          源码含 NotImplementedError: {hit}")
            if hit:
                for ln, line in enumerate(src.splitlines(), 1):
                    if "NotImplementedError" in line:
                        print(f"          {emit.name}:{ln}: {line.strip()[:110]}")
                warns.append("emit 里有 NotImplementedError —— 确认它不会在你要传的参数上触发"
                             "（上次就是 alpha<1.0 撞这条，挂上去秒死）")
            if "--alpha" in src:
                print("          emit 接受 --alpha 参数")
                warns.append("传 --alpha 之前先跑 --limit-studies 20 冒烟，不许直接上全量")
            else:
                print("          emit 未见 --alpha 参数")

    if table is not None:
        if not table.exists() or table.stat().st_size == 0:
            fails.append(f"逐类表不存在或空：{table}")
        else:
            try:
                obj = json.loads(table.read_text(encoding="utf-8"))
            except Exception as exc:
                fails.append(f"逐类表不是合法 json：{type(exc).__name__}: {exc}")
                obj = None
            if isinstance(obj, dict):
                pc = obj.get("per_class_members", obj)
                if not isinstance(pc, dict) or not pc:
                    fails.append("逐类表里找不到 per_class_members")
                else:
                    union: set[str] = set()
                    for k, v in sorted(pc.items(), key=lambda kv: str(kv[0])):
                        if not isinstance(v, list) or not v:
                            fails.append(f"类 {k} 的成员列表为空")
                            continue
                        union |= set(v)
                    print(f"逐类表    {table}（{len(pc)} 类，并集 {len(union)} 员）")
                    print(f"          并集：{sorted(union)}")
                    if members:
                        miss = sorted(set(members) - union)
                        if miss:
                            warns.append(f"你指定要跑的成员不在表里：{miss}")

    if npz is not None and members:
        if not npz.exists():
            fails.append(f"npz 不存在：{npz}")
        else:
            try:
                import numpy as np  # noqa: PLC0415
            except Exception:
                warns.append("numpy 不可用，跳过 npz 键校验")
            else:
                try:
                    z = np.load(npz, allow_pickle=True)
                    keys = set(z.keys())
                    need = {f"{m}__probs" for m in members}
                    miss = sorted(need - keys)
                    print(f"npz       {npz.name}（{len(keys)} 键）")
                    if miss:
                        fails.append(f"npz 缺这些成员的 __probs：{miss}")
                    else:
                        print(f"          {len(need)} 个成员的 __probs 全在")
                except Exception as exc:
                    fails.append(f"npz 读不了：{type(exc).__name__}: {exc}")

    print("")
    for w in warns:
        print(f"[WARN] {w}")
    if fails:
        for f in fails:
            print(f"[FAIL] {f}")
        print("PREFLIGHT FAIL —— 不许提交")
        return 2
    print("PREFLIGHT PASS" + ("（有 WARN，按 WARN 逐条确认后再跑）" if warns else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="提交件自测器（纯标准库）")
    sub = ap.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("csv", help="结构校验一份 submission.csv")
    c.add_argument("path")
    c.add_argument("--expect-studies", type=int, default=1414)

    m = sub.add_parser("compare", help="两份 csv 逐格比对")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("--tol", type=float, default=1e-6)

    p = sub.add_parser("preflight", help="跑作业前预检")
    p.add_argument("--emit", default=None)
    p.add_argument("--table", default=None)
    p.add_argument("--npz", default=None)
    p.add_argument("--members", nargs="+", default=None)

    a = ap.parse_args()
    if a.mode == "csv":
        return check_csv(Path(a.path), a.expect_studies)
    if a.mode == "compare":
        return compare(Path(a.a), Path(a.b), a.tol)
    return preflight(Path(a.emit) if a.emit else None,
                     Path(a.table) if a.table else None,
                     Path(a.npz) if a.npz else None,
                     a.members)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("[SELFTEST-ERROR] 自测器自己崩了 → 结论无效，不许当通过")
        sys.exit(3)
