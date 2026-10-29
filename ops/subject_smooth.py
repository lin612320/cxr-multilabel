#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""subject_smooth.py —— 按 subject 对提交 CSV 的概率做组内平滑（零成本后处理）

为什么要有这个脚本（CCG 5 要素）
------------------------------------------------------------------
[场景] 线上 test 集 1,414 study / 136 subject，每 subject 平均 10.40 个 study
       （中位 6，最大 62，91.9% 的 subject 含多个 study）。
       官方 valid 只有 859 study / 228 subject = 3.77 个/subject。
       实测：同 subject 内概率标准差 0.1293，全局 0.2368 —— 组内方差只有全局的 55%，
       说明同一患者的多 study 输出高度一致，存在可利用的冗余。
[结论] 把每个 study 的概率向「同 subject 均值」收缩 ᾱ：
           p' = alpha * p + (1 - alpha) * group_stat
       alpha=1 等价于不动，alpha=0 等价于整组取同一个值。
       组内配对只占全部配对的 0.67%（约 6,650 / 999,000），
       所以压低组内分辨力的代价极小，而 99.3% 的跨组配对可能受益于去噪。
[边界] 只在「给定标签 CSV」时才能算 AUC 并给方向结论；本机没有真实官方 valid 标签，
       所以在服务器上跑。脚本本身的行为（分组、alpha 语义、写出格式）可在本机全测。
[验证] tmp/test_subject_smooth.py：alpha=1 必须逐字节等于输入；alpha=0 必须整组相等；
       单 study 的 subject 对任何 alpha 都不变；AUC 实现对拍 sklearn。
[不做] 不做逐类选权重、不做 rank、不做 stacking —— 那些方向在 valid 口径已实测为负，
       这里只动「同一 subject 内的时间冗余」这一条从没碰过的轴。

用法
------------------------------------------------------------------
  # 纯变换
  python ops/subject_smooth.py --base-csv in.csv --alpha 0.7 --out out.csv

  # 带标签评估（服务器上）
  python ops/subject_smooth.py --base-csv in.csv --labels-csv official_valid.csv \
      --grid 1.0,0.9,0.8,0.7,0.6,0.5,0.0 --out-dir reports/smooth

  # 组内统计量换成 max / median
  python ops/subject_smooth.py --base-csv in.csv --alpha 0.0 --mode max --out out.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

NUM_CLASSES = 10
CANON = {
    "subject_id": "Subject_id",
    "study_id": "Study_id",
    "predict_class": "Predict_class",
    "probability": "Probability",
}
OUT_TOL = 2e-6          # 6 位小数的写出误差上限


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    """辅助函数里的致命错误：必须用退出码 4（raise SystemExit(字符串) 是 1）。"""
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ---------------------------------------------------------------- 读写
def read_sub(path: Path):
    """读提交 CSV，返回 (原表头, rows)。rows 保持原顺序，元素是 tuple
    (Subject_id, Study_id, Predict_class, Probability)。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        idx = {CANON[h.lower()]: i for i, h in enumerate(head) if h.lower() in CANON}
        need = set(CANON.values())
        if not need <= set(idx):
            die(f"  [FAIL] 表头缺列：{sorted(need - set(idx))}，实际 {head}")
        rows = []
        for ln, r in enumerate(rd, start=2):
            if not r or all(not x.strip() for x in r):
                continue
            try:
                rows.append((r[idx["Subject_id"]].strip(),
                             r[idx["Study_id"]].strip(),
                             int(r[idx["Predict_class"]]),
                             float(r[idx["Probability"]])))
            except (ValueError, IndexError) as exc:
                die(f"  [FAIL] 第 {ln} 行解析失败：{r} ({exc})")
    return head, rows


def read_eol(path: Path) -> bytes:
    """探测输入文件用的换行符，输出必须跟随它。

    为什么必须跟随：同一个 CSV 在 Windows 检出里是 CRLF、在 Linux 检出里是 LF，
    git 的 `* text=auto eol=lf` 会在入库/检出时改换行符而不改数值。如果工具固定
    写 CRLF，那么「alpha=1 应逐字节等于底座」这条判据在 Linux 上必然失败 ——
    2026-10-28 就是被这条卡住（底座 e13a0b3f CRLF vs 检出 10ecd803 LF，
    差 14,141 字节 = 行数 × 1）。跟随输入后两边都真恒等，判据不再依赖平台。
    """
    raw = path.read_bytes()
    return b"\r\n" if b"\r\n" in raw[:8192] else b"\n"


def write_sub(path: Path, head: list[str], rows,
             eol: bytes = b"\n") -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol.decode())
        w.writerow(head)
        for subj, study, cls, p in rows:
            w.writerow([subj, study, cls, f"{p:.6f}"])
    return path.read_bytes()


# ---------------------------------------------------------------- 变换
def smooth(rows, alpha: float, mode: str):
    """p' = alpha*p + (1-alpha)*组内统计。返回新 rows 和统计信息。"""
    import numpy as np

    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, (subj, _study, cls, _p) in enumerate(rows):
        groups[(subj, cls)].append(i)

    out = list(rows)
    stat_of: dict[tuple[str, int], float] = {}
    for key, idxs in groups.items():
        vals = np.asarray([rows[i][3] for i in idxs], dtype=np.float64)
        if mode == "mean":
            stat_of[key] = float(vals.mean())
        elif mode == "max":
            stat_of[key] = float(vals.max())
        elif mode == "median":
            stat_of[key] = float(np.median(vals))
        else:                                              # noqa: TRY003
            die(f"  [FAIL] 未知 mode={mode}")

    n_single = 0
    for key, idxs in groups.items():
        # 单元素组必须原样跳过：alpha*p + (1-alpha)*p 在浮点下不恒等于 p，
        # 会让「只有一个 study 的 subject」被改掉末位，破坏恒等性和可比性。
        if len(idxs) == 1:
            n_single += 1
            continue
        g = stat_of[key]
        for i in idxs:
            subj, study, cls, p = rows[i]
            v = alpha * p + (1.0 - alpha) * g
            out[i] = (subj, study, cls, min(1.0, max(0.0, v)))

    # 注意：这里必须按 study 计，不能按行计。每 study 有 10 类，按行会把
    # 「62 个 study 的 subject」误报成 620（2026-10-28 报告第 10 节指出的口径混用）。
    studies_by_subj: dict[str, set[str]] = defaultdict(set)
    for subj, study, _c, _p in rows:
        studies_by_subj[subj].add(study)
    n_per = {s: len(v) for s, v in studies_by_subj.items()}
    info = {
        "class_groups": len(groups),          # (subject, class) 组数 = subject 数 × 10
        "subjects": len(n_per),
        "studies": len({r[1] for r in rows}),
        "single_study_subjects": sum(1 for v in n_per.values() if v == 1),
        "single_class_groups": n_single,      # 只有一个成员的 (subject,class) 组
        "max_studies_per_subject": max(n_per.values()) if n_per else 0,
    }
    return out, info


# ---------------------------------------------------------------- 评估
def load_labels(path: Path) -> dict[str, "object"]:
    """官方标签 CSV -> {study_id: 10 维 0/1 向量}。

    必须与 `src/dataset.py:load_label_map` 完全同口径，两条都是硬要求：

    1. **CSV 里出现过的每个 study 都要有条目**，哪怕它的标签是空的
       （空标签 = 一个合法的「10 类全 0」样本）。丢掉会让 AUC 虚高。
    2. 标签列可能是**分号多标签串** `'7;6;9'`，也可能每行一个单值，两种都要吃。
       只认 `.isdigit()` 会把多标签串整行丢掉。

    2026-10-28 的实际故障：旧实现用 `if not c.isdigit(): continue`，
    **真正被丢掉的是「标签为多标签串」的行** —— 一个 study 若只有这类行，
    就整条不进结果。在 859 个官方 valid study 上丢了 348 个，只剩 511 个
    参与 AUC，算出 0.829468；正确口径是 0.8212526（w02 表），差 0.0071。
    注意：曾把原因写成「全阴性 study 标签列为空」，那是错的 —— 后续独立核查
    实测该 CSV 空标签行 = 0、全阴性 study = 0，所以主因是多标签串，不是空标签。
    两条逻辑都要保留，但归因别再写错。
    """
    import numpy as np

    y: dict[str, "np.ndarray"] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        low = [h.lower() for h in head]
        if "study_id" not in low or "predict_class" not in low:
            die(f"  [FAIL] 标签表头要含 Study_id/Predict_class，实际 {head}")
        i_s, i_c = low.index("study_id"), low.index("predict_class")
        for r in rd:
            if not r or len(r) <= max(i_s, i_c):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = y.get(s)
            if v is None:                     # 先建条目，再看有没有标签
                v = np.zeros(NUM_CLASSES, dtype=np.float64)
                y[s] = v
            raw = r[i_c].strip()
            if not raw or raw.lower() in ("nan", "none", "null"):
                continue                      # 全阴性：条目已建好，保持全 0
            for p in raw.split(";"):
                p = p.strip()
                if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                    v[int(p) - 1] = 1.0
    return y


def macro_auc(rows, labels: dict, only_studies: set[str] | None = None):
    """rows 里的概率按 (study, class) 组装成矩阵，算逐类 AUC 再平均。"""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    p_of: dict[str, list[float]] = {}
    for _subj, study, cls, p in rows:
        if only_studies is not None and study not in only_studies:
            continue
        if not 1 <= cls <= NUM_CLASSES:
            die(f"  [FAIL] 类别越界 {cls}")
        p_of.setdefault(study, [0.0] * NUM_CLASSES)[cls - 1] = p

    studies = [s for s in p_of if s in labels]
    if not studies:
        return None, [], 0
    P = np.asarray([p_of[s] for s in studies], dtype=np.float64)
    Y = np.asarray([labels[s] for s in studies], dtype=np.float64)

    per = []
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        if y.min() == y.max():          # 只剩一个类别，AUC 无定义
            per.append(float("nan"))
        else:
            per.append(float(roc_auc_score(y, P[:, c])))
    ok = [v for v in per if v == v]
    return (sum(ok) / len(ok) if ok else None), per, len(studies)


def study_sizes(rows) -> dict[str, int]:
    subj_of = {s: subj for subj, s, _c, _p in rows}
    cnt: dict[str, int] = defaultdict(int)
    for s in subj_of:
        cnt[subj_of[s]] += 1
    return {s: cnt[subj_of[s]] for s in subj_of}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-csv", required=True)
    ap.add_argument("--out")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--mode", default="mean", choices=["mean", "max", "median"])
    ap.add_argument("--labels-csv")
    ap.add_argument("--allow-missing-labels", action="store_true",
                    help="标签表缺 study 时降级为 WARN（默认 FAIL，与 fuse_search 一致）")
    ap.add_argument("--expect-auc", type=float,
                    help="口径锚点：alpha=1 的 macroAUC 必须等于它，用来证明评估口径正确")
    ap.add_argument("--expect-tol", type=float, default=5e-6)
    ap.add_argument("--grid", help="逗号分隔的 alpha 列表，例如 1.0,0.8,0.6,0.4,0.0")
    ap.add_argument("--out-dir")
    ap.add_argument("--report-json")
    args = ap.parse_args()

    base = Path(args.base_csv)
    if not base.exists():
        return fail(f"找不到 {base}")
    head, rows = read_sub(base)
    raw_in = base.read_bytes()
    sha_in = hashlib.sha256(raw_in).hexdigest()
    eol = read_eol(base)
    print("=" * 78)
    print(f"底座 {base.name}  {len(rows):,} 行  sha256 {sha_in[:16]}")
    print(f"  {len({r[0] for r in rows})} subject / {len({r[1] for r in rows})} study"
          f" / {len({r[2] for r in rows})} class")

    dup = len(rows) - len({(r[1], r[2]) for r in rows})
    if dup:
        return fail(f"有 {dup} 个 (study, class) 重复行")

    sizes = study_sizes(rows)
    import numpy as np
    # 这里必须按 subject 平均（1414/136 = 10.40），不能按 study 加权（会得到 21.67）。
    # 2026-10-28 报告第 10 节已经点过我口径混用，别再让日志里出现两个都能叫
    # 「每 subject study 数」的数。
    _by_subj: dict[str, set[str]] = defaultdict(set)
    for subj, study, _c, _p in rows:
        _by_subj[subj].add(study)
    sv = np.asarray([len(v) for v in _by_subj.values()], dtype=float)
    print(f"  每 subject 的 study 数（按 subject 平均，非按 study 加权）："
          f"均值 {sv.mean():.2f} 中位 {np.median(sv):.0f} 最大 {sv.max():.0f}"
          f"  >1 个 study 的 subject 占 {100*(sv > 1).mean():.1f}%")

    labels = load_labels(Path(args.labels_csv)) if args.labels_csv else None
    if labels is not None:
        miss = sorted(s for s in sizes if s not in labels)
        print(f"  标签 {len(labels)} study；底座 {len(sizes)} study 里缺标签 {len(miss)} 个")
        if miss:
            print(f"    前 5 个缺标签：{miss[:5]}")
            if not args.allow_missing_labels:
                return fail(f"缺 {len(miss)} 个 study 的标签 —— 与 fuse_search 口径不一致，"
                            f"AUC 会虚高（全阴性样本被丢掉）。确认标签文件完整，"
                            f"或加 --allow-missing-labels 明确降级")
            print("    [WARN] --allow-missing-labels 已显式降级，AUC 口径不标准")

    # ---- 网格模式 ----
    if args.grid:
        alphas = [float(x) for x in args.grid.split(",") if x.strip()]
        out_dir = Path(args.out_dir or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        print("")
        print(f"  {'alpha':>6} {'macroAUC':>9} {'Δ':>9} {'n变':>7} {'≥4组AUC':>9} {'≥6组AUC':>9}")
        print("  " + "-" * 62)
        strata = {
            "ge4": {s for s, n in sizes.items() if n >= 4},
            "ge6": {s for s, n in sizes.items() if n >= 6},
        }
        res = []
        for a in alphas:
            new, info = smooth(rows, a, args.mode)
            rec = {"alpha": a, "mode": args.mode}
            if labels is not None:
                auc, per, n = macro_auc(new, labels)
                rec.update({"auc": auc, "per_class": per, "n_studies": n})
                s4 = macro_auc(new, labels, strata["ge4"])[0]
                s6 = macro_auc(new, labels, strata["ge6"])[0]
                rec.update({"auc_ge4": s4, "auc_ge6": s6})
                nch = sum(1 for x, y in zip(rows, new) if abs(x[3] - y[3]) > 1e-9)
                print(f"  {a:6.2f} {auc:9.6f} {'':>9} {nch:7d} "
                      f"{(f'{s4:9.6f}' if s4 else '        -')} "
                      f"{(f'{s6:9.6f}' if s6 else '        -')}")
            else:
                nch = sum(1 for x, y in zip(rows, new) if abs(x[3] - y[3]) > 1e-9)
                print(f"  {a:6.2f} {'-':>9} {'-':>9} {nch:7d} {'-':>9} {'-':>9}")
            res.append(rec)

        if labels is not None and res and res[0].get("auc"):
            ref = res[0]["auc"]
            if args.expect_auc is not None:
                dev = abs(ref - args.expect_auc)
                if dev > args.expect_tol:
                    print(f"  [FAIL] 口径锚点不符：alpha=1 算出 {ref:.6f}，"
                          f"期望 {args.expect_auc:.6f}，偏差 {dev:.2e} > {args.expect_tol:.0e}")
                    print("    → 评估口径有问题（标签覆盖、聚合方式、study 顺序），"
                          "这轮所有 alpha 结论都不可用")
                    return fail("口径锚点不符，拒绝出结论")
                print(f"  [OK] 口径锚点通过：alpha=1 = {ref:.6f}（期望 {args.expect_auc:.6f}）")
            best = max(res, key=lambda r: r["auc"] if r.get("auc") else -9)
            for r in res:
                if r.get("auc"):
                    r["delta"] = r["auc"] - ref
            # 重打带 Δ 的表
            print("")
            print(f"  {'alpha':>6} {'macroAUC':>9} {'Δ':>9}")
            print("  " + "-" * 30)
            for r in res:
                if r.get("auc"):
                    print(f"  {r['alpha']:6.2f} {r['auc']:9.6f} {r.get('delta', 0):+9.6f}")
            print("")
            print(f"  最优 alpha={best['alpha']:.2f}  AUC={best['auc']:.6f}  "
                  f"Δ={best.get('delta', 0):+.6f}")
            neg = [r for r in res if r.get("delta") is not None and r["delta"] < -1e-9]
            print(f"  {len(neg)}/{len(res)} 个 alpha 比不动作更差")
            if abs(best.get("delta", 0)) < 5e-4:
                print("  → Δ 小于 5e-4，在 0.005 的配对分辨力下与噪声无异，"
                      "不要为它花一次提交")
            else:
                print(f"  → 建议提交 alpha={best['alpha']:.2f}（Δ={best['delta']:+.6f}）")

        # 写出最优 + 对照
        picks = []
        if labels is not None and res:
            best = max(res, key=lambda r: r["auc"] if r.get("auc") else -9)
            picks = [("control_alpha1.00", 1.0, args.mode),
                     (f"best_alpha{best['alpha']:.2f}", best["alpha"], args.mode)]
        for name, a, m in picks:
            new, _info = smooth(rows, a, m)
            p = out_dir / f"{name}.csv"
            raw = write_sub(p, head, new, eol)
            same = hashlib.sha256(raw).hexdigest() == sha_in
            print(f"  写出 {p}  {len(raw)} B  {len(new):,} 行"
                  f"{'  （与底座逐字节相同 ✅）' if same else ''}")
        if args.report_json:
            Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report_json).write_text(
                json.dumps({"base": str(base), "sha256_in": sha_in, "rows": len(rows),
                            "mode": args.mode, "grid": res}, ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(f"  报告 {args.report_json}")
        return 0

    # ---- 单点模式 ----
    if args.alpha is None:
        return fail("要么给 --alpha，要么给 --grid")
    if args.out is None:
        return fail("单点模式必须给 --out")
    new, info = smooth(rows, args.alpha, args.mode)
    nch = sum(1 for x, y in zip(rows, new) if abs(x[3] - y[3]) > 1e-9)
    raw = write_sub(Path(args.out), head, new, eol)
    sha_out = hashlib.sha256(raw).hexdigest()

    print("")
    print(f"  alpha={args.alpha}  mode={args.mode}")
    print(f"  {info['subjects']} subject / {info['studies']} study"
          f"  → (subject,class) 组 {info['class_groups']:,}"
          f"，其中只有 1 个成员的组 {info['single_class_groups']:,}")
    print(f"  只有 1 个 study 的 subject 有 {info['single_study_subjects']} 个"
          f"（这些行必须逐位不变）")
    print(f"  {nch:,} / {len(rows):,} 行改变（{100*nch/len(rows):.1f}%）")
    if args.alpha >= 1.0 - 1e-12:
        if sha_out == sha_in:
            print(f"  ✅ alpha=1 与底座逐字节相同（恒等性成立，换行符 {eol!r}）")
        elif raw.replace(b"\r\n", b"\n") == raw_in.replace(b"\r\n", b"\n"):
            print("  ✅ alpha=1 数值恒等（归一化换行符后逐字节相同）")
        else:
            mx = max(abs(x[3] - y[3]) for x, y in zip(rows, new))
            print(f"  [WARN] alpha=1 逐字节不同，最大|Δ|={mx:.3e}"
                  f"（{'仅写出精度，可接受' if mx <= OUT_TOL else '异常'}）")
            if mx > OUT_TOL:
                return fail("alpha=1 却改变了数值，平滑逻辑有问题")
    # 不变量：单 study 的 subject 必须不变
    bad = 0
    for x, y in zip(rows, new):
        if sizes[x[1]] == 1 and abs(x[3] - y[3]) > 1e-12:
            bad += 1
    print(f"  单 study 的 subject 被改动的行 = {bad}（必须为 0）")
    if bad:
        return fail(f"单 study 的 subject 变了 {bad} 行")

    print(f"  {args.out}  {len(raw)} B  sha256 {sha_out}")
    if labels is not None:
        a0, _p, n0 = macro_auc(rows, labels)
        a1, per1, n1 = macro_auc(new, labels)
        print("")
        print(f"  评估 {n1} study：平滑前 {a0:.6f} → 平滑后 {a1:.6f}  Δ={a1-a0:+.6f}")
        print("  逐类：" + " ".join(f"c{i+1}:{v:.4f}" for i, v in enumerate(per1)))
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
