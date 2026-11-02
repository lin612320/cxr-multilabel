"""ops/force_swap.py — 强制替换某个成员，出提交 CSV（不经过 picker 选择）

为什么需要它：`fuse_search` 的逐类选择器会在池内重选最优解，于是「单模更强的新成员」
经常被它判成没价值（`used_new=NO`），产出的 CSV 与底座逐字节相同。
而线上两次真正的进步（1113a 的 +0.12、altA 的 +0.08）都是**强制换成员**换来的，
那次 picker 也没选。

所以这里只做一件事：**固定逐类表，只把指定成员硬换掉**，其余一字不动。

数学（关键）：底座 CSV 里每类的概率是「该类 n 个成员的均值」。
换掉其中一个成员后新均值可以精确反推，不需要重跑模型：

    new_mean = (old_mean * n - old_member_prob + new_member_prob) / n

所以只要手里有：底座 CSV + 逐类表 + 旧成员概率 + 新成员概率，就能出任意替换后的
提交文件，且未受影响的类**逐位不变**。

用法：
    python ops/force_swap.py \
        --base-csv  <77.71 那份> \
        --per-class-json <逐类表 json> \
        --npz <含旧成员概率的 npz> [<含新成员概率的 npz> ...] \
        --replace OLD_RUNID=NEW_RUNID [--replace ...] \
        --out <输出 csv>

退出码：0 成功；4 输入/校验失败（并打印具体原因）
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
PROB_TOL = 2e-6      # 反推公式的浮点容差（csv 写出精度是 6 位小数）


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def load_npz_probs(paths: list[Path], need: set[str]) -> tuple[dict, dict]:
    """从若干 npz 里把 need 里的成员概率捞出来。返回 (probs, sizes)。"""
    probs: dict[str, "object"] = {}
    sizes: dict[str, float] = {}
    for p in paths:
        if not p.exists():
            continue
        d = load_any(p)
        for rid in list(need):
            if rid in probs:
                continue
            k = f"{rid}__probs"
            if k in d.files:
                probs[rid] = d[k]
                try:
                    sizes[rid] = float(json.loads(str(d[f"{rid}__meta"]))["fp16_mb"])
                except Exception:                              # noqa: BLE001
                    sizes[rid] = float("nan")
    return probs, sizes

def load_any(p: Path):
    import numpy as np
    return np.load(p, allow_pickle=True)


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


def load_per_class(path: Path) -> dict[int, list[str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    # 吃两种格式：扁平 {c1:[...]} 和 pick_report 的 perclass.per_class_members
    if isinstance(d, dict) and "perclass" in d:
        d = d["perclass"]
    if isinstance(d, dict) and "per_class_members" in d:
        d = d["per_class_members"]
    if not isinstance(d, dict):
        raise ValueError("逐类表结构不认识")
    return {int(k[1:]): list(v) for k, v in d.items() if k.startswith("c")}


def main() -> int:
    ap = argparse.ArgumentParser(description="强制替换成员，出提交 CSV")
    ap.add_argument("--base-csv", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--npz", nargs="+", required=True,
                    help="含成员概率的 npz，可以给多个，按顺序找")
    ap.add_argument("--replace", action="append", default=[],
                    help="OLD_RUNID=NEW_RUNID，**只要逐类表里有 OLD 的类都换**，可重复")
    ap.add_argument("--class-replace", action="append", default=[],
                    help="C=OLD=NEW（C 写 8 或 c8），**只换 c 这一类**，可重复。"
                         "为什么需要它：评测是 10 个独立逐类 AUC，而 --replace 是成员级的，"
                         "会把 t02 出现在 c1/c4/c6/c8 四个位置一起换掉 —— 目标类涨了，"
                         "另外三类可能一起塌。逐类换才能只动想动的那一列。")
    ap.add_argument("--class-add", action="append", default=[],
                    help="C=MEMBER，**只给 c 这一类加一个成员**（n → n+1，均值按 "
                         "(col*n + new)/(n+1) 重算）。"
                         "为什么要区分「加」和「换」：有些类上**单个成员就比整组融合强**"
                         "（如 c8 的 i04 0.7317 vs 融合 0.7306），这时把弱成员换掉不如"
                         "把强成员加进来 —— 换成等号两边都要动，加只加一条。")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-mb", type=float, default=500.0)
    args = ap.parse_args()

    import numpy as np

    if not args.replace and not args.class_replace and not args.class_add:
        return fail("--replace / --class-replace / --class-add 至少要给一个")

    swaps = []
    for spec in args.replace:
        if "=" not in spec:
            return fail(f"--replace 格式应为 OLD=NEW，收到 {spec}")
        o, n = spec.split("=", 1)
        swaps.append((o.strip(), n.strip()))

    # (类号, 旧, 新) —— 只作用在指定的那一类
    cswaps: list[tuple[int, str, str]] = []
    for spec in args.class_replace:
        parts = spec.split("=")
        if len(parts) != 3:
            return fail(f"--class-replace 格式应为 C=OLD=NEW，收到 {spec}")
        cs, o, n = (x.strip() for x in parts)
        cs = cs.lstrip("cC")
        if not cs.isdigit() or not 1 <= int(cs) <= NUM_CLASSES:
            return fail(f"--class-replace 的类号认不出来: {spec}")
        cswaps.append((int(cs), o, n))

    # (类号, 新成员) —— 只给这一类**加**一个成员
    cadds: list[tuple[int, str]] = []
    for spec in args.class_add:
        if "=" not in spec:
            return fail(f"--class-add 格式应为 C=MEMBER，收到 {spec}")
        cs, m = spec.split("=", 1)
        cs = cs.strip().lstrip("cC")
        if not cs.isdigit() or not 1 <= int(cs) <= NUM_CLASSES:
            return fail(f"--class-add 的类号认不出来: {spec}")
        cadds.append((int(cs), m.strip()))

    # ---- 1. 底座 CSV ----
    base_csv = Path(args.base_csv)
    if not base_csv.exists():
        return fail(f"底座 CSV 不存在: {base_csv}")
    raw = base_csv.read_bytes()
    print(f"底座 {base_csv.name}  {len(raw)} B  sha256 {hashlib.sha256(raw).hexdigest()[:16]}…")

    rows = list(csv.reader(base_csv.open(encoding="utf-8")))
    if rows[0] != HEADER:
        return fail(f"底座表头不对: {rows[0]}")
    study_order: list[str] = []
    subj_of: dict[str, str] = {}
    base: dict[tuple[str, int], float] = {}
    for r in rows[1:]:
        sid, cls, pv = r[1], int(r[2]), float(r[3])
        if sid not in subj_of:
            study_order.append(sid)
            subj_of[sid] = r[0]
        base[(sid, cls)] = pv
    if len(study_order) != 1414:
        return fail(f"底座 study 数 {len(study_order)} != 1414")
    if len(base) != 1414 * NUM_CLASSES:
        return fail(f"底座行数 {len(base)} != {1414*NUM_CLASSES}")
    print(f"底座 {len(study_order)} study / {len(base):,} 个 (study,class)")

    # ---- 2. 逐类表 ----
    per_class = load_per_class(Path(args.per_class_json))
    lack = [c for c in range(1, NUM_CLASSES + 1) if c not in per_class]
    if lack:
        return fail(f"逐类表缺这些类: {lack}")

    # ---- 3. 概率与体积 ----
    old_ids = {o for o, _ in swaps} | {o for _, o, _ in cswaps}
    new_ids = ({n for _, n in swaps} | {n for _, _, n in cswaps}
               | {m for _, m in cadds})
    # 体积必须按**整个并集**取，不能只取被替换的那两个成员：
    # 2026-11-02 那次就是只取了 old|new，其余 6 个成员取不到 size → 求和变 NaN
    # → 整段 500MB 检查被静默跳过，一份从没被门卫看过的候选直接出了包。
    union_all = set(old_ids) | set(new_ids)
    for c in range(1, NUM_CLASSES + 1):
        union_all.update(per_class[c])
    probs, sizes = load_npz_probs([Path(x) for x in args.npz], union_all)
    miss = [r for r in (old_ids | new_ids) if r not in probs]
    if miss:
        return fail(f"这些成员的概率找不到: {miss}\n         在 {len(args.npz)} 个 npz 里都没命中")

    # 每个成员的 study 顺序必须与底座 CSV 一致 —— 顺序一错，概率就和 study 错配，
    # 而结果看起来完全正常。这是最难查的一类错，所以逐一对齐后硬断言。
    study_ids_new: list[str] = []
    for p in args.npz:
        pp = Path(p)
        if not pp.exists():
            continue
        d = load_any(pp)
        ids = [str(s) for s in d["study_ids"]]
        if set(ids) != set(study_order):
            return fail(f"{pp.name} 的 study 集合与底座 CSV 不一致")
        study_ids_new = ids
        break
    idx_of = {s: i for i, s in enumerate(study_ids_new)}
    order = [idx_of[s] for s in study_order]     # 把 npz 概率按底座 CSV 的行序取

    # ---- 4. 逐类替换 ----
    out_probs: dict[int, np.ndarray] = {}
    touched: list[int] = []
    for c in range(1, NUM_CLASSES + 1):
        members = per_class[c]
        n = len(members)
        base_col = np.asarray([base[(s, c)] for s in study_order], dtype=np.float64)
        col = base_col.copy()
        hit = [(o, nw) for o, nw in swaps if o in members]
        hit += [(o, nw) for cc, o, nw in cswaps if cc == c]
        if hit and len({o for o, _ in hit}) != len(hit):
            return fail(f"c{c} 里同一个旧成员被替换了两次")
        if n and any(o not in members for cc, o, _ in cswaps if cc == c):
            bad = [o for cc, o, _ in cswaps if cc == c and o not in members]
            return fail(f"c{c} 的逐类表里没有 {bad}，这一类换不动")
        changed = False
        for o, nw in hit:
            if nw in members:
                return fail(f"c{c} 里新成员 {nw.split('_')[0]} 已经在逐类表里了，替换无意义")
            old_p = np.asarray(probs[o], dtype=np.float64)[order, c - 1]
            new_p = np.asarray(probs[nw], dtype=np.float64)[order, c - 1]
            col = (col * n - old_p + new_p) / n
            changed = True
        if changed:
            touched.append(c)
        elif any(cc == c for cc, _ in cadds):
            # 「加一个成员」：n → n+1，新均值 = (col*n + new)/(n+1)
            for cc, m in cadds:
                if cc != c:
                    continue
                if m in members:
                    return fail(f"c{c} 里新成员 {m.split('_')[0]} 已经在逐类表里了，加不进去")
                new_p = np.asarray(probs[m], dtype=np.float64)[order, c - 1]
                col = (col * n + new_p) / (n + 1)
                n += 1                      # 同一类加两个也能算对
                changed = True
            if changed:
                touched.append(c)
        out_probs[c] = col

    if not touched:
        return fail("替换没有命中任何类 —— 旧成员不在逐类表里，这份等于没换")

    # ---- 5. 体积 ----
    # ⚠️ 成员级替换**不能**简单地把旧成员从并集里删掉：旧成员只要还留在别的类里，
    #    部署时就还得加载它。2026-11-02 那次就是这么把并集报小了的 ——
    #    方向是「报小」，比报大更危险。
    # 正确做法：把每一类**替换后真正会用到的成员**算出来，再取并集。
    final_members: dict[int, set[str]] = {}
    for c in range(1, NUM_CLASSES + 1):
        hit_map: dict[str, str] = {}
        for o, nw in swaps:
            if o in per_class[c]:
                hit_map[o] = nw
        for cc, o, nw in cswaps:
            if cc == c:
                hit_map[o] = nw
        ms = {hit_map.get(m, m) for m in per_class[c]}
        ms |= {m for cc, m in cadds if cc == c}
        final_members[c] = ms
    union = set()
    for ms in final_members.values():
        union |= ms
    # sizes 只对「npz 里确实有这个成员」的键有值；缺失的键和 NaN 都要当成「读不到」
    nan = sorted(m for m in union if m not in sizes or sizes[m] != sizes[m])
    print(f"  部署并集 {len(union)} 成员")
    if nan:
        # 这里必须硬失败：算不出并集体积就等于没有 500MB 门卫，
        # 而撤销机会只有一次 —— 宁可不出件，也不能出一份没核过的。
        return fail(f"这些成员体积读不到，500MB 无法核定: {[m.split('_')[0] for m in nan]}\n"
                    f"         把含这些成员的 npz 也一起传给 --npz")
    tot = sum(sizes[m] for m in union)
    print(f"  并集 {tot:.2f} MB（上限 {args.budget_mb}）")
    if tot > args.budget_mb + 1e-9:
        return fail(f"并集 {tot:.2f} MB 超预算 {args.budget_mb}")

    # ---- 6. 写 CSV + 自检 ----
    pos = {s: i for i, s in enumerate(study_order)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _eol = read_eol(Path(args.base_csv)).decode()
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=_eol)
        w.writerow(HEADER)
        for s in study_order:
            i = pos[s]
            for c in range(1, NUM_CLASSES + 1):
                v = float(np.clip(out_probs[c][i], 0.0, 1.0))
                w.writerow([subj_of[s], s, c, f"{v:.6f}"])

    # 逐行对比：受影响类必须变、未受影响类必须逐位不变
    changed = 0
    maxd = 0.0
    off = 0
    with out.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            k = (r[1], int(r[2]))
            dd = abs(float(r[3]) - base[k])
            if dd > 1e-9:
                changed += 1
                maxd = max(maxd, dd)
                if k[1] not in touched:
                    off += 1
    print("")
    print(f"  受影响类别 c{touched}（{len(touched)}/{NUM_CLASSES}）")
    print(f"  与底座相比 {changed:,} / {len(base):,} 行不同，最大|Δ|={maxd:.6f}")
    print(f"  落在未受影响类上的差异 = {off}（必须为 0）")
    if off != 0:
        return fail(f"在不该变的类上变了 {off} 行，反推公式有问题")
    if changed == 0:
        return fail("一行都没变，替换没生效")

    raw = out.read_bytes()
    nlines = sum(1 for _ in out.open(encoding="utf-8"))
    print("")
    print(f"  {out.name}  {len(raw)} B  {nlines-1} 行  sha256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
