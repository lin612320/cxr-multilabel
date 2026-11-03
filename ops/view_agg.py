"""ops/view_agg.py —— 零参数、按体位做 study 内聚合

为什么是这个方向
================
2026-11-03 实测：subject 平滑 α=0.80 线上 **77.88**（+0.16），而我预估 77.80 ——
低估约 2 倍。原因是 valid 3.77 study/患者、test 10.40，**收益随 test 自身结构放大**。

十次线上实测里只有这一条本地能预测线上；前面所有「换成员 / 改聚合 / 重训」
的线上表现都是抽签（seed 双胞胎 −0.013/−0.008 已判死）。区别在于：
**它的收益来自 test 自身的结构，不是从 valid 上拟合出来的东西。**

所以下一条同类的、还没做过的 test 结构是**体位**：

    线上 test 的 ViewPosition：AP 1090 / PA 402 / LATERAL 370 / LL 217 / 空 139
    → 侧位（LATERAL + LL，同一体位的两种写法）占 217+370 = 587 / 2,218 = **26.5%**
    而 valid 的无 PA 占 62.5%，构成明显不同（我们自己早先的估算是
    「test 68.5% AP-only vs 本地 46%」，判它值 −0.02~0.03，但从来没实测过）。

现在 study 内是把**所有图**等权平均。侧位片是完全不同的投影，一个主要在正位上
学到东西的模型在侧位上系统性更差 —— 把它平均进去等于**稀释正位信号**。
而 test 的侧位比例比 valid 高，所以这个稀释在 test 上更重。

这一批测的就是：**丢掉侧位（或按体位分组再混合）能不能涨**。零参数、不拟合、
只依赖 test 自带的 ViewPosition 元数据。

两组体位
========
`src/dataset.py` 的 VIEW_NAMES = ("AP","PA","LATERAL","LL","OTHER") → 0..4。
**LATERAL 与 LL 是同一体位（左侧位）的两种写法**（样本格式说明里写明），
所以这里必须合并，否则会被当成两类、把同一体位的样本拆散：

    FRONTAL = AP(0) | PA(1)
    LATERAL = LATERAL(2) | LL(3)
    OTHER   = OTHER(4)

候选规则（全部零参数，除了 blend 的一个 w）
    all           现状：所有图等权平均
    frontal_only  只用正位；没有正位就退回全部
    lateral_only  只用侧位（对照，预期很差）
    drop_other    有正位或侧位时丢掉 OTHER
    blend_w       w·frontal_mean + (1−w)·lateral_mean（只在两者都有的 study 上），
                  单边的 study 用自己那一支的均值

纪律
====
- **同一个规则作用于全部 10 个类**，不做逐类选择。逐类选就是过拟合，
  这一点在 1124_c 已经付过学费（10 类 CI 全跨 0）。
- 只有**全局** valid 增益为正的规则才会出件；出件时再叠加 α 平滑。
- 出件的底座必须是线上 77.88 那份的 study 顺序与换行符。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
HEADER = ["Subject_id", "Study_id", "Predict_class", "Probability"]

FRONTAL, LATERAL, OTHER = 0, 1, 2
VIEW_GROUPS = {0: FRONTAL, 1: FRONTAL, 2: LATERAL, 3: LATERAL, 4: OTHER}
GROUP_NAMES = {FRONTAL: "frontal", LATERAL: "lateral", OTHER: "other"}


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


def load_npz(path: Path, suffix: str = "__img"):
    d = np.load(path, allow_pickle=True)
    for k in ("study_idx", "view_idx"):
        if k not in d.files:
            die(f"{path.name} 里没有 {k} —— 采集时要用 --save-image-level，"
                f"且必须传 view_map（旧版 collect 不存体位，要重采）")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    view = np.asarray(d["view_idx"], dtype=np.int64)
    study_ids = [str(s) for s in d["study_ids"]]
    rid_img = {k[: -len(suffix)]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.endswith(suffix)}
    if not rid_img:
        die(f"{path.name} 里没有 <rid>{suffix}（试过 suffix={suffix!r}）")
    n_img = len(sidx)
    if len(view) != n_img:
        die(f"view_idx 长度 {len(view)} 与图数 {n_img} 不一致")
    for rid, a in rid_img.items():
        if a.shape != (n_img, NUM_CLASSES):
            die(f"{rid} 图级形状 {a.shape} != ({n_img},{NUM_CLASSES})")
    uniq = sorted(set(int(v) for v in view))
    if uniq == [4] or not set(uniq) - {4}:
        die(f"{path.name} 的 view_idx 全是 OTHER(4) —— 采集时 view_map 没传进去，重采")
    return rid_img, study_ids, sidx, view


def view_group(view_idx: np.ndarray) -> np.ndarray:
    return np.array([VIEW_GROUPS[int(v)] for v in view_idx], dtype=np.int64)


def study_view_mix(sidx: np.ndarray, vg: np.ndarray, n_study: int):
    """每个 study 有哪些体位组：返回 (has_frontal, has_lateral, has_other, n_img)。"""
    hf = np.zeros(n_study, dtype=bool)
    hl = np.zeros(n_study, dtype=bool)
    ho = np.zeros(n_study, dtype=bool)
    cnt = np.zeros(n_study, dtype=np.int64)
    np.logical_or.at(hf, sidx, vg == FRONTAL)
    np.logical_or.at(hl, sidx, vg == LATERAL)
    np.logical_or.at(ho, sidx, vg == OTHER)
    np.add.at(cnt, sidx, 1)
    return hf, hl, ho, cnt


def _masked_mean(rid_img, members, c, sidx, n_study, keep: np.ndarray | None = None):
    """「先对每个成员的 study 内图取均值，再对成员等权平均」——**就是部署口径**。

    返回 (均值, 有有效图?)。分母是**该 study 在图集里被保留的图数**，
    分子**只对该成员求和**，最后再除以成员数。

    ⚠️ 2026-11-03 的教训：第一版把「成员的和」直接除以「图数」、忘了再除成员数，
    于是每个类的列被整体放大 len(members) 倍（c8 有 4 个成员 ⇒ 均值被顶到 1.0）。
    valid 上**完全看不出来**，因为每类乘一个常数是保序变换、AUC 一位不变
    （0.821252 照样对）；只有落到 CSV 里才暴露成 mean 0.79 vs 0.42。
    所以这道除法必须由「成员数」显式出现，不能靠分母碰巧对上。
    """
    acc = np.zeros(n_study)
    den = np.zeros(n_study)
    if keep is not None:
        np.add.at(den, sidx, keep.astype(np.float64))
    else:
        np.add.at(den, sidx, 1.0)
    for m in members:
        p = rid_img[m][:, c - 1]
        num = np.zeros(n_study)
        np.add.at(num, sidx, p if keep is None else np.where(keep, p, 0.0))
        acc += num / np.maximum(den, 1.0)
    return acc / max(len(members), 1), den > 0


def _group_mean(rid_img, members, c, sidx, vg, n_study, want: int, fallback_all: bool):
    """某一体位组在某类的 study 级均值；该 study 没有这一组时按 fallback 规则填。"""
    out, ok = _masked_mean(rid_img, members, c, sidx, n_study, keep=(vg == want))
    if fallback_all:
        allmean, _ = _masked_mean(rid_img, members, c, sidx, n_study)
        out = np.where(ok, out, allmean)
    return out, ok


def columns(rid_img, per_class, study_ids, sidx, vg, n_study, rule: str,
            w: float = 0.5) -> dict:
    """按规则算每一类的 study 级概率列。返回 {c: (n_study,)}。"""
    out = {}
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in rid_img]
        if not ms:
            die(f"c{c} 的成员一个都不在 npz 里")
        allmean, _ = _masked_mean(rid_img, ms, c, sidx, n_study)

        if rule == "all":
            out[c] = allmean
            continue
        if rule == "frontal_only":
            out[c] = _group_mean(rid_img, ms, c, sidx, vg, n_study, FRONTAL, True)[0]
            continue
        if rule == "lateral_only":
            out[c] = _group_mean(rid_img, ms, c, sidx, vg, n_study, LATERAL, True)[0]
            continue
        if rule == "drop_other":
            # 有正位或侧位时只在这两类里平均；全是 OTHER 就退回全部
            keep = (vg == FRONTAL) | (vg == LATERAL)
            m2, ok2 = _masked_mean(rid_img, ms, c, sidx, n_study, keep=keep)
            out[c] = np.where(ok2, m2, allmean)
            continue
        if rule.startswith("blend"):
            # 允许 "blend0.25" 这种把 w 写在规则名里的写法（CLI 表格就是这样产生的），
            # 这样 CLI 打印出来的规则名可以直接回灌、不必另传 w。
            try:
                w = float(rule[len("blend"):])
            except ValueError:
                pass
            f, okf = _group_mean(rid_img, ms, c, sidx, vg, n_study, FRONTAL, False)
            l, okl = _group_mean(rid_img, ms, c, sidx, vg, n_study, LATERAL, False)
            both = okf & okl
            only_f = okf & ~okl
            only_l = okl & ~okf
            v = np.where(both, w * f + (1 - w) * l, np.where(only_f, f,
                       np.where(only_l, l, allmean)))
            out[c] = v
            continue
        die(f"未知规则 {rule}")
    return out


def macro_auc(cols: dict, Y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    v = []
    for c in range(1, NUM_CLASSES + 1):
        y = Y[:, c - 1]
        if 0 < y.sum() < len(y):
            v.append(float(roc_auc_score(y, cols[c])))
    return float(np.mean(v)) if v else float("nan")


def write_submission_like_base(base_csv: Path, scores: np.ndarray,
                               study_ids: list[str], out_csv: Path) -> Path:
    raw = base_csv.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:8192] else "\n"
    rows = list(csv.reader(base_csv.open(encoding="utf-8-sig")))
    if rows[0] != HEADER:
        die(f"底座表头不对: {rows[0]}")
    pos = {s: i for i, s in enumerate(study_ids)}
    order, subj = [], {}
    for r in rows[1:]:
        if r[1] not in subj:
            order.append(r[1])
            subj[r[1]] = r[0]
    miss = [s for s in order if s not in pos]
    if miss:
        die(f"底座里有 {len(miss)} 个 study 不在分数表里（例 {miss[:3]}）")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(HEADER)
        for s in order:
            i = pos[s]
            for c in range(1, NUM_CLASSES + 1):
                w.writerow([subj[s], s, c,
                            f"{float(np.clip(scores[i, c-1], 0.0, 1.0)):.6f}"])
    return out_csv


def csv_diff(a: Path, b: Path) -> dict:
    """两份提交表逐 (study, class) 比概率，用来验证「重造链」能不能复现线上件。"""
    def load(p: Path):
        out = {}
        with p.open(encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            next(rd)
            for r in rd:
                if len(r) < 4:
                    continue
                out[(r[1].strip(), int(r[2]))] = float(r[3])
        return out
    la, lb = load(a), load(b)
    keys = set(la) & set(lb)
    only_a, only_b = len(set(la) - set(lb)), len(set(lb) - set(la))
    if not keys:
        return {"n": 0, "max_abs": None, "mean_abs": None,
                "only_a": only_a, "only_b": only_b}
    d = np.array([abs(la[k] - lb[k]) for k in keys])
    return {"n": len(keys), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "only_a": only_a, "only_b": only_b}


def main() -> int:
    ap = argparse.ArgumentParser(description="按体位做 study 内聚合（零参数）")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--test-npz", default=None)
    ap.add_argument("--valid-suffix", default="__img",
                    help="图级概率的键后缀：__img（非 TTA，默认）或 __img_tta（部署口径）")
    ap.add_argument("--test-suffix", default=None, help="缺省跟 --valid-suffix 一致")
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--base-csv", default=None, help="写 CSV 时按它的 study 顺序与换行符")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.80,
                    help="选出的规则之后叠一层 subject 平滑（线上 77.88 用的就是 0.80）")
    ap.add_argument("--blend-grid", default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--emit", default="none", choices=["none", "best"])
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ops.alpha_vs_k import load_labels, load_subject_map, smooth

    d = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
    pcm = d.get("per_class_members") or d.get("perclass", {}).get("per_class_members")
    per_class = {}
    for k, v in pcm.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            per_class[int(ks)] = list(v)
    if len(per_class) != NUM_CLASSES:
        return fail(f"逐类表只解析出 {len(per_class)} 类")

    rid, ids, sidx, view = load_npz(Path(args.valid_npz), args.valid_suffix)
    t_suffix = args.test_suffix or args.valid_suffix
    n_study = len(ids)
    vg = view_group(view)
    lab = load_labels(Path(args.labels_csv))
    subj = load_subject_map(Path(args.labels_csv))
    keep = [i for i, s in enumerate(ids) if s in lab]
    if len(keep) != n_study:
        return fail(f"valid 有 {n_study-len(keep)} 个 study 没标签")
    Y = np.stack([lab[s] for s in ids])

    print("=" * 78)
    print(f"valid {n_study} study / {len(view)} 图")
    print("=" * 78)

    # ---- 体位构成 ----
    def composition(tag, sidx_, view_, ids_):
        v = view_group(view_)
        dist = {GROUP_NAMES[g]: int((v == g).sum()) for g in (FRONTAL, LATERAL, OTHER)}
        n = len(v)
        hf, hl, ho, cnt = study_view_mix(sidx_, v, len(ids_))
        mixed = int((hf & hl).sum())
        fo = int((hf & ~hl).sum())
        lo = int((hl & ~hf).sum())
        oo = int((~hf & ~hl).sum())
        print(f"  [{tag}] 图 {n}："
              + "  ".join(f"{k} {c} ({c/n*100:.1f}%)" for k, c in dist.items()))
        print(f"         study {len(ids_)}：只有正位 {fo} / 只有侧位 {lo} / 两者都有 {mixed}"
              f" / 全 OTHER {oo}"
              f"（多图 study {int((cnt>1).sum())}，均 {cnt.mean():.2f} 图/study）")
        return {"images": dist, "front_only": fo, "lateral_only": lo,
                "mixed": mixed, "other_only": oo}

    comp_v = composition("valid", sidx, view, ids)
    comp_t = None
    if args.test_npz:
        rid_t, ids_t, sidx_t, view_t = load_npz(Path(args.test_npz), t_suffix)
        comp_t = composition("test", sidx_t, view_t, ids_t)

    # ---- 规则表 ----
    print("")
    print("规则（同一规则作用于全部 10 类，不逐类选）")
    print(f"  {'规则':<16}{'valid macro':>13}{'Δ':>12}{'侧面 study 受影响':>18}")
    base = macro_auc(columns(rid, per_class, ids, sidx, vg, n_study, "all"), Y)
    rows = [{"rule": "all", "macro": base, "delta": 0.0}]
    print(f"  {'all（现状）':<16}{base:>13.6f}{0.0:>+12.6f}{'—':>18}")
    grid = [float(x) for x in args.blend_grid.split(",") if x.strip()]
    cand = [("frontal_only", 0.0), ("lateral_only", 0.0), ("drop_other", 0.0)]
    cand += [(f"blend{w:.2f}", w) for w in grid]
    hf, hl, _, _ = study_view_mix(sidx, vg, n_study)
    for rule, w in cand:
        m = macro_auc(columns(rid, per_class, ids, sidx, vg, n_study, rule, w), Y)
        rows.append({"rule": rule, "macro": m, "delta": m - base, "w": w})
        print(f"  {rule:<16}{m:>13.6f}{m-base:>+12.6f}{int((hl).sum()):>18}")
    best = max(rows, key=lambda r: r["macro"])
    print("")
    print(f"  → 最优规则 {best['rule']}  Δ={best['delta']:+.6f}")
    if best["delta"] <= 0:
        print("  → 没有规则超过现状；体位这条轴**判死**，不出件")

    # ---- 复现校验：把 rule=all + α 重造一遍，和底座（线上件）逐格比 ----
    # 这是这批实验最要紧的一道自检：如果「重采 → all 规则 → α 平滑」不能复现底座，
    # 那么后面任何规则相对 all 的 Δ 都不能代表线上。
    repro = None
    if args.test_npz and args.base_csv:
        vt = view_group(view_t)
        subj_of = load_subject_map(Path(args.base_csv))

        def _build(rule: str, w: float):
            cc = columns(rid_t, per_class, ids_t, sidx_t, vt, len(ids_t), rule, w)
            sc = np.stack([cc[c] for c in range(1, NUM_CLASSES + 1)], axis=1)
            if args.alpha < 1.0:
                sm = smooth({c: sc[:, c - 1] for c in range(1, NUM_CLASSES + 1)},
                            ids_t, subj_of, args.alpha)
                sc = np.stack([sm[c] for c in range(1, NUM_CLASSES + 1)], axis=1)
            return sc

        pa = write_submission_like_base(Path(args.base_csv), _build("all", 0.5), ids_t,
                                        out / f"repro_all_a{args.alpha:.2f}.csv")
        diff = csv_diff(Path(args.base_csv), pa)
        sha_a = hashlib.sha256(pa.read_bytes()).hexdigest()
        exact = (diff["max_abs"] is not None and diff["max_abs"] == 0.0)
        print("")
        print("复现校验（rule=all + α 与底座逐格比）")
        print(f"  {pa.name}  sha={sha_a[:16]}  比对格数 {diff['n']}")
        if diff["max_abs"] is not None:
            print(f"  max|Δ|={diff['max_abs']:.3e}  mean|Δ|={diff['mean_abs']:.3e}"
                  f"  仅底座有 {diff['only_a']} / 仅本件有 {diff['only_b']}")
        print("  " + ("✅ 逐位复现底座 —— 重造链与线上件一致，Δ 可直接信"
                      if exact else
                      "⚠️ 没有逐位复现（TTA/采集差异），Δ 仍以同链内部比较为准，"
                      "但线上兑现率存在不确定性"))
        repro = {"csv": str(pa), "sha256": sha_a, "exact": exact, **diff}

    # ---- 出件 ----
    cands = []
    if args.emit == "best" and best["delta"] > args.min_gain and best["rule"] != "all":
        if not (args.test_npz and args.base_csv):
            print("  ⚠️ 缺 --test-npz / --base-csv，只报数不出件")
        else:
            sc = _build(best["rule"], best.get("w", 0.5))
            p = write_submission_like_base(
                Path(args.base_csv), sc, ids_t,
                out / f"attn_view_{best['rule'].replace('.', '')}_a{args.alpha:.2f}.csv")
            raw = p.read_bytes()
            d_base = csv_diff(Path(args.base_csv), p)
            print(f"  ✅ {p.name}  {len(raw):,} B  sha={hashlib.sha256(raw).hexdigest()[:16]}")
            print(f"     与底座 max|Δ|={d_base['max_abs']:.3e}")
            cands.append({"rule": best["rule"], "csv": str(p),
                          "valid_delta": round(best["delta"], 6),
                          "alpha": args.alpha,
                          "max_abs_vs_base": d_base["max_abs"],
                          "sha256": hashlib.sha256(raw).hexdigest()})

    rep = {"valid_composition": comp_v, "test_composition": comp_t,
           "valid_suffix": args.valid_suffix, "test_suffix": t_suffix,
           "baseline_valid": base, "rules": rows, "best": best,
           "alpha": args.alpha, "min_gain": args.min_gain,
           "reproduction_check": repro, "candidates": cands}
    (out / "view_agg_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("")
    print(f"  报告 {out/'view_agg_report.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                                   # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
