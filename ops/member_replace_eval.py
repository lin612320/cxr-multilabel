"""ops/member_replace_eval.py —— 「把一个成员全局换掉」到底值多少（逐类 + macro + CI）

为什么需要这个而不是逐类 sweep
==============================
`agg_diagnose --per-class-sweep` 每次只看**一个类**的换/加，且每个类只保留 top-5 变体。
b1124t 就卡在这：

  · c5 单类「k01 → s04_e12_s999」Δ +0.004587，ci95 下界 > 0（第一次过门卫）
  · 但 `force_swap` 的 500MB 并集门卫**阻止单类替换生效**：
    7 成员 fp16 已占 **479.11 MB**，只要 k01 还留在别的类里，并集就还是
    479.11 + 58.0 = **537.12 MB** > 500（日志实测正是 537.12）。
  · 能过体积门卫的唯一形态是**把 k01 从所有类里换掉**：
    479.11 − 53.08 + 58.0 = **484.03 MB** ✅

所以需要的读数是：「OLD 在它出现的**每一个类**上换成 NEW 的 Δ 之和」，
而不是某一类的单个最优变体。本脚本就是算这个，且带按患者的配对 bootstrap。

判定
====
- 逐类给 Δ 与 ci95；
- 给 macro Δ = Σ(逐类 Δ)/10；
- 只有当 macro Δ ≥ 0（且最好 CI 不跨 0）时才建议换 —— 因为换掉一个成员是
  **全局动作**，不能因为一类涨就整体换。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
IMG = "__img"
PROBS = "__probs"


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


def load_npz(paths):
    """返回 (rid -> (n_img,10) 或 (n_study,10), study_ids, sidx)。优先 __img。"""
    img, prb, ids, sidx = {}, {}, None, None
    for p in paths:
        d = np.load(p, allow_pickle=True)
        cur = [str(s) for s in d["study_ids"]] if "study_ids" in d.files else None
        if cur is not None:
            if ids is None:
                ids = cur
                if "study_idx" in d.files:
                    sidx = np.asarray(d["study_idx"], dtype=np.int64)
            elif cur != ids:
                die(f"{p} 的 study_ids 与前面不一致")
        for k in d.files:
            if k.endswith(IMG):
                img.setdefault(k[: -len(IMG)], np.asarray(d[k], dtype=np.float64))
            elif k.endswith(PROBS):
                prb.setdefault(k[: -len(PROBS)], np.asarray(d[k], dtype=np.float64))
    return img, prb, ids, sidx


def study_mean(M, sidx, n_study):
    if M.shape[0] == n_study:
        return M
    if sidx is None or M.shape[0] != len(sidx):
        die(f"成员概率形状 {M.shape} 既不是 study 级也不是图级")
    acc = np.zeros((n_study, M.shape[1]))
    cnt = np.bincount(sidx, minlength=n_study).astype(np.float64)
    np.add.at(acc, sidx, M)
    return acc / np.maximum(cnt, 1.0)[:, None]


def load_labels(path: Path):
    lab, subj = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s, i_c, i_st = (head.index("study_id"), head.index("predict_class"),
                          head.index("subject_id"))
        for r in rd:
            if len(r) <= max(i_s, i_c, i_st):
                continue
            s = r[i_st].strip()
            if not s:
                continue
            v = lab.setdefault(s, np.zeros(NUM_CLASSES))
            subj[s] = r[i_s].strip()
            raw = r[i_c].strip()
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        v[int(p) - 1] = 1.0
    return lab, subj


def auc(x, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


def main() -> int:
    ap = argparse.ArgumentParser(description="把某成员全局换掉值多少")
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--bootstrap", type=int, default=400)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    img, prb, ids, sidx = load_npz([Path(p) for p in args.npz])
    n_study = len(ids)
    if not img and not prb:
        die("npz 里没有成员概率")
    cols = {}
    for rid in set(list(img) + list(prb)):
        M = img.get(rid)
        if M is None or M.shape[0] != n_study:
            M = prb.get(rid, M)
        cols[rid] = study_mean(M, sidx, n_study)

    pj = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
    pc = pj.get("per_class_members") or pj["perclass"]["per_class_members"]
    per_class = {}
    for k, v in pc.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            per_class[int(ks)] = list(v)

    lab, subj = load_labels(Path(args.labels_csv))
    miss = [s for s in ids if s not in lab]
    if miss:
        die(f"{len(miss)} 个 study 没标签")
    Y = np.stack([lab[s] for s in ids])

    for m in (args.old, args.new):
        if m not in cols:
            die(f"成员 {m} 不在 npz 里（有：{sorted(cols)[:6]}…）")

    where = [c for c in range(1, NUM_CLASSES + 1) if args.old in per_class[c]]
    print(f"  {args.old} 出现在 {len(where)} 个类：{where}")
    if not where:
        die(f"{args.old} 不在任何类里，没什么可换")

    gmap = {}
    for i, s in enumerate(ids):
        gmap.setdefault(subj.get(s, s), []).append(i)
    groups = [np.array(v) for v in gmap.values() if len(v) > 1]
    rng = np.random.RandomState(0)

    rows, tot, tot_boot = [], 0.0, []
    for c in where:
        ms = [m for m in per_class[c] if m in cols]
        if args.old not in ms:
            continue
        p_old = np.mean([cols[m][:, c - 1] for m in ms], axis=0)
        ms_new = [args.new if m == args.old else m for m in ms]
        p_new = np.mean([cols[m][:, c - 1] for m in ms_new], axis=0)
        y = Y[:, c - 1]
        a_old, a_new = auc(p_old, y), auc(p_new, y)
        d = a_new - a_old
        tot += d
        # 按患者的配对 bootstrap（只在目标类上）
        bs = []
        for _ in range(args.bootstrap):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True)
                                  for g in groups]) if groups else None
            if idx is None or len(np.unique(y[idx])) < 2:
                continue
            bs.append(auc(p_new[idx], y[idx]) - auc(p_old[idx], y[idx]))
        ci = ([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
              if bs else None)
        rows.append({"class": c, "members": ms, "auc_old": a_old, "auc_new": a_new,
                     "delta": d, "ci95": ci})
        tot_boot.append(bs)
        ci_s = ("[%+.5f, %+.5f]" % (ci[0], ci[1])) if ci else "—"
        print(f"  c{c:<2} {len(ms)} 成员  {a_old:.5f} → {a_new:.5f}  "
              f"Δ {d:+.6f}  ci95 {ci_s}")

    macro = tot / NUM_CLASSES
    print("")
    print(f"  合计（仅这 {len(rows)} 类）Δ = {tot:+.6f}  ⇒  macro Δ = {macro:+.6f}")
    print(f"  换算展示分：×100 ≈ {macro * 100:+.3f}")
    verdict = "可以换" if tot >= 0 else "不能换（总和为负，换掉整体会掉）"
    print(f"  判定：{verdict}")

    rep = {"old": args.old, "new": args.new, "classes": rows,
           "delta_sum": tot, "macro_delta": macro, "verdict": verdict,
           "bootstrap": args.bootstrap,
           "note": "只有总和 ≥ 0 才建议全局替换；单类过门卫不足以支撑全局动作"}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告 {p}")
    return 0 if tot >= 0 else 3


if __name__ == "__main__":
    sys.exit(main())
