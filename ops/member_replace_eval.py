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
- 给 macro Δ = Σ(逐类 Δ)/**9**（官方主指标只算前 9 类，c10 No Finding 不计分，
  见 2026-11-06 17:xx 群答疑与 `ops/metrics.py`）；
- 只有当**计分类上的 Δ 总和 ≥ 0** 时才建议换 —— 换掉一个成员是全局动作，
  不能因为一类涨就整体换；c10 涨得再多也不加分，忽略。
- 10 类口径只作对照打印，不再作为判据。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (  # noqa: E402
    ALL_CLASSES,
    EVAL_CLASSES,
    delta_sum,
    macro_delta,
)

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


def _read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_study, i_cls, i_subj = (head.index("study_id"), head.index("predict_class"),
                                  head.index("subject_id"))
        rows = []
        for r in rd:
            if len(r) <= max(i_study, i_cls, i_subj):
                continue
            rows.append((r[i_study].strip(), r[i_subj].strip(), r[i_cls].strip()))
    return rows


def load_labels(path: Path, probe_ids):
    """返回 (lab, subj, mode)。

    长表里 Study_id / Subject_id 两列语义容易写反。这里两种解释都建一份，
    用 `probe_ids`（npz 里的 study 列表）的命中数选对的那份，并打印选择了哪种。
    - mode="study"：键 = Study_id，subj 映射到 Subject_id（语义正确）
    - mode="subject"：键 = Subject_id，subj 映射到 Study_id（历史行为）
    """
    rows = _read_rows(path)
    maps = {"study": ({}, {}, 1), "subject": ({}, {}, 1)}  # mode -> (lab, subj, 1)
    for study, subject, raw in rows:
        for mode in ("study", "subject"):
            key = study if mode == "study" else subject
            other = subject if mode == "study" else study
            lab, smap, _ = maps[mode]
            v = lab.setdefault(key, np.zeros(NUM_CLASSES))
            smap[key] = other
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        v[int(p) - 1] = 1.0

    probe = list(probe_ids)
    hits = {m: sum(1 for s in probe if s in maps[m][0]) for m in maps}
    best = max(hits, key=lambda m: hits[m])
    if hits[best] == 0:
        die(f"{len(probe)} 个 study 在标签里一个都没命中（两种列解释都试过）"
            f"；示例 ids={probe[:3]}，标签首行键={list(maps['study'][0])[:3]}")
    if best == "subject" and hits["study"] == 0:
        print(f"  [WARN] 标签按 Subject_id 命中（{hits['subject']}/{len(probe)}）——"
              f"说明 npz 的 study_ids 实际是 subject 级，患者分组将退化为单元素组")
    print(f"  标签命中：按键=Study_id {hits['study']}/{len(probe)} ｜ "
          f"按键=Subject_id {hits['subject']}/{len(probe)} → 采用 {best}")
    return maps[best][0], maps[best][1], best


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

    lab, subj, _mode = load_labels(Path(args.labels_csv), ids)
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

    deltas = {r["class"]: r["delta"] for r in rows}
    tot9, tot10 = delta_sum(deltas, EVAL_CLASSES), delta_sum(deltas, ALL_CLASSES)
    m9, m10 = macro_delta(deltas, EVAL_CLASSES), macro_delta(deltas, ALL_CLASSES)
    ignored = sorted(set(deltas) - set(EVAL_CLASSES))

    print("")
    print(f"  逐类 Δ 总和：计分 {len(EVAL_CLASSES)} 类 = {tot9:+.6f}"
          f"（全部 {NUM_CLASSES} 类 = {tot10:+.6f}）"
          + (f"；不计分类 {ignored} 的 Δ 已忽略" if ignored else ""))
    print(f"  macro Δ：9 类 = {m9:+.6f}（官方口径）  10 类 = {m10:+.6f}（仅对照）")
    print(f"  换算展示分：9 类 ×100 ≈ {m9 * 100:+.3f} ｜ 10 类 ×100 ≈ {m10 * 100:+.3f}")
    verdict = "可以换" if tot9 >= 0 else "不能换（计分类总和为负，换掉整体会掉）"
    print(f"  判定：{verdict}")

    rep = {"old": args.old, "new": args.new, "classes": rows,
           "delta_sum_eval9": tot9, "delta_sum_all10": tot10,
           "macro_delta_eval9": m9, "macro_delta_all10": m10,
           "eval_classes": list(EVAL_CLASSES), "ignored_classes": ignored,
           "verdict": verdict, "bootstrap": args.bootstrap,
           "note": "官方主指标只算前 9 类（c10 不计分）。判据是计分类 Δ 总和 ≥ 0；"
                   "10 类口径仅作对照，不得用于决策。"}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告 {p}")
    return 0 if tot9 >= 0 else 3


if __name__ == "__main__":
    sys.exit(main())
