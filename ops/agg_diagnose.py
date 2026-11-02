#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""agg_diagnose.py —— 给「study 内聚合方式」这条轴定价

背景（为什么需要这个脚本）
------------------------------------------------------------------
提交件是 **study 级**概率。测试集 2,218 张图 / 1,414 个 study ≈ 1.57 图/study。
一张 study 的多张图怎么聚合成一个概率，直接决定提交值 —— 但整条链上它被写死成 mean：

  src/train.py:1743   选 best.pth 用 cfg.agg（g04/k01/k04/m02 是 **max**，i05/t02/w02 是 mean）
  scripts/collect_member_probs.py:135   存 npz 用 **mean**
  submit/code/utils.py:312 agg_study_mean   提交用 **mean**

也就是说 7 个部署成员里有 4 个是「在 max 口径下被选为最优」的，提交时却按 mean 使用；
而所有历史融合结论也都是在 mean 口径下求出来的。这个错配从未被检查过。

本脚本做三件事
------------------------------------------------------------------
1. **定价**：算图级 macro-AUC 与 study 级 mean AUC 的差。图级是「不可提交的上界」
   （提交必须是 study 级），差值就是聚合这一步损耗掉的排序能力。
2. **对比**：同一批成员，study 级分别用 mean / max / per-member（各自训练口径）聚合，
   再用逐类成员表融合，比较 macro-AUC。
3. **锚点**：--expect-auc 用来验证口径。study-mean 融合必须等于现方案的分
   （w02 表 = 0.8212526），对不上说明标签或聚合实现有问题，直接退出。

用法
------------------------------------------------------------------
  python ops/agg_diagnose.py --npz valid_img.npz --labels-csv $CXR_DATA/cxr_first/valid.csv \
      --per-class-json ops/perclass_w02.json --expect-auc 0.8212526 --out report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

NUM_CLASSES = 10


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ---------------------------------------------------------------- 标签
def load_labels(path: Path) -> dict[str, np.ndarray]:
    """官方标签 CSV -> {study_id: 10 维 0/1}。

    与 src/dataset.py:load_label_map 同口径：按 Study_id 为**每个出现过的 study**
    建条目（空标签=全 0）+ 解析分号多标签串。
    2026-10-28 的故障就是只认纯数字，把多标签串整行丢掉，859 个 study 里丢了 348。
    """
    y: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        low = [h.lower() for h in head]
        if "study_id" not in low or "predict_class" not in low:
            die(f"标签表头要含 Study_id/Predict_class，实际 {head}")
        i_s, i_c = low.index("study_id"), low.index("predict_class")
        for r in rd:
            if not r or len(r) <= max(i_s, i_c):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = y.get(s)
            if v is None:
                v = np.zeros(NUM_CLASSES, dtype=np.float64)
                y[s] = v
            raw = r[i_c].strip()
            if not raw or raw.lower() in ("nan", "none", "null"):
                continue
            for p in raw.split(";"):
                p = p.strip()
                if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                    v[int(p) - 1] = 1.0
    return y


def macro_auc(P: np.ndarray, Y: np.ndarray, tag: str = "") -> tuple[float, list]:
    """逐类 AUC 再平均。单类只有一个取值的类跳过（AUC 未定义）。"""
    from sklearn.metrics import roc_auc_score

    if P.shape != Y.shape:
        die(f"形状不符 {P.shape} vs {Y.shape} {tag}")
    per = []
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        per.append(float("nan") if y.min() == y.max() else float(roc_auc_score(y, P[:, c])))
    ok = [v for v in per if v == v]
    return (float(sum(ok) / len(ok)) if ok else float("nan")), per


# ---------------------------------------------------------------- 聚合
def agg_study(img: np.ndarray, sidx: np.ndarray, n_study: int, how: str) -> np.ndarray:
    """图级 (n_img,10) -> study 级 (n_study,10)。how ∈ {mean, max}。"""
    out = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    if how == "mean":
        np.add.at(out, sidx, img.astype(np.float64))
        cnt = np.bincount(sidx, minlength=n_study).astype(np.float64)
        return out / np.maximum(cnt, 1)[:, None]
    if how == "max":
        np.maximum.at(out, sidx, img.astype(np.float64))
        return out
    die(f"未知聚合 {how}")


def fuse(per_member: dict[str, np.ndarray], per_class: dict[int, list[str]],
         names: list[str]) -> np.ndarray:
    """按逐类成员表融合：每类对该类成员取等权平均。"""
    n = next(iter(per_member.values())).shape[0]
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in per_member]
        if not ms:
            die(f"c{c} 的成员一个都不在 npz 里")
        out[:, c - 1] = np.mean([per_member[m][:, c - 1] for m in ms], axis=0)
    return out


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="含 <rid>__img / study_idx 的 npz")
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--per-class-json", default=None,
                    help="逐类成员表；给了才算融合口径对比")
    ap.add_argument("--expect-auc", type=float, default=None,
                    help="锚点：study-mean 融合的 macro-AUC 必须等于它")
    ap.add_argument("--expect-tol", type=float, default=5e-6)
    ap.add_argument("--agg-map", default="",
                    help="手工指定训练口径，格式 g04=max,k01=max,i05=mean；"
                         "不给则优先读 npz 里的 agg_trained")
    ap.add_argument("--out", default=None, help="写 report.json")
    args = ap.parse_args()

    d = np.load(Path(args.npz), allow_pickle=True)
    if "study_idx" not in d.files:
        return fail("npz 里没有 study_idx —— 采集时要用 --save-image-level")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    study_ids = [str(s) for s in d["study_ids"]]
    n_study = len(study_ids)
    n_img = len(sidx)

    print("=" * 78)
    print(f"npz {Path(args.npz).name}  {n_img:,} 图 / {n_study:,} study"
          f"  ≈ {n_img / max(n_study, 1):.2f} 图/study")

    rid_img = {k[: -len("__img")]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.endswith("__img")}
    if not rid_img:
        return fail("npz 里没有任何 <rid>__img —— 采集时要用 --save-image-level")
    for rid, a in rid_img.items():
        if a.shape != (n_img, NUM_CLASSES):
            die(f"{rid} 图级形状 {a.shape} 不是 ({n_img},{NUM_CLASSES})")

    # 训练口径：优先 npz 里的 agg_trained，其次 --agg-map
    manual = {}
    if args.agg_map:
        for kv in args.agg_map.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                manual[k.strip()] = v.strip().lower()
    agg_of: dict[str, str] = {}
    for rid in rid_img:
        how = None
        mk = f"{rid}__meta"
        if mk in d.files:
            try:
                how = json.loads(str(d[mk])).get("agg_trained")
            except Exception:                                  # noqa: BLE001
                how = None
        if not how:
            short = rid.split("_")[0]
            how = manual.get(short) or manual.get(rid)
        agg_of[rid] = str(how).lower() if how in ("mean", "max") else "mean"

    labels = load_labels(Path(args.labels_csv))
    keep = [i for i, s in enumerate(study_ids) if s in labels]
    miss = n_study - len(keep)
    print(f"标签 {len(labels)} study；study 里缺标签 {miss}")
    if miss and args.expect_auc is not None:
        return fail(f"缺 {miss} 个 study 的标签，锚点校验没有意义")
    Y = np.asarray([labels[study_ids[i]] for i in keep])

    # ---- 1) 逐成员：图级 vs study-mean vs study-max ----
    print("")
    print(f"  {'成员':<12}{'训练agg':>8}{'图级AUC':>10}{'study-mean':>12}{'study-max':>11}"
          f"{'图级-mean':>11}")
    print("  " + "-" * 65)
    rows = []
    for rid in sorted(rid_img):
        img = rid_img[rid]
        y_img = np.asarray([labels[study_ids[j]] for j in sidx])      # 图沿用所属 study 的标签
        a_img, _ = macro_auc(img, y_img, "img")
        s_mean = agg_study(img, sidx, n_study, "mean")
        s_max = agg_study(img, sidx, n_study, "max")
        a_mean, _ = macro_auc(s_mean[keep], Y, "mean")
        a_max, _ = macro_auc(s_max[keep], Y, "max")
        rows.append({"rid": rid, "agg_trained": agg_of[rid],
                     "auc_image": a_img, "auc_study_mean": a_mean, "auc_study_max": a_max})
        print(f"  {rid.split('_')[0]:<12}{agg_of[rid]:>8}{a_img:>10.6f}{a_mean:>12.6f}"
              f"{a_max:>11.6f}{a_img - a_mean:>+11.6f}")

    # ---- 2) 融合口径对比 ----
    fused = None
    if args.per_class_json:
        pj = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
        pc = pj.get("per_class_members") or pj.get("perclass", {}).get("per_class_members")
        if not pc:
            die("per-class json 里找不到 per_class_members")
        per_class = {}
        for k, v in pc.items():
            ks = str(k).strip().lstrip("cC")
            if ks.isdigit():
                per_class[int(ks)] = list(v)

        def build(how_map: dict[str, str]) -> dict[str, np.ndarray]:
            out = {}
            for rid, img in rid_img.items():
                out[rid] = agg_study(img, sidx, n_study, how_map[rid])
            return out

        need = {m for ms in per_class.values() for m in ms}
        lack = sorted(need - set(rid_img))
        if lack:
            print(f"\n  [WARN] 逐类表引用的成员缺图级概率：{[m.split('_')[0] for m in lack]}")
            print(f"         融合只按现有成员平均，口径会变，结果仅供参考")

        cands = {
            "study-mean（现状）": {r: "mean" for r in rid_img},
            "study-max（全部）": {r: "max" for r in rid_img},
            "per-member（各自训练口径）": agg_of,
        }
        print("")
        print("  融合后 macro-AUC（逐类成员表，成员内等权）：")
        print("  " + "-" * 65)
        frows = {}
        for tag, hm in cands.items():
            pm = build(hm)
            P = fuse(pm, per_class, list(rid_img))
            a, _ = macro_auc(P[keep], Y, tag)
            frows[tag] = a
            print(f"  {tag:<28}{a:.6f}")
        # 图级上界的融合（不可提交，仅作参照）
        y_img = np.asarray([labels[study_ids[j]] for j in sidx])
        Pf = np.zeros((n_img, NUM_CLASSES), dtype=np.float64)
        for c in range(1, NUM_CLASSES + 1):
            ms = [m for m in per_class[c] if m in rid_img]
            if ms:
                Pf[:, c - 1] = np.mean([rid_img[m][:, c - 1] for m in ms], axis=0)
        a_up, _ = macro_auc(Pf, y_img, "image-level")
        print(f"  {'图级融合（上界，不可提交）':<28}{a_up:.6f}")

        cur = frows["study-mean（现状）"]
        if args.expect_auc is not None:
            dev = abs(cur - args.expect_auc)
            if dev > args.expect_tol:
                print(f"\n  [FAIL] 口径锚点不符：study-mean 融合 {cur:.7f}，"
                      f"期望 {args.expect_auc:.7f}，偏差 {dev:.2e}")
                return fail("口径不对，上面的对比都不可用")
            print(f"\n  [OK] 口径锚点通过：study-mean 融合 = {cur:.7f}")

        print("")
        print("  ── 结论 ──")
        print(f"  聚合损耗（图级 − study-mean）= {a_up - cur:+.6f}")
        for tag in ("study-max（全部）", "per-member（各自训练口径）"):
            print(f"  {tag} 相对现状 = {frows[tag] - cur:+.6f}")
        fused = {"current": cur, "image_upper": a_up, **{k: v for k, v in frows.items()}}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"npz": str(args.npz), "n_img": int(n_img), "n_study": int(n_study),
             "members": rows, "fused": fused,
             "agg_of": agg_of}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  报告 {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
