#!/usr/bin/env python3
"""scripts/search_ensemble_clean.py — 在「干净成员」里搜 ≤500MB 的合规集成，并出提交文件。

为什么单独写一个而不是复用 search_ensemble.py
--------------------------------------------
这次的约束和上一版不同，多了三条：
  1. 只能用干净成员（纯 ImageNet / 官方数据自监督），member 清单由文件给
  2. 体积按 **fp16 落盘字节** 算（因为最终要转 fp16 才装得下）
  3. 必须同时报 **无 PA 子组** 和 **含 PA 子组** 的分数 —— 线上 test 74.8% 是无 PA 片，
     而 2026103a 那批实验证明「全体分数会把最该优化的一半稀释掉」

选模型的口径（合规）
--------------------
主目标用 **官方 valid 的整体 macro-AUC**（规则第 7 条：valid 只用于选模型）。
另外并列报两个子组，以及一个「按 valid 自身体位构成加权」的目标：
    valid 自身无 PA 占 62.5%  →  obj_B = 0.625*AUC(无PA) + 0.375*AUC(含PA)
注意：**只用 valid 自己的构成，不引用任何 test 统计**（那是灰区）。

用法（在 GPU 节点上跑，需要给成员预测一遍 official valid）
    python scripts/search_ensemble_clean.py \
        --run-ids-file experiments/batch_20261104_a/ensemble_members.txt \
        --data-dir $CXR_DATA --cache-root <cache 父目录> --results-root results \
        --out-dir results/batch_20261104_a/_ensemble \
        --test-probs results/batch_20261103_a/_infer/test_probs_clean.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import NUM_CLASSES, CXRCache, CXRDataset, compute_stats  # noqa: E402
from src.train import build_model, log  # noqa: E402

BUDGET_MB = 500.0
VALID_NO_PA_SHARE = 0.625      # 官方 valid 自身构成（实测 62.5%），不是 test 的数字


# --------------------------------------------------------------------------
# 基础
# --------------------------------------------------------------------------
def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro(probs: np.ndarray, labels: np.ndarray, rows: np.ndarray | None = None) -> float:
    p = probs if rows is None else probs[rows]
    y = labels if rows is None else labels[rows]
    v = [auc(y[:, c], p[:, c]) for c in range(NUM_CLASSES)]
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def find_ckpt(run_id: str, roots: list[Path]) -> Path | None:
    for r in roots:
        hits = sorted(r.glob(f"*/{run_id}/best.pth"))
        if hits:
            return hits[0]
    return None


@torch.no_grad()
def val_probs(ckpt: Path, data_dir: Path, cache_root: Path, device,
              batch_size: int = 64, workers: int = 4):
    """对 official valid 出 study 级概率（study 内 mean，与线上 --agg mean 一致）。"""
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    name = st.get("model_name") or st.get("config", {}).get("model")
    size = int(st.get("size") or st.get("config", {}).get("size") or 320)
    cache_dir = cache_root / f"v1_{size}"
    cache = CXRCache(cache_dir)
    mean, std = compute_stats(cache, "train")
    ds = CXRDataset(cache, "valid", None, None, train=False, mean=mean, std=std)
    model = build_model(name, NUM_CLASSES, pretrained=False, size=size).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    chunks, sidx = [], []
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers):
        x = b["image"].to(device, non_blocking=True)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        with torch.amp.autocast("cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
            chunks.append(torch.sigmoid(model(x)).float().cpu().numpy())
        sidx.append(b["study_idx"].numpy())
    ip, si = np.concatenate(chunks), np.concatenate(sidx)
    n = int(si.max()) + 1
    acc = np.zeros((n, NUM_CLASSES))
    np.add.at(acc, si, ip.astype(np.float64))
    cnt = np.bincount(si, minlength=n)
    n_par = sum(p.numel() for p in model.parameters())
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32), list(ds.study_list), \
        {"model": name, "size": size, "n_params": int(n_par),
         "fp16_mb": round(n_par * 2 / 2 ** 20, 2), "val_macro_auc": st.get("macro_auc"),
         "epoch": st.get("epoch")}


def view_groups(csv: Path) -> dict[str, set]:
    df = pd.read_csv(csv, dtype=str)
    return df.groupby("Study_id").ViewPosition.apply(
        lambda s: set(str(v) for v in s.dropna())).to_dict()


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-ids-file", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--results-root", nargs="+", default=["results"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-probs", default=None,
                    help="job_infer 产出的 test_probs_clean.npz。"
                         "不给就只出搜索结论、不出 submission.csv")
    ap.add_argument("--no-test-submission", action="store_true",
                    help="显式不出 submission.csv（即便给了 --test-probs）")
    ap.add_argument("--allow-partial-test", action="store_true",
                    help="⚠️ 危险：选中子集里有的成员没有 test 概率时，用剩下的成员凑一个 CSV。"
                         "默认关闭 —— 那会悄悄换掉集成组成，交出去的分数和报告对不上")
    ap.add_argument("--max-members", type=int, default=18,
                    help="超过这个数就退化为贪心（2^n 撑不住）")
    ap.add_argument("--topk-boot", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # utf-8-sig：成员清单是在 Windows 上编辑的，可能带 BOM。
    # 用 utf-8 读会把第一个 run_id 读成 "\ufeffg01_..."，然后"找不到成员"这种
    # 看起来像环境问题的假故障 —— 直接吃掉 BOM，别让人在这里浪费时间。
    ids = [x.strip() for x in
           Path(args.run_ids_file).read_text(encoding="utf-8-sig").splitlines()
           if x.strip() and not x.strip().startswith("#")]
    log("=" * 90)
    log(f"合规集成搜索：{len(ids)} 个候选成员   device={device}")
    log("=" * 90)

    # ---- 1. official valid 上逐个出概率 ----
    labels = None
    study_ids = None
    members, probs = [], []
    for i, rid in enumerate(ids, 1):
        ck = find_ckpt(rid, [Path(p) for p in args.results_root])
        if ck is None:
            log(f"[{i}/{len(ids)}] ❌ 找不到 {rid} —— 跳过")
            continue
        try:
            p, sids, meta = val_probs(ck, Path(args.data_dir), Path(args.cache_root), device)
        except Exception as exc:
            log(f"[{i}/{len(ids)}] ❌ {rid}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue
        if study_ids is None:
            study_ids = sids
        elif sids != study_ids:
            log(f"[{i}/{len(ids)}] ❌ {rid} 的 study 顺序不一致 —— 跳过")
            continue
        # 标签：从 valid.csv 取
        members.append({"run_id": rid, **meta})
        probs.append(p)
        log(f"[{i}/{len(ids)}] ✅ {rid}  {meta['model']}@{meta['size']}  "
            f"fp16={meta['fp16_mb']}MB  ckpt_val={meta['val_macro_auc']}")

    if not members:
        log("[FAIL] 没有任何成员可用")
        return 2
    P = np.stack(probs)                      # (M, N, 10)
    from src.dataset import load_label_map
    lm = load_label_map(Path(args.data_dir) / "cxr_first" / "valid.csv")
    labels = np.stack([lm[s] for s in study_ids]).astype(np.float32)
    n_study = len(study_ids)

    vg = view_groups(Path(args.data_dir) / "cxr_first" / "valid.csv")
    no_pa = np.array([not ("PA" in vg.get(s, set())) for s in study_ids])
    log("")
    log(f"official valid {n_study} study；无 PA {int(no_pa.sum())} ({no_pa.mean()*100:.1f}%)")

    # ---- 2. 单模三口径 ----
    log("")
    log("单个成员的三口径 macro-AUC")
    log(f"{'run_id':<44}{'全体':>8}{'无PA':>8}{'含PA':>8}{'fp16MB':>8}")
    for i, m in enumerate(members):
        a = macro(P[i], labels)
        an = macro(P[i], labels, np.where(no_pa)[0])
        ah = macro(P[i], labels, np.where(~no_pa)[0])
        m.update({"auc_all": a, "auc_nopa": an, "auc_hapa": ah})
        log(f"{m['run_id']:<44}{a:>8.4f}{an:>8.4f}{ah:>8.4f}{m['fp16_mb']:>8.1f}")

    # ---- 3. 子集搜索 ----
    M = len(members)
    sizes = np.array([m["fp16_mb"] for m in members])
    idx_np = np.where(no_pa)[0]
    idx_hp = np.where(~no_pa)[0]
    log("")
    log(f"开始搜索：{M} 个成员 → {'全子集 2^M-1' if M <= args.max_members else '贪心'}"
        f"  （预算 {BUDGET_MB:.0f} MB，按 fp16）")

    rows = []
    if M <= args.max_members:
        sumP = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
        cands = []
        for r in range(1, M + 1):
            for combo in itertools.combinations(range(M), r):
                mb = float(sizes[list(combo)].sum())
                if mb > BUDGET_MB:
                    continue
                avg = P[list(combo)].mean(axis=0)
                cands.append((combo, mb, macro(avg, labels)))
        log(f"  合法子集（含体积约束）{len(cands)} 个")
        cands.sort(key=lambda x: -x[2])
    else:
        chosen, cur = [], np.zeros((n_study, NUM_CLASSES))
        cands = []
        for _ in range(M):
            best = None
            for j in range(M):
                if j in chosen:
                    continue
                if sizes[chosen + [j]].sum() > BUDGET_MB:
                    continue
                avg = (cur * len(chosen) + P[j]) / (len(chosen) + 1)
                a = macro(avg, labels)
                if best is None or a > best[0]:
                    best = (a, j, avg)
            if best is None:
                break
            a, j, avg = best
            chosen.append(j)
            cur = avg
            cands.append((tuple(chosen), float(sizes[chosen].sum()), a))
        log(f"  贪心得到 {len(cands)} 个前缀")

    # ---- 4. top-K 补子组分数 + 患者簇 bootstrap ----
    def sub_score(combo):
        avg = P[list(combo)].mean(axis=0)
        return (avg, macro(avg, labels, idx_np), macro(avg, labels, idx_hp))

    top = cands[:args.topk_boot]
    detailed = []
    for combo, mb, a in top:
        avg, an, ah = sub_score(combo)
        detailed.append({"members": [members[j]["run_id"] for j in combo],
                         "fp16_mb": round(mb, 1),
                         "auc_all": round(a, 5),
                         "auc_nopa": round(an, 5),
                         "auc_hapa": round(ah, 5),
                         "obj_B_valid_share": round(VALID_NO_PA_SHARE * an
                                                    + (1 - VALID_NO_PA_SHARE) * ah, 5)})
    detailed.sort(key=lambda x: -x["auc_all"])
    log("")
    log("Top 候选（主目标 = 全体 valid macro-AUC）")
    log(f"{'全体':>9}{'无PA':>9}{'含PA':>9}{'obj_B':>9}{'fp16MB':>8}  成员")
    for d in detailed[:10]:
        log(f"{d['auc_all']:>9.4f}{d['auc_nopa']:>9.4f}{d['auc_hapa']:>9.4f}"
            f"{d['obj_B_valid_share']:>9.4f}{d['fp16_mb']:>8.1f}  "
            f"{len(d['members'])}个: {','.join(x.split('_')[0] for x in d['members'])}")

    best = detailed[0]
    bestB = max(detailed, key=lambda x: x["obj_B_valid_share"])

    # ------------------------------------------------------------------
    # 4.5 先把报告落盘 —— 搜索结论绝对不能因为"出 CSV 失败"而一起丢掉。
    # 2026-10-24 的教训：原来是先出 CSV、后写 report，结果新增成员的 test 概率
    # 缺失导致 KeyError，15340 个子集白算一遍，_ensemble/ 目录空的，
    # 只剩 train.log 里的 Top-10 文本。
    # ------------------------------------------------------------------
    report = {"n_members": M, "study": n_study,
              "valid_no_pa_share": float(no_pa.mean()),
              "members": members, "top": detailed,
              "submissions": [], "submission_skipped": []}
    report_path = out / "ensemble_report.json"

    def flush_report() -> None:
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")

    flush_report()
    log("")
    log(f"搜索结论已先落盘 -> {report_path}（后面出 CSV 失败也不会丢）")

    # ------------------------------------------------------------------
    # 5. 出 test 提交（能出就出，出不了就明确跳过并说明原因）
    # ------------------------------------------------------------------
    if not args.test_probs:
        log("")
        log("[skip] 没给 --test-probs，本批只出搜索结论，不出 submission.csv")
        report["submission_skipped"].append({"reason": "未提供 --test-probs"})
        flush_report()
    elif args.no_test_submission:
        log("")
        log("[skip] 指定了 --no-test-submission，只出搜索结论")
        report["submission_skipped"].append({"reason": "指定 --no-test-submission"})
        flush_report()
    elif not Path(args.test_probs).exists():
        log("")
        log(f"[skip] --test-probs 指向的文件不存在：{args.test_probs}")
        report["submission_skipped"].append(
            {"reason": f"文件不存在: {args.test_probs}"})
        flush_report()
    else:
        tp = np.load(args.test_probs, allow_pickle=True)
        have = set(tp.files)
        t_ids = [str(s) for s in tp["study_ids"]]
        log("")
        log(f"test 概率里有 {sum(1 for k in have if k.endswith('__probs'))} 个成员")
        miss_global = [m["run_id"] for m in members
                       if f"{m['run_id']}__probs" not in have]
        if miss_global:
            log(f"⚠️ 这些成员没有 test 概率（本批新训的成员通常没跑过 test 推理）：")
            for x in miss_global:
                log(f"     - {x}")

        # 列格式沿用**已经被平台接受过**的那一版：Subject_id, Study_id, Predict_class, Probability。
        # 答疑 #21 说「Subject_id 不用包含」，即不必须，但没禁止；既然历史提交带着它被正常评分，
        # 就不要为了少一列去冒格式风险。
        test_csv = Path(args.data_dir) / "cxr_first" / "test.csv"
        subj_of: dict[str, str] = {}
        if test_csv.exists():
            d = pd.read_csv(test_csv, dtype=str)
            subj_of = d.groupby("Study_id").Subject_id.first().to_dict()

        for tag, sel in (("best_overall", best), ("best_objB", bestB)):
            missing = [rid for rid in sel["members"] if f"{rid}__probs" not in have]
            if missing and not args.allow_partial_test:
                # 绝不用"剩下的成员"凑一个 CSV —— 那会悄悄换掉集成组成，
                # 交出去的分数和报告里写的不是一回事。
                log("")
                log(f"[skip] {tag}: 选中子集里有 {len(missing)} 个成员没有 test 概率")
                for x in missing:
                    log(f"         - {x}")
                log(f"       → 不出 submission.csv。要出这次，先给这些成员跑一次 test 推理"
                    f"（scripts/collect_member_probs.py）。")
                report["submission_skipped"].append(
                    {"tag": tag, "reason": "缺 test 概率", "missing": missing})
                flush_report()
                continue

            avg = np.mean([tp[f"{rid}__probs"] for rid in sel["members"]], axis=0)
            df = pd.DataFrame({
                "Subject_id": [subj_of.get(s, "") for s in t_ids
                               for _ in range(NUM_CLASSES)],
                "Study_id": np.repeat(t_ids, NUM_CLASSES),
                "Predict_class": np.tile(np.arange(1, NUM_CLASSES + 1), len(t_ids)),
                "Probability": avg.reshape(-1).astype(np.float64),
            })
            path = out / f"submission_{tag}.csv"
            df.to_csv(path, index=False, float_format="%.6f")
            log("")
            log(f"[{tag}] 成员 {len(sel['members'])}  fp16 合计 {sel['fp16_mb']} MB")
            log(f"         valid 全体 {sel['auc_all']:.4f}  无PA {sel['auc_nopa']:.4f}  "
                f"含PA {sel['auc_hapa']:.4f}")
            log(f"         -> {path}  ({path.stat().st_size / 1024:.0f} KB, {len(df)} 行)")
            report["submissions"].append(
                {"tag": tag, **sel, "csv": str(path), "rows": int(len(df))})
            flush_report()

    log("")
    log(f"明细 -> {report_path}")
    log("=" * 90)
    log("⚠️ 体积只算了权重（fp16）。延迟必须在目标机器上实测：")
    log("   A100 上先按 mean ≤25ms 自检（×3.5 ≈ 88ms，留 12% 余量），再到 T4 复核。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(3)
