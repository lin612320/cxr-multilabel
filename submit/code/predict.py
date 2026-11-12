#!/usr/bin/env python3
"""code/predict.py — 从原始图片目录生成 submission.csv。

用法
----
    python predict.py --data-root <数据根> --model-dir <model/> --out submission.csv

    # 复现校验：和历史上被接受的 submission.csv 逐位对比
    python predict.py --data-root <数据根> --model-dir <model/> \\
        --out /tmp/repro.csv --verify-against submission.csv

    # 冒烟（只跑 20 个 study，不写正式文件）
    python predict.py --data-root <数据根> --model-dir <model/> \\
        --out /tmp/smoke.csv --limit-studies 20

输入输出口径
------------
* 输入 = 主办方原始数据（`test.csv` + `test/subject_x/study_x/pic_x.jpg`），
  **不依赖我们训练期的 npy 缓存** —— 复测机器上不会有缓存。
* 输出 = 官方格式 csv：`Subject_id, Study_id, Predict_class, Probability`，
  每个 study 固定 10 行，utf-8 无 BOM，`\\n` 换行，6 位小数。
* study 顺序 = `sorted(Study_id)`，与历史被接受版本逐字节一致。

分数口径（不写进代码也会被问，所以写在这里）
--------------------------------------------
官方 valid 859 study macro-AUC：
    本文件产出的逐类融合  0.82208   ← 线上 77.51
    同为这 7 个成员统一平均 0.81602
    最强单模 v01(e6,s42)  0.80540
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# code/ 目录即工作目录时 import 兄弟模块；被别处 import 时也能找到
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from utils import (ALPHA, BLEND_W, NUM_CLASSES, Inferencer, agg_study_mean,  # noqa: E402
                   agg_study_mean_max, fuse_per_class, index_images,
                   load_per_class_json, locate_layouts, log, postprocess_study,
                   read_meta_csv, read_submission_csv, union_members,
                   write_submission_csv)

#: JPEG 1/4 尺度解码的目标边长，由 `--draft` 设置；None = 全解码。
#: 做成模块级是为了不把参数一路穿过 run_predict 的 15 个位置参数 —— 那里已经够长了，
#: 再加一个 boolean 位置参数是给未来自己埋雷。
_DRAFT_SIZE: int | None = None


def build_study_table(test_csv: Path, img_index: dict[str, Path],
                      limit_studies: int = 0
                      ) -> tuple[list[str], list[str], list[list[Path]], list[str]]:
    """按 test.csv 建 (study_ids, subjects, 每 study 的图路径, 被跳过的 dicom)。

    study 顺序 = sorted(Study_id)：历史被接受的 submission.csv 就是这个顺序，
    保持不变才能做逐字节复现校验。

    为什么按 dicom 逐张核对而不是按目录扫：test.csv 是权威清单。目录里多一张
    图（例如残留文件）不该悄悄进推理，少一张图必须报出来而不是算进分母。
    """
    meta = read_meta_csv(test_csv)
    study_of: dict[str, str] = {}
    imgs_of: dict[str, list[str]] = {}
    missing: list[str] = []
    for r in meta:
        dic = str(r["Dicom_id"]).strip()
        sid = str(r["Study_id"]).strip()
        sub = str(r.get("Subject_id", "")).strip()
        study_of.setdefault(sid, sub)
        if dic not in img_index:
            missing.append(dic)
            continue
        imgs_of.setdefault(sid, []).append(dic)

    study_ids = sorted(study_of)
    empty = [s for s in study_ids if not imgs_of.get(s)]
    if empty:
        raise RuntimeError(
            f"{len(empty)} 个 study 一张图都没找到，例如 {empty[:3]} —— "
            f"图片目录与 test.csv 不匹配，停下而不是输出半份提交")
    if missing:
        # 有图缺但是 study 仍有图：允许继续，但必须让操作者看见
        log(f"  ⚠️  test.csv 里 {len(missing)} 个 Dicom_id 在目录里找不到，"
            f"例如 {missing[:3]}（这些图不参与推理）")
    if limit_studies:
        study_ids = study_ids[:int(limit_studies)]

    subjects = [study_of[s] for s in study_ids]
    paths = [[img_index[d] for d in imgs_of[s]] for s in study_ids]
    return study_ids, subjects, paths, missing


def run_predict(data_root: Path, model_dir: Path, out: Path,
                members: list[str] | None, batch_size: int, fp16: bool,
                limit_studies: int, verify_against: Path | None,
                per_class_json: Path | None = None,
                blend_w: float = 1.0, alpha: float = 1.0,
                best: dict[str, str] | None = None,
                beta: float = 0.0, dump_probs: Path | None = None,
                accel: str = "none") -> int:
    t0 = time.perf_counter()
    test_csv, img_dir = locate_layouts(data_root)
    log("=" * 78)
    log("PREDICT")
    log("=" * 78)
    log(f"  数据根   {data_root}")
    log(f"  test.csv {test_csv}")
    log(f"  图片目录 {img_dir}")
    log(f"  权重目录 {model_dir}")

    img_index = index_images(img_dir)
    log(f"  目录内图片 {len(img_index):,} 张")
    study_ids, subjects, study_paths, _ = build_study_table(
        test_csv, img_index, limit_studies)
    n_img = sum(len(p) for p in study_paths)
    log(f"  study {len(study_ids):,}   图 {n_img:,}   "
        f"平均每 study {n_img / max(1, len(study_ids)):.2f} 张")

    per_class = load_per_class_json(per_class_json) if per_class_json else None
    if per_class is not None:
        # 外部 json 给了表就以它为准：成员清单 = 这张表的并集，避免两处真值打架
        need = sorted({m for v in per_class.values() for m in v})
        if members:
            extra = sorted(set(members) - set(need))
            if extra:
                log(f"  ⚠️ --members 里这些不在逐类表中，不会被用到：{extra}")
        use = need
        log(f"  逐类成员表 {per_class_json}")
    else:
        use = members or union_members()
    log(f"  成员 {len(use)} 个（逐类子集的并集）")
    infer = Inferencer(model_dir, use, fp16=fp16, per_class=per_class,
                       draft_size=_DRAFT_SIZE, accel=accel).load(verbose=True)

    # 拉平成一个图列表，同时记录每张图属于第几个 study
    flat: list[Path] = []
    sidx: list[int] = []
    for k, ps in enumerate(study_paths):
        for p in ps:
            flat.append(p)
            sidx.append(k)
    log(f"\n  开始前向：{len(flat):,} 图 × {len(use)} 成员")
    t1 = time.perf_counter()
    img_probs = infer.predict_paths(flat, batch_size=batch_size)
    log(f"  前向完成 {time.perf_counter() - t1:.1f}s")

    sidx_arr = np.asarray(sidx, dtype=np.int64)

    # ---- 诊断用：把「图→study」的两列原始概率落成 npz（不影响 csv）----
    # 2026-11-07 用途：与历史 77.90 参照件差 3.328e-03，需要在不重跑前向的前提下
    # 穷举 (blend_w, alpha, 平滑口径) 找到精确解。落了这份 npz，后续所有变体都是
    # 秒级的 numpy 运算，不用再占 GPU。
    if dump_probs:
        _dp: dict[str, np.ndarray] = {
            "study_ids": np.asarray(study_ids, dtype=object),
            "subjects": np.asarray(subjects, dtype=object),
            "n_images": np.asarray([len(p) for p in study_paths], dtype=np.int64),
        }
        for rid, p in img_probs.items():
            mm, xx = agg_study_mean_max(p, sidx_arr, len(study_ids))
            _dp[f"{rid}__mean"] = mm.astype(np.float32)
            _dp[f"{rid}__max"] = xx.astype(np.float32)
        _dp["members"] = np.asarray(sorted(img_probs), dtype=object)
        np.savez_compressed(dump_probs, **_dp)
        log(f"  已落诊断 npz: {dump_probs} "
            f"({Path(dump_probs).stat().st_size / 1024:.0f} KB)")

    # 后处理全部收敛到 utils.postprocess_study 一个入口：
    #   ① 图→study（mean / max 各一列）② 逐类融合 + blend ③ β 偏向最强成员 ④ 患者平滑
    # 三个参数都默认关闭（1.0 / 0.0），结果与旧路径（纯 mean、无平滑）逐位相同。
    log(f"\n  后处理 blend_w={blend_w:g}  beta={beta:g}  alpha={alpha:g}")
    if best:
        log("  逐类最强成员：" + "  ".join(f"{k}={v}" for k, v in sorted(best.items())))
    study_probs = postprocess_study(img_probs, sidx_arr, len(study_ids),
                                    infer.per_class, subjects,
                                    w=blend_w, alpha=alpha,
                                    best=best, beta=beta)

    out = Path(out)
    write_submission_csv(out, study_ids, subjects, study_probs)
    log(f"\n  -> {out}  ({out.stat().st_size / 1024:.0f} KB, "
        f"{len(study_ids) * NUM_CLASSES:,} 行)")

    # ---- 自检：逐类打印分布，明显异常（全 0 / 全 1 / NaN）必须看见 ----
    log("")
    for c in range(NUM_CLASSES):
        col = study_probs[:, c]
        log(f"  c{c + 1:<2} mean={col.mean():.4f} min={col.min():.4f} "
            f"max={col.max():.4f}")
    if not np.isfinite(study_probs).all():
        log("[FAIL] 概率含 NaN/Inf")
        return 2

    rc = 0
    if verify_against is not None:
        rc = verify_reproduction(out, Path(verify_against), study_ids)
    log(f"\n  总耗时 {time.perf_counter() - t0:.1f}s")
    log("PREDICT OK" if rc == 0 else "PREDICT OK 但复现校验未通过")
    return rc


def verify_reproduction(new_csv: Path, ref_csv: Path,
                        study_ids: list[str], tol: float = 1e-6) -> int:
    """与历史 submission.csv 对比。

    比什么、不比什么：
      · 比**同一套 study 的概率值**（这是"复现同一份提交"的定义）
      · 不比行顺序之外的东西：行顺序已经固定为 sorted(Study_id)，若不同说明口径变了
    容差 1e-6 = csv 的写出精度。超过说明数值路径真的变了，不是浮点抖动。
    """
    ref_ids, ref_probs = read_submission_csv(ref_csv)
    new_idx, ref_idx = {}, {s: i for i, s in enumerate(ref_ids)}
    for i, s in enumerate(study_ids):
        new_idx[s] = i
    common = [s for s in ref_ids if s in new_idx]
    log("")
    log("=" * 78)
    log(f"REPRODUCE CHECK   vs {ref_csv}")
    log("=" * 78)
    if not common:
        log("  [FAIL] 两份文件的 Study_id 完全不相交")
        return 2
    if len(common) != len(ref_ids) or len(common) != len(study_ids):
        log(f"  ⚠️  study 覆盖不一致：ref {len(ref_ids)} / new {len(study_ids)} "
            f"/ 交集 {len(common)}（--limit-studies 时会这样，正式跑不该）")
    _, new_probs = read_submission_csv(new_csv)
    a = np.stack([new_probs[new_idx[s]] for s in common])
    b = np.stack([ref_probs[ref_idx[s]] for s in common])
    diff = np.abs(a - b)
    worst = float(diff.max())
    n_bad = int((diff > tol).sum())
    log(f"  比对 {len(common)} study × {NUM_CLASSES} 类")
    log(f"  最大绝对差 {worst:.3e}   超容差({tol:g})元素 {n_bad}")
    if n_bad:
        k = int(np.unravel_index(np.argmax(diff), diff.shape)[0])
        log(f"  最差 study {common[k]}  "
            f"new={np.round(a[k], 6).tolist()}")
        log(f"  {' ' * len(str(common[k]))}  ref={np.round(b[k], 6).tolist()}")
        log("  [FAIL] 复现不一致 —— 先查预处理 / 聚合口径 / 成员清单")
        return 2
    log("  [OK] 与参考提交逐值一致")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="从原始图片目录生成 submission.csv（官方格式）")
    ap.add_argument("--data-root", required=True,
                    help="数据根目录（含 test.csv 与 test/）")
    ap.add_argument("--model-dir", required=True,
                    help="权重目录（model/*.pth + norm_stats.json）")
    ap.add_argument("--out", required=True, help="输出 csv 路径")
    ap.add_argument("--per-class-json", default=None,
                    help="逐类成员表 json（可以直接给 pick_latency_report.json）。"
                         "给了它就以它为准，--members 只用于核对冲突。")
    ap.add_argument("--members", nargs="+", default=None,
                    help="只跑这些成员（默认=逐类子集的并集）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fp16", action="store_true",
                    help="半精度推理（需在申报表里写明推理精度）")
    ap.add_argument("--limit-studies", type=int, default=0, help="冒烟：只跑前 N 个 study")
    ap.add_argument("--blend-w", type=float, default=BLEND_W,
                    help="p = w·mean + (1−w)·max（成员等权之后这一层）。"
                         f"默认 {BLEND_W} = 本材料包 submission.csv 出件时用的值；"
                         "传 1.0 = 纯 mean（历史行为）")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="患者平滑 p' = α·p + (1−α)·同患者组均值(含自身)。"
                         f"默认 {ALPHA} = 本材料包 submission.csv 出件时用的值；"
                         "传 1.0 = 不平滑（历史行为）")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="把权重额外推向该类最强成员：p=(1−β)·base+β·best。默认 0.0 = 关闭。"
                         "需要同时给 --best-json")
    ap.add_argument("--best-json", default=None,
                    help='逐类最强成员表 {"c1": "成员名", ...}，由 ops/pick_best_member.py 产出')
    ap.add_argument("--dump-probs", default=None,
                    help="诊断用：把图→study 的 mean/max 两列落成 npz（不影响 csv）")
    ap.add_argument("--draft", type=int, default=0,
                    help="JPEG 按 1/4 尺度解码的目标边长（0=全解码，与历史件逐位一致）。"
                         "实测每张省 14.3 ms；**必须先做 4 位小数逐格比对**再用于出件")
    ap.add_argument("--accel", default="graph",
                    choices=["none", "graph", "compile", "stream", "both"],
                    help="推理实现加速（不改权重、不改预测），必须与 cost.py 同值")
    ap.add_argument("--verify-against", default=None,
                    help="与历史 submission.csv 做逐值复现校验")
    args = ap.parse_args()

    # 逐类成员表：没显式给就取 model/per_class_members.json（材料包随权重一起交付）。
    # 附录 A 的默认命令不带 --per-class-json，若在这里不接上，就会退回内置表 —— 那是另一份件。
    if args.per_class_json is None:
        _cand = Path(args.model_dir) / "per_class_members.json"
        if _cand.exists():
            args.per_class_json = str(_cand)

    global _DRAFT_SIZE
    _DRAFT_SIZE = args.draft or None

    return run_predict(Path(args.data_root), Path(args.model_dir), Path(args.out),
                       args.members, args.batch_size, args.fp16,
                       args.limit_studies,
                       Path(args.verify_against) if args.verify_against else None,
                       Path(args.per_class_json) if args.per_class_json else None,
                       blend_w=args.blend_w, alpha=args.alpha,
                       best=(json.loads(Path(args.best_json).read_text(encoding="utf-8"))
                             if args.best_json else None),
                       beta=args.beta,
                       dump_probs=Path(args.dump_probs) if args.dump_probs else None,
                       accel=args.accel)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] predict.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
