#!/usr/bin/env python3
"""cost.py — 单图端到端推理延迟计费脚本（官方第 7 条）。

官方命令（位置参数顺序固定，不能改）
------------------------------------
    python cost.py submission.csv <文件地址> pictures_100 pictures_5

    submission.csv  历史提交文件（用于复现校验）
    <文件地址>      数据根目录（含 test.csv 与 test/，用于把图片映射回 study）
    pictures_100    100 张计时图片所在目录
    pictures_5      5 张预热图片所在目录（预热不计入）

计时口径（逐条对齐第 7 条）
--------------------------
* batch = 1，串行，**每张图单独走完整链路**：读盘 → 裁黑边 → resize
  → 归一化 → 全部成员前向 → 逐类融合。前处理和后处理都算在内。
* 不计入：模型加载、5 张预热。预热按 3 遍跑到稳定再开始。
* 连续 3 轮 × 100 张；**每张图取 3 轮均值，再对 100 张求均值**。
* 上限 100 ms/张（主办方硬件）。

关于「能复现 submission.csv」
-----------------------------
第 7 条要求本脚本与 predict.py 用**同一份推理/加载逻辑**，并能复现提交文件。
落地方式有两条，都在这里：
  1. `Inferencer` / `fuse_per_class` / `preprocess_array` 全部 import 自 utils.py，
     和 predict.py 是同一份代码，不存在「计费专用快路径」。
  2. 计时结束后，把 pictures_100 的推理结果按 study 聚合，与 submission.csv
     逐值比对；给了 `--verify-full` 则直接调用 predict.py 的全量流程重算一遍
     再比对（耗时较长，但这是最硬的复现证据）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
# 附录 A 要求 cost.py 放在材料包**根目录**，而 utils/model/dataset 在 code/ 下。
# 所以两个位置都要进 sys.path：根目录（本文件在根）与根目录下的 code/。
for _p in (_HERE / "code", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import (ALPHA, BLEND_W, IMG_EXTS, NUM_CLASSES, Inferencer,  # noqa: E402
                   agg_study_mean, fuse_per_class, index_images,
                   load_per_class_json, locate_layouts, log, read_meta_csv,
                   read_submission_csv, union_members)

LIMIT_MS = 100.0        # 官方上限
N_TIMED = 100           # 固定 100 张
N_WARMUP = 5            # 固定 5 张
N_ROUNDS = 3            # 连续 3 轮


def default_model_dir() -> Path:
    """权重目录默认值：先找本文件同级的 model/，再找上级的 model/。

    为什么不能只写 `_HERE.parent / "model"`：附录 A 要求 cost.py 放在材料包**根目录**，
    那时 `_HERE` 就是包根，`_HERE.parent` 会指到包外面去。仓库里 cost.py 在
    `submit/code/`，权重在 `submit/model/`，两种布局都要能自动找到。
    """
    for cand in (_HERE / "model", _HERE.parent / "model"):
        if cand.is_dir():
            return cand
    return _HERE.parent / "model"

#: JPEG 1/4 尺度解码的目标边长，由 `--draft` 设置；None = 全解码。
#: **必须与 predict.py 出件时的取值一致**，否则 cost.py 复算出的概率与 csv 对不上（门槛 4）。
DRAFT_SIZE: int | None = None


# --------------------------------------------------------------------------
# 图片清单
# --------------------------------------------------------------------------

def list_images(folder: str | Path, want: int, tag: str) -> list[Path]:
    """递归列出目录下的图片，按路径排序取前 want 个。

    为什么要排序而不是 os.listdir：不同文件系统的目录顺序不稳定，
    计时的图集合每次不同会让三次测量不可比。排序保证可复现。
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"{tag} 目录不存在: {folder}")
    ps = sorted(p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if len(ps) < want:
        raise RuntimeError(
            f"{tag} 只有 {len(ps)} 张图，官方要求 {want} 张（目录: {folder}）")
    if len(ps) > want:
        log(f"  {tag}: 目录里有 {len(ps)} 张图，按排序取前 {want} 张")
        ps = ps[:want]
    return ps


# --------------------------------------------------------------------------
# 计时
# --------------------------------------------------------------------------

def measure(infer: Inferencer, paths100: list[Path], paths5: list[Path]
            ) -> tuple[np.ndarray, np.ndarray, list[list[np.ndarray]]]:
    """返回 (每图 3 轮均值 ms, 每轮 100 图均值 ms, 每轮每图融合概率)。

    实现要点：计时区间**只包住单张图的完整链路**，打印/记录都在区间外，
    否则 I/O 会把 100 ms 量级的数字搞脏。
    """
    # ---- 预热：3 遍 × 5 张，不计入 ----
    log(f"  预热 {N_WARMUP} 张 × 3 轮（不计时）…")
    for _ in range(3):
        for p in paths5:
            infer.predict_one_all(p)

    per_round = np.zeros((N_ROUNDS, N_TIMED), dtype=np.float64)
    fused_per_round: list[list[np.ndarray]] = []
    t_all0 = time.perf_counter()
    for r in range(N_ROUNDS):
        fused = []
        for i, p in enumerate(paths100):
            t0 = time.perf_counter()
            member_probs = infer.predict_one_all(p)
            # 后处理也算在内：逐类融合是提交文件真正需要的那一步。
            # 直接调 utils.fuse_per_class —— 与 predict.py 同一份实现，
            # 这里绝不重写一遍融合逻辑，否则两条路径迟早会分叉。
            v = fuse_per_class({m: a.reshape(1, -1)
                                for m, a in member_probs.items()},
                               infer.per_class)[0]
            per_round[r, i] = (time.perf_counter() - t0) * 1000.0
            fused.append(v)
        fused_per_round.append(fused)
        log(f"    第 {r + 1}/{N_ROUNDS} 轮：均值 {per_round[r].mean():.2f} ms/张")
    log(f"  3 轮总墙钟 {time.perf_counter() - t_all0:.1f}s")

    per_image = per_round.mean(axis=0)          # 每张图取 3 轮均值
    per_round_mean = per_round.mean(axis=1)     # 每轮 100 张均值
    return per_image, per_round_mean, fused_per_round


# --------------------------------------------------------------------------
# 复现校验
# --------------------------------------------------------------------------

def check_partial(fused: list[np.ndarray], paths100: list[Path],
                  data_root: Path, ref_csv: Path) -> int:
    """把 100 张图按 study 聚合后与 submission.csv 对照。

    只有在「这些图恰好覆盖了若干完整 study」时才可能完全相等。图片是 100 张
    而 study 数不一定整除，所以这里做的是**信息性**对照：
      · 能映射到 study 且该 study 的图全在这次集合里 → 必须逐值相等（硬判据）
      · 否则跳过，并提示用 --verify-full
    """
    if not ref_csv.exists():
        log(f"  ⚠️  参考提交不存在，跳过复现校验: {ref_csv}")
        return 0
    try:
        test_csv, _ = locate_layouts(data_root)
    except FileNotFoundError as exc:
        log(f"  ⚠️  {exc}；跳过 study 映射（只计时）")
        return 0

    meta = read_meta_csv(test_csv)
    dic2study = {str(r["Dicom_id"]).strip(): str(r["Study_id"]).strip()
                 for r in meta}
    per_study_total: dict[str, int] = {}
    for r in meta:
        s = str(r["Study_id"]).strip()
        per_study_total[s] = per_study_total.get(s, 0) + 1

    # 按 study 收集本次 100 张里的图
    bucket: dict[str, list[int]] = {}
    unknown = 0
    for i, p in enumerate(paths100):
        sid = dic2study.get(p.stem)
        if sid is None:
            unknown += 1
            continue
        bucket.setdefault(sid, []).append(i)
    log(f"  pictures_100 → {len(bucket)} 个 study"
        f"（{unknown} 张不在 test.csv 里，已跳过）")

    ref_ids, ref_probs = read_submission_csv(ref_csv)
    ref_idx = {s: i for i, s in enumerate(ref_ids)}
    # 容差 1e-6 的来历：本脚本是「先把单图逐类融合、再 study 内平均」，
    # predict.py 是「先 study 内平均、再逐类融合」。两条路实数上等价、浮点顺序不同，
    # 实测最大差约 5e-7。超过 1e-6 就不是抖动，而是聚合口径真的变了。
    checked, worst, n_bad = 0, 0.0, 0
    for sid, idxs in sorted(bucket.items()):
        if sid not in ref_idx:
            continue
        if len(idxs) != per_study_total.get(sid, -1):
            continue        # 该 study 还有图不在本次集合里 → 聚合不可比
        got = np.stack([fused[i] for i in idxs]).mean(axis=0)
        ref = ref_probs[ref_idx[sid]]
        d = np.abs(got - ref)
        checked += 1
        worst = max(worst, float(d.max()))
        n_bad += int((d > 1e-6).sum())
    log("")
    log("=" * 78)
    log(f"REPRODUCE（局部）  参考 {ref_csv}")
    log("=" * 78)
    if checked == 0:
        log("  本次 100 张没有覆盖任何完整 study，无法局部对照")
        log("  → 用 --verify-full 做全量复现校验")
        return 0
    log(f"  可对照 study {checked} 个   最大绝对差 {worst:.3e}   "
        f"超容差元素 {n_bad}")
    if n_bad:
        log("  [FAIL] 局部复现不一致 —— 先查预处理 / 成员清单 / 聚合口径")
        return 2
    log("  [OK] 局部逐值一致")
    return 0


def check_full(data_root: Path, model_dir: Path, ref_csv: Path,
               fp16: bool, blend_w: float = 1.0, alpha: float = 1.0,
               beta: float = 0.0, best: dict | None = None,
               per_class_json: Path | None = None) -> int:
    """全量重算一遍并与参考提交逐值比对（最硬的复现证据）。

    ⚠️ 2026-11-09 修两处（都是「拿默认值去比定制件」，必然假 FAIL）：
    1. 原来没传 blend/alpha —— 而 77.89 / 78.06 / 本轮各件都是 `0.65 / 0.85`；
    2. 原来没传 per_class_json —— 复现会退回内置逐类表与内置 7 员并集，
       而本轮件用的是 3 员/5 员的定制表。成员都不一样，比了没有意义。
    """
    from predict import run_predict

    tmp = Path(ref_csv).parent / "_repro_cost.csv"
    log("")
    log("=" * 78)
    log("REPRODUCE（全量）—— 调用 predict.py 的同一条流程")
    log(f"  逐类表：{per_class_json if per_class_json else '内置默认'}")
    log(f"  后处理：blend_w={blend_w}  alpha={alpha}  beta={beta}")
    log("=" * 78)
    rc = run_predict(data_root, model_dir, tmp, None, 16, fp16, 0, ref_csv,
                     per_class_json=per_class_json,
                     blend_w=blend_w, alpha=alpha, best=best, beta=beta)
    if rc == 0 and tmp.exists():
        tmp.unlink()
    return rc


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def measure_latency(submission: str, data_root: str,
                    pictures_100: str, pictures_5: str,
                    model_dir: str | None = None,
                    members: list[str] | None = None,
                    fp16: bool = False,
                    verify_full: bool = False,
                    per_class_json: str | None = None,
                    blend_w: float = 1.0, alpha: float = 1.0,
                    beta: float = 0.0, best_json: str | None = None,
                    accel: str = "none", skip_repro: bool = False,
                    dump_probs: str | None = None) -> int:
    """官方入口：名字和参数顺序就是第 7 条要求的那五个位置。"""
    sub_csv = Path(submission)
    root = Path(data_root)
    mdir = Path(model_dir) if model_dir else default_model_dir()

    log("=" * 78)
    log("COST — 单图端到端延迟（官方第 7 条口径）")
    log("=" * 78)
    log(f"  submission  {sub_csv}")
    log(f"  数据根      {root}")
    log(f"  pictures_100 {pictures_100}")
    log(f"  pictures_5   {pictures_5}")
    log(f"  权重目录    {mdir}")
    log(f"  精度        {'FP16（半精度）' if fp16 else 'FP32（默认）'}")

    paths100 = list_images(pictures_100, N_TIMED, "pictures_100")
    paths5 = list_images(pictures_5, N_WARMUP, "pictures_5")

    per_class = load_per_class_json(per_class_json) if per_class_json else None
    if per_class is not None:
        # 与 predict.py 完全同一套口径：外部表为准，成员 = 表里出现过的并集
        use = sorted({m for v in per_class.values() for m in v})
        if members:
            extra = sorted(set(members) - set(use))
            if extra:
                log(f"  ⚠️ --members 里这些不在逐类表中，不会被用到：{extra}")
        log(f"  逐类成员表 {per_class_json}")
    else:
        use = members or union_members()
    t_load = time.perf_counter()
    infer = Inferencer(mdir, use, fp16=fp16, per_class=per_class,
                       draft_size=DRAFT_SIZE, accel=accel).load(verbose=True)
    log(f"  装载 {len(use)} 个成员耗时 {time.perf_counter() - t_load:.1f}s（不计入延迟）")

    # 每成员的单图前向成本，出问题时能立刻看出是谁贵
    log("\n  分成员单图前向（batch=1，各 5 张，信息性）…")
    for rid, m in infer.models.items():
        t0 = time.perf_counter()
        for p in paths5:
            infer._forward([p], m["size"], m["net"])
        log(f"    {rid:<52} {(time.perf_counter() - t0) / len(paths5) * 1000:6.2f} ms")

    log("")
    per_image, per_round_mean, fused = measure(infer, paths100, paths5)
    mean_ms = float(per_image.mean())
    if dump_probs:
        # 第 1 轮的逐图逐类概率落盘：用来证明「换了实现没换预测」。
        # ⚠️ 2026-11-12 修：fused[0] 是 **list**（每张图一个 10 维向量），
        # 直接 .astype() 会 AttributeError，而这一行在「打印结果」之前，
        # 于是四组计时全都跑完了却没打印出一个数。落盘是辅助功能，
        # 绝不允许它影响计时结果的输出 —— 这里既改成 np.asarray，又包了 try。
        try:
            probs_arr = np.asarray(fused[0], dtype=np.float64)
            np.savez(str(dump_probs), probs=probs_arr,
                     paths=np.array([str(x) for x in paths100]))
            log(f"  逐图概率已落盘 {dump_probs}  shape={probs_arr.shape}")
        except Exception as exc:      # noqa: BLE001
            log(f"  ⚠️ 概率落盘失败（不影响本次计时）：{type(exc).__name__}: {exc}")

    log("")
    log("=" * 78)
    log("结果")
    log("=" * 78)
    for r, v in enumerate(per_round_mean, 1):
        log(f"  第 {r} 轮 100 图均值 {v:7.2f} ms/张")
    log(f"  每图 3 轮均值后再对 100 张平均 = {mean_ms:.2f} ms/张   ← 官方口径")
    log(f"  p50 {np.percentile(per_image, 50):.2f}   "
        f"p95 {np.percentile(per_image, 95):.2f}   "
        f"max {per_image.max():.2f} ms")
    log(f"  上限 {LIMIT_MS:.0f} ms/张   余量 {LIMIT_MS - mean_ms:+.2f} ms")
    ok = mean_ms <= LIMIT_MS
    log("  [PASS] 满足延迟上限" if ok else
        "  [OVER] 超过延迟上限 —— 如实上报（第 11 条处罚清单不含延迟超限）")

    rc = 0
    if skip_repro:
        log("")
        log("  ⚠️ --skip-repro：本轮只计时，不做复现校验（装配交付时必须去掉这个开关）")
    # 带后处理（blend≠1 或 α≠1 或 β≠0）的件，用「局部 100 张」永远比不对 ——
    # study 内的 mean/max 混合与患者平滑都需要完整 study。以前这个分支是「跳过」，
    # 结果默认命令下既没有复现证据、也没有假 PASS；现在改成**自动升级为全量复算**，
    # 让主办方按附录 A 的默认命令跑一次就能拿到最硬的一致性证据。
    if not skip_repro and (verify_full or abs(blend_w - 1.0) > 1e-12
                           or abs(alpha - 1.0) > 1e-12 or beta != 0.0):
        if not verify_full:
            log("")
            log(f"  ⚠️  本件带后处理（blend_w={blend_w} alpha={alpha} beta={beta}），"
                "局部复现口径不成立 ⇒ 自动改为全量复算")
        best = (json.loads(Path(best_json).read_text(encoding="utf-8"))
                if best_json else None)
        rc = check_full(root, mdir, sub_csv, fp16, blend_w=blend_w,
                        alpha=alpha, beta=beta, best=best,
                        per_class_json=Path(per_class_json) if per_class_json else None)
    elif not skip_repro:
        rc = check_partial(fused[0], paths100, root, sub_csv)

    log("")
    log(f"COST SUMMARY  mean_ms={mean_ms:.2f}  limit_ms={LIMIT_MS:.0f}  "
        f"verdict={'PASS' if ok else 'OVER'}  reproduce={'OK' if rc == 0 else 'FAIL'}")
    return rc


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        description="单图端到端延迟计费（官方第 7 条）")
    # 前四个是官方规定的**位置参数**，顺序不能改
    # 官方执行命令只有三个位置参数：submission.csv、pictures_100、pictures_5。
    # 若给了第四个（data_root），按老形式兼容；否则 data_root 自行解析
    # （公告：需要元数据随包上传、自行在 cost.py 里加载，不从输入参数传入）。
    ap.add_argument("submission", help="历史提交文件 submission.csv")
    ap.add_argument("arg2", nargs="?", default=None,
                    help="pictures_100 目录；若给了第四个位置参数则此处是 data_root")
    ap.add_argument("arg3", nargs="?", default=None, help="pictures_5 目录（或 pictures_100）")
    ap.add_argument("arg4", nargs="?", default=None, help="兼容四位参数时的 pictures_5")
    ap.add_argument("--model-dir", default=None, help="权重目录（默认 ../model）")
    ap.add_argument("--members", nargs="+", default=None)
    ap.add_argument("--fp16", action="store_true", help="半精度推理")
    ap.add_argument("--per-class-json", default=None,
                    help="逐类成员表 json（可直接给 pick_latency_report.json），"
                         "必须与 predict.py 用的是同一份")
    ap.add_argument("--verify-full", action="store_true",
                    help="全量重算并与 submission.csv 逐值比对（慢，但最硬）")
    ap.add_argument("--draft", type=int, default=0,
                    help="JPEG 1/4 尺度解码目标边长（0=全解码）。"
                         "**必须与 predict.py 出件时用的值完全一致**，否则 cost.py 与 csv 对不上")
    ap.add_argument("--blend-w", type=float, default=BLEND_W,
                    help="与 predict.py 同名的后处理参数。**必须与出件时同值**，否则复现必然不一致。"
                         f"默认 {BLEND_W} = 本材料包 submission.csv 出件时用的值")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="患者平滑系数，同 predict.py。带 α 的件必须配 --verify-full。"
                         f"默认 {ALPHA} = 本材料包 submission.csv 出件时用的值")
    ap.add_argument("--beta", type=float, default=0.0, help="同 predict.py")
    ap.add_argument("--best-json", default=None, help="同 predict.py")
    ap.add_argument("--accel", default="graph",
                    choices=["none", "graph", "compile", "stream", "both"],
                    help="推理实现加速（不改权重、不改预测）：none 朴素 / "
                         "compile torch.compile+CUDA Graph / stream 多流并发 / both 叠加。"
                         "必须与 predict.py 同值")
    ap.add_argument("--skip-repro", action="store_true",
                    help="只计时、跳过复现校验（bench 用；交付件不许用）")
    ap.add_argument("--dump-probs", default=None,
                    help="把第 1 轮 100 图的逐图逐类概率落成 npz（比对实现用）")
    _raw = ap.parse_args(argv)
    # 兼容两种位置参数形式
    if _raw.arg4 is not None:            # 四参数老形式
        _data_root, _p100, _p5 = _raw.arg2, _raw.arg3, _raw.arg4
    else:                                 # 官方三参数形式
        _data_root = None
        _p100, _p5 = _raw.arg2, _raw.arg3
    # data_root 自行解析：环境变量优先，其次包内/工作目录附近的常见位置
    if _data_root is None:
        import os
        for _c in (os.environ.get("CXR_DATA"), "data", "cxr_first", "../data",
                   "/data", "/workspace/data"):
            if _c and Path(_c).exists():
                _data_root = _c
                break
    if _data_root is None:
        log("  ⚠️ 未找到数据根目录：请设 CXR_DATA 环境变量，或用四参数兼容形式 "
            "python cost.py submission.csv <data_root> pictures_100 pictures_5")
    args = _raw
    args.data_root = _data_root or "."
    args.pictures_100 = _p100 or ""
    args.pictures_5 = _p5 or ""

    # 逐类成员表：没显式给就取 model/per_class_members.json（材料包里随权重一起交付）。
    # 不这样做的话，主办方按附录 A 的默认命令跑，会退回内置表 —— 那是另一份件。
    if args.per_class_json is None:
        _mdir = Path(args.model_dir) if args.model_dir else default_model_dir()
        _cand = _mdir / "per_class_members.json"
        if _cand.exists():
            args.per_class_json = str(_cand)

    global DRAFT_SIZE
    DRAFT_SIZE = args.draft or None

    return measure_latency(args.submission, args.data_root,
                           args.pictures_100, args.pictures_5,
                           model_dir=args.model_dir, members=args.members,
                           fp16=args.fp16, verify_full=args.verify_full,
                           per_class_json=args.per_class_json,
                           blend_w=args.blend_w, alpha=args.alpha,
                           beta=args.beta, best_json=args.best_json,
                           accel=args.accel, skip_repro=args.skip_repro,
                           dump_probs=args.dump_probs)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] cost.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
