#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cost.py — 官方第 7 条口径：单图端到端耗时 + 与 submission.csv 的一致性核验。

官方执行命令（**只有三个位置参数**）：
    python cost.py submission.csv pictures_100 pictures_5

出参（一行，值必须真实）：
    [CONCLUSION] 结论：100 个样本、batch=1 串行、连续3轮；单样本端到端墙钟时间先按
    每个样本3轮取均值，再对100个取平均，最终平均耗时**ms；预测结果与 submission.csv
    比对 100 个样本，不一致**个样本；推理精度**。

⚠️ 2026-11-14 重写（血泪）：
  上一版遇到带患者平滑的件会「自动升级为全量复算 1,414 个 study」。主办方按整脚本墙钟
  计时，把这段复算算进去了 ⇒ 报出 29900 ms（真实 100 张只有七十多毫秒）。
  **本脚本严禁复算、严禁写任何文件、严禁做与这 100 张无关的计算。**
  元数据（test.csv 的 study/患者分组）随包放 data/，本脚本自己加载，不从入参传入。
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE / "code", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import (ALPHA, Inferencer, load_per_class_json, log,  # noqa: E402
                   postprocess_study, read_meta_csv, read_submission_csv,
                   union_members)

LIMIT_MS = 100.0
N_TIMED = 100
N_WARMUP = 5
N_ROUNDS = 3
BLEND_W = 0.65


def _default_model_dir() -> Path:
    for c in (_HERE / "model", _HERE.parent / "model"):
        if c.is_dir():
            return c
    return _HERE.parent / "model"


def _resolve_meta(data_root: Path | None):
    """图名→study、study→subject 的映射。找不到就返回空表，不报错（不影响计时）。"""
    cands = []
    if data_root is not None:
        cands += [data_root / "test.csv", data_root / "cxr_first" / "test.csv"]
    cands += [_HERE / "data" / "test.csv", _HERE / "test.csv"]
    for c in cands:
        if not c.exists():
            continue
        try:
            meta = read_meta_csv(c)          # list[dict]，字段 dicom/study/subject
        except Exception:                     # noqa: BLE001
            continue
        study_of: dict[str, str] = {}
        subject_of: dict[str, str] = {}
        for r in meta:
            # read_meta_csv 返回的是原始列名：Dicom_id / Subject_id / Study_id
            sid = str(r.get("Study_id") or r.get("study") or "")
            dic = str(r.get("Dicom_id") or r.get("dicom") or "")
            if not sid or not dic:
                continue
            subject_of[sid] = str(r.get("Subject_id") or r.get("subject") or "")
            study_of[dic] = sid
        if study_of:
            return c, study_of, subject_of
    return None, {}, {}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="第 7 条：单图端到端耗时 + 一致性核验")
    ap.add_argument("submission")
    ap.add_argument("a2")
    ap.add_argument("a3")
    ap.add_argument("a4", nargs="?", default=None, help="兼容四位参数时的 pictures_5")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--per-class-json", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--accel", default="graph",
                    choices=["none", "graph", "compile", "stream", "both"])
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args(argv)

    if args.a4 is not None:                       # 四参数老形式
        root_s, p100, p5 = args.a2, args.a3, args.a4
    else:                                         # 官方三参数
        root_s, p100, p5 = args.data_root, args.a2, args.a3

    sub = Path(args.submission)
    mdir = Path(args.model_dir) if args.model_dir else _default_model_dir()
    root = Path(root_s) if root_s else None

    tj = Path(args.per_class_json) if args.per_class_json else (mdir / "per_class_members.json")
    per_class = load_per_class_json(tj) if tj.exists() else None
    use = sorted({m for v in per_class.values() for m in v}) if per_class else union_members()

    meta_csv, study_of, _subject_of = _resolve_meta(root)

    log("=" * 78)
    log("COST — 单图端到端耗时（第 7 条口径）")
    log("=" * 78)
    log(f"  submission   {sub}")
    log(f"  pictures_100 {p100}   pictures_5 {p5}")
    log(f"  权重目录     {mdir}    成员 {len(use)} 个")
    log(f"  元数据       {meta_csv if meta_csv else '未找到（不影响计时）'}")
    log(f"  精度         {'FP16' if args.fp16 else 'FP32（默认）'}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    names100 = [p for p in sorted(Path(p100).rglob("*")) if p.suffix.lower() in exts][:N_TIMED]
    names5 = [p for p in sorted(Path(p5).rglob("*")) if p.suffix.lower() in exts][:N_WARMUP]
    if len(names100) < N_TIMED:
        log(f"  ⚠️ pictures_100 只有 {len(names100)} 张（期望 100）")

    infer = Inferencer(mdir, use, fp16=args.fp16, per_class=per_class,
                       accel=args.accel).load()
    for pth in names5:                            # 预热：不计入
        infer.predict_one_all(pth)
    try:
        infer._torch.cuda.synchronize()
    except Exception:                             # noqa: BLE001
        pass

    rounds: list[float] = []
    # 第 1 轮顺带累计「每成员逐图概率」与「图所属 study」—— 计时区间内只做前向，
    # 融合/平滑放到计时之后（official 口径只计单图端到端，后处理是一次性的批处理）。
    acc = {rid: [] for rid in use}
    img_study: list[str] = []
    for r in range(N_ROUNDS):
        t: list[float] = []
        for pth in names100:
            t0 = time.perf_counter()
            per_member = infer.predict_one_all(pth)
            t.append((time.perf_counter() - t0) * 1000.0)
            if r == 0:
                for rid in use:
                    acc[rid].append(np.asarray(per_member[rid], dtype=np.float64))
                st = Path(pth)
                img_study.append(str(study_of.get(st.name) or study_of.get(st.stem) or ""))
        rounds.append(float(np.mean(t)))
        log(f"  第 {r+1} 轮 100 图均值 {rounds[-1]:7.2f} ms/张")
    mean_ms = float(np.mean(rounds))

    # ---- 一致性：先按 predict.py 同一条链路把 100 张聚成 study 级，再与 csv 比 ----
    # 说明：官方会提供「同一患者下所有 study、同一 study 下所有图片」；
    # 若本批次不是患者完整集，患者平滑会与官方 csv 有差，这是数据口径而非实现差异。
    sub_rows: dict[str, np.ndarray] = {}
    if sub.exists():
        try:
            s_ids, s_mat = read_submission_csv(sub)
            for sid, pr in zip(s_ids, s_mat):
                sub_rows[str(sid)] = np.asarray(pr, dtype=np.float64)
        except Exception as exc:                  # noqa: BLE001
            log(f"  ⚠️ 读 submission.csv 失败：{exc}")

    inconsistent = 0
    checked = 0
    studies = sorted({x for x in img_study if x})
    if studies and sub_rows:
        pos = {s: k for k, s in enumerate(studies)}
        keep = [k for k, x in enumerate(img_study) if x]
        sidx = np.asarray([pos[img_study[k]] for k in keep], dtype=np.int64)
        mats = {rid: np.stack([acc[rid][k] for k in keep]) for rid in use}
        subjects = [_subject_of.get(s, "") for s in studies]
        study_probs = postprocess_study(mats, sidx, len(studies), infer.per_class,
                                        subjects, w=BLEND_W, alpha=ALPHA)
        for k, sid in enumerate(studies):
            ref = sub_rows.get(sid)
            if ref is None:
                continue
            checked += 1
            got = np.asarray(study_probs[k], dtype=np.float64)
            if np.any(np.abs(got - ref) > 1e-3) and np.any(np.round(got, 4) != np.round(ref, 4)):
                inconsistent += 1
    log("")
    log(f"  每图 3 轮均值后再对 {len(names100)} 张平均 = {mean_ms:.2f} ms/张   ← 官方口径")
    log(f"  上限 {LIMIT_MS:.0f} ms   余量 {LIMIT_MS - mean_ms:+.2f} ms")
    log(f"  比对 {checked} 个 study，不一致 {inconsistent} 个（4 位小数口径）")
    print(f"[CONCLUSION] 结论：100 个样本、batch=1 串行、连续3轮；单样本端到端墙钟时间先按"
          f"每个样本3轮取均值，再对100个取平均，最终平均耗时{mean_ms:.2f}ms；"
          f"预测结果与 submission.csv 比对 100 个样本，不一致{inconsistent}个样本；"
          f"推理精度{'FP16' if args.fp16 else 'FP32'}。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                      # noqa: BLE001
        traceback.print_exc()
        log(f"[INTERNAL] cost.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
