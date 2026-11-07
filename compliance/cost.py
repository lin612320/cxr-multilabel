#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cost.py —— 官方口径的端到端耗时测试 + 一致性核验（参考实现）

严格遵守 2026-11-04 群答疑口径：

  计时单元 = 单个 Study_id；成绩 = 100 个 study 的平均耗时（≤100ms）
  端到端区间 = 磁盘读取 → JPEG/PNG 解码 → 归一化 → H2D 传输 → GPU 推理
              → GPU 同步 → 后处理 → CSV 写入及文件刷新
  多图 study 允许图内并行；**禁止跨 study 预取**（study 之间严格串行）
  预热 5 个 study 不计入成绩；正式 100 个 study 连续 3 轮，
  先每 study 取 3 轮均值，再对 100 个 study 取平均
  一致性 = 双方概率统一 round 到小数点后 4 位再比；
           概率 / 二值判定(Gate) / 排序 三者全过才判定一致
  自然发生的文件缓存不设额外限制，不要求每轮清空

用法（与主办方命令形态一致）：

  python cost.py <submission.csv> <pictures_100> <pictures_5>
  python cost.py --submission x.csv --pictures_100 d100 --pictures_5 d5 --json out.json

本文件**不包含任何推理逻辑**：必须从 predict.py 导入
  - build_models(cfg=None) -> 任意模型容器
  - predict_study(models, image_paths) -> dict[int, float]   # 10 类概率，键 1..10
以保证与最终出件用的是同一套推理函数（补充说明九（三））。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}
STUDY_RE = re.compile(r"(study[_-]?\d+)", re.IGNORECASE)


# ---------------------------------------------------------------- 计时工具
class PhaseTimer:
    """把一次 study 处理拆成若干段，最后给端到端总时长（含 I/O 与 flush）。"""

    __slots__ = ("mark", "phases")

    def __init__(self) -> None:
        self.mark = time.perf_counter()
        self.phases: dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.phases[name] = self.phases.get(name, 0.0) + (now - self.mark) * 1000.0
        self.mark = now

    def total_ms(self) -> float:
        return sum(self.phases.values())


# ---------------------------------------------------------------- study 发现
def discover_studies(root: Path, mode: str = "auto") -> dict[str, list[Path]]:
    """返回 {study_id: [图片路径...]}。

    官方 cost_data_test 的目录结构未必是「一 study 一目录」，因此两种都支持：
      - 目录名本身像 study_xxx  → 按目录分组
      - 否则从文件名里抓 study_xxx → 按文件名分组
    """
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
    if not files:
        raise SystemExit(f"[FAIL] {root} 下没有找到图片（支持后缀 {sorted(IMG_EXT)}）")

    by_dir = {}
    for p in files:
        by_dir.setdefault(p.parent.name, []).append(p)
    dir_like = sum(1 for d in by_dir if STUDY_RE.search(d))

    use_dir = (mode == "dir") or (mode == "auto" and dir_like >= max(1, len(by_dir) * 0.8))
    groups: dict[str, list[Path]] = {}
    if use_dir:
        for d, ps in by_dir.items():
            m = STUDY_RE.search(d)
            key = m.group(1) if m else d
            groups.setdefault(key, []).extend(ps)
        src = "目录名"
    else:
        for p in files:
            m = STUDY_RE.search(p.stem)
            if not m:
                raise SystemExit(
                    f"[FAIL] 文件名里找不到 study 编号：{p.name}\n"
                    f"  用 --study-from dir 或让文件名包含 study_xxx"
                )
            groups.setdefault(m.group(1), []).append(p)
        src = "文件名"

    for k in groups:
        groups[k].sort()
    print(f"[INFO] study 发现方式 = {src}；study 数 = {len(groups)}；图片数 = {len(files)}")
    return groups


# ---------------------------------------------------------------- submission
def load_submission(path: Path) -> dict[tuple[str, str], dict[int, float]]:
    """读 submission.csv → {(subject, study): {class: prob}}；study 键用 study 编号。"""
    out: dict[tuple[str, str], dict[int, float]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        need = {"Subject_id", "Study_id", "Predict_class", "Probability"}
        missing = need - set(r.fieldnames or [])
        if missing:
            raise SystemExit(f"[FAIL] submission 缺列：{missing}（实际列 {r.fieldnames}）")
        for row in r:
            k = (row["Subject_id"], row["Study_id"])
            out.setdefault(k, {})[int(row["Predict_class"])] = float(row["Probability"])
    if not out:
        raise SystemExit(f"[FAIL] submission 为空：{path}")
    return out


def match_submission_key(sid: str, sub: dict[tuple[str, str], dict[int, float]]):
    """把 cost 侧的 study 编号对到 submission 的 (subject, study) 键。"""
    s = sid.lower().replace("-", "_")
    for (sj, st), v in sub.items():
        st_n = st.lower().replace("-", "_")
        if st_n == s or st_n.endswith(s) or s.endswith(st_n.split("_")[-1]):
            return (sj, st), v
    # 退化：纯数字比较
    digits = re.sub(r"\D", "", sid)
    if digits:
        for (sj, st), v in sub.items():
            if re.sub(r"\D", "", st) == digits:
                return (sj, st), v
    return None, None


# ---------------------------------------------------------------- 一致性
def compare_one(pred: dict[int, float], ref: dict[int, float], gate: float, ndigits: int):
    """官方口径：双方先 round 到 ndigits 位，再比 概率 / 二值判定 / 排序。

    2026-11-06 答疑放宽了两处（按这个来，别用旧的严格相等）：
      · 排序：**严格相反才算不一致**。有先后变并列（任一侧相等）不算。
      · 二值：用**舍入后**的概率比阈值；临界值处的反转**可以赦免**
        （任一侧距阈值 ≤ 1e-3 即视为临界）。
    """
    cls = sorted(set(pred) & set(ref))
    if len(cls) < 2:
        return {"ok": False, "reason": f"可比类别不足（{len(cls)}）", "maxd": None}

    p = np.array([pred[c] for c in cls], dtype=float)
    q = np.array([ref[c] for c in cls], dtype=float)
    p4 = np.round(p, ndigits)
    q4 = np.round(q, ndigits)

    maxd = float(np.max(np.abs(p4 - q4)))
    prob_ok = maxd <= 1e-3 + 1e-12

    # ---- 二值判定：舍入后比阈值，临界反转赦免 ----
    bin_bad = []
    for i, c in enumerate(cls):
        if bool(p4[i] >= gate) != bool(q4[i] >= gate):
            near = min(abs(p4[i] - gate), abs(q4[i] - gate)) <= 1e-3 + 1e-12
            if not near:
                bin_bad.append(int(c))
    bin_ok = not bin_bad

    # ---- 排序：只有严格相反才算不一致；并列不算 ----
    rev = []
    for i in range(len(cls)):
        for j in range(i + 1, len(cls)):
            d1, d2 = p4[i] - p4[j], q4[i] - q4[j]
            if d1 * d2 < 0:
                rev.append((int(cls[i]), int(cls[j])))
    order_ok = not rev

    ok = prob_ok and bin_ok and order_ok
    reason = []
    if not prob_ok:
        reason.append(f"概率Δ={maxd:.6g}>1e-3")
    if not bin_ok:
        reason.append(f"二值判定反了(类{bin_bad})")
    if not order_ok:
        reason.append(f"排序严格相反(类对{rev[:3]})")
    return {"ok": ok, "reason": "；".join(reason) or "一致", "maxd": maxd}


# ---------------------------------------------------------------- 主流程
def run(args) -> int:
    # ★ 必须在计时开始前导入并构建，模型加载/初始化/预热都不计入成绩
    try:
        import predict  # noqa: WPS433  —— 与出件同一套推理逻辑
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"[FAIL] 无法 import predict.py：{e}")

    for fn in ("build_models", "predict_study"):
        if not hasattr(predict, fn):
            raise SystemExit(
                f"[FAIL] predict.py 缺少 `{fn}`。\n"
                f"  cost.py 必须调用与出件相同的推理函数，不能自己实现一遍。\n"
                f"  请在 predict.py 里补：\n"
                f"    build_models(cfg=None) -> models\n"
                f"    predict_study(models, image_paths: list[Path]) -> dict[int,float]"
            )

    sub = load_submission(Path(args.submission))
    g100 = discover_studies(Path(args.pictures_100), args.study_from)
    g5 = discover_studies(Path(args.pictures_5), args.study_from) if args.pictures_5 else {}

    # 硬校验：100 个 study 必须在 submission 里找得到（否则无法比对）
    resolved, unresolved = {}, []
    for sid in g100:
        key, ref = match_submission_key(sid, sub)
        if key is None:
            unresolved.append(sid)
        else:
            resolved[sid] = (key, ref)
    if unresolved:
        print(f"[WARN] {len(unresolved)} 个 study 在 submission 里对不上，跳过比对：" f"{unresolved[:8]}…")
    print(f"[INFO] 可比对 study = {len(resolved)} / {len(g100)}")

    # predict_study 是否接受 preloaded（接受则省一次读盘，但仍计入 read_decode 段）
    import inspect

    try:
        _params = inspect.signature(predict.predict_study).parameters
        accept_preloaded = "preloaded" in _params or any(
            p.kind == p.VAR_KEYWORD for p in _params.values()
        )
    except (TypeError, ValueError):
        accept_preloaded = False
    print(f"[INFO] predict_study 接受 preloaded = {accept_preloaded}")

    models = predict.build_models()
    n_rounds = args.rounds
    n_studies = args.study_limit or len(g100)
    study_ids = list(g100)[:n_studies]

    # ---------- 预热：5 个 study，不计入成绩 ----------
    if g5:
        print(f"[INFO] 预热 {len(g5)} 个 study（不计入）")
        for sid, paths in g5.items():
            predict.predict_study(models, paths)
    if args.cuda:
        import torch

        torch.cuda.synchronize()

    # ---------- 3 轮正式测量 ----------
    per_round: list[dict[str, float]] = []       # 每轮 {study: ms}
    phase_acc: dict[str, float] = {}
    pred_cache: dict[str, dict[int, float]] = {}  # 只用于一致性比对，不计入计时
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for rd in range(n_rounds):
        if args.cuda:
            import torch

            torch.cuda.synchronize()
        round_ms: dict[str, float] = {}
        # 每轮都写一次 CSV（含写入+flush 的耗时，官方要求计入）
        with open(out_csv, "a", newline="", encoding="utf-8") as fout:
            w = csv.writer(fout)
            if rd == 0 and fout.tell() == 0:
                w.writerow(["Study_id", "Predict_class", "Probability"])

            for sid in study_ids:
                paths = g100[sid]
                tm = PhaseTimer()

                # ---- 1) 读盘 + 解码（study 内并行，**不跨 study 预取**）
                def _load(p: Path):
                    from PIL import Image

                    with Image.open(p) as im:
                        return np.asarray(im.convert("RGB"))

                with ThreadPoolExecutor(max_workers=args.io_workers) as ex:
                    imgs = list(ex.map(_load, paths))
                tm.lap("read_decode")

                # ---- 2) 归一化 + H2D + 前向 + 同步（全在 predict_study 里）
                if accept_preloaded:
                    probs = predict.predict_study(models, paths, preloaded=imgs)
                else:
                    probs = predict.predict_study(models, paths)
                if args.cuda:
                    import torch

                    torch.cuda.synchronize()
                tm.lap("forward")

                # ---- 3) 后处理（逐类成员平均已在 predict_study 内完成；此处仅整理）
                items = sorted(probs.items())
                tm.lap("post")

                # ---- 4) CSV 写入 + flush（官方明确计入）
                for c, v in items:
                    w.writerow([sid, c, f"{v:.6f}"])
                fout.flush()
                tm.lap("write")

                round_ms[sid] = tm.total_ms()
                for k, v in tm.phases.items():
                    phase_acc[k] = phase_acc.get(k, 0.0) + v
                if rd == 0:
                    pred_cache[sid] = probs

        per_round.append(round_ms)
        mean_ms = statistics.fmean(round_ms.values())
        print(f"[INFO] 第 {rd + 1}/{n_rounds} 轮：{len(round_ms)} 个 study，平均 {mean_ms:.2f} ms/study")

    # ---------- 3 轮聚合：先每 study 取 3 轮均值，再对 study 取平均 ----------
    study_mean = {sid: statistics.fmean(per_round[r][sid] for r in range(n_rounds)) for sid in study_ids}
    avg_ms = statistics.fmean(study_mean.values())

    # ---------- 一致性比对（4 位小数口径） ----------
    mism = []
    for sid in study_ids:
        if sid not in resolved:
            continue
        _key, ref = resolved[sid]
        res = compare_one(pred_cache[sid], ref, args.gate, args.ndigits)
        if not res["ok"]:
            mism.append((sid, res))

    # ---------- 报告 ----------
    n = max(1, n_rounds * len(study_ids))
    print()
    print("=" * 74)
    print(f"端到端分段耗时（{n_rounds} 轮 × {len(study_ids)} study 累计，单位 ms/study）")
    print("=" * 74)
    order = ["read_decode", "forward", "post", "write"]
    label = {"read_decode": "读盘+解码", "forward": "归一化+H2D+前向+同步",
             "post": "后处理", "write": "CSV写入+flush"}
    for k in order:
        if k in phase_acc:
            print(f"  {label[k]:<24s} {phase_acc[k] / n:8.2f}")
    print(f"  {'端到端合计':<24s} {avg_ms:8.2f}")
    print()
    print(f"每轮平均：" + "  ".join(f"R{i + 1}={statistics.fmean(per_round[i].values()):.2f}ms" for i in range(n_rounds)))
    print(f"study 耗时分布：p50={np.percentile(list(study_mean.values()), 50):.2f}  "
          f"p90={np.percentile(list(study_mean.values()), 90):.2f}  "
          f"max={max(study_mean.values()):.2f}  min={min(study_mean.values()):.2f}")
    print()

    limit = args.limit_ms
    if avg_ms <= limit:
        verdict = f"未超过上限"
    elif avg_ms <= 150:
        verdict = f"超过上限（属「暂不认定」档，可申请一次整改复测）"
    else:
        verdict = f"严重超过上限（>150ms，不予复测）"

    concl = (
        f"[CONCLUSION] 结论：{len(study_ids)} 个 study、batch=1 串行、连续 {n_rounds} 轮；"
        f"单 study 端到端墙钟时间先按每 study {n_rounds} 轮取均值，再对 {len(study_ids)} 个 study 取平均，"
        f"最终平均耗时 {avg_ms:.1f} ms，{verdict}；"
        f"预测结果与 submission.csv 比对（概率统一保留小数点后 {args.ndigits} 位）"
        f"{len(study_ids) - len(mism) - len([s for s in study_ids if s not in resolved])} 个 study 一致，"
        f"不一致 {len(mism)} 个；推理精度 {args.precision}。"
    )
    print(concl)
    if mism:
        print()
        print(f"[不一致清单] 共 {len(mism)} 个 study：")
        for sid, res in mism[:20]:
            print(f"  {sid}: {res['reason']}" + (f"（maxΔ={res['maxd']:.3g}）" if res["maxd"] is not None else ""))
        if len(mism) > 20:
            print(f"  ……其余 {len(mism) - 20} 个见 json")

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "avg_ms": avg_ms,
                    "limit_ms": limit,
                    "n_studies": len(study_ids),
                    "rounds": n_rounds,
                    "per_study_ms": study_mean,
                    "phases_ms_per_study": {k: v / n for k, v in phase_acc.items()},
                    "n_mismatch": len(mism),
                    "mismatches": [{"study": s, **r} for s, r in mism],
                    "precision": args.precision,
                    "gate": args.gate,
                    "ndigits": args.ndigits,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[INFO] 明细已写 {args.json}")

    return 0 if (not mism and avg_ms <= limit) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="端到端耗时 + 一致性核验（官方 study 级口径）")
    # 兼容主办方命令形态：位置参数 submission, pictures_100, pictures_5
    ap.add_argument("pos", nargs="*", help="[submission.csv] [pictures_100] [pictures_5]")
    ap.add_argument("--submission", default=None)
    ap.add_argument("--pictures_100", default=None)
    ap.add_argument("--pictures_5", default=None)
    ap.add_argument("--study-from", choices=["auto", "dir", "file"], default="auto")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--limit-ms", type=float, default=100.0)
    ap.add_argument("--gate", type=float, default=0.5, help="二值判定阈值，官方默认 0.5")
    ap.add_argument("--ndigits", type=int, default=4, help="一致性比对保留小数位，官方 4")
    ap.add_argument("--precision", default="fp16", help="申报精度：fp32/fp16/int8/bf16")
    ap.add_argument("--io-workers", type=int, default=4, help="study 内并行读图线程数（不跨 study）")
    ap.add_argument("--study-limit", type=int, default=0, help="只测前 N 个 study（调试用）")
    ap.add_argument("--out-csv", default="cost_out.csv")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-cuda", dest="cuda", action="store_false")
    ap.set_defaults(cuda=True)
    a = ap.parse_args(argv)

    if len(a.pos) >= 1 and not a.submission:
        a.submission = a.pos[0]
    if len(a.pos) >= 2 and not a.pictures_100:
        a.pictures_100 = a.pos[1]
    if len(a.pos) >= 3 and not a.pictures_5:
        a.pictures_5 = a.pos[2]
    if not a.submission or not a.pictures_100:
        ap.error("必须给 submission.csv 和 pictures_100")

    return run(a)


if __name__ == "__main__":
    sys.exit(main())
