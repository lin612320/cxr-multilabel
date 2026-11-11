#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""7 员推理加速 benchmark —— **真 batch=1 端到端**（2026-11-11 重写）。

要回答：78.06 那件（7 员）能不能在不动权重、不动预测的前提下，从约 149 ms 压到 ≤100 ms。
规则依据：《补充说明》第九条(二)(三) —— 100–150 ms 暂不认定、可限期优化后复测一次，
且复测只允许优化「推理实现（精度、算子、量化、编译）」，不得换权重、不得改预测；
允许 |Δp|≤1e-3 且不改变二值判定与排序。

⚠️ 2026-11-11 重写原因（黄建豪指出，全部成立）：
  上一版用 `torch.stack(pre[s])` 把 100 张拼成**一个 batch=100** 再前向、再除以 100 ——
  量到的是吞吐，不是 batch=1 端到端；而本轮要验证的恰恰是「batch=1 时 launch/访存受限」，
  那个数会给出**虚假的 ≤100 ms 达标**，不能作为复测证据。
  另外上一版把 preprocess 放在计时区外、只把 load_gray 计入 decode，
  也不符合官方口径「从读取图片文件到写出最终预测结果」。
  现在：**每轮完整重跑 100 张，逐张 解码 → 裁边 → resize → 上卡 → batch=1 前向 → 概率**，
  整段计时后除以 100；一致性也在 batch=1 的逐张输出上比。

四组（每组都完整跑 100 张 × 3 轮）：
  A_base        现状（Inferencer 默认路径，成员串行）
  B_compile     torch.compile(mode="reduce-overhead")（自动 CUDA Graph）
  C_multistream 4 条 CUDA stream：一张图内的成员分发到多流并发（权重不动）
  D_compile_ms  B + C

用法：
  python scripts/bench_speedup.py --model-dir submit/model_s04 \
      --per-class-json ops/perclass_s04.json \
      --pictures100 ~/zwork/pics100/pictures_100 --pictures5 ~/zwork/pics100/pictures_5 \
      --out results/bench_speedup.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "submit" / "code"))

from utils import (Inferencer, load_gray, load_per_class_json, log,  # noqa: E402
                   preprocess_array, to_tensor_chw)

N_ROUNDS = 3
WARMUP = 5
TOL = 1e-3
LIMIT = 100.0


def list_imgs(d: Path, n: int):
    ps = sorted(p for p in d.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(ps) < n:
        raise SystemExit(f"{d} 只有 {len(ps)} 张，不够 {n}")
    return ps[:n]


def run_batch1(infer, paths, sizes, streams=None):
    """完整跑一遍：逐张 解码+裁边+resize+上卡+batch=1 前向。返回 {rid: (N,10)}。

    ⚠️ 2026-11-11 第二次修（黄建豪重跑后四组全挂，`results={}`）：
    上一版直接 `net(x)`，漏了两件事 ——
      1) 没有 `x.half()`：模型在 `Inferencer.load()` 里已被 `model.half()`，输入却是 float32
         ⇒ `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type
         (torch.cuda.HalfTensor) should be the same`。四组全死在这一句。
      2) 用了 `softmax`：这是**多标签**任务，出件用的是 `sigmoid`。softmax 会强行让 10 类
         概率和等于 1，概率全错（虽然不影响排序 AUC，但拿它当"预测没变"的证据是错的）。
    现在**直接复用 `infer._forward_tensor()`** —— 那正是 predict.py / cost.py 走的同一条
    推理函数（fp16 half + autocast + sigmoid），符合《补充说明》第九条(三)「同一推理函数」的要求。
    """
    rids = list(sizes)
    out = {rid: np.zeros((len(paths), 10), dtype=np.float32) for rid in rids}
    nst = len(streams) if streams else 0
    for i, p in enumerate(paths):
        arr = load_gray(p)                                   # 解码（计入）
        chw = {}
        for sz in set(sizes.values()):
            chw[sz] = to_tensor_chw(preprocess_array(arr, sz),  # 裁边+resize（计入）
                                    infer.mean, infer.std)
        if streams:                                          # 一张图内成员并发
            for j, rid in enumerate(rids):
                st = streams[j % nst]
                with torch.cuda.stream(st):
                    out[rid][i] = infer._forward_tensor(chw[sizes[rid]].unsqueeze(0),
                                                        infer.models[rid]["net"])[0]
            for st in streams:
                st.synchronize()
        else:                                                # 成员串行
            for rid in rids:
                out[rid][i] = infer._forward_tensor(chw[sizes[rid]].unsqueeze(0),
                                                    infer.models[rid]["net"])[0]
    return out


def bench(tag, infer, p100, p5, sizes, ref, streams=None):
    try:
        run_batch1(infer, p5, sizes, streams)                # 预热（compile 也发生在这）
        rounds, first = [], None
        for r in range(N_ROUNDS):
            t0 = time.perf_counter()
            probs = run_batch1(infer, p100, sizes, streams)
            torch.cuda.synchronize()
            rounds.append((time.perf_counter() - t0) / len(p100) * 1000.0)
            if r == 0:
                first = probs
        e2e = float(np.mean(rounds))
        res = {"e2e_ms_batch1": round(e2e, 2),
               "rounds": [round(x, 2) for x in rounds],
               "pass_100ms": bool(e2e <= LIMIT)}
        if ref is not None:
            worst = max(float(np.abs(ref[k] - first[k]).max()) for k in first)
            nbad = sum(int((np.abs(ref[k] - first[k]) > TOL).any(axis=1).sum()) for k in first)
            same = bool(all(np.array_equal(np.argsort(-ref[k], axis=1),
                                           np.argsort(-first[k], axis=1)) for k in first))
            res.update({"max_dp": worst, "n_img_over_tol": int(nbad), "same_order": same})
        log(f"[bench] {tag:<14} 端到端(batch=1) {e2e:7.2f} ms  "
            f"{'PASS' if e2e <= LIMIT else 'OVER'}  轮次={res['rounds']}"
            + ("" if ref is None else
               f"  max|Δp|={res['max_dp']:.2e} 超差张数={res['n_img_over_tol']} 排序同={res['same_order']}"))
        return res
    except Exception as e:
        log(f"[bench] {tag} 失败：{type(e).__name__}: {e}")
        traceback.print_exc()
        return None


def member_meta(mdir: Path, sizes: dict) -> dict:
    """每个成员落盘文件的字节数与 sha256（任务书要求的返回物）。"""
    meta = {}
    for rid in sizes:
        p = mdir / f"{rid}.pth"
        if p.exists():                        # 注意软链：exists() 会跟随链接
            real = p.resolve()
            h = hashlib.sha256()
            with open(real, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            meta[rid] = {"link": str(p), "real": str(real),
                         "bytes": real.stat().st_size, "sha256": h.hexdigest()}
        else:
            meta[rid] = {"link": str(p), "missing": True}
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--pictures100", required=True)
    ap.add_argument("--pictures5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true",
                    help="只跑 A32_base（现状，fp32）。用途：先花 3 分钟回答「78.06 到底是不是已经 >150ms」"
                         "——>150 属「严重超限、不再安排复测」，那就没必要再花 40 分钟找救法。")
    ap.add_argument("--fp16", action="store_true",
                    help="额外测一组 fp16 作「精度优化」候选（规则允许，需验证 |Δp|≤1e-3）。"
                         "**基线组一律用 fp32，因为 78.06 那件实际是 fp16=False 出的**，"
                         "用 fp16 当基线会低估真实耗时。")
    a = ap.parse_args()

    mdir = Path(a.model_dir)
    per_class = load_per_class_json(a.per_class_json)
    infer = Inferencer(mdir, None, fp16=True, per_class=per_class).load(verbose=True)
    sizes = {rid: int(m["size"]) for rid, m in infer.models.items()}
    log(f"[bench] model_dir={mdir}  成员 {len(sizes)} 个  尺寸 {sorted(set(sizes.values()))}")

    p100 = list_imgs(Path(a.pictures100), 100)
    p5 = list_imgs(Path(a.pictures5), WARMUP)
    log(f"[bench] 计时图 100={len(p100)} 预热={len(p5)}  口径=batch=1 逐张端到端（含解码/裁边/resize）")

    res, ref32 = {}, None

    # ---- 基线：fp32（与 78.06 那件出件时的精度一致）----
    infer32 = Inferencer(mdir, None, fp16=False, per_class=per_class).load(verbose=True)
    log(f"[bench] 基线精度 fp32（Inferencer.fp16={infer32.fp16}）；78.06 那件就是 fp32 出的")
    r = bench("A32_base", infer32, p100, p5, sizes, None)
    if r:
        res["A32_base"] = r
        ref32 = run_batch1(infer32, p100, sizes)

    if a.quick:
        out_q = {"model_dir": str(mdir), "members": list(sizes), "n_img": len(p100),
                 "caliber": "QUICK: 只测 A32_base（fp32 现状，batch=1 逐张端到端，3 轮均值）",
                 "tol": TOL, "limit_ms": LIMIT,
                 "member_meta": member_meta(mdir, sizes), "results": res}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out_q, ensure_ascii=False, indent=2), encoding="utf-8")
        e2e = res.get("A32_base", {}).get("e2e_ms_batch1")
        if e2e is None:
            log("[bench] QUICK 结论：A32_base 没跑出来，无法判定")
        elif e2e > 150:
            log(f"[bench] QUICK 结论：{e2e} ms > 150 ⇒ 属「严重超限」，按第九条(二)不再安排复测，"
                f"78.06 这条路判死；不必再跑优化组")
        elif e2e > LIMIT:
            log(f"[bench] QUICK 结论：{e2e} ms 落在 100–150 灰区 ⇒ 值得跑 full 找救法")
        else:
            log(f"[bench] QUICK 结论：{e2e} ms ≤100 ⇒ 现状就合规，直接出件")
        return 0

    # ---- fp32 + compile ----
    try:
        for rid in infer32.models:
            infer32.models[rid]["net"] = torch.compile(infer32.models[rid]["net"],
                                                       mode="reduce-overhead", fullgraph=False)
        r = bench("B32_compile", infer32, p100, p5, sizes, ref32)
        if r:
            res["B32_compile"] = r
    except Exception as e:
        log(f"[bench] fp32+compile 不可用：{type(e).__name__}: {e}")

    # ---- fp32 + skip（多流）----
    i32b = Inferencer(mdir, None, fp16=False, per_class=per_class).load(verbose=False)
    st = [torch.cuda.Stream() for _ in range(4)]
    r = bench("C32_multistream", i32b, p100, p5, sizes, ref32, streams=st)
    if r:
        res["C32_multistream"] = r

    # ---- fp16 基线（「精度优化」候选；规则允许，但需 |Δp|≤1e-3）----
    infer16 = Inferencer(mdir, None, fp16=True, per_class=per_class).load(verbose=False)
    r = bench("A16_base", infer16, p100, p5, sizes, ref32)
    if r:
        res["A16_base"] = r
        # fp16 + compile（若 A16 已达标，这条通常不必用）
        try:
            for rid in infer16.models:
                infer16.models[rid]["net"] = torch.compile(infer16.models[rid]["net"],
                                                           mode="reduce-overhead", fullgraph=False)
            r = bench("B16_compile", infer16, p100, p5, sizes, ref32)
            if r:
                res["B16_compile"] = r
        except Exception as e:
            log(f"[bench] fp16+compile 不可用：{type(e).__name__}: {e}")

    out = {"model_dir": str(mdir), "members": list(sizes), "n_img": len(p100),
           "caliber": ("batch=1 per-image end-to-end (decode+preprocess+forward), mean of 3 rounds. "
                 "已知偏差1：未把 study 聚合/blend/alpha 的融合开销计入（numpy 级，预计 <1ms）。"
                 "已知偏差2：_forward_tensor 内部 .cpu().numpy() 每张同步，会低估多流并行收益。"
                 "基线为 fp32（与 78.06 那件出件精度一致）；fp16 组只作「精度优化」候选。"),
           "tol": TOL, "limit_ms": LIMIT,
           "member_meta": member_meta(mdir, sizes), "results": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    best = min((v["e2e_ms_batch1"] for v in res.values()), default=None)
    log(f"[bench] 已写 {a.out}")
    log(f"[bench] 结论：最快端到端(batch=1) = {best} ms；"
        f"{'有方案 ≤100ms' if best and best <= LIMIT else '没有任何方案 ≤100ms'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
