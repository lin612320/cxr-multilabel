#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""7 员推理加速 benchmark（2026-11-11）。

要回答一句话：**在不改权重、不改预测的前提下，78.06 那件（7 员）能不能从 149 ms 压到 ≤100 ms。**

依据《补充说明》第九条(二)：100–150 ms 属「暂不认定，允许限期优化后复测一次」，
且「复测仅允许优化推理实现（精度、算子、量化、编译），不得更换已提交模型权重或改变预测结果」。
第九条(三)：复测允许 |Δp|≤1e-3 且不改变二值判定与排序。

所以这里测四组，每组都按官方口径（100 张 × batch=1 × 连续 3 轮，含解码到出结果）：
  A_base        现状（Inferencer 默认路径）
  B_compile     torch.compile(mode="reduce-overhead")，该 mode 自动启用 CUDA Graph
  C_multistream 4 条 CUDA stream 并发跑成员（不动权重）
  D_compile_ms  B 基础上再多流（若 B 成功）

一致性：B/C/D 的「每成员每图 10 类概率」与 A 逐张比对，打印 max|Δp| 与超容差张数。

用法：
  python scripts/bench_speedup.py --model-dir submit/model \
      --per-class-json ops/perclass_s04.json \
      --pictures100 ~/zwork/pics100/pictures_100 --pictures5 ~/zwork/pics100/pictures_5 \
      --out results/bench_speedup.json
"""
from __future__ import annotations

import argparse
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


def preload(paths, infer, sizes):
    """一张图只解码一次，再按各成员 size 预处理（与 predict.py 同口径）。"""
    out = {s: [] for s in set(sizes.values())}
    for p in paths:
        arr = load_gray(p)
        for s in out:
            out[s].append(to_tensor_chw(preprocess_array(arr, s), infer.mean, infer.std))
    return out


def time_decode(paths, rounds=2):
    t0 = time.perf_counter()
    for _ in range(rounds):
        for p in paths:
            load_gray(p)
    return (time.perf_counter() - t0) / (len(paths) * rounds) * 1000


def run_all(infer, pre, sizes, streams=None):
    out = {}
    if streams:
        for i, (rid, s) in enumerate(sizes.items()):
            with torch.cuda.stream(streams[i % len(streams)]):
                x = torch.stack(pre[s]).to(infer.device, non_blocking=True)
                with torch.no_grad():
                    y = infer.models[rid]["net"](x)
                out[rid] = torch.softmax(y.float(), dim=1).cpu().numpy()
        torch.cuda.synchronize()
    else:
        by = {}
        for rid, s in sizes.items():
            by.setdefault(s, []).append(rid)
        for s, rids in by.items():
            x = torch.stack(pre[s]).to(infer.device, non_blocking=True)
            for rid in rids:
                with torch.no_grad():
                    y = infer.models[rid]["net"](x)
                out[rid] = torch.softmax(y.float(), dim=1).cpu().numpy()
            del x
    return out


def bench(tag, infer, pre100, pre5, sizes, dec_ms, ref, streams=None):
    try:
        run_all(infer, pre5, sizes, streams)          # 预热（编译也发生在这里）
        rounds, first = [], None
        for r in range(N_ROUNDS):
            t0 = time.perf_counter()
            probs = run_all(infer, pre100, sizes, streams)
            torch.cuda.synchronize()
            rounds.append((time.perf_counter() - t0) / len(pre100[list(sizes.values())[0]]) * 1000)
            if r == 0:
                first = probs
        fwd = float(np.mean(rounds))
        e2e = dec_ms + fwd
        res = {"fwd_ms": round(fwd, 2), "decode_ms": round(dec_ms, 2),
               "e2e_ms": round(e2e, 2), "rounds": [round(x, 2) for x in rounds],
               "pass_100ms": bool(e2e <= LIMIT)}
        if ref is not None:
            worst = max(float(np.abs(ref[k] - first[k]).max()) for k in first)
            nbad = sum(int((np.abs(ref[k] - first[k]) > TOL).any(axis=1).sum()) for k in first)
            res.update({"max_dp": worst, "n_img_over_tol": int(nbad),
                        "same_order": bool(np.all([np.array_equal(np.argsort(-ref[k], axis=1),
                                                                 np.argsort(-first[k], axis=1))
                                                  for k in first]))})
        log(f"[bench] {tag:<14} 前向 {fwd:6.2f} + 解码 {dec_ms:5.2f} = 端到端 {e2e:6.2f} ms "
            f"{'PASS' if e2e <= LIMIT else 'OVER'}"
            + ("" if ref is None else
               f"   max|Δp|={res['max_dp']:.2e} 超差张数={res['n_img_over_tol']} 排序同={res['same_order']}"))
        return res
    except Exception as e:
        log(f"[bench] {tag} 失败：{type(e).__name__}: {e}")
        traceback.print_exc()
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--pictures100", required=True)
    ap.add_argument("--pictures5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mdir = Path(a.model_dir)
    per_class = load_per_class_json(a.per_class_json)
    infer = Inferencer(mdir, None, fp16=True, per_class=per_class).load(verbose=True)
    sizes = {rid: int(m["size"]) for rid, m in infer.models.items()}
    log(f"[bench] 成员 {len(sizes)} 个  尺寸 {sorted(set(sizes.values()))}")

    p100 = list_imgs(Path(a.pictures100), 100)
    p5 = list_imgs(Path(a.pictures5), WARMUP)
    pre100, pre5 = preload(p100, infer, sizes), preload(p5, infer, sizes)
    dec_ms = time_decode(p100)
    log(f"[bench] 解码 {dec_ms:.2f} ms/张（100 张 × 2 遍）")

    res = {}
    ref = None
    r = bench("A_base", infer, pre100, pre5, sizes, dec_ms, None)
    if r:
        res["A_base"] = r
        ref = run_all(infer, pre100, sizes)

    # B: compile(reduce-overhead) —— 自动 CUDA Graph
    try:
        for rid in infer.models:
            infer.models[rid]["net"] = torch.compile(infer.models[rid]["net"],
                                                     mode="reduce-overhead", fullgraph=False)
        r = bench("B_compile", infer, pre100, pre5, sizes, dec_ms, ref)
        if r:
            res["B_compile"] = r
    except Exception as e:
        log(f"[bench] torch.compile 不可用：{type(e).__name__}: {e}")

    # C: 未编译 + 多流
    i2 = Inferencer(mdir, None, fp16=True, per_class=per_class).load(verbose=False)
    st = [torch.cuda.Stream() for _ in range(4)]
    r = bench("C_multistream", i2, pre100, pre5, sizes, dec_ms, ref, streams=st)
    if r:
        res["C_multistream"] = r

    # D: 编译 + 多流
    if "B_compile" in res:
        i3 = Inferencer(mdir, None, fp16=True, per_class=per_class).load(verbose=False)
        try:
            for rid in i3.models:
                i3.models[rid]["net"] = torch.compile(i3.models[rid]["net"],
                                                      mode="reduce-overhead", fullgraph=False)
            st3 = [torch.cuda.Stream() for _ in range(4)]
            r = bench("D_compile_ms", i3, pre100, pre5, sizes, dec_ms, ref, streams=st3)
            if r:
                res["D_compile_ms"] = r
        except Exception as e:
            log(f"[bench] D 失败：{type(e).__name__}: {e}")

    out = {"members": list(sizes), "n_img": len(p100), "tol": TOL, "limit_ms": LIMIT,
           "results": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    best = min((v["e2e_ms"] for v in res.values()), default=None)
    log(f"[bench] 已写 {a.out}   最快端到端 = {best} ms")
    log(f"[bench] 结论：{'有方案 ≤100ms' if best and best <= LIMIT else '没有任何方案 ≤100ms'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
