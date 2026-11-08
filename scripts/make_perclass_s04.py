#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「s04 集」逐类成员表：把 w02 表里的 k01 全部换成 s04。

为什么是这一件：线上 77.89 用的是 w02 表（c1/c3/c5/c10 里都有 k01）。
2026-11-06 那次 78.08 的真实机制，就是把这 4 个类的 k01 换成 s04（MaxViT e12 s999，
单模 0.803144 vs k01 0.791569，单模分差 +0.0116），线上 +0.18。
那次是在成品 csv 上做加减，所以复算不出来；这里用「换成员 + 代码重算」把同一件事做干净。

体积核对（第8条 500 MiB）：
    现役 7 员 fp16 = 479.11 MiB
    去掉 k01（convnext_t，53.08）换上 s04（maxvit_t，58.01）
    ⇒ 484.04 MiB，合规（与 BASE_78.08.md 记录的一致）

只改表，不动权重，不训练。输出可直接给 predict.py --per-class-json。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OLD = "k01_convnext_t_320_e25_s7_full"
NEW = "s04_maxvit224_e12_s999"
FP16_MB = {
    "g04_densenet201_320_e10_s42_full": 34.55,
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7": 38.51,
    "k01_convnext_t_320_e25_s7_full": 53.08,
    "k04_convnext_s_320_e25_s42_full": 94.34,
    "m02_convnext_t_ssl_320_e10_s42_full": 53.08,
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7": 38.51,
    "w02_convnextbase_full_e10_grouped_hflip_s7": 167.04,
    "s04_maxvit224_e12_s999": 58.01,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="ops/perclass_w02.json")
    ap.add_argument("--out", default="ops/perclass_s04.json")
    ap.add_argument("--old", default=OLD)
    ap.add_argument("--new", default=NEW)
    a = ap.parse_args()

    src = Path(a.base)
    if not src.exists():
        print(f"[FAIL] 基准表不存在：{src}", file=sys.stderr)
        return 2
    d = json.loads(src.read_text(encoding="utf-8"))
    tbl = d.get("per_class_members") if isinstance(d.get("per_class_members"), dict) else d
    if not isinstance(tbl, dict) or "c1" not in tbl:
        print(f"[FAIL] {src} 里找不到 c1..c10（顶层键：{list(d)[:8]}）", file=sys.stderr)
        return 3

    out = {k: list(v) for k, v in tbl.items()}
    swapped: list[str] = []
    for k in sorted(out, key=lambda x: int(x[1:]) if x[1:].isdigit() else 99):
        if a.old in out[k]:
            out[k] = [a.new if m == a.old else m for m in out[k]]
            swapped.append(k)

    members = sorted({m for v in out.values() for m in v})
    vol = sum(FP16_MB.get(m, 0.0) for m in members)
    print(f"[表] {src} → {a.out}")
    print(f"[换] {a.old} → {a.new}，涉及类：{swapped or '无（基准表里没有 k01）'}")
    print(f"[并集] {len(members)} 个成员：")
    for m in members:
        print(f"    {FP16_MB.get(m, float('nan')):7.2f} MiB  {m}")
    print(f"[体积] fp16 合计 = {vol:.2f} MiB  "
          f"{'✅ ≤500' if vol <= 500 else '❌ 超 500，必须 int8 或换别的'}")
    for k in sorted(out, key=lambda x: int(x[1:])):
        print(f"    {k}: {out[k]}")
    if vol > 500:
        print("[FAIL] 体积超限，不写文件", file=sys.stderr)
        return 4

    payload = {
        "_comment": "s04 集：w02 表里 k01 全部换成 s04（MaxViT e12 s999）。"
                    "78.08 那次机制的可复现实现。由 scripts/make_perclass_s04.py 生成。",
        "_base": str(src),
        "_swap": f"{a.old} -> {a.new}",
        "_classes_swapped": swapped,
        "_fp16_total_mib": round(vol, 2),
        "per_class_members": out,
    }
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"[OK] 已写 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
