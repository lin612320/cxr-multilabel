# -*- coding: utf-8 -*-
"""生成「并入官方验证集」的训练配置：`configs/mv_<成员>.yaml`

原则：**只加一个键，别的一个字都不动。**

为什么不手写 5 个新 yaml：这 5 个成员的配置是历史训练的原件（k04 还是 10-22 冻结的），
手抄一遍就可能把 seed / epochs / lr / 增广抄错，而错一个键就白烧 3 小时卡，
还会让「并入验证集」的收益和别的变量混在一起，事后掰不清。

做法：文本级追加 `add_valid_to_train: true`，如果原文件里已经有这个键或
`valid_official: true`，改成合规组合（两者不能同时开，见 train.py 的硬检查），
然后用 yaml.safe_load 对拍：**除这两个键之外必须逐键相等**，否则不写文件。

跑法： py scripts/make_merge_valid_configs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "configs"

#: 成员 rid -> 原配置（历史训练用的原件，不许改）
SRC = {
    "k01_convnext_t_320_e25_s7_full":
        "experiments/batch_20261024_b/configs/k01_convnext_t_320_e25_s7_full.yaml",
    "k04_convnext_s_320_e25_s42_full":
        "experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml",
    "m02_convnext_t_ssl_320_e10_s42_full":
        "experiments/batch_20261025_b/configs/m02_convnext_t_ssl_320_e10_s42_full.yaml",
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7":
        "experiments/batch_20261106_a/configs/t02_efficientnetv2s_full_e8_grouped_hflip_s7.yaml",
    "w02_convnextbase_full_e10_grouped_hflip_s7":
        "experiments/batch_20261108_a/configs/w02_convnextbase_full_e10_grouped_hflip_s7.yaml",
}

ALLOWED_DIFF = {"add_valid_to_train", "valid_official"}


def main() -> int:
    try:
        import yaml
    except ImportError:
        print("[FATAL] 需要 pyyaml 才能在写盘前逐键对拍", file=sys.stderr)
        return 2

    fails = []
    for rid, rel in SRC.items():
        src = ROOT / rel
        if not src.exists():
            print(f"  ❌ 缺原配置 {rel}")
            fails.append(rid)
            continue
        text = src.read_text(encoding="utf-8")
        base = yaml.safe_load(text)
        if not isinstance(base, dict):
            print(f"  ❌ {rel} 不是顶层 mapping")
            fails.append(rid)
            continue

        # 文本级处理：去掉旧的 add_valid_to_train / 改写 valid_official，然后追加
        kept = [ln for ln in text.splitlines()
                if not ln.lstrip().startswith("add_valid_to_train:")
                and not ln.lstrip().startswith("valid_official:")]
        kept.append("")
        kept.append("# 2026-11-12 生成：训练集并入官方验证集（《规则》第 3 条）。")
        kept.append("# 选择（成员表 / blend_w / alpha / 轮数）均在并入前定死，并入后不再用官方验证集做任何选择。")
        kept.append("add_valid_to_train: true")
        kept.append("valid_official: false")
        new_text = "\n".join(kept).rstrip() + "\n"

        new = yaml.safe_load(new_text)
        diff = {k for k in set(base) | set(new) if base.get(k) != new.get(k)}
        bad = diff - ALLOWED_DIFF
        if bad:
            print(f"  ❌ {rid} 除白名单外还有键变了：{sorted(bad)}")
            fails.append(rid)
            continue
        if not new.get("add_valid_to_train"):
            print(f"  ❌ {rid} add_valid_to_train 没落上")
            fails.append(rid)
            continue

        dst = OUTDIR / f"mv_{rid}.yaml"
        dst.write_text(new_text, encoding="utf-8")
        print(f"  ✅ {dst.name}")
        print(f"      源 {rel}")
        print(f"      差异键 {sorted(diff)}"
              f"；epochs={new.get('epochs')} seed={new.get('seed')} "
              f"size={new.get('size')} model={new.get('model')}")

    if fails:
        print(f"\n[FAIL] {len(fails)} 个成员没生成：{fails}")
        return 1
    print(f"\n[OK] 5 份 mv_*.yaml 已生成，除 add_valid_to_train/valid_official 外逐键与原配置相同")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
