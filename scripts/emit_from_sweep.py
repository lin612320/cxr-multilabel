"""scripts/emit_from_sweep.py —— 把逐类 sweep 的「可采纳」结果直接落成提交件

为什么要有这一步
================
`ops/agg_diagnose.py --per-class-sweep` 只给数：每一类换掉谁 / 加入谁、融合 AUC、
400 次配对 bootstrap 的 CI。它**不出 CSV**。而比赛只剩每天一格提交，
人要的是「能上传的文件 + 每个文件改了什么 + sha256」，不是让我手抄参数再跑一遍。

本脚本做的事：
  1. 读 sweep json（`rows[*].adoptable` 已经是「delta ≥ min_gain 且 ci95 下界 > 0」的过滤结果）；
  2. **每类单独一件**：只改一个类，风险最小，方便逐个试；
  3. **合并一件**：把所有可采纳改动一次做完（限制最多 max_classes 个类，按 delta 排序）；
  4. 每件都记 sha256 / 字节数 / 改了哪些类 / 本地 Δmacro 估计 / 体积门卫结果。

出件一律调 `ops/force_swap.py` —— 它内置三件事，不能绕：
  · 500MB 体积门卫按**成员并集**取（缺一个就硬失败，不放行）；
  · 逐类换/加的并集算术（旧成员留在别的类里仍算体积）；
  · 跟随底座的 study 顺序与换行符（CRLF/LF）。

用法：
  python scripts/emit_from_sweep.py \
      --sweep results/.../sweep12.json \
      --base-csv "11.03作业/提交_20261104/submission.csv" \
      --per-class-json ops/perclass_w02.json \
      --npz results/.../_probs/test_all12_img.npz \
      --out-dir results/.../emit --budget-mb 500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

NUM_CLASSES = 10


def main() -> int:
    ap = argparse.ArgumentParser(description="把 sweep 的可采纳结果落成提交件")
    ap.add_argument("--sweep", required=True, help="agg_diagnose 的 per-class-sweep json")
    ap.add_argument("--base-csv", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--npz", nargs="+", required=True, help="test 侧概率池（含新成员）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-mb", type=float, default=500.0)
    ap.add_argument("--max-classes", type=int, default=4,
                    help="合并件最多同时改几个类（按 delta 排序）")
    ap.add_argument("--min-ci-lo", type=float, default=0.0,
                    help="额外收紧：要求 bootstrap CI 下界 > 这个值才采纳")
    ap.add_argument("--tag", default="sweep")
    ap.add_argument("--allow-ci-cross", action="store_true",
                    help="严格门卫（ci95 下界>0）一个都不给时，退回「Δ 最大」的变体出件。"
                         "平台保留最高分 ⇒ 下行风险为 0，空着才是损失。回落件会带 _fallback 后缀")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep = json.loads(Path(args.sweep).read_text(encoding="utf-8"))

    def locate_rows(d):
        """agg_diagnose 的 --out 是嵌套的：per-class-sweep 在 d["per_class_sweep"]["rows"]。
        b1124r 我按顶层 d["rows"] 读，直接 FAIL —— 这里三种路径都试。"""
        if isinstance(d.get("per_class_sweep"), dict) and d["per_class_sweep"].get("rows"):
            return d["per_class_sweep"]["rows"], d["per_class_sweep"]
        if isinstance(d.get("rows"), list) and d["rows"]:
            return d["rows"], d
        return None, None

    rows, sw_meta = locate_rows(sweep)
    if not rows:
        print("  [FAIL] sweep json 里定位不到 per-class-sweep 的 rows")
        print("         顶层键有：", list(sweep.keys()))
        return 4
    print(f"  读入 {len(rows)} 个类；bootstrap={sw_meta.get('bootstrap_rounds')}"
          f" min_gain={sw_meta.get('min_gain')}")

    # ---- 每个类挑一条最好的可采纳改动 ----
    picks = []
    for r in rows:
        c = r.get("class")
        adopt = r.get("adoptable") or []
        if not adopt:
            continue
        best = max(adopt, key=lambda v: v.get("delta", -9))
        lo = None
        if isinstance(best.get("ci95"), (list, tuple)) and len(best["ci95"]) == 2:
            lo = float(best["ci95"][0])
        if lo is not None and lo <= args.min_ci_lo:
            continue
        picks.append({"class": c, "kind": best.get("kind"), "old": best.get("old"),
                      "new": best.get("new"), "delta": float(best.get("delta", 0.0)),
                      "ci95": best.get("ci95")})
    relaxed = False
    if not picks:
        if not args.allow_ci_cross:
            print("  没有可采纳的改动（所有类的 ci95 下界都不 > 0）——这一批不出件，这是正常结果")
            return 0
        print("  严格门卫没有可采纳项 → 退回 fallback：取每个类「Δ 最大」的变体（CI 可能跨 0）")
        relaxed = True
        for r in rows:
            vs = [v for v in (r.get("variants") or []) if v.get("delta", -9) > 0]
            if not vs:
                continue
            best = max(vs, key=lambda v: v["delta"])
            picks.append({"class": r["class"], "kind": best.get("kind"),
                          "old": best.get("old"), "new": best.get("new"),
                          "delta": float(best["delta"]), "ci95": best.get("ci95")})
        if not picks:
            print("  fallback 也没有任何 Δ>0 的变体 —— 这一批确实没有可交的东西")
            return 0
    if relaxed:
        args.tag = args.tag + "_fallback"

    picks.sort(key=lambda p: -p["delta"])
    print(f"  可采纳 {len(picks)} 个类（按 Δ 排序）：")
    for p in picks:
        print(f"    c{p['class']:<2} {p['kind']:<7} {str(p['old']):>6} → {p['new']:<6}"
              f"  Δ {p['delta']:+.6f}  ci95 {p['ci95']}")

    def call_force_swap(changes, out_name):
        cmd = [sys.executable, "ops/force_swap.py",
               "--base-csv", args.base_csv,
               "--per-class-json", args.per_class_json,
               "--npz", *args.npz,
               "--out", str(out_dir / out_name),
               "--budget-mb", str(args.budget_mb)]
        for p in changes:
            if p["kind"] == "replace":
                cmd += ["--class-replace", f"{p['class']}={p['old']}={p['new']}"]
            else:
                cmd += ["--class-add", f"{p['class']}={p['new']}"]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(f"    [FAIL] force_swap 退出码 {r.returncode}（{out_name}）")
            tail = (r.stdout or "").strip().splitlines()[-12:]
            for ln in tail:
                print("      " + ln)
            return None
        p_out = out_dir / out_name
        if not p_out.exists():
            print(f"    [FAIL] force_swap 说成功但没产出 {p_out}")
            return None
        raw = p_out.read_bytes()
        return {"csv": str(p_out), "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "changes": [{"class": p["class"], "kind": p["kind"],
                             "old": p["old"], "new": p["new"],
                             "delta": p["delta"], "ci95": p["ci95"]}
                            for p in changes]}

    results = []
    # 每类单独一件（风险最小，方便一个一个试）
    for i, p in enumerate(picks):
        name = f"{args.tag}_c{p['class']}_{p['kind']}_{p['new']}.csv"
        r = call_force_swap([p], name)
        if r:
            print(f"    ✅ {name}  {r['bytes']:,} B  sha={r['sha256'][:16]}"
                  f"  Δ≈{p['delta']:+.6f}")
            results.append(r)

    # 合并一件
    combo = picks[: max(1, args.max_classes)]
    if len(combo) > 1:
        name = f"{args.tag}_combo{len(combo)}.csv"
        r = call_force_swap(combo, name)
        if r:
            print(f"    ✅ {name}  {r['bytes']:,} B  sha={r['sha256'][:16]}"
                  f"  合计 Δ≈{sum(x['delta'] for x in combo):+.6f}"
                  f"（改动 {[x['class'] for x in combo]}）")
            results.append(r)

    rep = out_dir / f"{args.tag}_emit_report.json"
    rep.write_text(json.dumps({"base_csv": args.base_csv, "picks": picks,
                               "candidates": results,
                               "relaxed": relaxed,
                               "budget_mb": args.budget_mb},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  报告 {rep}")
    print(f"  共 {len(results)} 份候选件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
