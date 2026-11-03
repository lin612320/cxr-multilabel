"""tests/test_agg_nested.py —— 钉住 ops/agg_nested.py

核心要钉的两件事：
1. **工具必须能测出「max 更好」**（否则真数据给「没增益」时我分不清是真结论还是工具瞎了）。
2. **池化伪影必须被显式暴露**：同一个 mean 口径，逐折平均与"把折外预测拼起来再算一次 AUC"
   必须给出不同的数 —— attn_agg 的 +0.004094 就是在这个差上叠了选择偏差。
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = sys.executable
TOOL = REPO / "ops" / "agg_nested.py"

from ops.agg_nested import (  # noqa: E402
    FORMS, build_all, class_columns, fold_aucs, nested_selection, paired_stats,
    per_class_fold_auc,
)
from ops.attn_agg import patient_folds, study_bags  # noqa: E402

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  [OK] " + m)
    else:
        fail += 1
        print("  [NG] " + m)


NC = 10


def toy(mode="max_friendly", n_pat=60, k=2, seed=3, n_img=3):
    """mode=max_friendly：阳性 study 只有**一张图**很高、其余是噪声，
        所以 max 能分开、mean 会被噪声图糊掉（AUC 明显更低）。
       mode=flat：所有图概率几乎一样 ⇒ 各形式等价，不该出现虚假增益。

    第一版把信号做得太干净（阳性 0.85 / 噪声 0.10）⇒ mean 也能完美分开、三种形式
    AUC 全 1.0，于是「max 更好」和「池化伪影」都测不出来。合成集必须留出区分度。
    """
    rng = np.random.RandomState(seed)
    ids, subj_of, Y = [], {}, []
    sidx, rows = [], []
    for p in range(n_pat):
        sub = f"p{p:03d}"
        pos = {c: (1 if rng.rand() < 0.45 else 0) for c in range(1, NC + 1)}
        for j in range(k):
            ids.append(f"{sub}_s{j}")
            subj_of[f"{sub}_s{j}"] = sub
            Y.append(np.array([pos[c] for c in range(1, NC + 1)], dtype=np.float32))
            img = rng.uniform(0.05, 0.90, size=(n_img, NC))
            for c in range(1, NC + 1):
                if mode == "max_friendly" and pos[c]:
                    # 阳性：抬一张图到 0.92 附近，其余仍是 [0.1,0.9] 的高噪声
                    img[0, c - 1] = rng.uniform(0.88, 0.97)
                elif mode == "flat":
                    base = 0.75 if pos[c] else 0.25
                    img[:, c - 1] = base + 0.02 * rng.rand(n_img)
            for r in img:
                sidx.append(len(ids) - 1)
                rows.append(r)
    return np.stack(rows), np.array(sidx), ids, subj_of, np.stack(Y)


def cols_from(p_img, ids, sidx, subj_of):
    per_class = {c: ["m1"] for c in range(1, NC + 1)}
    rid = {"m1": p_img}
    bags = study_bags(sidx, len(ids))
    return build_all(rid, per_class, bags, len(ids))


print("[1] 六种形式的算术")
p_img, sidx, ids, subj_of, Y = toy("max_friendly", n_pat=3, k=1)
rid = {"m1": p_img}
bags = study_bags(sidx, len(ids))
cc = class_columns(rid, {c: ["m1"] for c in range(1, NC + 1)}, 1, bags, len(ids))
v0 = p_img[bags[0], 0]                      # 第一个 study 的 3 张图、c1
chk(abs(cc["mean"][0] - v0.mean()) < 1e-12, f"mean = 图均值 {cc['mean'][0]:.4f}")
chk(abs(cc["max"][0] - v0.max()) < 1e-12, f"max = 图最大 {cc['max'][0]:.4f}")
chk(abs(cc["top2"][0] - np.sort(v0)[-2:].mean()) < 1e-12,
    f"top2 = 最高两张均值 {cc['top2'][0]:.4f}")
for w in (0.25, 0.50, 0.75):
    want = w * cc["mean"][0] + (1 - w) * cc["max"][0]
    chk(abs(cc[f"blend{w:.2f}"][0] - want) < 1e-12, f"blend{w:.2f} = w·mean+(1−w)·max")
chk(set(cc) == set(FORMS), f"形式列表齐全 {sorted(cc)}")

print()
print("[2] 多成员：先各成员 study 内该形式，再成员等权")
rid2 = {"a": p_img, "b": np.clip(p_img * 0.5 + 0.1, 0, 1)}
cc2 = class_columns(rid2, {c: ["a", "b"] for c in range(1, NC + 1)}, 1, bags, len(ids))
want = (p_img[bags[0], 0].max() + np.clip(p_img[bags[0], 0] * 0.5 + 0.1, 0, 1).max()) / 2
chk(abs(cc2["max"][0] - want) < 1e-12, f"两成员的 max 取平均 {cc2['max'][0]:.4f}")

print()
print("[3] **工具能测出 max 更好**（否则后面的负结论不可信）")
p_img, sidx, ids, subj_of, Y = toy("max_friendly", n_pat=80, k=2)
cols = cols_from(p_img, ids, sidx, subj_of)
folds = patient_folds(ids, subj_of, 5, seed=0)
fa = fold_aucs(cols, Y, folds)
m_mean = np.mean(fa["per_fold"]["mean"])
m_max = np.mean(fa["per_fold"]["max"])
print(f"    逐折平均：mean {m_mean:.4f}  max {m_max:.4f}  top2 {np.mean(fa['per_fold']['top2']):.4f}")
chk(m_max > m_mean + 0.02, f"max 明显优于 mean（{m_max:.4f} > {m_mean:.4f} + 0.02）")

pc = per_class_fold_auc(cols, Y, folds)
ns = nested_selection(pc, folds)
sel_mean = np.mean(ns["fold_values"])
g = paired_stats(ns["fold_values"], fa["per_fold"]["mean"])
print(f"    嵌套 {sel_mean:.4f}  对照 mean {m_mean:.4f}  Δ {g['mean']:+.4f}")
chk(g["mean"] > 0.02, f"嵌套 Δ 为正且够大（{g['mean']:+.4f}）")
chk(g["positive"] >= 4, f"多数折为正（{g['positive']}/{g['n']}）")
stable = all(ns["stability"][c].get("max", 0) >= 4 for c in range(1, NC + 1))
chk(stable, "每类各折几乎都选 max（形式稳定）")

print()
print("[4] 基线口径必须是「逐折平均」，不是池化")
fold_mean_mean = float(np.mean(fa["per_fold"]["mean"]))
truth = float(np.mean(ns["fold_values"])) - fold_mean_mean
print(f"    逐折平均 {fold_mean_mean:.6f}   池化 OOF {fa['pooled_oof']['mean']:.6f}   "
      f"差 {fa['pooled_oof']['mean'] - fold_mean_mean:+.6f}")
chk("pooled_oof" in fa and len(fa["per_fold"]["mean"]) == 5, "同时给了逐折与池化两个读数")
chk(abs(g["mean"] - truth) < 1e-12,
    f"嵌套 Δ 是相对**逐折平均**算的（{g['mean']:+.6f}），不是相对池化那一个数")

print()
print("[5] 无信号时不许出现虚假增益")
p_img2, sidx2, ids2, subj2, Y2 = toy("flat", n_pat=80, k=2)
cols2 = cols_from(p_img2, ids2, sidx2, subj2)
folds2 = patient_folds(ids2, subj2, 5, seed=0)
pc2 = per_class_fold_auc(cols2, Y2, folds2)
ns2 = nested_selection(pc2, folds2)
fa2 = fold_aucs(cols2, Y2, folds2)
g2 = paired_stats(ns2["fold_values"], fa2["per_fold"]["mean"])
print(f"    flat 集合：嵌套 Δ {g2['mean']:+.5f}")
chk(abs(g2["mean"]) < 0.02, f"flat 集合上增益很小（{g2['mean']:+.5f}）")

print()
print("[6] paired_stats 算术")
ps = paired_stats([0.80, 0.79, 0.81], [0.79, 0.79, 0.79])
chk(abs(ps["mean"] - (0.01 + 0.0 + 0.02) / 3) < 1e-12, f"配对差均值 {ps['mean']:.6f}")
chk(ps["positive"] == 2 and ps["n"] == 3, "正负计数")
chk(np.isnan(paired_stats([0.8], [0.8])["se"]), "单点无法算 se → nan")

print()
print("[7] 端到端 CLI")
tmp = Path(tempfile.mkdtemp(prefix="an_"))
n_img = p_img.shape[0]
# 3 张图/study，按 study 顺序展开
np.savez(tmp / "valid.npz", study_idx=sidx, study_ids=np.array(ids),
         m1__img=p_img.astype(np.float32))
lab = tmp / "labels.csv"
with lab.open("w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["Subject_id", "Study_id", "Predict_class"])
    for i, s in enumerate(ids):
        pos = [str(c) for c in range(1, NC + 1) if Y[i][c - 1] > 0.5]
        wr.writerow([subj_of[s], s, ";".join(pos)])
pj = tmp / "pc.json"
pj.write_text(json.dumps({"per_class_members": {f"c{c}": ["m1"] for c in range(1, NC + 1)}}),
              encoding="utf-8")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--seeds", "0,1", "--boot", "40", "--out-json", str(tmp / "o.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stdout[-400:] if r.returncode else ''}")
if r.returncode == 0:
    rep = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
    chk(set(rep["seeds"]) == {"0", "1"}, f"两个折叠 seed 都跑了 {sorted(rep['seeds'])}")
    d0 = rep["seeds"]["0"]
    chk(len(d0["forms"]) == len(FORMS), "六种形式都有读数")
    chk(d0["nested"]["gain"]["mean"] > 0.02, f"seed0 嵌套 Δ {d0['nested']['gain']['mean']:+.4f}")
    chk(rep["seeds"]["1"]["nested"]["gain"]["mean"] > 0.02, "seed1 也为正（折叠划分不敏感）")
    chk("picks_by_majority" in d0["nested"], "多数票形式进了报告")

print()
print("[8] 全局单一 blend（零决策）")
from ops.agg_nested import blend_columns, per_fold_macro  # noqa: E402

bc1 = blend_columns(cols, 1.0)
bc0 = blend_columns(cols, 0.0)
chk(all(np.allclose(bc1[c], cols[(c, "mean")]) for c in range(1, NC + 1)), "w=1 就是 mean")
chk(all(np.allclose(bc0[c], cols[(c, "max")]) for c in range(1, NC + 1)), "w=0 就是 max")
bc75 = blend_columns(cols, 0.75)
chk(all(np.allclose(bc75[c], cols[(c, "blend0.75")]) for c in range(1, NC + 1)),
    "w=0.75 与预计算的 blend0.75 逐位相同")
pf = per_fold_macro(bc75, Y, folds)
chk(len(pf) == len(folds), f"每折一个读数（{len(pf)}）")
chk(np.mean(pf) > np.mean(per_fold_macro(bc1, Y, folds)),
    "max_friendly 合成集上 blend0.75 优于 mean")

print()
print("[9] batch_j 里那段 ckpt 解析脚本必须能跑（2026-11-03 因漏 `out = []` 整段跳过）")
import re  # noqa: E402
import types  # noqa: E402

sh = (REPO / "experiments" / "batch_20261124_j" / "run_agg_nested.sh").read_text(encoding="utf-8")
blocks = re.findall(r"<<'PY'\n(.*?)\nPY", sh, re.S)
ck = [b for b in blocks if "find_ckpt" in b]
chk(len(ck) == 1, f"脚本里有 1 段 ckpt 解析（实际 {len(ck)}）")
if ck:
    fake_pkg = types.ModuleType("scripts")
    fake_mod = types.ModuleType("scripts.collect_member_probs")
    fake_mod.find_ckpt = lambda rid, roots: (
        None if rid == "nope" else REPO / "results" / rid / "best.pth")
    fake_pkg.collect_member_probs = fake_mod
    saved = {k: sys.modules.get(k) for k in ("scripts", "scripts.collect_member_probs")}
    sys.modules["scripts"] = fake_pkg
    sys.modules["scripts.collect_member_probs"] = fake_mod
    work = tmp / "ck"
    (work / "ops").mkdir(parents=True, exist_ok=True)
    (work / "ops" / "perclass_w02.json").write_text(
        json.dumps({"per_class_members": {f"c{c}": ["m1", "m2"] for c in range(1, NC + 1)}}),
        encoding="utf-8")
    import io  # noqa: E402
    from contextlib import redirect_stdout
    cwd = Path.cwd()
    buf = io.StringIO()
    try:
        import os  # noqa: E402
        os.chdir(work)
        with redirect_stdout(buf):
            exec(compile(ck[0], "<ckpt-snippet>", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    lines = [x for x in buf.getvalue().splitlines() if x.strip()]
    chk(len(lines) == 2, f"两个成员各出一行（{lines}）")
    chk(all(x.endswith("best.pth") for x in lines), "输出都是 best.pth 路径")

print()
print("[10] CLI 走全局 w 网格 + 全局 bootstrap + w×α（b1124k 就是死在这条路径上）")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--seeds", "0,1", "--boot", "20",
                    "--global-w-grid", "0.50,0.75,0.90",
                    "--global-boot", "20",
                    "--global-alpha-grid", "1.0,0.9,0.8",
                    "--out-json", str(tmp / "og.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stderr[-300:] if r.returncode else ''}")
if r.returncode == 0:
    rg = json.loads((tmp / "og.json").read_text(encoding="utf-8"))
    g = rg["global_form"]
    chk(len(g["w_grid"]) == 3, "w 网格进报告")
    chk(g["w_best"] in g["w_grid"], f"选了 w={g['w_best']}（按最差 seed）")
    chk("w_best_by_mean" in g, "同时留了按平均选的 w 作对照")
    chk(g["bootstrap"]["n"] == 20, f"全局 bootstrap 跑了 {g['bootstrap']['n']} 次")
    chk(g["alpha_after_blend"] is not None
        and g["alpha_after_blend"]["alpha_best"] in (1.0, 0.9, 0.8),
        "w 之后再扫了 α")

print()
print("[11] 选 w 用「最差 seed」而不是「平均最高」")
ds = {"a": [0.003, 0.003, 0.003], "b": [0.010, -0.001, 0.010]}
all_pos = [w for w in ds if min(ds[w]) > 0]
pick = max(all_pos or list(ds),
           key=lambda w: (min(ds[w]), sum(ds[w]) / len(ds[w])))
chk(pick == "a", f"平均更高的 b（+0.0063）被最差 seed 淘汰，选 {pick}")
chk(max(ds, key=lambda w: sum(ds[w]) / len(ds[w])) == "b", "按平均会选 b（作为对照）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] agg_nested {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
