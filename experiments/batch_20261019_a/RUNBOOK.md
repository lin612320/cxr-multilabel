# batch_20261019_a — RUNBOOK

> 前两批的结论已经定了：**单种子下，小于 0.005 的任何方法比较都不成立**
> （批次B 实测种子底噪 0.00505）。所以本批**不再比较方法**，
> 把预算全部投给唯一被证实有效的杠杆：**跨折集成**。

---

## 0. 这批在干什么

### 为什么不再比方法

批次B 的 01 和 08 只差一个随机种子，其余逐字相同，宏平均差 **0.00505**；
而 01–07 七个方法 run 的全距只有 **0.00492** —— 比换种子还小。
换句话说：**批次B 里 LR、ASL、分辨率的全部排序都是噪声**，
谁再拿「A 比 B 高 0.002」当结论，就是在骗自己。

### 为什么改投集成

我在本地用 8 个 `val_pred.npz` 做了配对 bootstrap（同一批 study 重采样 1,000 次）：

| 对比 | 差值 | 95% CI | 判定 |
|---|---:|---|---|
| 单模型最好(08) → 7 模型平均 | +0.00622 | [+0.00187, +0.01074] | ✅ 显著 |
| 单模型最好(08) → 8 模型平均 | +0.00729 | [+0.00349, +0.01115] | ✅ 显著 |

注意基准是「按验证集 max 挑出来的最好单模型」，这个基准**自带乐观偏差**。
集成在这么不利的对比下仍然显著赢，所以它是真的。

**但有一个边界**：那 8 个模型全部训练在 fold 0 的**同一份 80% 数据**上，
多样性只来自架构/学习率/种子。**本批就是要拿跨折集成去突破这个上限。**

### 为什么只跑 fold 1–4

fold 0 的两个格子批次B 已经跑过、audit 干净，直接复用：

| 复用 | 来自 | macro_auc |
|---|---|---:|
| `04_swin_t_320_e14_lr1e4` | batch_20261018_a | 0.797631 |
| `01_convnext_t_320_e10_lr1e4` | batch_20261018_a | 0.796802 |

加上本批 8 个 run，凑成 **5 折 × 2 架构 = 10 个模型**，正好覆盖全部训练数据。
（`batch_manifest.json` 的 `reuses` 字段记了这件事。）

### 附带收益：真正的 5 折 CV

现在所有结论都建立在 fold 0 一个数上。本批跑完，五个折都有读数，
取平均后误差按 √5 缩小 —— 这才是能用来判断「本地涨了 0.005 算不算涨」的尺子。

---

## 1. 流程（顺序不能换）

```bash
cd ~/projects/cxr-multilabel
git pull                                  # 必须拉到 batch_20261019_a 那次提交
source experiments/batch_20261019_a/l2_paths.env

python ops/scripts/gate.py --batch experiments/batch_20261019_a --expect ops/env.lock
bash experiments/batch_20261019_a/submit.sh
```

`submit.sh` 已经是修好的版本：`--gres=gpu:A100:1`、`%1` 串行、`--cpus-per-task=4`。
期望 8 个 run、约 **105 分钟**（swin 15.6 × 4 + convnext 8.0 × 4 ≈ 94 分钟 + 开销）。

跑完：

```bash
python ops/scripts/sync_state.py --batch experiments/batch_20261019_a
python ops/scripts/audit.py      --batch experiments/batch_20261019_a   # 必须另一个 agent 实例
python ops/scripts/report.py     --batch experiments/batch_20261019_a
```

---

## 2. ⭐ 本批最重要的一件事：生成 10 模型跨折集成提交文件

**只在这一步能吃到跨折集成的收益。** 10 个权重全部是 **size 320**，
这是硬约束 —— `make_submission.py` 只接受一个 `--cache-dir`，
混进 384 的模型会**静默**用 320 的图前向，结果看着正常但数是错的。

10 个 `--ckpt` 按这个顺序给（fold 0 用批次B 的，fold 1–4 用本批的）：

```bash
cd ~/projects/cxr-multilabel
source experiments/batch_20261019_a/l2_paths.env

"$CXR_PYTHON" src/make_submission.py \
  --ckpt \
    results/batch_20261018_a/04_swin_t_320_e14_lr1e4/best.pth \
    results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth \
    results/batch_20261019_a/01_swin_t_320_e14_f1/best.pth \
    results/batch_20261019_a/02_convnext_t_320_e10_f1/best.pth \
    results/batch_20261019_a/03_swin_t_320_e14_f2/best.pth \
    results/batch_20261019_a/04_convnext_t_320_e10_f2/best.pth \
    results/batch_20261019_a/05_swin_t_320_e14_f3/best.pth \
    results/batch_20261019_a/06_convnext_t_320_e10_f3/best.pth \
    results/batch_20261019_a/07_swin_t_320_e14_f4/best.pth \
    results/batch_20261019_a/08_convnext_t_320_e10_f4/best.pth \
  --cache-dir "$CXR_CACHE_320" \
  --out submission/sub_20261019_ens10.csv \
  --test-csv "$CXR_DATA/cxr_first/test.csv" \
  --batch-size 32 --workers 4
```

要点：

- **不要加 `--thresholds`。** 阈值只影响 Macro-F1，判分是 Macro-AUC；
  加了会多一列 `Gate`，而 `Gate` 语义主办方至今没确认。
- 必须看到末行 **`SUBMISSION OK`**。`SUBMISSION INVALID` 绝对不要上传。
- 期望：study 数 1,414、14,140 行。
- **先自检 `state["size"]`**：脚本日志里每个 ckpt 都会打印，10 个必须全是 320。
- **这一步只是把文件造出来，不改变今天上不上传** ——
  上传节奏由林子航按校准曲线决定（第 2 份单模型的线上读数回来之后，再上这份集成）。

---

## 3. 交付清单（缺一项，本批算未完成）

| # | 文件 | 数量 | 用途 |
|---:|---|---:|---|
| 1 | `results/batch_20261019_a/<run_id>/metrics.json` | 8 | 指标 + per-class AUC |
| 2 | `results/batch_20261019_a/<run_id>/val_pred.npz` | 8 | 图级验证概率，L1 侧复算跨折集成 |
| 3 | `results/batch_20261019_a/<run_id>/train.log` | 8 | 逐 epoch 曲线 |
| 4 | `experiments/batch_20261019_a/SUMMARY.csv` | 1 | 原文件 |
| 5 | `experiments/batch_20261019_a/state.json` | 1 | audit 第 3 项比对 config md5 |
| 6 | `experiments/batch_20261019_a/FAILED.md` | 1 | 原文件 |
| 7 | `per_class_auc.csv` | 1 | 10 类 × 8 run + 验证正例数 |
| 8 | `submission/sub_20261019_ens10.csv` | 1 | ⭐ 10 模型跨折集成 |
| 9 | `submission/submission_meta.json` | 1 | ⭐ 同上 |
| 10 | `make_submission_stdout_*.log` | 1 | 要把每个 ckpt 的 size 留痕 |
| 11 | `SHA256SUMS.txt` | 1 | 以上全部哈希 |

**四条硬要求**（`PROJECT.md` 4.4「交付纪律」）：

- 原文件，不许摘抄、截图、「我算了一下是 0.79」。
- 打包成一个 zip 交给**林子航**，不要放自己机器上报路径。
- 打包前逐个对：`zip 内哈希 == 服务器 sha256sum 输出`。
- `per_class_auc.csv` 格式同前两批（每类一行，末列验证正例数）。

**验收判据**：林子航拿到后要能在本地把每个数重算出来（`scripts/ensemble_eval.py`）。算不出来就是没交付。

---

## 4. 判据表：本批结果怎么读

| 对比 | 看什么 | 预期 |
|---|---|---|
| 5 折 macro_auc 的平均与散布 | 五个折之间的差异 | 折间差异若 > 0.01，说明 fold 0 的单个读数不可靠，以后一律用 5 折平均 |
| 跨折 10 模型集成 vs 同折 8 模型集成 | `scripts/ensemble_eval.py` 配对 bootstrap | 跨折应显著更高；若不显著，说明收益已经吃满，下一步换数据侧 |
| swin vs convnext 在 5 折上的差 | 只在 5 折平均上比，不比单折 | 单折比较一律不算 |

---

## 5. 坑

- **不要往这批里塞新的 knob。** 已证明单种子分辨不出 0.005 的差异，
  再塞 knob 只会得到一堆无法判读的数字。要加 knob，就同时开 3 个种子，成本 ×3。
- `MaxSubmitPU=10`、`MaxJobsPU=4`：本批 8 个，安全。
- 如果某个 run 掉到 CPU 上跑（`nvidia-smi -L` 无输出），直接当失败处理。
- 跨折模型的 `fold` 字段必须与目录名一致，audit 会核对 config md5，改过就不认。
