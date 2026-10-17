# batch_20261018_a — RUNBOOK

> 上一批 `batch_20261017_a` 的六个 run 已全部跑完、audit 干净。
> 本批只做一件事：**把训练 schedule 修对，并把 run 预算翻三倍**；
> 顺带用批次A 最好的那个权重产出**第一份真实线上成绩**。

---

## 0. 这批为什么这么设计（一句话版）

批次A 的六个 run，验证集最好的那次出现在**第 3–8 个 epoch**，
可是每个 run 都跑满 25 个 epoch 的余弦退火 —— 后面 17–22 个 epoch
是在高学习率上空转。本批把 `epochs` 砍到 10、`warmup` 砍到 1，
单 run 从 30–53 分钟降到 12–18 分钟，一天能跑的数量从 12 个变成 30 个。

对照组是批次A-06（`convnext_t_320`，0.794350）。**只改 epoch 数**，
所以「变好还是变差」可以干净归因。

### 🔧 10-17 22:50 修订：两个 swin 的 epochs 从 10 改成 14

黄建豪补发的逐 epoch 曲线推翻了「一律砍到 10」这个设计：

| 曲线形状 | run | 含义 |
|---|---|---|
| 早峰后系统性下滑 | 02 / 03 / 05 / 06 | 砍到 10 轮成立 |
| **两个峰**（8 轮 0.7967 → 9–10 轮谷底 0.7888 → 11–14 轮 0.7964） | **04 swin** | **10 轮正好砍在谷底** |
| 还在爬（15 轮才见顶，10 轮只有 0.7543） | 01 scratch | 砍到 10 轮直接少 0.014 |

所以 04 / 05 两个 swin 改成 **14 轮**，其余六个保持 10 轮。
`estimate_minutes` 从 100 改为 **125**。

⚠️ 注意两个 swin run 里「14 轮」不等于批次A 的第 14 轮：余弦退火长度不同，
这里第 14 轮学习率已归零，前 14 轮的学习率整体略高于批次A。


另外新增一件事：**08 号是 01 号的换种子复跑**。
验证集只有 859 个 study，宏平均 AUC 的波动大概 ±0.01，
在没有这个噪声基线之前，任何「A 比 B 高 0.002」的结论都不算数。

---

## 1. 前置：补装 PyYAML（一次就够）

```bash
"$HOME/projects/cxr-venv/bin/python" -m pip install "PyYAML>=6.0"
```

requirements.txt 也已经补上了这一行。批次A 作业 100491 就是缺它在 import 阶段
2 秒失败，重提 100500 才跑起来 —— 以后不会再有这个坑。

## 2. 门卫

```bash
cd ~/projects/cxr-multilabel
git pull                      # 必须拉到 6f92a08 之后
source experiments/batch_20261018_a/l2_paths.env
python ops/scripts/gate.py --batch experiments/batch_20261018_a --expect ops/env.lock
```

期望 **18/18 PASS**（跟批次A 同一套检查）。

## 3. 提交

```bash
bash experiments/batch_20261018_a/submit.sh
```

这一版已经修好了两处，**不要再用手工 sbatch**：

| 项 | 改成了 | 为什么 |
|---|---|---|
| GPU 型号 | `--gres=gpu:A100:1`（读 `$CXR_GRES`） | 批次A 用 `--gres=gpu:1` 时落到过 5090，型号不受控 |
| 并发 | `%1`（`CXR_CONCURRENCY=1`） | MaxTRESPU 是每用户 1 张卡，`%4` 只会让 3 个作业排队 |
| CPU | `--cpus-per-task=4` | 反正只有 1 个作业在跑，把 4 核配额用完，顺带消掉 DataLoader 那条 warning |

## 4. 跑完以后（三件套，顺序不能换）

```bash
python ops/scripts/sync_state.py --batch experiments/batch_20261018_a
python ops/scripts/audit.py      --batch experiments/batch_20261018_a   # 必须另一个 agent 实例
python ops/scripts/report.py     --batch experiments/batch_20261018_a
```

## 5. ⭐ 本批最重要的一件事：产出一份真实提交文件

批次A 的六个 run 里，`04_swin_t_384_pretrained` 验证集宏平均 AUC 最高（0.796671）。
**用它的权重跑一遍 test，生成 submission.csv。**

```bash
cd ~/projects/cxr-multilabel
source experiments/batch_20261018_a/l2_paths.env

"$CXR_PYTHON" src/make_submission.py \
  --ckpt results/batch_20261017_a/04_swin_t_384_pretrained/best.pth \
  --cache-dir "$CXR_CACHE_384" \
  --out submission/sub_20261018_swin384.csv \
  --test-csv "$CXR_DATA/cxr_first/test.csv" \
  --batch-size 32 --workers 4
```

要点：

- **不要加 `--thresholds`**。阈值只影响 Macro-F1，不影响 Macro-AUC（评判指标是 AUC），
  加了反而多一列 `Gate`，语义至今没跟主办方确认过。
- 脚本最后会跑 `validate_submission` 自检，必须看到 `SUBMISSION OK` 才算完。
  看到 `SUBMISSION INVALID` **绝对不要上传**。
- 期望：`study 数 1,414`，`14,140 行`，文件 300–500 KB。
- **只接受单模型。** 第一份真实成绩的目的是校准「离线 0.7967 ↔ 线上多少」，
  掺了集成就说不清了。下一份再上集成。
- 传回给林子航：`sub_20261018_swin384.csv` + `submission_meta.json` + 脚本完整 stdout。
  他负责上传（账号在他那儿）。

## 6. 交付清单（本批未交齐，不得开下一批）

| # | 文件 | 数量 | 用途 |
|---:|---|---:|---|
| 1 | `results/batch_20261018_a/<run_id>/metrics.json` | 8 | 指标 + per-class AUC |
| 2 | `results/batch_20261018_a/<run_id>/val_pred.npz` | 8 | 图级验证概率，L1 侧离线复算集成/聚合 |
| 3 | `results/batch_20261018_a/<run_id>/train.log` | 8 | 逐 epoch 曲线，判 schedule |
| 4 | `experiments/batch_20261018_a/SUMMARY.csv` | 1 | 原文件 |
| 5 | `experiments/batch_20261018_a/state.json` | 1 | audit 第 3 项比对 config md5 |
| 6 | `experiments/batch_20261018_a/FAILED.md` | 1 | 原文件 |
| 7 | `per_class_auc.csv` | 1 | 10 类 × 8 run + 验证正例数 |
| 8 | `submission/sub_20261018_swin384.csv` | 1 | ⭐ 林子航上传用 |
| 9 | `submission/submission_meta.json` | 1 | ⭐ 同上 |
| 10 | `SHA256SUMS.txt` | 1 | 以上全部哈希 |

**四条硬要求（PROJECT.md 4.4「交付纪律」的落地版）：**

- **原文件，不许摘抄、截图、「我算了一下是 0.79」。** 汇总表可以有，
  但要附在文件后面，不能替代文件。
- **打包成一个 zip 交给林子航**，不要放执行方自己机器上再报路径
  （批次A 就栽在这里：「本机已取回 D:\Matchs\...」在 L1 侧不存在）。
- 打包前逐个对：`zip 内哈希 == 服务器 sha256sum 输出`。
- `per_class_auc.csv` 格式同批次A（每类一行，最后一列验证正例数）。

**验收判据一句话**：林子航拿到之后，要能在本地把表里每一个数重算出来。
有了 `val_pred.npz`，per-class AUC 与宏平均都能自己算 —— **算不出来就是没交付**。

`best.pth` 照旧**不回传**。`val_pred.npz` 每个约 60 KB，8 个一起回传。


## 7. 怎么读结果（判据）

| 对比 | 看什么 |
|---|---|
| 01 vs 批次A-06（0.794350） | 短 schedule 是升/平/降 —— **本批第一结论** |
| 02 / 03 vs 01 | 学习率该往上还是往下 |
| 04 vs 05 | swin 能不能降到 320 用（能就省 20% 时间） |
| 07 vs 01 | ASL 值不值得继续 |
| \|01 − 08\| | **重复性误差**。以后所有小于它的差值都当噪声，不写进结论 |

## 8. 坑

- 本机（林子航那侧）`experiments/batch_20261017_a/state.json` 被误删过一次。
  gate 发现 state.json 不存在会自动重建，不影响；但你服务器上那份**别删**。
- 单 run 现在只要 12–18 分钟，`--time=4:00:00` 有巨大余量，不用动。
- 如果某个 run 掉到 CPU 上跑（`nvidia-smi -L` 没输出），直接当失败处理，别等。
