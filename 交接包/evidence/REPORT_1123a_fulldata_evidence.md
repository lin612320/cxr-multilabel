# batch_20261123_a 前置核对 —— **未提交**（前提与实测相反）

核对时间 2026-10-28 19:00–20:30（本机时间）
远端 HEAD `9d9ae326b72ede60761ce2ed2967132353152472`
仓库状态：仅 `git pull --ff-only`（`6cab763..9d9ae32` fast-forward），**未改任何脚本 / config / split / predict.py**
作业状态：**未 sbatch**；未 scancel 任何作业（`107493_2` 未触碰）；线上 77.71 不动

---

## 0 一句话结论

任务书的前提「15 个成员都是 `valid_official: false` + `fold: 0`，只看了 80% 数据」**与实测相反**：五个目标底座（g04 / k04 / m02 / w02 / i05）及其他 13 个池成员**本来就在全量训练**（`train 30,344 图 / 18,513 study`，用官方 valid 859 study 监控）。因此原五份 config 不是「补 25% 数据」的 A/B：u04 / u05 相对底座只多一行默认值（等价重跑），u01–u03 混入了 `agg` / `grouped_batch` / `hflip` / `warmup` / `pretrained` 等别的变量。按原命令提交，五份日志都会打印 18,513、门卫会全绿，但**拿不到任何关于数据轴的信息**。

按用户裁定：**不跑，改设计**。本包是核对证据 + 改设计建议。

---

## 1 决定性证据 A — 五个底座自己的 train.log

```
=== results/batch_20261021_b/g04_densenet201_320_e10_s42_full
  cfg.fold = 0
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study
"val_studies": 859
=== results/batch_20261024_b/k04_convnext_s_320_e25_s42_full
  cfg.fold = 0
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study
"val_studies": 859
=== results/batch_20261025_b/m02_convnext_t_ssl_320_e10_s42_full
  cfg.fold = 0
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study
"val_studies": 859
=== results/batch_20261108_a/w02_convnextbase_full_e10_grouped_hflip_s7
  cfg.fold = 0
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study
"val_studies": 859
=== results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7
  cfg.fold = 0
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study
"val_studies": 859
```

5/5 全部是全量（18,513 study），没有一个跑的是 fold0 的 14,810。

---

## 2 决定性证据 B — 为什么 config 里写着 `fold: 0` 却是全量训练

`src/train.py:1114`：

```python
ds_kwargs = {"fold": int(cfg.get("fold", 0))} if not cfg.get("valid_official") else {}
```

`cfg.valid_official = True` 时 **`fold` 被整个丢弃**，`build_datasets` 走「训练集 = 全部 train / 验证集 = 官方 valid」分支（`src/dataset.py:448-474` docstring 原文：`valid_official=True ：用官方 valid 做验证，训练集用全部 train`）。

也就是说：**`fold: 0` 与「fold0 训练」不是一回事**。18 个成员的 config 里全都写着 `fold: 0`，但 `valid_official: true` 让这行完全失效——这正是「看到 `fold: 0` 就以为只用了 80%」的误读来源。

---

## 3 决定性证据 C — 18 个池成员逐个扫描

扫描方式：按 **run 目录**（不是按 config 文件名，避免跨批次同名碰撞）读 `train.log` 的 `cfg.valid_official` 与 `train N 图 / M study`。

| 成员 | valid_official | train 规模 | 来源 |
|---|---|---|---|
| g04_densenet201_320_e10_s42_full | True | 30,344 图 / 18,513 study | train.log |
| k04_convnext_s_320_e25_s42_full | True | 30,344 / 18,513 | train.log |
| m02_convnext_t_ssl_320_e10_s42_full | True | 30,344 / 18,513 | train.log |
| m01_convnext_t_ssl_320_e10_s7_full | True | 30,344 / 18,513 | train.log |
| w01_convnextbase_full_e10_grouped_hflip_s42 | True | 30,344 / 18,513 | train.log |
| w02_convnextbase_full_e10_grouped_hflip_s7 | True | 30,344 / 18,513 | train.log |
| i04_convnext_t_distill5_320_e10_s42_full | True | 30,344 / 18,513 | train.log |
| i04_efficientnetv2s_full_e6_grouped_hflip_s42 | True | 30,344 / 18,513 | train.log |
| i05_efficientnetv2s_full_e6_grouped_hflip_s7 | True | 30,344 / 18,513 | train.log |
| k01_convnext_t_320_e25_s7_full | True | 30,344 / 18,513 | train.log |
| x01_convnextbase_mixup02_e6_s42 | True | 30,344 / 18,513 | train.log |
| x02_convnextbase_mixup02_e10_s42 | True | 30,344 / 18,513 | train.log |
| c02_convnexttiny_ssl_ft_e6_s42 | True | 30,344 / 18,513 | train.log |
| p01_convnexttiny_pad320_e6_grouped_hflip_s42 | True | 30,344 / 18,513 | train.log |
| p02_efficientnetv2s_pad320_e6_grouped_hflip_s7 | True | 30,344 / 18,513 | train.log |
| t02_efficientnetv2s_full_e8_grouped_hflip_s7 | True | （无 train.log）config true + val_pred 38,976 B | config + 产物大小 |
| v02_efficientnetv2m_full_e6_grouped_hflip_s42 | True | （无 train.log）config true + val_pred 38,358 B | config + 产物大小 |
| **q01_densenet201_320_e10_s7** | **False** | **24,283 / 14,810** | train.log |
| **q02_convnextsmall_320_e25_s7** | **False** | **24,283 / 14,810** | train.log |

t02 / v02 的 train.log 不在 run 目录里（目录内只有 `best.pth`、`epoch_*.pth`、`val_pred.npz`），按两条独立证据判为全量：config 显式 `valid_official: true`；`val_pred.npz` 38,976 B / 38,358 B 落在 859 口径（g04 38,285 B；3,703 口径的 q01 是 157,319 B）。

**池里唯一的 fold0 成员是 1122a 新训的 q01 / q02**（也正是那一轮 `train study` 读出 14,810 的两份）。

---

## 4 决定性证据 D — 五份新 config 与各自底座的真实差异

`diff -u 底座 新`（去掉注释行）：

| run | 底座已有 `valid_official` | 新 config | 其他差异 |
|---|---|---|---|
| u01 ← g04 | **true** | true | `-agg: max` / `+agg: mean`、`+grouped_batch: true`、`+hflip: 0.5`、`+merge_official_valid: false` |
| u02 ← k04 | **true** | true | 同上，另 `-warmup_epochs: 2` / `+warmup_epochs: 1` |
| u03 ← m02 | **true** | true | 同上，另 `-pretrained: true` / `+pretrained: false`（`init_from` 同一 SSL 权重） |
| u04 ← w02 | **true** | true | **仅** `+merge_official_valid: false`（默认值） |
| u05 ← i05 | **true** | true | **仅** `+merge_official_valid: false`（默认值） |

`valid_official` 这一行**两边都是 true，根本没差**——任务书说的「只差 valid_official 一行」在纸上成立的是反方向（底座早就 true）。

五份新 config 的 `fold / valid_official / merge_official_valid` 当前值：

```
u01_densenet201_320_e10_s42_full.yaml:fold: 0
u01_densenet201_320_e10_s42_full.yaml:valid_official: true
u01_densenet201_320_e10_s42_full.yaml:merge_official_valid: false
（u02 / u03 / u04 / u05 逐字相同）
```

另：`src/train.py:1141` 传入的 `merge_official_valid` 未在 config 出现时默认 `False`，所以 `+merge_official_valid: false` 是 no-op。

---

## 5 这意味着什么

1. **「天花板 0.810 是因为每个成员少看了 25% 数据」被事实否掉。** 18 个池成员里的 16 个（除 1122a 的 q01/q02）看的都是 100%（30,344 图 / 18,513 study）。
2. **复盘文档的 +0.003 若成立，已经体现在现在的 0.810 里。** 数据轴没有可回收的增量——除非全量训练本身反而有害，而现有证据不支持这一点（全量版的 5 个成员正是底座里最强的几个：w02 0.8035、i05 0.8039、t02 0.8039、m02 0.8020、k04 0.8016）。
3. **原批次无论跑出什么，都不产出信息**：u04/u05 与 w02/i05 是等价重跑（同架构同种子同配方同数据，只多一个默认键）；u01–u03 的 Δ 同时混了 `agg` + `grouped_batch` + `hflip`（+ `warmup` / `pretrained`），无法归因给数据。而 `run_full.sh:144-153` 的门卫查的是「`train study` 是否 18,513」——它会**全绿通过**，因为底座本来就是 18,513。这个门卫查的是「全量有没有生效」，查不出「本来就全量」。
4. **仍有一个无法在本机核实的未知**：复盘文档 `项目历程复盘.md` 第七节那张 4/4 对照表，文档既不在仓库也不在本机（已全盘搜 `复盘` / `同配置对照` / `全量数据训练`，零命中），所以那 4 对具体是哪 4 个 run、当时的对照口径是什么，本轮无法独立复核。

---

## 6 改设计：真正的数据轴 A/B

### 6.1 Tier 0（首选，**零 GPU 训练成本**）

如果那 4 对 run 的 checkpoint 还在磁盘上，这件事可以**直接复算，不用训练**：

```bash
python src/eval_official_valid.py \
  --ckpt <fold0 版>/epoch_01.pth ... <fold0 版>/best.pth \
         <全量版>/epoch_01.pth ... <全量版>/best.pth \
  --cache-dir $CXR_CACHE_320 --agg max --out results/data_axis_ab.json
```

`src/eval_official_valid.py` 已存在，`--ckpt` 接受多份权重、`--agg {max,mean}`、在官方 valid 859 上算 `official_macro_auc` / 逐类 AUC。要点：

- **按 epoch 配对比**，不要 best-vs-best。全量版的 `best.pth` 是**在 859 上选出来的**（评测集选点），直接比会系统性高估全量版；逐 epoch 曲线不受选择偏差影响。
- 同一 epoch、同一 `--agg`、同一评测集下算 Δ，才是数据轴的干净读数。

**需要 owner 提供**：那 4 对 run 的名字（或复盘文档本身）。有了名字，这条复算约 10 分钟，无训练。

### 6.2 Tier 1（Tier 0 无法重建时才训）

给 1–2 个成员造 fold0 双胞胎：**复制底座 config 逐字不动，只把 `valid_official: true → false`**（`fold: 0` 保留，本来就在；`agg` / `grouped_batch` / `hflip` / `warmup` / `pretrained` 一律保持底座原值，**不要**沿用 u01–u03 那份改过的版本）。

按底座历史时长排序的候选：

| 成员 | 参与类数 | 体积 | 估计训练时长 | 备注 |
|---|---|---|---|---|
| i05 effv2s @320 e6 | 2/10（c2/c8） | 38.51 MB | ~12 min | 单模最强 0.8039；1113a 线上 +0.12 换入 |
| m02 convnext_t+SSL @320 e10 | 3/10（c5/c7/c8） | 53.08 MB | ~18 min | |
| w02 convnext_base @320 e10 s7 | 7/10 | 167.04 MB | ~30 min | 影响面最大 |
| k04 convnext_s @320 e25 | 4/10 | 94.34 MB | ~35 min | 25 轮，历史上 e5 就见顶 |
| g04 densenet201 @320 e10 | 6/10 | 69.09 MB | ~20 min | |

建议先 i05 + m02（合计 ~30 min，刚好落在「约 2 小时」预算内，还留出 collect / eval 余量）。训练完同样用 `eval_official_valid.py` 逐 epoch 评 859，与全量版同 epoch 配对比。**这需要 owner 新增两份 config（`valid_official: false`，其余逐字复制），我不自行改仓库。**

### 6.3 统计分辨率警告（先说清楚，免得再白跑）

- 官方 valid 859 study 的单模分辨力是 **±0.0187**（1115a 已实测）。要验证的效应是 **+0.003**，单对 best-vs-best 比较**在原理上检不出**。
- 固定 epoch 配对能压掉「评测集采样」这一层方差，但模型侧的随机性（初始化 / 数据顺序 / GPU 非确定性）仍在。只有 **≥0.01** 的效应能稳定读出；0.003 量级只能看**符号一致性**（同一批 4 对是否同向），4/4 同向的符号检验 p = 0.0625 —— 这在统计上只是「弱支持」，不是确证。
- 如果目标是「线上涨分」，数据轴现在的期望上限是 **0**（成员已全量）；如果目标是「解释 0.028 的线上-本地差距」，数据轴解释不了，剩下的方向仍是：成员多样性、线上-本地口径差、标签/分布。

---

## 7 边界（不要外推）

- 只核对了 18 个池成员 + 5 个目标底座；未逐一回溯全部历史 run（磁盘上 `train 24,283 图` 的 fold0 run 共 ~80 个，清单见 `evidence/08_fold0_run_inventory.txt`）。
- t02 / v02 无 `train.log`，判定靠 config + `val_pred.npz` 字节数两条独立证据，非直接日志。
- 复盘文档不在仓库/本机，+0.003 与 4/4 无法独立复核；本报告只把它当作「任务书引用的前提」，未验证其真伪。
- 未改仓库任何文件；未提交作业；未上传任何 CSV；线上 77.71 不动；未 scancel 任何作业。

---

## 8 本包证据文件

| 文件 | 内容 |
|---|---|
| `evidence/01_base_train_logs.txt` | §1 五份底座 train.log 的远端逐字输出 |
| `evidence/02_member_scan_18.txt` | §3 的 run 目录级扫描原始输出（含同名碰撞行） |
| `evidence/03_config_diffs_u01_u05.txt` | §4 五份 `diff -u` 原始输出 |
| `evidence/04_new_config_valid_official.txt` | 五份新 config 的 `fold/valid_official/merge_official_valid` 原文 |
| `evidence/05_run_full_sh_gate.txt` | `run_full.sh` 的 BASE_JSON / RUNS / BASE7 / REF_AUC / train study 门卫行号与原文 |
| `evidence/06_dataset_train_code.txt` | `src/dataset.py:448-474` 与 `src/train.py` 相关行原文 |
| `evidence/07_t02_v02_fallback.txt` | t02/v02 无 train.log 的替代证据（ls + config + val_pred 字节） |
| `evidence/08_fold0_run_inventory.txt` | 磁盘上所有 `train 24,283 图` 的 fold0 run 清单 |
| `evidence/09_eval_official_valid_cli.txt` | `eval_official_valid.py` 的参数面（Tier 0/1 复算工具） |

各文件 sha256 见 `SHA256SUMS`。
