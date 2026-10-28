# 批次F（batch_20261026_a）全量数据重训 —— 结果与提交文件

- 日期：2026-10-19
- 仓库 HEAD：`354859b2fc9ebb4b97cb9473953573f3d8758a4a`
- Slurm job：`103909`（等价手工 sbatch；`--array=0-3%1`，A100-80GB，4 CPU / 16G，4h）
- 数据：train **30,344 图 / 18,513 study**；valid 官方 **1,422 图 / 859 study**
- 切分 md5：`bb6f3d283154c2aee6cf898dd9db33cd`

## 1. 训练结果

4/4 `exit=0`，`metrics.minutes` 合计 52.64；`FAIL` / `Traceback` / `out of memory` / `CUDA error` 均 0。

| run | model | best_epoch | macro_auc（官方 valid） | minutes |
|---|---|---|---|---|
| f01_convnext_t_320_e10_s7_full | convnext_tiny | 6 | 0.7885866957689535 | 9.58 |
| f02_convnext_s_320_e10_s42_full | convnext_small | 4 | 0.7976478918306252 | 15.18 |
| f03_swin_t_320_e14_s42_rs_full | swin_t | 10 | 0.7889059852382758 | 18.62 |
| f04_resnet50_moco_320_e10_s7_full | resnet50 | 4 | 0.7868294538511392 | 9.26 |

4/4 的 `train_images` 均为 30,344，`val_studies` 均为 859；`git_commit` 均为 `354859b2…`；`size` 均为 320。
task 结束时刻：19:23:52 / 19:39:08 / 19:58:12 / 20:09:03。

## 2. 提交文件

- `submission/sub_20261026_full4.csv`
  - 524,640 B
  - 14,141 行（含表头）= 1,414 study × 10 类
  - 表头：`Subject_id,Study_id,Predict_class,Probability`
  - SHA-256：`a41c085edadea9dee9a5d4ace131c9e9c0e1682a6eafe5424f9976e223bc5edf`
  - `make_submission.sh` 格式校验通过
- `submission/submission_meta.json`
  - 1,189 B
  - SHA-256：`b5a2c21e8cddd29b23e7b166e74a3e10337d2a735dd504b7457e131ff8fecefb`
  - `n_studies=1414`、`rows=14140`、`has_gate=false`、10 个阈值均 0.5
  - 4 个模型 best_epoch：6 / 4 / 10 / 4

## 3. 基线对比（fold-0 旧模型，官方 valid）

| 基线模型 | fold0 macro_auc | 官方 valid macro_auc | 差 |
|---|---|---|---|
| 08_convnext_t_320_e10_lr1e4_seed7 | 0.80185518094843 | 0.7863290715874977 | -0.01552610936093235 |
| b01_convnext_s_320_e10_s42 | 0.8012524805743692 | 0.7943705510759186 | -0.0068819294984505675 |
| 01_rs_swin_t_320_e14_seed42 | 0.7930847907633697 | 0.7841861272857523 | -0.008898663477617363 |
| 02_resnet50_moco_resnet50_r5w_320_e10_s7 | 0.7951569167014586 | 0.7851405510388053 | -0.010016365662653293 |

- 基线均值：0.7875065752469934
- 全量模型均值：0.7904925066722485
- 差值：+0.0029859314252550506
- 逐对差值：
  - f01 vs 08_convnext_t：+0.0022576241814558085
  - f02 vs b01_convnext_s：+0.003277340754706648
  - f03 vs 01_rs_swin_t：+0.0047198579525234985
  - f04 vs 02_resnet50_moco：+0.0016889028123339145
- 4/4 为正。按作业单判据（0~0.005：收益有限，但仍交全量版）→ 提交全量版。

## 4. 偏差与待修项

1. `experiments/batch_20261026_a/submit.sh` 前置 4 报 `[FAIL] 320 缓存里 valid 的图只有 0 张（期望约 1,422）`，但 `$CXR_CACHE_320/meta.json` 的 `entries_by_split.valid=1422`、`index.json` 中 `Counter(split).valid=1422`、`images.npy` shape `(33984,320,320)`。
   - 检查语句：`find "$CXR_CACHE_320" -path '*valid*' -name '*.npy' | wc -l`
   - cache_v1 为单文件 `images.npy` + 扁平 `index.json`，该语句返回 0。
   - 本次未改仓库文件；经用户授权后按脚本其余参数等价手工 sbatch（job `103909`）。
2. `make_submission.py` 与 `eval_official_valid.py` 均在 srun A100 上执行（两脚本自动选择 cuda）。
3. 包内不含 `best.pth`；4 个权重（106 / 188 / 105 / 90 MB）仍留在服务器 `results/batch_20261026_a/`。

## 5. 包内容

- `runs/f01…f04/`：每个 run 的 `metrics.json`、`val_pred.npz`、`train.log`
- `submission/`：提交 CSV、meta、`check.txt`（行数/表头/SHA-256）
- `baseline_official_valid.json`
- `logs/cxr26_103909_0..3.log`
- `REPORT_batch26.md`、`FILELIST.txt`、`SHA256SUMS.txt`
