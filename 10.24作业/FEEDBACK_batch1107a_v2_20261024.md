# batch_20261107_a（第二版）执行回执：任务 0–2 成功，任务 3 崩溃（`No module named 'src'`），无 CSV

- 执行时间：2026-10-24 21:52:42 – 22:27:46（服务器时间），作业 **112262**
- 仓库：`~/projects/cxr-multilabel`，HEAD **`3e4c8f2dc7ee201b703e690f4bab17ec35d41eb4`**（`main`，≥ 作业单要求的 `8e13006`）
- 结论：一个作业 `--array="0-3%1"` 串行。**任务 0 / 1 / 2 均 `exit=0`**；**任务 3 在决策脚本第一屏后崩溃**，`_final/` 为空，**无 `submission_best.csv`、无 `pick_report.json`**。
- 处置：按作业单停手——未重跑、未手工 sbatch、未改任何文件。任务 3 的完整 stderr 见第五节。

## 一、`submit.sh` 完整输出（全绿，提交 job 112262）

```text
nohup: ignoring input
======================================================================
 提交 batch_20261107_a · 容量线 + 离线决策出 CSV（一个作业）

  为什么是容量：13 个成员单模全挤在 0.795–0.804，集成 Top-20 全落在
  0.8160±0.0004。换组合到顶了，唯一没动过的轴是**容量**。
   v01 convnext_base   fp16≈177MB   （配合 4 个锚点合计 412MB，仍在上限内）
   v02 efficientnet_v2_m fp16≈108MB

  任务 0..1  2 个容量训练（配方与 i01 逐位相同，只换 backbone）
  任务 2     13 个成员 valid+test 概率，各带 hflip-TTA
  任务 3     决策 + **出 submission.csv**（含 0.81514 复现验收点）
======================================================================

【0】自身静态检查
  ✅ 没有「命令替换裸用 grep」
  ✅ 所有 grep 都加了 -- 保护（模式串以 - 开头也不会被当成选项）

【1】代码前置检查
  ✅ scripts/collect_member_probs.py 含 '--tta-out'
  ✅ scripts/collect_member_probs.py 含 'def predict_study'
  ✅ scripts/pick_final_ensemble.py 含 'def perclass_on_set'
  ✅ scripts/pick_final_ensemble.py 含 'GATE_EXPECT'
  ✅ scripts/pick_final_ensemble.py 含 'def best_single_subset'
  ✅ scripts/pick_final_ensemble.py 含 'MIN_TTA_GAIN'
  ✅ src/train.py 含 'grouped_batch'
  ✅ src/train.py 含 'def supcon_loss'
  ✅ src/train.py 含 'provenance'
  ✅ src/dataset.py 含 'rrc_min'

【2】合规硬闸必须真的会拦（5 个用例，约 2 分钟，中间没输出是在 import torch）
  ✅ 医学权重 BioViL      被拦=True 跑完=False
  ✅ 医学权重 XRV         被拦=True 跑完=False
  ✅ test_matched     被拦=True 跑完=False
  ✅ supcon+mixup 互锁  被拦=True 跑完=False
  ✅ 干净配置对照           被拦=False 跑完=True
  ✅ 该拦的全拦住，干净配置没被误拦

【2b】两个新脚本的冒烟（这批的交付点全靠它们）
  ✅ scripts/collect_member_probs.py --help
  ✅ scripts/pick_final_ensemble.py --help
  ✅ collect 认识 --tta-out
  ✅ collect 认识 --limit-studies
  ✅ 没有概率时 RC=2 且明确报错（不是静默出空文件）
  ✅ 两个脚本都能跑，护栏也在

【3】config 合法性
  ✅ config 全部合法（v 组容量点 / e6 / grouped / hflip / 全量）

【4】成员清单
  候选成员 13 个（应为 13 = 4 锚点 + 4 i 组 + s04 + t01 + t02 + 2 容量）
  ✅ 每一行都是合法 run_id（没有注释或标题）
  ✅ 没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06
  ✅ 0.81514 复现验收点的 5 个成员全在池子里
  ✅ 2 个新 config 都在清单里

【5】数据与缓存
  ✅ 320 缓存与切分都在（本批只用 320）

切分 md5: bb6f3d283154c2aee6cf898dd9db33cd（期望 bb6f3d283154c2aee6cf898dd9db33cd）
将执行的 2 个训练 run：
  [0] v01_convnextbase_full_e6_grouped_hflip_s42
       convnext_base@320 e6 seed42  grouped=true hflip=0.5 全量=true
  [1] v02_efficientnetv2m_full_e6_grouped_hflip_s42
       efficientnet_v2_m@320 e6 seed42  grouped=true hflip=0.5 全量=true

提交作业（数组 0-3%1，共 4 个任务）…
  Submitted batch job 112262

==============================================================
 已提交：Submitted batch job 112262
   任务 0-1  2 个容量训练（串行，约 35 分钟）
   任务 2        收集 valid+test 概率（含 TTA，约 25 分钟）
   任务 3       决策 + 出 CSV（不到 1 分钟）
==============================================================
```

【0】的两条 ✅（`--` 保护 + 自检）都在，v1 的误报 `[FAIL] '--tta-out'` 已消失。

## 二、四个任务时间线

| 任务 | 内容 | 开始 | 结束 | 用时 | 结果 |
|---|---|---|---|---|---|
| 0 | v01 convnext_base 训练 | 21:52:42 | 22:07:21 | 14m39s | `exit=0` |
| 1 | v02 efficientnet_v2_m 训练 | 22:07:22 | 22:24:25 | 17m03s | `exit=0` |
| 2 | 13 成员 valid+test 概率（含 TTA） | 22:24:26 | 22:27:45 | 3m19s | `exit=0`，4 个 npz 齐 |
| 3 | 决策 + 出 CSV | 22:27:46 | 立即 | < 1s | **RC=3，`ModuleNotFoundError`** |

整个作业 21:52:42 → 22:27:46，共 **35 分 04 秒**（预估 60 分钟）。

## 三、任务 0 / 1：两个容量点（official valid，859 studies）

| 任务 | run | 模型 | macro-AUC | best ep | 分钟 | 参数量 | fp32 | 对照 Δ |
|---|---|---|---|---|---|---|---|---|
| 0 | v01 | convnext_base | **0.8053958361818362** | 6/6 | 13.8 | 87,576,714 | 334.1 MB | **+0.0067388**（vs i01 0.7986570355） |
| 1 | v02 | efficientnet_v2_m | **0.8022472800494838** | 4/6 | 16.9 | 52,871,166 | 201.7 MB | +0.0012555（vs i04 0.8009917509） |

- **v01 ≥ +0.005 达标**：容量（convnext_tiny → base）是真实缺口，+0.00674。
- **v02 在 ±0.005 噪声带内**：同容量级换族（effv2_s → effv2_m）没有收益。
- v01 同时刷新**单模最好成绩**：此前最好单模是 t02 0.8039487，v01 高 **+0.0014472**。
- ⚠️ v01 的 best epoch 落在**最后一轮 6/6**（v02 在第 4 轮），容量线可能还没训够；这是下一批「在容量上加深」的直接依据。
- 两跑 `Traceback / RuntimeError / FileNotFoundError` 均 0 条，`[合规]` 均 0 条，`grouped_batch` 各 2 条。
- 部署预算：v01 fp16 ≈ 167.0 MB，与 4 个锚点（g04+k01+k04+m02，fp16 ≈ 235.0 MB）合计 **≈ 402.1 MB ≤ 500 MB**，容量点可以进最终集成。

## 四、任务 2：13 成员概率收集（`exit=0`）

- `[collect] 成员数 = 13`，`✅ 13 个成员的 best.pth 都在`；valid / test 两段都打印 `TTA=hflip`。
- valid：859 studies / 1,422 图；test：1,414 studies / 2,218 图。
- 全部成员 fp32 合计 **1744.0 MB**（fp16 约 872.0 MB），预算要在子集里挑。
- 产物（`results/batch_20261107_a/_infer/`）：

| 文件 | 大小 | 时间 |
|---|---|---|
| `valid/valid_probs.npz` | 306K | 22:26 |
| `valid/valid_probs_tta.npz` | 325K | 22:26 |
| `valid/collect_meta.json` | 5.5K | 22:26 |
| `test/test_probs.npz` | 470K | 22:27 |
| `test/test_probs_tta.npz` | 503K | 22:27 |
| `test/collect_meta.json` | 5.5K | 22:27 |

- 日志收尾：`[collect] end = 2026-10-24 22:27:45  exit=0` + `[collect] 四个 npz 齐了：valid/test × plain/tta`。
- 13 个成员的 valid 单模值与清单一致（例：v01 0.8053958、v02 0.8022473、i05 0.8038904、t02 0.8039487、i01 0.7986570）。

## 五、任务 3 完整日志（原样）

```text
==============================================================
[job] batch   = batch_20261107_a
[job] task    = 3 / 共 4 个
[job]           0..1 训练 | 2 收集概率 | 3 决策出 CSV
[job] host    = anode20
[job] start   = 2026-10-24 22:27:46
==============================================================
GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-ee968a83-6a06-3a3f-fe2e-e8dffb343f28)
[job] 这是决策任务
==============================================================
[decide] batch = batch_20261107_a
[decide] host  = anode20
[decide] start = 2026-10-24 22:27:46
==============================================================
[decide] ✅ 四个 npz 都在
========================================================================================
PICK  候选 13  预算 500.0 MB（fp16，按并集算）
========================================================================================
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/scripts/pick_final_ensemble.py", line 440, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/scripts/pick_final_ensemble.py", line 236, in main
    from src.dataset import load_label_map
ModuleNotFoundError: No module named 'src'
[INTERNAL] ModuleNotFoundError: No module named 'src'

[FAIL] run_decide.sh 在第 38 行异常退出（RC=3）—— 决策/出 CSV 没完成
```

`results/batch_20261107_a/_final/` 为空（`ls -la` 只有 `.` 和 `..`）。

## 六、根因：决策脚本缺 `sys.path.insert`（同目录兄弟脚本都有）

- `experiments/batch_20261107_a/run_decide.sh` 第 38 行按**绝对路径**调用：
  `"$PY" "$REPO/scripts/pick_final_ensemble.py" ...`
- Python 用脚本路径设 `sys.path[0]`，此时是 `<repo>/scripts`；虽然 `run_decide.sh` 先 `cd "$REPO"`，但 **cwd 不会自动进 `sys.path`**，所以 `src` 包（仓库根）不可见。
- `scripts/pick_final_ensemble.py` 顶部只 import 标准库 + numpy（`sys`、`Path` 都在），**全文没有任何 `sys.path.insert`**；`from src.dataset import load_label_map` 直到 `main()` 内第 **236** 行才执行。
- 同目录两个兄弟脚本都做了这件事，所以任务 2 能跑：
  - `scripts/collect_member_probs.py:39` → `sys.path.insert(0, str(Path(__file__).resolve().parent.parent))`
  - `scripts/search_ensemble_clean.py:42` → 同一行
  - `scripts/pick_final_ensemble.py` → **没有**

**为什么【2b】没拦住**：两个冒烟都到不了第 236 行——

1. `--help`：argparse 在 `parse_args()` 阶段就退出，`main()` 根本没进；
2. 「没有概率时 RC=2」：在 npz 读取处提前返回，也在第 236 行之前。

所以【2b】打印的「两个脚本都能跑」只证明了语法/argparse，不证明 `src` 能 import。

**建议修法（与兄弟脚本一致，一行）**：在 `scripts/pick_final_ensemble.py` 的 `from pathlib import Path`（第 24 行）之后加：

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

**建议加固（防止同类回归）**：把第 236 行的 `from src.dataset import load_label_map` 提到模块顶层（放上面这行之后）。这样 `--help` 冒烟也会真正执行 `src` 导入，路径不对时【2b】立即失败，而不是等 35 分钟后在任务 3 才炸。

**补跑范围**：四个 npz 已在盘上且校验正常，**只需补跑任务 3**；不需要重训、不需要重跑任务 2。按纪律本次未执行任何补跑，等修复后由作业单指示。

## 七、当前可复用状态（服务器上）

- 仓库 `main` / `3e4c8f2`，工作区与本批相关的改动只有历史遗留的 `M experiments/batch_20261019_a/l2_paths.env`（未触碰）。
- `results/batch_20261107_a/v01_.../` 与 `v02_.../`：`metrics.json`、`provenance.json`、`checkpoints.jsonl`、`val_pred.npz`、`train.log`、`best.pth`、`epoch_*.pth` 全在（**未删、未 git add**）。
- `_infer/`：4 个 npz + 2 个 `collect_meta.json` 全在（见第四节）。
- `_final/`：空。
- 未创建 `/tmp/packP`，未推 `results/batch_20261107_a` 分支，未上传任何 CSV，main 未动。

## 八、边界

- 未改 `src/` / `scripts/` / `configs/` / `submit.sh` / `ensemble_members.txt` / `--array=...%1`，一个字节都没动。
- 未手工 sbatch、未重试任务 3、未绕过门禁；未删任何 `epoch_*.pth`；未跳过任务 2（它本来就跑完了）。
- 未推 main、未 git add 权重、未上传 CSV、未与其他批次混跑。
- 任务 3 崩溃发生在 GPU 刚分配后，实际算力消耗可忽略；训练与收集共 35 分钟有效产出已保留。
