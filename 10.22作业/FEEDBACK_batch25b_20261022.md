# 反馈 · batch_20261025_b（SSL 预训练 + 微调链）

日期：2026-10-22
仓库：`~/projects/cxr-multilabel`，HEAD `b1509618c2c2f8d1f32785f67e8bdb323b19ce5b`（与作业单要求一致）
作业单：`给黄建豪的作业单_batch20261025b.md`

## 一、提交情况（已按原命令执行，未改任何文件）

`bash experiments/batch_20261025_b/submit.sh` 返回 RC=0，输出 5 行 ✅：

```
✅ ssl_pretrain.py 存在
✅ SimCLR 损失实现存在
✅ train.py 支持 init_from
✅ SSL 有断点续训
✅ SSL 到上限会保存部分骨干
```

两个 job id：

```
============ 作业1：SSL 预训练 ============
  SSL job id = 108448
============ 作业2：微调数组（2 个）============
  微调 job id = 108449
```

提交参数（脚本原样，未改）：SSL `--time=4:00:00`、`--max-hours 3.5`、`crop 224`、`batch 96`、`epochs 100`；微调 `--array=0-1%1`、`--dependency=afterany:108448`、`--time=4:00:00`。

## 二、SSL 作业 108448：首个 step 崩溃（非 OOM）

- 节点：anode21，NVIDIA A100-SXM4-80GB
- 开始：2026-10-22 14:47:15；日志 908 B，SHA-256 `244eed103b50f57ee00d667cdc9fb5d5a631d20d5395c7631ce6efb939b3003f`
- 无任何 `loss=` / `[epoch ...]` 行，未完成一个 step

日志 `experiments/batch_20261025_b/logs/ssl_108448.log` 全文：

```
==============================================================
[ssl] host  = anode21
[ssl] start = 2026-10-22 14:47:15
GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-64264d29-ad72-b071-d67f-16984bbaa39b)
==============================================================
[ssl] backbone=convnext_tiny  params=27.82M  特征维度=768
[ssl] train 图数=30,344  crop=224  batch=96
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 276, in <module>
    main()
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 232, in main
    loss = nt_xent(model(v1), model(v2), args.temp)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 147, in nt_xent
    sim.fill_diagonal_(-1e9)
RuntimeError: value cannot be converted to type c10::Half without overflow
```

核对项：`train 图数=30,344` 命中；`Traceback` 存在；`CUDA out of memory` 无。**不是 OOM，因此作业单允许的 `batch-size 96→64` 修改未使用，也未改任何参数。**

产物状态：`results/ssl/` 为空目录（0 文件），无 `cnx_t_ssl.pth`、无 `*.resume.pth`；`results/batch_20261025_b/ssl_train.log` 648 B（`tee` 同内容副本）。

## 三、微调作业 108449（array 0-1%1）：因缺 SSL 骨干秒退

`afterany` 在 SSL 退出后立即启动。两个 task 均在 anode26，GPU 同上（UUID `GPU-0931dd55-e590-3865-2f13-3af7fb432ae0`）。

| task | run_id | start | 日志 | 大小 | SHA-256 |
|---|---|---|---|---|---|
| 0 | m01_convnext_t_ssl_320_e10_s7_full | 2026-10-22 14:48:46 | `cxr25b_108449_0.log` | 2,222 B | `897db04df584453aa3cf4edbd82b4b2482e6886b2be6fa53a23493642dad6f64` |
| 1 | m02_convnext_t_ssl_320_e10_s42_full | 2026-10-22 14:49:44 | `cxr25b_108449_1.log` | 2,228 B | `fb1e6e111d43bb7d0a466af3c8fc8819f1634e92d8ac6ea3f2ea3d58ae99b269` |

两个日志的公共关键段（逐字）：

```
  cfg.amp = True
  cfg.batch_size = 32
  cfg.epochs = 10
  cfg.fold = 0
  cfg.init_from = results/ssl/cnx_t_ssl.pth
  cfg.model = convnext_tiny
  cfg.pretrained = True
  cfg.size = 320
  cfg.valid_official = True
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study

⚠️  pretrained=true：使用 ImageNet 预训练权重。
    官方 FAQ 已确认允许：『可以用外部开源的预训练模型权重，不限制』

⚠️  init_from = results/ssl/cnx_t_ssl.pth（本地骨干权重，会覆盖上面的初始化）
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 1047, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 746, in main
    raise FileNotFoundError(f"init_from 指向的权重不存在: {init_path}")
FileNotFoundError: init_from 指向的权重不存在: results/ssl/cnx_t_ssl.pth
[INTERNAL] train.py 异常: FileNotFoundError: init_from 指向的权重不存在: results/ssl/cnx_t_ssl.pth
```

## 四、当前状态

- `squeue -u $USER`：无作业（两个作业均已退出）
- `results/ssl/`：空（0 文件）
- `results/batch_20261025_b/m01_convnext_t_ssl_320_e10_s7_full/`：空
- `results/batch_20261025_b/m02_convnext_t_ssl_320_e10_s42_full/`：空
- 无 `metrics.json` / `val_pred.npz`，无任何 `best.pth`
- `init_from` 的 `missing(骨干)` 核对无法进行（进程在加载权重前退出）

## 五、边界与未做事项

未修改 `src/`、`configs/`、`submit.sh`、`job.sh`、`job_ssl.sh`，未改 `--array` / `--dependency` / `--time` / `--batch-size`；未重试、未手工 sbatch、未单独重提微调；未 commit / push；未上传任何内容；批次 E 第 2 批（c01–c03、d01–d02）未启动。

## 六、复现命令（修复后按同一命令重跑即可）

```bash
cd ~/projects/cxr-multilabel
git fetch origin && git checkout main && git pull --ff-only
git log --oneline -1        # 当前 b150961
bash experiments/batch_20261025_b/submit.sh
```
