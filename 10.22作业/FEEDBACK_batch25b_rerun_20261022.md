# 反馈 · batch_20261025_b 重跑（HEAD 95a146a，SSL 仍首步崩溃）

日期：2026-10-22 15:0x
仓库：`~/projects/cxr-multilabel`，HEAD `95a146a07dfdca909b2e4f378aaf21a3ced1d2e2`
本批此前记录：`FEEDBACK_batch25b_20261022.md`（b150961，同一位置崩溃）

## 一、提交与自检：6 项全过

`bash experiments/batch_20261025_b/submit.sh` 原样执行，RC=0。输出：

```
✅ ssl_pretrain.py 存在
✅ SimCLR 损失实现存在
✅ train.py 支持 init_from
✅ SSL 有断点续训
✅ SSL 到上限会保存部分骨干

nt_xent 的 fp16 自检（模拟 AMP 下的 half 输入）：
  ✅ half 输入不溢出，loss=3.4686（内部已转 fp32）
```

```
============ 作业1：SSL 预训练 ============
  SSL job id = 108470

============ 作业2：微调数组（2 个）============
  微调 job id = 108471
```

提交前 `squeue -u $USER` 为空。未改任何文件、未改任何参数。

## 二、SSL 108470：仍然首个 step 崩溃，报错与上次完全相同

- 节点：anode16，NVIDIA A100-SXM4-80GB（UUID `GPU-e4463f77-0b35-2ed7-ea9b-8fa492afe0cb`）
- `[ssl] start = 2026-10-22 15:03:33`
- 日志 `ssl_108470.log`：908 B，SHA-256 `a6264294ba03f21ee9b7b7d949739f5ac9a96fca4bee53b6e91dbfbdb6295adb`
- 仍无任何 `loss=` / `[epoch ...]` 行，零 step

全文：

```
==============================================================
[ssl] host  = anode16
[ssl] start = 2026-10-22 15:03:33
GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-e4463f77-0b35-2ed7-ea9b-8fa492afe0cb)
==============================================================
[ssl] backbone=convnext_tiny  params=27.82M  特征维度=768
[ssl] train 图数=30,344  crop=224  batch=96
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 284, in <module>
    main()
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 240, in main
    loss = nt_xent(model(v1), model(v2), args.temp)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/ssl_pretrain.py", line 155, in nt_xent
    sim.fill_diagonal_(-1e9)
RuntimeError: value cannot be converted to type c10::Half without overflow
```

`train 图数=30,344` 命中；`CUDA out of memory` 无（**不是 OOM**，`--batch-size 96→64` 未使用）。

## 三、微调 108471（array 0-1%1）：再次因缺骨干秒退

| task | run_id | 日志 | 大小 | SHA-256 |
|---|---|---|---|---|
| 0 | m01_convnext_t_ssl_320_e10_s7_full | `cxr25b_108471_0.log` | 2,222 B | `45c00cc263499f1188d995aaf6b0af8e2d458e4313e1e8fc296c1364c3593898` |
| 1 | m02_convnext_t_ssl_320_e10_s42_full | `cxr25b_108471_1.log` | 2,228 B | `4ed5226c7834d6cdf4093714eec123711a518a9be74808bda72adab15c0d881c` |

公共关键段（逐字）：

```
  cfg.init_from = results/ssl/cnx_t_ssl.pth
train 30,344 图 / 18,513 study
valid 1,422 图 / 859 study

⚠️  init_from = results/ssl/cnx_t_ssl.pth（本地骨干权重，会覆盖上面的初始化）
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 1047, in <module>
    sys.exit(main())
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 746, in main
    raise FileNotFoundError(f"init_from 指向的权重不存在: {init_path}")
FileNotFoundError: init_from 指向的权重不存在: results/ssl/cnx_t_ssl.pth
[INTERNAL] train.py 异常: FileNotFoundError: init_from 指向的权重不存在: results/ssl/cnx_t_ssl.pth
```

`missing(骨干)` 核对无法进行（进程在加载权重前退出）。

## 四、现象与代码事实（供定位，不做修改）

1. `src/ssl_pretrain.py:239` 调用点位于 autocast 内：

```python
with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
    loss = nt_xent(model(v1), model(v2), args.temp)
```

2. 本次修复在 `nt_xent` 开头加了 `z1, z2 = z1.float(), z2.float()`（`95a146a` 的唯一改动，+10/−1），但 `sim = z @ z.t() / temp` 里的 `@`（matmul）在 autocast 内会再次把 fp32 输入降为 fp16，因此 `sim` 仍是 half，`fill_diagonal_(-1e9)` 依旧溢出。崩溃行号从 147 变成 155，与新增的 8 行 docstring/转换一致。
3. `submit.sh` 的 fp16 自检是在 **autocast 之外** 用 half 张量直接调 `nt_xent` 的：`.float()` 后能正常算，所以自检通过；它没有覆盖“调用点在 autocast 内”的真实路径。

推断（仅供参考）：最小修法是把损失计算移出 autocast（例如 `with torch.autocast("cuda", enabled=False):` 包住调用，或在 `nt_xent` 内对 matmul 结果再 `.float()`），并让自检模拟 autocast 上下文而不是只传 half 输入。

## 五、当前状态

- `squeue -u $USER`：空（108470、108471 均已退出）
- `results/ssl/`：空（0 文件，无 `cnx_t_ssl.pth`、无 `*.resume.pth`）
- `results/batch_20261025_b/m01_convnext_t_ssl_320_e10_s7_full/`：仅 `train.log` 1,008 B，无 metrics/npz
- m02 目录：空
- 无 `metrics.json` / `val_pred.npz` / `best.pth`，`/tmp/batch25b_results.tar.gz` 未生成

## 六、边界与未做事项

未修改 `src/`、`configs/`、`submit.sh`、`job.sh`、`job_ssl.sh`；未改 `--array` / `--dependency` / `--time` / `--batch-size`；未重试、未手工 sbatch、未单独重提微调；未 commit / push；未上传任何内容；批次 E 第 2 批（c01–c03、d01–d02）未启动。

## 七、复现命令

```bash
cd ~/projects/cxr-multilabel
git fetch origin && git checkout main && git pull --ff-only
git log --oneline -1        # 当前 95a146a
bash experiments/batch_20261025_b/submit.sh
```
