# 反馈 · batch_20261026_b（BioViL-T 对照）——N2 加载权重崩溃

日期：2026-10-22
仓库：`~/projects/cxr-multilabel`，HEAD `b0aa9a94900360932b0c1c410b936b9b04ba571d`（与作业单 `b0aa9a9` 一致）
作业单：`给黄建豪的作业单_batch20261022b.md`（第 2 件）

## 一、提交与预检（全部命中）

`bash experiments/batch_20261026_b/submit.sh` RC=0，预检逐行：

```
✅ train.py 支持 init_from
✅ 转换脚本存在
[prep] 下载 BioViL-T 图像编码器（约 105MB）...
✅ sha256 与 HF 官方 LFS oid 一致
✅ 已保存：/home/scc/pb24010438/projects/cxr-multilabel/weights/biovil/biovil_t_resnet50.pth  (97.8 MB)
加载自检：
  覆盖 320/320 键
  missing(骨干) = 无
  unexpected    = 无
  ✅ BioViL-T 主干可以完整装进 torchvision resnet50
切分 md5: bb6f3d283154c2aee6cf898dd9db33cd（期望 bb6f3d283154c2aee6cf898dd9db33cd）
将执行（共 2 个，只应有两个 n0*）：
  [0] n01_resnet50_imagenet_320_e10_s7_full  (resnet50, init_from=未设置)
  [1] n02_resnet50_biovil_320_e10_s7_full  (resnet50, init_from=weights/biovil/biovil_t_resnet50.pth)
Submitted batch job 108994
```

作业：`cxr26b`，array `0-1%1`。

## 二、N1（n01，ImageNet）正常完成

- 19:10:08 → 19:19:41，`exit=0`，用时 9.19 分钟
- 最佳 epoch **4**，官方 valid macro_auc **0.7838008315894973**，macro_f1 0.41489933897225806
- 逐类 AUC：0.7190 / 0.8509 / 0.7438 / 0.6822 / 0.8706 / 0.7602 / 0.7773 / 0.6704 / 0.8977 / 0.8659
- `results/batch_20261026_b/n01_resnet50_imagenet_320_e10_s7_full/` 三件套已生成（metrics.json / val_pred.npz / train.log），另有 best.pth
- 全程无 Traceback / OOM

## 三、N2（n02，BioViL-T）加载权重秒崩

- 19:19:42 启动，anode16，A100-SXM4-80GB
- 日志 `experiments/batch_20261026_b/logs/cxr26b_108994_1.log`（2,996 B）全文关键段：

```
⚠️  init_from = weights/biovil/biovil_t_resnet50.pth（本地骨干权重，会覆盖上面的初始化）
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 1047, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 749, in main
    _missing, _unexpected = model.load_state_dict(_sd, strict=False)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 2635, in load_state_dict
    raise RuntimeError(
RuntimeError: Error(s) in loading state_dict for ResNet:
	size mismatch for fc.weight: copying a param with shape torch.Size([1000, 2048]) from checkpoint, the shape in current model is torch.Size([10, 2048]).
	size mismatch for fc.bias: copying a param with shape torch.Size([1000]) from checkpoint, the shape in current model is torch.Size([10]).
[INTERNAL] train.py 异常: RuntimeError: Error(s) in loading state_dict for ResNet:
	size mismatch for fc.weight: copying a param with shape torch.Size([1000, 2048]) from checkpoint, the shape in current model is torch.Size([10, 2048]).
	size mismatch for fc.bias: copying a param with shape torch.Size([1000]) from checkpoint, the shape in current model is torch.Size([10]).
```

- 零 step，未生成 metrics.json / val_pred.npz / best.pth；`results/batch_20261026_b/n02_.../` 仅有 train.log（1,026 B）
- `missing(骨干)` 无法核对（进程在加载阶段退出）

## 四、根因

转换脚本 `scripts/convert_biovil_weights.py` 把源权重里所有 `encoder.encoder.*` 键整体剥前缀保留，而 **BioViL 图像编码器自身就带一个 1000 类 `fc`**，因此转换产物 `weights/biovil/biovil_t_resnet50.pth` **共 320 个键 = 318 个主干键 + `fc.weight (1000,2048)` + `fc.bias (1000,)`**（已只读核对，未改动文件）：

```
total keys 320
fc keys: ['fc.weight', 'fc.bias']
{'fc.weight': (1000, 2048), 'fc.bias': (1000,)}
```

`torch.nn.Module.load_state_dict(..., strict=False)` **只忽略缺失/多余键，不忽略形状不符**；checkpoint 的 1000 类分类头与模型的 10 类分类头冲突 → RuntimeError。

**自检为什么没抓到**：转换脚本里的加载自检用 `tvm.resnet50(weights=None)`（1000 类参考模型），checkpoint 与 1000 类模型完全对齐，所以打印「覆盖 320/320、missing(骨干)=无」；提交脚本里的第二道自检同样用 1000 类参考模型。真实训练模型是 10 类，自检路径与实际调用路径不一致——和 batch25b 的 autocast 自检是同一类问题（自检没有模拟真实模型）。

## 五、修复建议（未实施，供林子航参考）

1. **首选：转换脚本保存前剔除 `fc.*`**（`{k: v for k, v in sd.items() if not k.startswith("fc.")}`），得到 318 键的纯主干。这样 `strict=False` 会把 `fc.*` 记为 missing，正常加载。
2. **自检改为用真实 10 类模型**：`tvm.resnet50(weights=None); ref.fc = nn.Linear(2048, 10)`，再 `load_state_dict(strict=False)`，要求 `missing(骨干)=无`、`unexpected=无`。
3. 不建议在 `train.py` 里过滤 fc 键（属于 `src/` 改动，且有其他批次依赖）。

## 六、当前状态

- `squeue -u $USER`：空（`108994_0` exit=0，`108994_1` 崩溃退出；`sacct` 在本集群无记账数据）
- n01：三件套 + best.pth 完整
- n02：仅 train.log，其余空
- 未重试、未手工 sbatch、未改 `src/` / `configs/` / 转换脚本 / `submit.sh`、未改 `--array` / `--time` / `--dependency`、未换下载源
- 未上传任何内容；第 1 件的 CSV 已生成并回传本机，待用户核对后再决定是否上传

## 七、复现命令（修复后按同一命令重跑）

```bash
cd ~/projects/cxr-multilabel
git fetch origin && git checkout main && git pull --ff-only
git log --oneline -1        # 修复提交号
bash experiments/batch_20261026_b/submit.sh
```

注意：重跑前需删除旧的 `weights/biovil/biovil_t_resnet50.pth` 或确认 prepare 脚本会重新生成（其幂等逻辑可能直接复用旧文件）。
